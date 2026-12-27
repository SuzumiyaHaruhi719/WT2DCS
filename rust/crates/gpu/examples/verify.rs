//! WT2DCS_REF points to the directory containing dcs/ and pair/.
//! verify [rays per class per mesh] [exact|tree|bench|build] [adapter index] [pair substring]
use glam::Vec3;
use gpu::{Bvh, Camera, Card, Filter, Hit, Query, Ray, Scene, cpu};
use npyz::npz::NpzArchive;
use std::{env, path::Path, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const PAIRS: [&str; 5] = [
    "f_14b__f14b",
    "su_27__su27",
    "mi_24p__mi24p",
    "f_86f2__f86f",
    "bf_109k_4__bf109k4",
];

fn load(path: &Path) -> Result<Vec<[Vec3; 3]>> {
    let mut npz = NpzArchive::open(path)?;
    let a = npz.by_name("p")?.ok_or("no p")?;
    if !matches!(a.shape(), [_, 3, 3]) || a.order() != npyz::Order::C {
        return Err("expected contiguous triangles".into());
    }
    let mut p = vec![[Vec3::ZERO; 3]; a.shape()[0] as usize];
    let out = bytemuck::cast_slice_mut::<_, f32>(&mut p);
    match a.try_data::<f32>() {
        Ok(data) => {
            for (x, y) in out.iter_mut().zip(data) {
                *x = y?
            }
        }
        Err(a) => {
            for (x, y) in out.iter_mut().zip(a.data::<f64>()?) {
                *x = y? as f32
            }
        }
    }
    Ok(p)
}

fn make_rays(p: &[[Vec3; 3]], start: usize, n: usize, kind: usize) -> Vec<Ray> {
    (start..start + n)
        .map(|i| {
            let mut seed = (i as u32).wrapping_mul(2654435761);
            let mut rnd = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / 16777216.
            };
            let [a, b, c] = p[((rnd() * p.len() as f32) as usize).min(p.len() - 1)];
            let center = (a + b + c) / 3.;
            let normal = (b - a).cross(c - a).normalize_or_zero();
            let d = if kind == 1 {
                ((b - a).normalize_or_zero() + normal * (rnd() * 0.002 + 0.00001))
                    .normalize_or_zero()
            } else if i % 8 == 0 {
                [Vec3::X, Vec3::Y, Vec3::Z][i / 8 % 3]
            } else {
                (Vec3::new(rnd(), rnd(), rnd()) - Vec3::splat(0.5)).normalize_or_zero()
            };
            let direction = if d == Vec3::ZERO { Vec3::Z } else { d };
            let distance = match kind {
                1 => 0.05,
                2 => 0.005,
                _ => 1. + rnd() * 9.,
            };
            Ray {
                origin: center - direction * distance,
                direction,
                near: 0.,
                far: if kind == 2 { 0.02 } else { 50. },
            }
        })
        .collect()
}

fn same(a: Hit, b: Hit) -> bool {
    a.face == b.face || (a.found() && b.found() && (a.t - b.t).abs() <= 2e-6 + 1e-6 * a.t.abs())
}

fn check(bvh: &Bvh, scene: &Scene, p: &[[Vec3; 3]], n: usize, tree: bool) -> Result<usize> {
    let mut failed = 0;
    for kind in 0..3 {
        let total = if kind == 2 { n.div_ceil(4) } else { n };
        let mut bad = [0usize; 2];
        let mut misses = [0usize; 2];
        let mut fallback = 0;
        for start in (0..total).step_by(32768) {
            let rays = make_rays(p, start, 32768.min(total - start), kind);
            let q = if kind == 2 {
                Query::Nearest
            } else {
                Query::K(8)
            };
            let filter = Filter {
                exact: !tree,
                ..Default::default()
            };
            let baseline = cpu::cast(bvh, &rays, q, filter)?;
            let reference = if tree {
                baseline
            } else {
                let exact = cpu::exact(bvh, &rays, q, filter)?;
                fallback += exact
                    .iter()
                    .zip(&baseline)
                    .filter(|(a, b)| !same(**a, **b))
                    .count();
                exact
            };
            let gpu = scene.cast(&rays, q, filter)?;
            let first = if kind != 2 {
                scene.cast(&rays, Query::First, filter)?
            } else {
                Vec::new()
            };
            for (i, (&a, &b)) in reference.iter().zip(&gpu).enumerate() {
                let agrees = |a: Hit, b: Hit| {
                    same(a, b) || (tree && a.found() && b.found() && (a.t - b.t).abs() <= 0.00005)
                };
                if !agrees(a, b) && bad[1] < 2 {
                    println!("    slot {i} expected {a:?} got {b:?}");
                }
                bad[1] += usize::from(!agrees(a, b));
                misses[1] += usize::from(a.found() && !b.found());
                if kind != 2 && i % 8 == 0 {
                    bad[0] += usize::from(!agrees(a, first[i / 8]));
                    misses[0] += usize::from(a.found() && !first[i / 8].found());
                }
            }
        }
        println!(
            "  {} {total} bad={bad:?} missing={misses:?} CPU={fallback}",
            ["random", "grazing", "nearest"][kind]
        );
        failed += bad[0] + bad[1] + fallback;
    }
    Ok(failed)
}

fn bench(scene: &Scene, p: &[[Vec3; 3]], card: &Card) -> Result<()> {
    let res = 2048;
    let camera = Camera {
        ray: Ray {
            origin: Vec3::new(-12., -12., 16.),
            direction: -Vec3::Z,
            near: 0.,
            far: 32.,
        },
        right: Vec3::X,
        up: Vec3::Y,
        step: 24. / res as f32,
        width: res,
        height: res,
    };
    scene.camera_batches(
        Camera {
            height: 4,
            ..camera
        },
        Filter::default(),
        |_| Ok(()),
    )?;
    let rays = make_rays(p, 0, 1 << 20, 0);
    let coherent: Vec<_> = (0..1 << 20)
        .map(|i| Ray {
            origin: camera.ray.origin
                + camera.step * Vec3::new((i % 1024) as f32 * 2., (i / 1024) as f32 * 2., 0.),
            ..camera.ray
        })
        .collect();
    for (cam, list) in [(true, &rays), (false, &rays), (false, &coherent)] {
        let mut max = 0f64;
        let mut count = 0;
        let mut usage = 0;
        let mut sample_time = std::time::Duration::ZERO;
        let mut dispatch_sec = 0.;
        let mut record = |b: gpu::Batch| {
            max = max.max(b.elapsed.as_secs_f64());
            count += b.count;
            dispatch_sec += b.elapsed.as_secs_f64();
            let sample = Instant::now();
            usage = usage.max(card.memory().unwrap_or_default().1);
            sample_time += sample.elapsed();
            Ok(())
        };
        let t = Instant::now();
        if cam {
            scene.camera_batches(camera, Filter::default(), &mut record)?
        } else {
            scene.batches(list, Query::First, Filter::default(), &mut record)?
        }
        let sec = (t.elapsed() - sample_time).as_secs_f64();
        println!(
            "  submission+wait {:.2} Mray/s",
            count as f64 / dispatch_sec / 1e6
        );
        println!(
            "  camera={cam} rays={count} {:.2} Mray/s max={:.2} ms peak_commit={} sampled_video={usage}",
            count as f64 / sec / 1e6,
            max * 1000.,
            gpu::peak_commit()
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build_global()?;
    let root = std::path::PathBuf::from(env::var("WT2DCS_REF")?);
    let args: Vec<_> = env::args().collect();
    let n = args.get(1).map_or(Ok(16), |v| v.parse::<usize>())?;
    let mode = args.get(2).map_or("exact", String::as_str);
    let only = args
        .get(3)
        .filter(|s| *s != "all")
        .map(|v| v.parse::<usize>())
        .transpose()?;
    if mode == "build" {
        let mut p = load(&root.join("pair/f_14b__f14b/geo.npz"))?;
        p.extend(
            load(&root.join("dcs/f14b.npz"))?
                .into_iter()
                .take(1500000 - p.len()),
        );
        let t = Instant::now();
        let b = Bvh::new(&p, None, None)?;
        println!(
            "{} faces {:?} {} bytes peak={}",
            p.len(),
            t.elapsed(),
            b.bytes(),
            gpu::peak_commit()
        );
        return Ok(());
    }
    let mut failed = 0;
    let adapters = Card::adapters(false);
    if adapters.is_empty() {
        return Err("no hardware adapter".into());
    }
    for (i, adapter) in adapters.iter().enumerate() {
        if only.is_some_and(|v| v != i) {
            continue;
        }
        let card = Card::open(adapter, Some(128 << 20))?;
        println!(
            "{i} {} {:?} free={:?} limit={}",
            card.info.name,
            card.info.backend,
            card.free_memory(),
            card.limits.max_storage_buffer_binding_size
        );
        for pair in PAIRS {
            if args.get(4).is_some_and(|v| !pair.contains(v)) {
                continue;
            }
            let key = pair.split_once("__").ok_or("pair key")?.1;
            let paths = [format!("dcs/{key}.npz"), format!("pair/{pair}/geo.npz")];
            let mut other = None;
            for (j, path) in paths.iter().enumerate() {
                let p = load(&root.join(path))?;
                let t = Instant::now();
                let bvh = Bvh::new(&p, None, None)?;
                println!(
                    "{path} faces={} build={:?} bytes={}",
                    p.len(),
                    t.elapsed(),
                    bvh.bytes()
                );
                let scene = Scene::new(&card, &bvh)?;
                if mode == "bench" {
                    drop(bvh);
                    if j == 0 {
                        other = Some(scene)
                    } else {
                        scene.cast(&make_rays(&p, 0, 8192, 0), Query::First, Filter::default())?;
                        bench(&scene, &p, &card)?;
                    }
                } else {
                    failed += check(&bvh, &scene, &p, n, mode == "tree")?;
                }
            }
            drop(other);
        }
    }
    if failed != 0 {
        return Err(format!("{failed} differences").into());
    }
    Ok(())
}
