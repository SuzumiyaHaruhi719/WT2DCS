use glam::{DVec3, Vec3};
use gpu::{Bvh, Card, Filter, Hit, Query, Ray, Result, Scene};
use rayon::prelude::*;
use soup::Mesh;
use std::collections::HashMap;

pub enum Cast<'a> {
    Cpu(gpu::cpu::TwoSided),
    Gpu(Scene<'a>),
}
impl<'a> Cast<'a> {
    pub fn new(card: Option<&'a Card>, p: &[[Vec3; 3]], exclude: &[bool]) -> Result<Self> {
        let groups: Vec<_> = exclude.iter().copied().map(u32::from).collect();
        let groups = (!groups.is_empty()).then_some(groups.as_slice());
        Ok(if let Some(c) = card {
            Self::Gpu(Scene::new(c, &Bvh::new(p, None, groups)?)?)
        } else {
            Self::Cpu(gpu::cpu::TwoSided::new(p, groups)?)
        })
    }
    pub fn cast(&self, r: &[Ray], query: Query, exclude: bool) -> Result<Vec<Hit>> {
        let f = Filter {
            exclude: exclude as u32,
            ..Default::default()
        };
        match self {
            Self::Cpu(b) => b.cast(r, query, f.exclude),
            Self::Gpu(s) => s.cast(r, query, f),
        }
    }
}
pub fn ray(origin: Vec3, direction: Vec3, far: f32) -> Ray {
    Ray {
        origin,
        direction,
        near: 0.,
        far,
    }
}
pub fn cross([a, b, c]: [Vec3; 3]) -> Vec3 {
    (b - a).cross(c - a)
}
pub fn normal(t: [Vec3; 3]) -> Vec3 {
    let v = cross(t);
    v / (v.length() + 1e-12)
}
pub fn center([a, b, c]: [Vec3; 3]) -> Vec3 {
    (a + b + c) / 3.
}
pub struct Surfaces {
    pub area: Vec<f64>,
    pub n: Vec<Vec3>,
    pub fin: Vec<bool>,
    pub group: Vec<u8>,
    pub sal: Vec<f32>,
}
fn sign(x: f64) -> i8 {
    (x > 0.) as i8 - (x < 0.) as i8
}
pub fn surfaces(d: &Mesh, p: &[[DVec3; 3]], scene: &Cast) -> Result<Surfaces> {
    if p.len() != d.len() {
        return Err(gpu::Error::Input(
            "supply original positions for each DCS face",
        ));
    }
    let area = |i: usize| {
        let [a, b, c] = p[i];
        (b - a).cross(c - a)
    };
    let centre = |i: usize| {
        let [a, b, c] = p[i];
        (a + b + c) / 3.
    };
    let n: Vec<_> = (0..d.len()).map(|i| super::unit(area(i))).collect();
    let up: Vec<_> = (0..n.len())
        .filter(|&i| n[i].z.abs() < 0.75 && n[i].y.abs() > 0.45)
        .collect();
    let rays: Vec<_> = up
        .iter()
        .map(|&i| ray((centre(i) - n[i] * 0.004).as_vec3(), -n[i].as_vec3(), 0.35))
        .collect();
    let hits = scene.cast(&rays, Query::First, d.hidden.contains(&false))?;
    let key = |i: usize| ((centre(i) * 2.).floor().as_ivec3(), sign(n[i].y));
    let mut sums = HashMap::new();
    for (&i, h) in up.iter().zip(hits) {
        let v = sums.entry(key(i)).or_insert([0f64; 2]);
        let a = area(i).length();
        v[0] += a;
        if h.found() && n[h.face as usize].dot(n[i]).abs() > 0.6 {
            v[1] += a
        }
    }
    let mut fin = vec![false; d.len()];
    for i in up {
        let [total, thin] = sums[&key(i)];
        fin[i] = thin > 0.5 * total.max(2e-9)
    }
    let mut group = Vec::with_capacity(d.len());
    let mut sal = Vec::with_capacity(d.len());
    for i in 0..n.len() {
        let y = centre(i).y;
        let outer = sign(y) == sign(n[i].y);
        let upper = if fin[i] { outer } else { n[i].z >= 0. };
        group.push(if y > 0. { 0 } else { 2 } + u8::from(!upper));
        sal.push(if fin[i] {
            if outer { 4. } else { 1. }
        } else if n[i].z > 0.3 {
            3.
        } else if n[i].z < -0.3 {
            1.5
        } else {
            2.5
        });
    }
    Ok(Surfaces {
        n: n.into_iter().map(|x| x.as_vec3()).collect(),
        area: (0..d.len()).map(|i| area(i).length() * 0.5).collect(),
        fin,
        group,
        sal,
    })
}

pub fn open_at(s: &Cast, points: &[(DVec3, DVec3)], reach: f32, skin: bool) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(points.len());
    let (sn, cs) = 50f64.to_radians().sin_cos();
    let dirs: [_; 8] = std::array::from_fn(|i| (i as f64 * std::f64::consts::FRAC_PI_4).sin_cos());
    for chunk in points.chunks(32768) {
        let mut rays = vec![ray(Vec3::ZERO, Vec3::ZERO, reach); chunk.len() * 9];
        rays.par_chunks_mut(9).zip(chunk).for_each(|(r, &(p, n))| {
            let u = n
                .cross(if n.x.abs() < 0.9 { DVec3::X } else { DVec3::Z })
                .normalize_or_zero();
            let v = n.cross(u);
            let make = |d: DVec3| ray((p + d * 0.002).as_vec3(), d.as_vec3(), reach);
            r[0] = make(n);
            for (a, (y, x)) in r[1..].iter_mut().zip(dirs) {
                *a = make(n * cs + sn * (u * x + v * y))
            }
        });
        out.extend(
            s.cast(&rays, Query::Any, skin)?
                .as_chunks::<9>()
                .0
                .iter()
                .map(|c| c.iter().filter(|h| !h.found()).count() as f32 / 9.),
        );
    }
    Ok(out)
}
pub fn openness(s: &Cast, p: &[[DVec3; 3]], n: &[DVec3], skin: bool) -> Result<Vec<[f32; 4]>> {
    openness_on(None, s, p, n, skin)
}
pub(super) fn openness_on(
    card: Option<&Card>,
    s: &Cast,
    p: &[[DVec3; 3]],
    n: &[DVec3],
    skin: bool,
) -> Result<Vec<[f32; 4]>> {
    use gpu::wgpu::*;
    static SOURCE: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        format!(
            "enable wgpu_f64; {}\n{}",
            gpu::TRACE,
            include_str!("cones.wgsl")
        )
    });
    let device = card.filter(|c| {
        c.device.features().contains(Features::SHADER_F64) && c.info.backend == Backend::Vulkan
    });
    let mut out = vec![[0., 0., 1., 1.]; p.len()];
    let mut ids: Vec<_> = (0..p.len()).collect();
    // Large fin faces can be covered at their centres only.
    for (step, b) in [
        [1., 1., 1.],
        [4., 1., 1.],
        [1., 4., 1.],
        [1., 1., 4.],
        [5., 5., 2.],
        [5., 2., 5.],
        [2., 5., 5.],
        [10., 1., 1.],
        [1., 10., 1.],
        [1., 1., 10.],
    ]
    .into_iter()
    .enumerate()
    {
        for ids in ids.chunks(16384) {
            let centre = |i: usize| {
                let [a, x, y] = p[i];
                (a * b[0] + x * b[1] + y * b[2]) / (b[0] + b[1] + b[2])
            };
            let open = if let (Some(card), Cast::Gpu(scene)) = (device, s) {
                let mut data = Vec::with_capacity(ids.len() * 6 + 18);
                for &i in ids {
                    data.extend(centre(i).to_array());
                    data.extend(n[i].to_array())
                }
                let (sn, cs) = 50f64.to_radians().sin_cos();
                data.extend([cs, sn]);
                for j in 0..8 {
                    let (y, x) = (j as f64 * std::f64::consts::FRAC_PI_4).sin_cos();
                    data.extend([x, y])
                }
                let input = card.storage(&data)?;
                let mut constants = [0u32; 24];
                constants[16] = skin as u32;
                constants[18] = 1;
                constants[21] = ids.len() as u32;
                let params = card.storage(&constants)?;
                let [nodes, tris] = scene.geometry();
                let unused = card.storage(&[Hit::MISS])?;
                let counts = card.device.create_buffer(&BufferDescriptor {
                    label: None,
                    size: ids.len() as u64 * 8,
                    usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                card.dispatch(
                    &SOURCE,
                    "cones",
                    &[nodes, tris, &input, &params, &unused, &counts],
                    [(ids.len() * 18).div_ceil(64) as u32, 1, 1],
                )?;
                card.read::<u32>(&counts)?
                    .into_iter()
                    .map(|v| v as f32 / 9.)
                    .collect()
            } else {
                let points: Vec<_> = ids
                    .iter()
                    .flat_map(|&i| {
                        let c = centre(i);
                        [(c, n[i]), (c, -n[i])]
                    })
                    .collect();
                open_at(s, &points, 0.25, skin)?
            };
            for (&i, o) in ids.iter().zip(open.as_chunks::<2>().0) {
                for j in 0..2 {
                    out[i][j] = o[j].max(out[i][j]);
                    out[i][j + 2] = o[j].min(out[i][j + 2])
                }
            }
        }
        if step == 0 {
            ids.retain(|&i| {
                let [a, b, c] = p[i];
                out[i][0].max(out[i][1]) < 0.75 && (b - a).cross(c - a).length() > 0.004
            })
        }
    }
    Ok(out)
}
