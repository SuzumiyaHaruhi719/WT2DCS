use super::*;
use glam::{DMat3, DVec2, DVec3};
use gpu::Card;
use npyz::npz::NpzArchive;
use shape::{Plane, Sheet, Side};
use std::time::Instant;
type Archive = NpzArchive<std::io::BufReader<File>>;
fn read<T: npyz::Deserialize>(z: &mut Archive, k: &str, dims: &[usize]) -> Result<Vec<T>> {
    let a = z.by_name(k)?.ok_or("missing field")?;
    if a.order() != npyz::Order::C
        || a.shape()
            .iter()
            .map(|&x| x as usize)
            .ne(dims.iter().copied())
    {
        return Err(format!("bad grid: {k}").into());
    }
    Ok(a.into_vec::<T>()?)
}
fn grid(z: &mut Archive, k: &str) -> Result<[usize; 2]> {
    let a = z.by_name(k)?.ok_or("missing grid")?;
    match a.shape() {
        &[h, w] if (2..32768).contains(&h) && (2..32768).contains(&w) && h * w < 32 << 20 => {
            Ok([h as usize, w as usize])
        }
        _ => Err("invalid grid size".into()),
    }
}
fn planes<T>(
    path: &Path,
    mut f: impl FnMut(&mut Archive, usize, Plane) -> Result<T>,
) -> Result<Vec<T>> {
    let mut z = NpzArchive::open(path)?;
    let n = read::<i64>(&mut z, "n", &[])?[0];
    if !(0..=512).contains(&n) {
        return Err("invalid sheet count".into());
    }
    (0..n as usize)
        .map(|i| {
            let axes = DMat3::from_cols_slice(&read::<f64>(&mut z, &format!("M{i}"), &[3, 3])?)
                .transpose();
            let c = DVec3::from_slice(&read::<f64>(&mut z, &format!("c{i}"), &[3])?);
            let o = DVec2::from_slice(&read::<f64>(&mut z, &format!("o{i}"), &[2])?);
            f(&mut z, i, Plane { axes, c, o })
        })
        .collect()
}
fn grids(path: &Path) -> Result<(Vec<Sheet>, Vec<Side>)> {
    let sheets = planes(&path.join("outline.npz"), |z, i, plane| {
        let sh = grid(z, &format!("wg{i}"))?;
        let hs = grid(z, &format!("lo{i}"))?;
        let step = read::<f64>(z, &format!("g{i}"), &[])?[0];
        if step <= 0. {
            return Err("bad grid spacing".into());
        }
        let f = read::<f32>(z, &format!("F{i}"), &[sh[0], sh[1], 2])?;
        Ok(Sheet {
            run: 0,
            plane,
            step,
            width: sh[1],
            heights_width: hs[1],
            field: f.as_chunks::<2>().0.to_vec(),
            weight: read(z, &format!("wg{i}"), &sh)?,
            edge: read(z, &format!("fe{i}"), &sh)?,
            root: read(z, &format!("rt{i}"), &sh)?,
            lo: read(z, &format!("lo{i}"), &hs)?,
            hi: read(z, &format!("hi{i}"), &hs)?,
        })
    })?;
    let relief = planes(&path.join("relief.npz"), |z, i, plane| {
        let sh = grid(z, &format!("md{i}"))?;
        let side = Side {
            plane,
            width: sh[1],
            sign: read::<i64>(z, &format!("s{i}"), &[])?[0] as f64,
            md: read(z, &format!("md{i}"), &sh)?,
            mw: read(z, &format!("mw{i}"), &sh)?,
            hd: read(z, &format!("hd{i}"), &sh)?,
            hw: read(z, &format!("hw{i}"), &sh)?,
            od: read(z, &format!("od{i}"), &sh)?,
            ow: read(z, &format!("ow{i}"), &sh)?,
            tx: read(z, &format!("tx{i}"), &sh)?,
            ty: read(z, &format!("ty{i}"), &sh)?,
        };
        if side
            .ty
            .iter()
            .zip(&side.tx)
            .any(|(&y, &x)| y >= 0 && (y as usize >= sh[0] || x as usize >= sh[1]))
        {
            return Err("bad relief index".into());
        }
        Ok(side)
    })?;
    Ok((sheets, relief))
}
fn save_map(path: &Path, m: &project::Map, atlas: &project::Atlas) -> Result<()> {
    let mut z = Npz::open(path)?;
    let rows = &m.rows;
    let [w, h] = m.size;
    z.array("shape", "<u4", 2, "", bytemuck::cast_slice(&[h, w]))?;
    macro_rules! field {
        ($name:literal,$ty:literal,$dim:literal,$id:ident) => {
            z.array(
                $name,
                $ty,
                rows.len(),
                $dim,
                bytemuck::cast_slice(&rows.iter().map(|x| x.$id).collect::<Vec<_>>()),
            )?
        };
    }
    field!("px", "<i4", "", px);
    field!("tri", "<i4", "", tri);
    field!("b", "<u2", "2", b);
    field!("wt", "<i4", "", wt);
    field!("w", "<u2", "2", w);
    let select = |f: fn(&project::Row) -> bool| {
        rows.iter()
            .enumerate()
            .filter_map(|(i, x)| f(x).then_some(i as i32))
            .collect::<Vec<_>>()
    };
    let sure = select(|x| x.sure);
    let oi = select(|x| x.open.to_f32() >= 0.);
    z.array("sure", "<i4", sure.len(), "", bytemuck::cast_slice(&sure))?;
    z.array("oi", "<i4", oi.len(), "", bytemuck::cast_slice(&oi))?;
    z.array(
        "ov",
        "<f2",
        oi.len(),
        "",
        bytemuck::cast_slice(
            &oi.iter()
                .map(|&i| rows[i as usize].open)
                .collect::<Vec<_>>(),
        ),
    )?;
    let mut rim = vec![];
    for (i, &k) in atlas.image.iter().enumerate() {
        if k < rows.len() as u32 {
            rim.push(i as u32)
        }
    }
    let n = rim.len();
    for i in 0..n {
        rim.push(atlas.image[rim[i] as usize])
    }
    z.array("rim", "<i4", 2, &n.to_string(), bytemuck::cast_slice(&rim))?;
    z.finish()
}
fn save_geo(dst: &Path, key: &str, s: &shape::Surfaces, w: &shape::Placed) -> Result<()> {
    let mut z = Npz::open(&dst.join(format!("{key}.surf.npz")))?;
    let n = s.n.len();
    z.array("grp", "|i1", n, "", &s.group)?;
    z.array("fin", "|b1", n, "", bytemuck::cast_slice(&s.fin))?;
    z.array("sal", "<f4", n, "", bytemuck::cast_slice(&s.sal))?;
    z.finish()?;
    let m = &w.mesh;
    let n = m.len();
    let mut z = Npz::open(&dst.join("geo.npz"))?;
    z.array("p", "<f4", n, "3,3", bytemuck::cast_slice(&m.p))?;
    z.array("n", "<f4", n, "3", bytemuck::cast_slice(&w.n))?;
    z.array("uv", "<f4", n, "3,2", bytemuck::cast_slice(&m.uv))?;
    z.array("grp", "<u4", n, "", bytemuck::cast_slice(&m.part))?;
    z.array("id", "<i2", n, "", bytemuck::cast_slice(&m.mat))?;
    z.array(
        "open",
        "<f4",
        n,
        "2",
        bytemuck::cast_slice(&w.open.iter().map(|v| [v[0], v[1]]).collect::<Vec<_>>()),
    )?;
    z.array("range", "<f4", n, "4", bytemuck::cast_slice(&w.open))?;
    z.names("grps", &m.parts)?;
    z.names("mats", &m.mats)?;
    z.finish()
}
fn vectors<T: npyz::Deserialize>(a: &mut Archive, key: &str) -> Result<Vec<T>> {
    let data = a.by_name(key)?.ok_or("missing model array")?;
    if data.order() != npyz::Order::C || data.len() > 64 << 20 {
        return Err("invalid model array".into());
    }
    Ok(data.into_vec::<T>()?)
}
fn index<T: TryFrom<i64>>(a: &mut Archive, key: &str) -> Result<Vec<T>> {
    let data = a.by_name(key)?.ok_or("missing indices")?;
    if data.len() > 64 << 20 {
        return Err("invalid index size".into());
    }
    let columns = data.order() != npyz::Order::C;
    let dims = data.shape().to_vec();
    let mut indices = data.into_vec::<i64>()?;
    if columns && dims.len() == 2 {
        let n = dims[0] as usize;
        if dims[1] != 3 {
            return Err("expected triangle indices".into());
        }
        indices = (0..indices.len())
            .map(|i| indices[i % 3 * n + i / 3])
            .collect();
    }
    indices
        .into_iter()
        .map(|x| T::try_from(x).map_err(|_| "invalid index".into()))
        .collect()
}
fn reference_dcs(path: &Path) -> Result<(soup::Mesh, Vec<[DVec3; 3]>)> {
    let mut z = Archive::open(path)?;
    let mat = index::<u16>(&mut z, "mat")?;
    let n = mat.len();
    let p: Vec<[DVec3; 3]> = read::<f64>(&mut z, "p", &[n, 3, 3])?
        .as_chunks::<9>()
        .0
        .iter()
        .map(|a| std::array::from_fn(|i| DVec3::from_slice(&a[3 * i..])))
        .collect();
    let mut uv = |name| -> Result<_> {
        Ok(read::<f64>(&mut z, name, &[n, 3, 2])?
            .as_chunks::<6>()
            .0
            .iter()
            .map(|a| std::array::from_fn(|i| DVec2::from_slice(&a[2 * i..]).as_vec2()))
            .collect())
    };
    let mesh = soup::Mesh {
        p: p.iter().map(|t| t.map(|v| v.as_vec3())).collect(),
        uv: uv("uv")?,
        uv1: uv("uv1")?,
        mat,
        part: index(&mut z, "obj")?,
        hidden: read(&mut z, "hid", &[n])?,
        mats: vectors(&mut z, "mats")?,
        parts: vectors(&mut z, "objs")?,
    };
    if mesh.mat.iter().any(|&i| i as usize >= mesh.mats.len()) || mesh.part.len() != n {
        return Err("invalid DCS material table".into());
    }
    Ok((mesh, p))
}
fn reference_wt(path: &Path) -> Result<wt_read::Model> {
    let mut z = Archive::open(path)?;
    let v: Vec<[f64; 3]> = vectors::<f64>(&mut z, "v")?.as_chunks::<3>().0.to_vec();
    let vt: Vec<[f64; 2]> = vectors::<f64>(&mut z, "vt")?.as_chunks::<2>().0.to_vec();
    let f = index::<u32>(&mut z, "f")?;
    let ft = index::<u32>(&mut z, "ft")?;
    let fm = vectors::<i32>(&mut z, "fmat")?;
    let fg = vectors::<i32>(&mut z, "fgrp")?;
    let mats = vectors(&mut z, "mats")?;
    let grps = vectors(&mut z, "grps")?;
    if f != ft
        || f.len() != 3 * fm.len()
        || fm.len() != fg.len()
        || f.iter().any(|&i| i as usize >= v.len().min(vt.len()))
        || fm.iter().any(|&i| i as usize >= mats.len() || i > 65535)
        || fg.iter().any(|&i| i as usize >= grps.len())
    {
        return Err("invalid WT indices".into());
    }
    Ok(wt_read::Model {
        v,
        vt,
        f: f.as_chunks::<3>().0.to_vec(),
        fmat: fm.into_iter().map(|x| x as u16).collect(),
        fgrp: fg.into_iter().map(|x| x as u32).collect(),
        mats,
        grps,
        mtl: std::fs::read_to_string(path.with_extension("mtl"))?,
        materials: vec![],
    })
}
pub fn run(cmd: &str, name: &str, dst: &Path) -> Result<()> {
    let (unit, key) = name.split_once("__").ok_or("specify unit__aircraft")?;
    let mods = env::var_os("DCS_MODS").map(PathBuf::from);
    let game_d = game("DCS_GAME")?;
    let path = dcs_read::find(&game_d, mods.as_deref(), key)?;
    let (mut a, mut precise) = dcs_read::aircraft_precise(&path)?;
    let reference = env::var_os("WT2DCS_REF_MODELS").is_some();
    if reference {
        (a.mesh, precise) =
            reference_dcs(&game("WT2DCS_REF")?.join("dcs").join(format!("{key}.npz")))?;
    }
    let stock = dcs_read::Stock::scan(&game_d);
    let mut targets = dcs_read::targets(&game_d, mods.as_deref(), key, &stock, &a)?;
    let d = a.mesh;
    targets.textures = dcs_read::split(targets.textures, &d);
    let w = if reference {
        reference_wt(&game("WT2DCS_REF")?.join("wt").join(format!("{unit}.npz")))?
    } else {
        wt_read::model(&game("WT_GAME")?, unit)?
    };
    let card = match env::var("WT2DCS_CARD").as_deref() {
        Ok("cpu") => None,
        Ok(i) => Some(Card::open(
            Card::adapters(false)
                .get(i.parse::<usize>()?)
                .ok_or("adapter not found")?,
            None,
        )?),
        Err(_) => Card::best().ok(),
    };
    let card = card.as_ref();
    let start = Instant::now();
    if cmd == "fit" {
        let f = wt2dcs::fit_skin(
            card,
            &w,
            &d,
            &precise,
            &targets,
            key,
            shape::materials(&w.mtl),
        )
        .map_err(|e| e.to_string())?;
        eprintln!(
            "fit {:?} scale={} p50={} p90={} parts={} video={} peak={}",
            start.elapsed(),
            f.scale,
            f.back_p50_mm,
            f.back_p90_mm,
            f.part_xf.len(),
            card.and_then(|c| c.memory()).map_or(0, |v| v.1),
            gpu::peak_commit()
        );
        std::fs::write(dst.join("align.json"), serde_json::to_vec(&f)?)?;
        return Ok(());
    }
    let fit = shape::Fit::read_gz(File::open(
        Path::new("../src/wt2dcs/fits").join(format!("{name}.json.gz")),
    )?)?;
    let dcs = shape::Cast::new(card, &d.p, &d.hidden)?;
    let surf = shape::surfaces(&d, &precise, &dcs)?;

    let fields = if env::var_os("WT2DCS_SAVED_GRIDS").is_some() {
        let (s, r) = grids(&game("WT2DCS_REF")?.join("pair").join(name))?;
        shape::Grids::Saved(s, r)
    } else {
        shape::Grids::Build(&targets, &precise)
    };
    let wt = shape::place(card, &fit, w, &d, name, fields)?;
    let mem = || card.and_then(|x| x.memory()).map_or(0, |m| m.1);
    eprintln!(
        "shape {:?} faces={} sheets={} sides={} video={} peak={}",
        start.elapsed(),
        wt.mesh.len(),
        wt.sheets.len(),
        wt.relief.len(),
        mem(),
        gpu::peak_commit()
    );
    if env::var_os("WT2DCS_GAPS").is_some() {
        let rays = shape::probes(&d, &precise, &targets)?;
        let measure = |p: &[[glam::Vec3; 3]]| -> Result<[f32; 2]> {
            let mut gaps: Vec<_> = shape::Cast::new(card, p, &[])?
                .cast(&rays, gpu::Query::Nearest, false)?
                .into_iter()
                .map(|h| h.t * 1000.)
                .collect();
            if gaps.is_empty() {
                return Err("no visible skin probes".into());
            }
            gaps.sort_unstable_by(f32::total_cmp);
            Ok([gaps[gaps.len() / 2], gaps[gaps.len() * 9 / 10]])
        };
        let mut z = NpzArchive::open(game("WT2DCS_REF")?.join("pair").join(name).join("geo.npz"))?;
        let a = z.by_name("p")?.ok_or("reference has no triangles")?;
        if !matches!(a.shape(),[n,3,3] if *n<=4_000_000) || a.order() != npyz::Order::C {
            return Err("invalid triangle soup".into());
        }
        let p = a.into_vec::<f32>()?;
        eprintln!(
            "DCS to WT, p50 p90 mm: ref={:?} rust={:?}",
            measure(bytemuck::cast_slice(&p))?,
            measure(&wt.mesh.p)?
        );
    }
    drop(precise);
    save_geo(dst, key, &surf, &wt)?;
    if cmd == "shape" {
        return Ok(());
    }
    let dir = dst.join("maps");
    std::fs::create_dir_all(&dir)?;
    let begin = Instant::now();
    let mut io = std::time::Duration::ZERO;
    let projector = project::Projector::new(card, &d, &surf, &wt, dcs)?;
    let inside = dcs_read::airframes().frames[key]["inside"].as_str();
    let mut texture = |out: &str, names: &[String], size, skin, decal| -> Result<()> {
        if !out
            .chars()
            .all(|c| c.is_alphanumeric() || "._- ".contains(c))
        {
            return Err("invalid texture name".into());
        }
        let t = project::Texture::new(&d, &surf, names, size, decal, skin)?;
        for (j, g) in ["LU", "LL", "RU", "RL"]
            .iter()
            .enumerate()
            .take(if skin { 4 } else { 1 })
        {
            let map = if skin {
                format!("{out}_{g}")
            } else {
                out.to_owned()
            };
            if env::var("WT2DCS_MAP").is_ok_and(|v| !map.contains(&v)) {
                continue;
            }
            let now = Instant::now();
            let m = projector.bake(&t, skin.then_some(j as u8))?;
            if m.rows.is_empty() && !t.ids.iter().any(|&i| !skin || surf.group[i] == j as u8) {
                continue;
            }
            let bake = now.elapsed();
            let atlas = m.rim(true);
            let mut peak = mem();
            let buffers = card
                .map(|c| {
                    projector.expand_batches(c, &m, &atlas, inside, |_, _| {
                        peak = peak.max(mem());
                        Ok(())
                    })
                })
                .transpose()?;
            eprintln!(
                "{map} {} bake={bake:?} full={:?} video={}",
                m.rows.len(),
                now.elapsed(),
                peak
            );
            drop(buffers);
            let write = Instant::now();
            save_map(&dir.join(format!("{map}_map.npz")), &m, &atlas)?;
            io += write.elapsed();
        }
        Ok(())
    };
    for t in &targets.textures {
        texture(&t.out, &t.materials, [t.w, t.h], t.skin, false)?
    }
    if !targets.decal.is_empty() {
        texture("decal", &targets.decal, [4096, 4096], true, true)?
    }
    let (rays, rate) = projector.primary_rates();
    eprintln!(
        "project {:?}, export {io:?}, primary rays={rays} {rate:.2} Mray/s peak={}",
        begin.elapsed() - io,
        gpu::peak_commit()
    );
    Ok(())
}
