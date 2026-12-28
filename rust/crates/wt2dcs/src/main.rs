mod place;
use std::{
    env,
    fs::File,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};
use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
struct Npz(ZipWriter<BufWriter<File>>);
impl Npz {
    fn open(p: &Path) -> Result<Self> {
        Ok(Self(ZipWriter::new(BufWriter::new(File::create(p)?))))
    }
    fn array(&mut self, n: &str, ty: &str, count: usize, dims: &str, bytes: &[u8]) -> Result<()> {
        self.0.start_file(
            format!("{n}.npy"),
            SimpleFileOptions::default().compression_method(CompressionMethod::Stored),
        )?;
        let header =
            format!("{{'descr': '{ty}', 'fortran_order': False, 'shape': ({count},{dims}), }}");
        let size = (header.len() + 11).next_multiple_of(64) - 10;
        self.0.write_all(b"\x93NUMPY\x01\0")?;
        self.0.write_all(&(size as u16).to_le_bytes())?;
        writeln!(self.0, "{header:<w$}", w = size - 1)?;
        self.0.write_all(bytes)?;
        Ok(())
    }
    fn names(&mut self, n: &str, a: &[String]) -> Result<()> {
        let w = a
            .iter()
            .map(|s| s.chars().count())
            .max()
            .unwrap_or(1)
            .max(1);
        if w.saturating_mul(a.len()) > 32 << 20 {
            return Err("Name table exceeds 128 MiB".into());
        }
        let mut raw = Vec::with_capacity(w * a.len());
        for s in a {
            raw.extend(s.chars().map(u32::from).chain(std::iter::repeat(0)).take(w))
        }
        self.array(
            n,
            &format!("<U{w}"),
            a.len(),
            "",
            bytemuck::cast_slice(&raw),
        )
    }
    fn finish(self) -> Result<()> {
        self.0.finish()?.flush()?;
        Ok(())
    }
}
fn game(key: &str) -> Result<PathBuf> {
    Ok(env::var_os(key)
        .ok_or_else(|| format!("Set {key} to the installation directory"))?
        .into())
}
fn png(path: &Path, w: u32, h: u32, c: png::ColorType, bytes: &[u8]) -> Result<()> {
    let mut e = png::Encoder::new(BufWriter::new(File::create(path)?), w, h);
    e.set_color(c);
    e.set_depth(png::BitDepth::Eight);
    e.set_compression(png::Compression::Fast);
    let mut writer = e.write_header()?;
    writer.write_image_data(bytes)?;
    writer.finish()?;
    Ok(())
}
fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let cmd = args
        .next()
        .ok_or("Choose fit, shape, project, model, aircraft, targets, texture or detect")?;
    let name = args
        .next()
        .ok_or("Specify unit, aircraft, texture or skin path")?;
    let dst = PathBuf::from(args.next().unwrap_or_else(|| ".".into()));
    std::fs::create_dir_all(&dst)?;
    let out = |ext: &str| dst.join(format!("{}.{ext}", name.trim_end_matches('*')));
    if cmd != "detect"
        && (!name
            .trim_end_matches('*')
            .chars()
            .all(|x| x.is_alphanumeric() || "_-.".contains(x))
            || name.trim_end_matches('*').is_empty())
    {
        return Err("Invalid resource name".into());
    }
    let start = std::time::Instant::now();
    match cmd.as_str() {
        "fit" | "shape" | "project" => place::run(&cmd, &name, &dst)?,
        "model" => {
            let m = wt_read::model(&game("WT_GAME")?, &name)?;
            eprintln!("{} faces {:?}", m.f.len(), start.elapsed());
            let mut z = Npz::open(&out("npz"))?;
            z.array("v", "<f8", m.v.len(), "3", bytemuck::cast_slice(&m.v))?;
            z.array("vt", "<f8", m.vt.len(), "2", bytemuck::cast_slice(&m.vt))?;
            for n in ["f", "ft"] {
                z.array(n, "<u4", m.f.len(), "3", bytemuck::cast_slice(&m.f))?;
            }
            z.array("fmat", "<u2", m.f.len(), "", bytemuck::cast_slice(&m.fmat))?;
            z.array("fgrp", "<u4", m.f.len(), "", bytemuck::cast_slice(&m.fgrp))?;
            z.names("mats", &m.mats)?;
            z.names("grps", &m.grps)?;
            z.finish()?;
            std::fs::write(out("mtl"), m.mtl)?;
        }
        "aircraft" | "targets" => {
            let mods: Vec<_> = env::var_os("DCS_MODS")
                .map(PathBuf::from)
                .into_iter()
                .collect();
            let path = dcs_read::find(&game("DCS_GAME")?, &mods, &name)?;
            let a = dcs_read::aircraft(&path)?;
            if cmd == "targets" {
                let game = game("DCS_GAME")?;
                let stock = dcs_read::Stock::scan(&game);
                let mut targets = dcs_read::targets(&game, &mods, &name, &stock, &a)?;
                targets.textures = dcs_read::split(targets.textures, &a.mesh);
                serde_json::to_writer(
                    File::create(dst.join(format!("{name}_targets.json")))?,
                    &targets,
                )?;
                return Ok(());
            }
            let m = &a.mesh;
            let n = m.len();
            eprintln!("{n} faces {:?}", start.elapsed());
            serde_json::to_writer(
                File::create(dst.join(format!("{name}_inv.json")))?,
                &serde_json::json!({"mats":a.mats,"note":a.note,"args":{},"edm":path}),
            )?;
            let mut z = Npz::open(&out("npz"))?;
            z.array("p", "<f4", n, "3,3", bytemuck::cast_slice(&m.p))?;
            z.array("uv", "<f4", n, "3,2", bytemuck::cast_slice(&m.uv))?;
            z.array("uv1", "<f4", n, "3,2", bytemuck::cast_slice(&m.uv1))?;
            z.array("mat", "<u2", n, "", bytemuck::cast_slice(&m.mat))?;
            z.array("obj", "<u4", n, "", bytemuck::cast_slice(&m.part))?;
            z.array("hid", "|b1", n, "", bytemuck::cast_slice(&m.hidden))?;
            z.array("ctl", "|b1", n, "", bytemuck::cast_slice(&a.ctl))?;
            z.names("mats", &m.mats)?;
            z.names("objs", &m.parts)?;
            z.finish()?;
        }
        "texture" => {
            let t = wt_read::Textures::open(&game("WT_GAME")?, Some(&dst))?;
            let p = t.read(&name)?;
            png(
                &out("png"),
                p.width,
                p.height,
                png::ColorType::Rgba,
                p.px.as_flattened(),
            )?;
        }
        "detect" => {
            let skin = wt_read::Skin::open(Path::new(&name))?;
            let units = wt_read::detect(&skin, &game("WT_GAME")?, &dcs_read::airframes().frames)?;
            serde_json::to_writer(File::create(dst.join("detect.json"))?, &units)?;
            let mut seen = std::collections::BTreeSet::new();
            let mut files = vec![];
            let mut errors = vec![];
            for b in skin.blocks() {
                let dir = b.parent().ok_or("Missing skin directory")?;
                if !seen.insert(dir.to_owned()) {
                    continue;
                }
                for (rule, path) in wt_read::rules(dir)? {
                    if path.metadata()?.len() == 0 {
                        continue;
                    }
                    let relative = path.strip_prefix(&skin.root)?.to_owned();
                    let p = match wt_read::decode_skin(&path, files.len(), &[]) {
                        Ok(p) => p,
                        Err(e) => {
                            // A broken optional sheet must not discard the other replacement rules.
                            eprintln!("{}: {e}", relative.display());
                            errors.push((rule, relative, e.to_string()));
                            continue;
                        }
                    };
                    png(
                        &dst.join(format!("skin_{}.png", files.len())),
                        p.width,
                        p.height,
                        png::ColorType::Rgb,
                        p.px.as_flattened(),
                    )?;
                    files.push((rule, relative));
                }
            }
            serde_json::to_writer(File::create(dst.join("files.json"))?, &files)?;
            serde_json::to_writer(File::create(dst.join("decode_errors.json"))?, &errors)?;
            if files.is_empty() && !errors.is_empty() {
                return Err("No readable replacement images in this skin".into());
            }
        }
        _ => {
            return Err(
                "Choose fit, shape, project, model, aircraft, targets, texture or detect".into(),
            );
        }
    }
    Ok(())
}
