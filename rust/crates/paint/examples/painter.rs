//! Run on the project machine after compare.py has unpacked one aircraft.
use paint::*;
use soup::{Mesh, Rgb};
use std::{
    collections::HashMap,
    fs,
    io::Read,
    path::{Path, PathBuf},
    time::Instant,
};
type Names = HashMap<String, (Vec<String>, Vec<String>)>;
type Shapes = HashMap<String, [usize; 2]>;
struct Cache {
    dir: PathBuf,
    sizes: Shapes,
}
impl Cache {
    fn path(&self, key: &str) -> Result<PathBuf> {
        if key.is_empty() || key.contains(['/', '\\', ':']) || key == "." || key == ".." {
            return Err(Error::Input("fixture key must be a file name".into()));
        }
        Ok(self.dir.join(key))
    }
    fn read<T: bytemuck::Pod>(&self, key: &str) -> Result<Vec<T>> {
        let mut f =
            fs::File::open(self.path(key)?).map_err(|e| Error::Input(format!("{key}: {e}")))?;
        let n = f.metadata()?.len() as usize;
        let size = std::mem::size_of::<T>();
        if !n.is_multiple_of(size) || n > 512 * 1024 * 1024 {
            return Err(Error::Input(key.into()));
        }
        let mut a = vec![T::zeroed(); n / size];
        f.read_exact(bytemuck::cast_slice_mut(&mut a))?;
        Ok(a)
    }
    fn flags(&self, key: &str) -> Result<Vec<bool>> {
        Ok(self.read::<u8>(key)?.into_iter().map(|v| v != 0).collect())
    }
    fn mesh(&self, k: &str, names: &mut Names) -> Result<Mesh> {
        let (mats, parts) = names
            .remove(k)
            .ok_or_else(|| Error::Input("mesh names".into()))?;
        Ok(Mesh {
            mats,
            parts,
            p: self.read(&format!("{k}p"))?,
            uv: self.read(&format!("{k}uv"))?,
            uv1: if k == "d" { self.read("duv1")? } else { vec![] },
            hidden: match k {
                "d" => self.flags("dhid")?,
                "b" => self.flags("bmoved")?,
                _ => vec![],
            },
            mat: self.read(if k == "d" {
                "dmat"
            } else if k == "b" {
                "bid"
            } else {
                "wid"
            })?,
            part: self.read(if k == "d" {
                "dobj"
            } else if k == "b" {
                "bgrp"
            } else {
                "wgrp"
            })?,
        })
    }
    fn write<T: bytemuck::Pod>(&self, key: &str, px: &[T]) -> Result<()> {
        Ok(fs::write(
            self.path(&format!("{key}.raw"))?,
            bytemuck::cast_slice(px),
        )?)
    }
}
impl Source for Cache {
    fn map(&self, t: &Texture, group: Option<usize>) -> Result<Option<Map>> {
        let mut k = t.name.clone();
        if let Some(i) = group {
            k.push_str(["_LU", "_LL", "_RU", "_RL"][i])
        }
        let Some(&[w, h]) = self.sizes.get(&k) else {
            return Ok(None);
        };
        let name = |s: &str| format!("{k}{s}");
        Ok(Some(Map {
            size: Grid { w, h },
            px: self.read(&name("px"))?,
            tri: self.read(&name("tri"))?,
            b: self.read(&name("b"))?,
            wt: self.read(&name("wt"))?,
            w: self.read(&name("w"))?,
            rim: self.read(&name("rim"))?,
            sure: self.read(&name("sure"))?,
            openness: self
                .read(&name("oi"))?
                .into_iter()
                .zip(self.read(&name("ov"))?)
                .collect(),
        }))
    }
    fn stock(&self, t: &Texture, g: Grid) -> Result<Option<Rgb>> {
        let key = format!("{}stock", t.name);
        if !self.path(&key)?.exists() {
            return Ok(None);
        }
        let px = self.read(&key)?;
        if px.len() != g.len() {
            return Err(Error::Input(key));
        }
        Ok(Some(Rgb {
            px,
            width: g.w as u32,
            height: g.h as u32,
        }))
    }
    fn clean(&self, id: usize, image: &Rgb, mask: &[u8]) -> Result<()> {
        self.write(&format!("wt_{id}_clean"), &image.px)?;
        self.write(
            &format!("wt_{id}_clean_mask"),
            &mask.iter().map(|&x| x * 255).collect::<Vec<_>>(),
        )
    }
    fn stage(&self, t: &Texture, stage: &str, bytes: &[u8]) -> Result<()> {
        if std::env::var_os("PAINT_TRACE").is_some() {
            self.write(&format!("{}_{stage}", t.name), bytes)?
        }
        Ok(())
    }
    fn group(
        &self,
        t: &Texture,
        group: usize,
        px: &[u32],
        col: &[[u8; 3]],
        known: &[u8],
    ) -> Result<()> {
        eprintln!(
            "{} {group} {} / {} known",
            t.name,
            known.iter().filter(|&&x| x != 0).count(),
            px.len()
        );
        if std::env::var_os("PAINT_TRACE").is_some() {
            self.write(&format!("{}_{group}_colour", t.name), col)?;
            self.write(&format!("{}_{group}_known", t.name), known)?
        }
        Ok(())
    }
    fn save(&mut self, t: &Texture, image: Picture) -> Result<()> {
        match image {
            Picture::Diffuse(p) => self.write(&t.name, &p.px),
            Picture::Decal(p) => self.write(&t.name, &p.px),
        }
    }
}
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build_global()?;
    let dir = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("supply the fixture folder")?,
    );
    let root = std::env::var_os("WT2DCS_REF").ok_or("set WT2DCS_REF")?;
    let (mut names, sizes, plan): (Names, Shapes, Plan) =
        serde_json::from_reader(fs::File::open(dir.join("fixture.json"))?)?;
    let mut cache = Cache { dir, sizes };
    let dcs = cache.mesh("d", &mut names)?;
    let mut control = cache.flags("ctl")?;
    let re = regex::Regex::new("(?i)slat|flap|aileron|stab|elev|rudder|canard")?;
    let mut obj = dcs.parts.iter().map(|s| re.is_match(s)).collect::<Vec<_>>();
    for (&part, &on) in dcs.part.iter().zip(&control) {
        *obj.get_mut(part as usize).ok_or("object")? |= on
    }
    for (&part, on) in dcs.part.iter().zip(&mut control) {
        *on = obj[part as usize]
    }
    let scene = Scene {
        dcs: &dcs,
        wt: &cache.mesh("w", &mut names)?,
        below: cache.mesh("b", &mut names)?,
        normal: &cache.read("wn")?,
        open: cache.read("wopen")?,
        group: cache.read("group")?,
        salience: cache.read("sal")?,
        hd: cache.read("S")?,
        distance: cache.read("hd")?,
        inside: cache.flags("inside")?,
        buried: cache.flags("buried")?,
        control,
    };
    let mut tex = Vec::new();
    for i in 0..scene.wt.mats.len() {
        let key = i.to_string();
        let Some(&[w, h]) = cache.sizes.get(&key) else {
            tex.push(None);
            continue;
        };
        tex.push(Some(Skin::new(
            Rgb {
                width: w as u32,
                height: h as u32,
                px: cache.read(&format!("{i}rgb"))?,
            },
            &cache.read(&format!("{i}base"))?,
            cache.read(&format!("{i}cover"))?,
            &cache.read(&format!("{i}hinge"))?,
            &cache.read(&format!("{i}attached"))?,
        )?))
    }
    let adapter = std::env::args().nth(2).unwrap_or_default().to_lowercase();
    let card = if adapter == "cpu" {
        None
    } else {
        let devices = gpu::Card::adapters(false);
        let selected = devices
            .iter()
            .find(|a| a.get_info().name.to_lowercase().contains(&adapter));
        if !adapter.is_empty() && selected.is_none() {
            return Err("requested graphics adapter unavailable".into());
        }
        selected.map(|a| gpu::Card::open(a, None)).transpose()?
    };
    eprintln!(
        "filler adapter {}",
        card.as_ref().map_or("CPU", |c| c.info.name.as_str())
    );
    let pair = card.as_ref().map(|c| (&c.device, &c.queue));
    let model = fill::Lama::load(
        &Path::new(&root).join("models/big-lama.pt"),
        pair.as_ref().map(|p| p as &dyn fill::Card),
    )?;
    let peak = std::sync::atomic::AtomicU64::new(0);
    std::thread::scope(|scope| -> Result<()> {
        let thread = scope.spawn(|| -> Result<()> {
            let start = Instant::now();
            let pre = prepare(&scene, &plan, &mut tex, &cache, &model)?;
            eprintln!(
                "hinges {:?} gpu {:?}",
                pre.times,
                card.as_ref().and_then(|c| c.memory())
            );
            let times = pre.compose(&scene, &plan, &mut tex, &mut cache, &model)?;
            eprintln!("{times:?}");
            eprintln!("elapsed {:?}", start.elapsed());
            Ok(())
        });
        while !thread.is_finished() {
            if let Some((_, bytes)) = card.as_ref().and_then(|c| c.memory()) {
                peak.fetch_max(bytes, std::sync::atomic::Ordering::Relaxed);
            }
            std::thread::sleep(std::time::Duration::from_millis(100))
        }
        thread
            .join()
            .map_err(|_| Error::Input("worker thread stopped".into()))?
    })?;
    eprintln!("peak local graphics bytes {}", peak.into_inner());
    Ok(())
}
