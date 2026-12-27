//! Resolve stock textures without extracting files or executing livery scripts.
use super::*;
use glam::Vec2;
use regex::Regex;
use serde::Serialize;
use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    io::Read,
};
use walkdir::WalkDir;
use zip::ZipArchive;

#[derive(Clone, Debug, Serialize)]
pub struct Source {
    pub path: PathBuf,
    pub member: Option<String>,
}
impl Source {
    fn loose(path: PathBuf) -> Self {
        Self { path, member: None }
    }
    fn child(&self, name: &str) -> Self {
        if let Some(dir) = &self.member {
            Self {
                path: self.path.clone(),
                member: Some(format!("{dir}/{name}")),
            }
        } else {
            Self::loose(self.path.join(name))
        }
    }
    fn bytes(&self, max: u64) -> Result<Vec<u8>> {
        let f = File::open(&self.path)?;
        let mut buf = Vec::new();
        if let Some(name) = &self.member {
            let mut z = ZipArchive::new(f)?;
            let item = z.by_name(name)?;
            check(item.size() <= max)?;
            item.take(max + 1).read_to_end(&mut buf)?;
        } else {
            f.take(max + 1).read_to_end(&mut buf)?;
        }
        check(buf.len() as u64 <= max)?;
        Ok(buf)
    }
    pub fn has_alpha(&self) -> Result<bool> {
        Ok(wt_read::with_alpha(&self.bytes(512 << 20)?)
            .map_err(|e| Error::Message(e.to_string()))?
            .1)
    }
    pub fn read(&self) -> Result<soup::Rgba> {
        let p = if self.member.is_some() {
            wt_read::image_bytes(&self.bytes(512 << 20)?)
        } else {
            wt_read::read_image(&self.path)
        };
        p.map_err(|e| Error::Message(format!("{}: {e}", self.path.display())))
    }
}
#[derive(Default)]
pub struct Stock {
    index: HashMap<String, Source>,
}
fn extension(p: &Path) -> String {
    p.extension()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase()
}
fn stem(p: &Path) -> String {
    p.file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .to_lowercase()
}
fn picture(p: &Path) -> bool {
    matches!(
        extension(p).as_str(),
        "tga" | "dds" | "png" | "bmp" | "jpg" | "jpeg"
    )
}
impl Stock {
    pub fn scan(game: &Path) -> Self {
        let mut stock = Self::default();
        for dir in [
            "Bazar/Textures",
            "CoreMods",
            "Mods/aircraft",
            "Bazar/World/textures",
        ] {
            stock.add(&game.join(dir))
        }
        stock
    }
    fn add(&mut self, root: &Path) {
        for e in WalkDir::new(root)
            .sort_by_file_name()
            .into_iter()
            .filter_entry(|e| !e.file_name().eq_ignore_ascii_case("Liveries"))
            .flatten()
        {
            if !e.file_type().is_file() {
                continue;
            }
            let p = e.into_path();
            if picture(&p) {
                self.index
                    .entry(stem(&p))
                    .or_insert_with(|| Source::loose(p));
            } else if extension(&p) == "zip"
                && p.to_string_lossy().to_ascii_lowercase().contains("textur")
                && let Ok(f) = File::open(&p)
                && let Ok(z) = ZipArchive::new(f)
            {
                for name in z.file_names() {
                    let q = Path::new(name);
                    if picture(q) {
                        self.index.entry(stem(q)).or_insert_with(|| Source {
                            path: p.clone(),
                            member: Some(name.into()),
                        });
                    }
                }
            }
        }
    }
}
#[derive(Default, Serialize)]
pub struct Targets {
    pub textures: Vec<Target>,
    pub decal: Vec<String>,
    pub globals: Vec<(String, String, String)>,
    pub blank: Vec<String>,
    pub doff: Vec<String>,
    pub stock_liveries: usize,
    pub painted: usize,
    pub no_texture: Vec<(String, f64, bool)>,
}
#[derive(Default, Clone, Serialize)]
pub struct Target {
    pub tex: String,
    pub materials: Vec<String>,
    pub skin: bool,
    pub area: f64,
    pub out: String,
    pub stock: Option<Source>,
    /// DCS's own RoughMet picture for this texture.
    pub rough: Option<Source>,
    /// Its name if the game finds it without a livery folder.
    pub rough_name: Option<String>,
    pub w: u32,
    pub h: u32,
}
fn children(p: &Path) -> Vec<PathBuf> {
    let mut v: Vec<_> = std::fs::read_dir(p)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .collect();
    v.sort();
    v
}
fn stock_dirs(root: &Path, mod_dir: Option<&Path>, frame: &Value) -> Vec<PathBuf> {
    let mut paths = vec![];
    for name in frame["stock"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
    {
        if let Some(p) = mod_dir {
            paths.push(p.join("Liveries").join(name));
            continue;
        }
        paths.push(root.join("Bazar/Liveries").join(name));
        for base in ["CoreMods/aircraft", "CoreMods/WWII Units", "Mods/aircraft"] {
            for dir in children(&root.join(base)) {
                let d = dir.join("Liveries").join(name);
                if d.is_dir() && !paths.contains(&d) {
                    paths.push(d)
                }
            }
        }
    }
    paths
}
fn lua(dirs: Vec<PathBuf>, mut visit: impl FnMut(Source, &str)) {
    for d in dirs {
        let entries = children(&d);
        for path in entries.iter().filter(|p| p.is_dir()) {
            if let Ok(s) = Source::loose(path.join("description.lua")).bytes(16 << 20) {
                visit(Source::loose(path.clone()), &String::from_utf8_lossy(&s))
            }
        }
        for p in entries.into_iter().filter(|p| extension(p) == "zip") {
            if let Ok(f) = File::open(&p)
                && let Ok(z) = ZipArchive::new(f)
            {
                for name in z.file_names().filter(|n| n.ends_with("description.lua")) {
                    let src = Source {
                        path: p.clone(),
                        member: Some(name.into()),
                    };
                    if let Ok(s) = src.bytes(16 << 20) {
                        visit(
                            Source {
                                path: p.clone(),
                                member: Some(name.rsplit_once('/').map_or("", |x| x.0).into()),
                            },
                            &String::from_utf8_lossy(&s),
                        )
                    }
                }
            }
        }
    }
}
fn regex(pattern: &str) -> Regex {
    Regex::new(pattern).expect("constant pattern")
}
pub fn targets(
    game: &Path,
    mods: Option<&Path>,
    key: &str,
    stock: &Stock,
    a: &Aircraft,
) -> Result<Targets> {
    let frame = airframes().frames.get(key).ok_or(Invalid)?;
    let mod_dir = frame["mod"].as_str().and_then(|s| mods.map(|p| p.join(s)));
    let mut extra = Stock::default();
    if let Some(p) = &mod_dir {
        extra.add(&p.join("Textures"))
    }
    let mut out = Targets::default();
    let mut painted: HashMap<String, Vec<(Source, String)>> = HashMap::new();
    let mut global = IndexMap::new();
    let mut rough: HashMap<String, Vec<(Source, String, bool)>> = HashMap::new();
    let is_rough = regex("(?i)rough");
    let line =
        regex(r#"\{\s*"([^"]+)"\s*,\s*([A-Za-z_0-9]+)\s*,\s*"([^"]*)"\s*,\s*(true|false)\s*\}"#);
    let folder = regex(r#"\b\w+\s*\.\.\s*""#);
    lua(stock_dirs(game, mod_dir.as_deref(), frame), |dir, src| {
        out.stock_liveries += 1;
        for c in line.captures_iter(&folder.replace_all(src, "\"")) {
            if matches!(&c[2], "2" | "13" | "SPECULAR" | "ROUGHNESS_METALLIC")
                && is_rough.is_match(&c[3])
                && !c[3].contains([':', '/', '\\'])
            {
                rough.entry(c[1].into()).or_default().push((
                    dir.clone(),
                    c[3].into(),
                    &c[4] == "true",
                ))
            }
            if matches!(&c[2], "0" | "DIFFUSE") {
                let tx = &c[3];
                // A cross-livery path still marks paint (Mirage F1). Never resolve it.
                let sources = painted.entry(c[1].into()).or_default();
                if !tx.contains([':', '/', '\\']) && tx != ".." && tx != "." {
                    sources.push((dir.clone(), tx.into()));
                }
            } else if &c[4] == "true" && matches!(&c[2], "2" | "13" | "ROUGHNESS_METALLIC") {
                let ch = if &c[2] == "2" {
                    "2"
                } else {
                    "ROUGHNESS_METALLIC"
                };
                global
                    .entry((c[1].to_owned(), ch.to_owned()))
                    .or_insert_with(|| c[3].to_owned());
            }
        }
    });
    out.painted = painted.len();
    out.globals = global.into_iter().map(|((m, ch), t)| (m, ch, t)).collect();
    let num = regex(r"(?i)number|bort|digit|tail_?num|serial|^empty$|_signs?$");
    let skip = regex(
        r"(?i)skeleton|wisp|vapor|damage|_dam\b|glass|pilot|bano|banno|light|lamp|afterburn|_af_ring|forsag|forsaz|flame|net$|parachute|k36|seat|steklo|prop_blur|blur|rotor_disk|hgu_|helmet|_char_|visor|F-15EC_",
    );
    let dam = regex(r"(?i)damaged?|_dam\b");
    let clean = regex("[^A-Za-z0-9_]+");
    let mesh = &a.mesh;
    let mut areas = vec![0.; mesh.mats.len()];
    for (i, &[x, y, z]) in mesh.p.iter().enumerate() {
        if !mesh.hidden[i] {
            areas[mesh.mat[i] as usize] += (y - x).cross(z - x).length() as f64 * 0.5
        }
    }
    let mut grouped = BTreeMap::new();
    for (m, v) in &a.mats {
        let number = |i| v.tex.get(&i).is_some_and(|s| num.is_match(s));
        if number(0) {
            out.blank.push(m.clone())
        }
        if number(3) {
            out.doff.push(m.clone())
        }
        let Some(tex) = v.tex.get(&0) else { continue };
        let Some(idx) = mesh.mats.iter().position(|q| q == m) else {
            continue;
        };
        let area = areas[idx];
        let skin = painted.contains_key(m);
        if area <= 0.
            || number(0)
            || v.blending == 1
            || skip.is_match(m)
                && !(skin
                    && area > 4.
                    && m.to_ascii_lowercase().contains("dam")
                    && !skip.is_match(&dam.replace_all(m, "")))
        {
            continue;
        }
        let t = grouped.entry(tex.to_lowercase()).or_insert_with(|| Target {
            tex: tex.clone(),
            ..Default::default()
        });
        t.materials.push(m.clone());
        t.area += area;
        t.skin |= skin;
        if !number(3) && v.tex.contains_key(&3) && v.uvch.get(&3).is_some_and(|&c| c >= 1) {
            out.decal.push(m.clone())
        }
    }
    out.decal.sort();
    for (k, mut t) in grouped {
        let files = extra
            .index
            .get(&k)
            .or_else(|| stock.index.get(&k))
            .cloned()
            .into_iter()
            .chain(
                t.materials
                    .iter()
                    .filter_map(|m| painted.get(m))
                    .flatten()
                    .flat_map(|(p, n)| ["", ".dds", ".tga"].map(|e| p.child(&format!("{n}{e}")))),
            );
        let (w, h) = if let Some((file, w, h)) = files
            .filter_map(|s| s.read().ok().map(|p| (s, p.width, p.height)))
            .next()
        {
            t.stock = Some(file);
            (w, h)
        } else {
            out.no_texture.push((
                t.tex.clone(),
                (t.area * 10.).round_ties_even() / 10.,
                t.skin,
            ));
            if !t.skin {
                continue;
            }
            (4096, 4096)
        };
        let find = |n: &str| {
            let n = n.to_lowercase();
            extra.index.get(&n).or_else(|| stock.index.get(&n)).cloned()
        };
        let own = t
            .materials
            .iter()
            .filter_map(|m| a.mats.get(m)?.tex.get(&2));
        let lines = || t.materials.iter().filter_map(|m| rough.get(m)).flatten();
        // The general picture first. A stock livery can have a special one.
        t.rough_name = std::iter::once(format!("{}_roughmet", t.tex))
            .chain(own.filter(|n| is_rough.is_match(n)).cloned())
            .chain(lines().filter(|l| l.2).map(|l| l.1.clone()))
            .find(|n| find(n).is_some());
        t.rough = t.rough_name.as_deref().and_then(find).or_else(|| {
            lines()
                .filter(|l| !l.2)
                .flat_map(|(dir, n, _)| ["", ".dds", ".tga"].map(|e| dir.child(&format!("{n}{e}"))))
                .find(|s| s.read().is_ok())
        });
        let exp = ((t.area.max(0.01) / 0.5).sqrt() / 0.0015)
            .log2()
            .round_ties_even()
            .clamp(if t.skin { 11. } else { 10. }, 13.) as u32;
        let size = (1 << exp).min(w.max(h).max(if t.skin { 4096 } else { 2048 }));
        let factor = size as f64 / w.max(h) as f64;
        t.w = (w as f64 * factor) as u32;
        t.h = (h as f64 * factor) as u32;
        t.out = clean.replace_all(&t.tex, "_").into_owned();
        out.textures.push(t)
    }
    Ok(out)
}
fn area(uv: [Vec2; 3]) -> f64 {
    let [a, b, c] = uv.map(|v| v.as_dvec2());
    (b - a).perp_dot(c - a).abs() * 0.5
}
pub fn split(targets: Vec<Target>, m: &soup::Mesh) -> Vec<Target> {
    let mut areas = vec![0.; m.mats.len()];
    for (i, &[p, q, r]) in m.p.iter().enumerate() {
        if !m.hidden.get(i).copied().unwrap_or(false)
            && let Some(&id) = m.mat.get(i)
            && (id as usize) < areas.len()
        {
            areas[id as usize] += (q - p).cross(r - p).length() as f64 * 0.5;
        }
    }
    let mut out = vec![];
    for t in targets {
        let mut ids = IndexMap::new();
        let mut rest = vec![];
        for name in &t.materials {
            if let Some(i) = m.mats.iter().position(|s| s == name) {
                ids.insert(i as u16, name.clone());
            } else {
                rest.push(name.clone())
            }
        }
        if !t.skin || ids.len() < 2 {
            out.push(t);
            continue;
        }
        let mut sel = vec![];
        let mut valid = vec![];
        for (i, &id) in m.mat.iter().enumerate() {
            if ids.contains_key(&id)
                && !m.hidden.get(i).copied().unwrap_or(false)
                && m.uv[i].iter().all(|x| x.is_finite())
            {
                let [p, q, r] = m.p[i];
                let a = (q - p).cross(r - p).length() as f64 * 0.5;
                let b = area(m.uv[i]);
                let ratio = a / b.max(1e-12);
                if a > 1e-7 && b > 1e-10 {
                    valid.push((ratio, a))
                }
                sel.push((i, ratio, b));
            }
        }
        valid.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let half = valid.iter().map(|v| v.1).sum::<f64>() * 0.5;
        let mut sum = 0.;
        let threshold = valid
            .into_iter()
            .find(|x| {
                sum += x.1;
                sum >= half
            })
            .map_or(0., |x| x.0 / 25.);
        let mut masks = vec![];
        for (id, name) in ids {
            let mut map = vec![false; 1024 * 1024];
            for &(i, r, b) in &sel {
                if m.mat[i] == id && (b == 0. || r >= threshold) {
                    visibility::raster(&mut map, m.uv[i].map(|v| v.as_dvec2()), 1024)
                }
            }
            let count = map.iter().filter(|&&v| v).count();
            masks.push((name, count, areas[id as usize], map))
        }
        masks.sort_by_key(|x| std::cmp::Reverse(x.1));
        let mut groups: Vec<(Vec<String>, Vec<bool>, bool)> = vec![];
        for (name, count, mat_area, map) in masks {
            let tiny = (count as f64) < 0.003 * 1048576.;
            let overlap = |(_, g, _): &(Vec<String>, Vec<bool>, bool)| {
                g.iter().zip(&map).filter(|(a, b)| **a && **b).count()
            };
            let group = groups
                .iter()
                .position(|g| overlap(g) * 20 <= count.max(1))
                .or_else(|| {
                    if groups.len() >= 4 || (tiny && mat_area < 0.004) {
                        groups
                            .iter()
                            .enumerate()
                            .min_by_key(|(_, g)| overlap(g))
                            .map(|x| x.0)
                    } else {
                        None
                    }
                });
            if let Some(i) = group {
                groups[i].0.push(name);
                for (a, b) in groups[i].1.iter_mut().zip(map) {
                    *a |= b
                }
                groups[i].2 &= tiny;
            } else {
                groups.push((vec![name], map, tiny))
            }
        }
        for (i, (mut materials, _, tiny)) in groups.into_iter().enumerate() {
            let mut q = t.clone();
            if i == 0 {
                materials.append(&mut rest)
            } else {
                q.out += ["", "__b", "__c", "__d"][i];
                if tiny {
                    q.w /= 2;
                    q.h /= 2;
                }
            }
            q.materials = materials;
            out.push(q)
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn split_gives_tiny_patches_over_40cm2_half_size_textures() {
        let quad = |u0: f32, u1: f32, side: f32| {
            let p = [
                [
                    Vec3::ZERO,
                    Vec3::new(side, 0., 0.),
                    Vec3::new(side, side, 0.),
                ],
                [
                    Vec3::ZERO,
                    Vec3::new(side, side, 0.),
                    Vec3::new(0., side, 0.),
                ],
            ];
            let uv = [
                [Vec2::new(u0, u0), Vec2::new(u1, u0), Vec2::new(u1, u1)],
                [Vec2::new(u0, u0), Vec2::new(u1, u1), Vec2::new(u0, u1)],
            ];
            (p, uv)
        };
        // main: 1 m^2, large UV [0.0..0.5]^2
        // patch: 225 cm^2 (0.15 m)^2 >= 40 cm^2, tiny overlapping UV [0.1..0.14]^2 (0.0016 < 0.003)
        // speck: 25 cm^2 (0.05 m)^2 < 40 cm^2, tiny overlapping UV [0.1..0.12]^2 (merges into main)
        // wing_r: 1 m^2, overlapping large UV [0.0..0.5]^2 (full-size split)
        let mut mesh = soup::Mesh {
            mats: vec![
                "main".into(),
                "patch".into(),
                "speck".into(),
                "wing_r".into(),
            ],
            ..Default::default()
        };
        for (mat, (u0, u1, side)) in [
            (0u16, (0.0, 0.5, 1.0)),
            (1, (0.1, 0.14, 0.15)),
            (2, (0.1, 0.12, 0.05)),
            (3, (0.0, 0.5, 1.0)),
        ] {
            let (p, uv) = quad(u0, u1, side);
            mesh.p.extend(p);
            mesh.uv.extend(uv);
            mesh.mat.extend([mat, mat]);
            mesh.hidden.extend([false, false]);
        }
        let target = Target {
            tex: "body".into(),
            materials: vec![
                "main".into(),
                "patch".into(),
                "speck".into(),
                "wing_r".into(),
            ],
            skin: true,
            area: 2.025,
            out: "body".into(),
            stock: None,
            rough: None,
            rough_name: None,
            w: 4096,
            h: 4096,
        };
        let got = split(vec![target], &mesh);
        assert_eq!(got.len(), 3);
        assert_eq!(got[0].out, "body");
        assert_eq!((got[0].w, got[0].h), (4096, 4096));
        assert!(got[0].materials.contains(&String::from("main")));
        assert!(got[0].materials.contains(&String::from("speck")));
        assert_eq!(got[1].out, "body__b");
        assert_eq!(got[1].materials, vec![String::from("wing_r")]);
        assert_eq!((got[1].w, got[1].h), (4096, 4096));
        assert_eq!(got[2].out, "body__c");
        assert_eq!(got[2].materials, vec![String::from("patch")]);
        assert_eq!((got[2].w, got[2].h), (2048, 2048));
    }
}
