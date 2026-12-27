use super::*;
use indexmap::IndexMap;
use std::{collections::HashSet, fs, path::PathBuf};
use walkdir::WalkDir;

pub fn safe(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with(['/', '\\'])
        && s.split(['/', '\\']).all(|p| {
            let stem = p.split('.').next().unwrap_or("").trim_end().to_uppercase();
            !p.is_empty()
                && !p.ends_with([' ', '.'])
                && !p.contains([':', '\0'])
                && !matches!(
                    stem.as_str(),
                    "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
                )
                && !((stem.starts_with("COM") || stem.starts_with("LPT"))
                    && matches!(
                        &stem[3..],
                        "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
                    ))
        })
}
pub struct Skin {
    pub root: PathBuf,
    _temp: Option<tempfile::TempDir>,
}
impl Skin {
    pub fn open(path: &Path) -> Result<Self> {
        if path.is_dir() {
            return Ok(Self {
                root: path.to_path_buf(),
                _temp: None,
            });
        }
        let mut z = zip::ZipArchive::new(File::open(path)?)?;
        let temp = tempfile::tempdir()?;
        let root = temp.path().to_path_buf();
        let mut left = 8u64 << 30;
        for i in 0..z.len() {
            let mut f = z.by_index(i)?;
            if f.is_dir() {
                continue;
            }
            if !safe(f.name()) || f.is_symlink() {
                return Err(Error::Message("Unsafe skin ZIP entry".into()));
            }
            let n = f.size();
            left = left
                .checked_sub(n)
                .ok_or_else(|| Error::Message("Skin ZIP exceeds 8 GiB".into()))?;
            let out = root.join(f.name().replace('\\', "/"));
            fs::create_dir_all(out.parent().ok_or(Invalid)?)?;
            let mut dst = File::create_new(out)?;
            check(std::io::copy(&mut (&mut f).take(n + 1), &mut dst)? == n)?;
        }
        Ok(Self {
            root,
            _temp: Some(temp),
        })
    }
    pub fn blocks(&self) -> Vec<PathBuf> {
        WalkDir::new(&self.root)
            .into_iter()
            .filter_map(std::result::Result::ok)
            .filter(|e| {
                e.file_type().is_file()
                    && e.path()
                        .extension()
                        .is_some_and(|s| s.eq_ignore_ascii_case("blk"))
            })
            .map(|e| e.into_path())
            .collect()
    }
}
pub fn norm(n: &str) -> String {
    n.to_ascii_lowercase()
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .collect()
}
pub fn detect(
    skin: &Skin,
    game: &Path,
    frames: &IndexMap<String, serde_json::Value>,
) -> Result<IndexMap<String, Vec<String>>> {
    let units = units(game)?;
    let mut keys = HashSet::new();
    let mut aliases = HashSet::new();
    for p in skin.blocks() {
        let k = p
            .file_stem()
            .ok_or(Invalid)?
            .to_string_lossy()
            .to_lowercase()
            .replace('-', "_");
        if !units.contains_key(&k) {
            aliases.insert(norm(&k));
        }
        keys.insert(k);
    }
    if keys.is_empty() {
        return Err(Error::Message(
            "Choose a skin folder or ZIP containing a .blk file".into(),
        ));
    }
    let mut out = IndexMap::new();
    for n in units
        .into_keys()
        .filter(|n| keys.contains(n) || aliases.contains(&norm(n)))
    {
        let matching: Vec<_> = frames
            .iter()
            .filter(|(_, a)| {
                a["wt"]
                    .as_array()
                    .is_some_and(|v| v.iter().any(|x| x == &n))
            })
            .map(|(k, _)| k.clone())
            .collect();
        out.insert(n, matching);
    }
    if out.is_empty() {
        return Err(Error::Message(
            "No installed War Thunder model matches these .blk files".into(),
        ));
    }
    out.sort_by_cached_key(|_, v| v.is_empty());
    Ok(out)
}
pub fn rules(dir: &Path) -> Result<IndexMap<String, PathBuf>> {
    let mut files = std::collections::HashMap::new();
    let mut blocks = vec![];
    for f in fs::read_dir(dir)? {
        let f = f?;
        if !f.file_type()?.is_file() {
            continue;
        }
        let key = f.file_name().to_string_lossy().to_lowercase();
        if key.ends_with(".blk") {
            blocks.push(f.path())
        }
        files.insert(key, f.path());
    }
    blocks.sort();
    let mut out = IndexMap::new();
    let re = regex::Regex::new(r#"from:t\s*=\s*"([^"]+)"\s*;?\s*to:t\s*=\s*"([^"]+)""#)
        .expect("constant pattern");
    for p in blocks {
        let f = limited(File::open(p)?, 16 << 20)?;
        for c in re.captures_iter(&String::from_utf8_lossy(&f)) {
            if let Some(path) = files.get(&c[2].to_lowercase()) {
                out.entry(c[1].to_lowercase())
                    .or_insert_with(|| path.clone());
            }
        }
    }
    Ok(out)
}
pub fn read_image(p: &Path) -> Result<soup::Rgba> {
    let file = map(p)?;
    image_bytes(&file)
}
pub fn image_bytes(b: &[u8]) -> Result<soup::Rgba> {
    Ok(with_alpha(b)?.0)
}
pub fn with_alpha(b: &[u8]) -> Result<(soup::Rgba, bool)> {
    if b.starts_with(b"DDS ") {
        return dds(b);
    }
    let format = image::guess_format(b).unwrap_or(image::ImageFormat::Tga);
    let mut reader = image::ImageReader::with_format(std::io::Cursor::new(b), format);
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(16384);
    limits.max_image_height = Some(16384);
    limits.max_alloc = Some(MAX as u64);
    reader.limits(limits);
    let image = reader.decode()?;
    let alpha = image.color().has_alpha();
    let rgba = image.into_rgba8();
    let (width, height) = rgba.dimensions();
    let px = bytemuck::allocation::cast_slice_box(rgba.into_raw().into_boxed_slice()).into_vec();
    Ok((soup::Rgba { width, height, px }, alpha))
}
pub type Fix = (usize, [f64; 4], Option<[u8; 3]>, [u8; 3]);
pub fn decode_skin(path: &Path, id: usize, fix: &[Fix]) -> Result<soup::Rgb> {
    Ok(correct(read_image(path)?, id, fix))
}
pub fn correct(mut p: soup::Rgba, id: usize, fix: &[Fix]) -> soup::Rgb {
    let (w, h) = (p.width as usize, p.height as usize);
    for &(_, [x, y, u, v], old, new) in fix.iter().filter(|f| f.0 == id) {
        for j in (y * h as f64) as usize..((v * h as f64) as usize).min(h) {
            for i in (x * w as f64) as usize..((u * w as f64) as usize).min(w) {
                let q = &mut p.px[j * w + i];
                if old.is_none_or(|o| (0..3).all(|k| q[k].abs_diff(o[k]) < 14)) {
                    q[..3].copy_from_slice(&new)
                }
            }
        }
    }
    let mut raw: Vec<u8> = bytemuck::allocation::cast_vec(p.px);
    for i in 0..w * h {
        raw.copy_within(i * 4..i * 4 + 3, i * 3)
    }
    raw.truncate(w * h * 3);
    soup::Rgb {
        width: p.width,
        height: p.height,
        px: bytemuck::allocation::cast_slice_box(raw.into_boxed_slice()).into_vec(),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nested_zip() {
        use std::io::Write;
        let mut file = tempfile::NamedTempFile::new().unwrap();
        let mut z = zip::ZipWriter::new(&mut file);
        let opt = zip::write::SimpleFileOptions::default();
        z.start_file("skin/unit.blk", opt).unwrap();
        z.write_all(br#"from:t="BODY*"; to:t="paint.TGA""#).unwrap();
        z.start_file("skin/paint.tga", opt).unwrap();
        let mut tga = [0; 18];
        tga[2] = 2;
        tga[12] = 1;
        tga[14] = 1;
        tga[16] = 24;
        z.write_all(&tga).unwrap();
        z.write_all(&[30, 20, 10]).unwrap();
        z.finish().unwrap();
        let s = Skin::open(file.path()).unwrap();
        let r = rules(&s.root.join("skin")).unwrap();
        let path = &r["body*"];
        assert_eq!(read_image(path).unwrap().px, [[10, 20, 30, 255]]);
        assert_eq!(
            decode_skin(
                path,
                0,
                &[(0, [0., 0., 1., 1.], Some([10, 20, 30]), [1, 2, 3])]
            )
            .unwrap()
            .px,
            [[1, 2, 3]]
        );
    }
    #[test]
    fn zip_paths() {
        for x in [
            "../a",
            "C:evil",
            "a/COM1.dds",
            "b\\..\\x",
            "x. /y",
            "/abs",
            "nul",
            "a:stream",
        ] {
            assert!(!safe(x))
        }
        assert!(safe("user/a.blk"))
    }
}
