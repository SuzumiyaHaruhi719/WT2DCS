use indexmap::IndexMap;
use serde_json::Value;
#[derive(serde::Deserialize)]
pub struct Table {
    pub frames: IndexMap<String, Value>,
    pub drop: Value,
    pub nudge: Value,
}
pub fn airframes() -> &'static Table {
    static TABLE: std::sync::OnceLock<Table> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        serde_json::from_str(include_str!("airframes.json")).expect("built-in aircraft table")
    })
}
mod edm;
mod stock;
pub use stock::*;
mod visibility;
pub use edm::{Aircraft, Inventory, Material, Stats};
use std::path::{Path, PathBuf};
pub use visibility::RayCast;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Invalid EDM data. Verify your game files or update the aircraft mod.")]
    Invalid,
    #[error("Cannot read {0}")]
    Message(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Zip(#[from] zip::result::ZipError),
}
pub type Result<T> = std::result::Result<T, Error>;
use Error::Invalid;
fn check(ok: bool) -> Result<()> {
    if ok { Ok(()) } else { Err(Invalid) }
}

/// The folder of an aircraft mod. Its name carries the version, so every folder
/// with the model counts. The version checked here wins, then the newest one.
fn mod_dir(game: &Path, mods: &[PathBuf], frame: &serde_json::Value) -> Option<PathBuf> {
    let known = frame["mod"].as_str()?;
    let model = Path::new("Shapes").join(frame["edm"].as_str()?);
    let digits = |s: &str| -> Vec<u32> {
        s.split(|c: char| !c.is_ascii_digit())
            .filter_map(|n| n.parse().ok())
            .collect()
    };
    let own = game.join("Mods/aircraft");
    mods.iter()
        .chain([&own])
        .flat_map(|root| std::iter::once(root.clone()).chain(stock::children(root)))
        .filter(|dir| dir.join(&model).is_file())
        .max_by_key(|dir| {
            let name = dir.file_name().unwrap_or_default().to_string_lossy();
            (name == known, digits(&name))
        })
}
/// `mods` are folders that hold aircraft mods.
pub fn find(game: &Path, mods: &[PathBuf], key: &str) -> Result<PathBuf> {
    let frame = airframes()
        .frames
        .get(key)
        .ok_or_else(|| Error::Message(format!("unknown aircraft {key}")))?;
    let name = frame["edm"].as_str().ok_or(Invalid)?;
    if frame["mod"].is_string() {
        if let Some(dir) = mod_dir(game, mods, frame) {
            return Ok(dir.join("Shapes").join(name));
        }
    } else {
        for dir in ["CoreMods", "Mods", "Bazar/World/Shapes"] {
            for e in walkdir::WalkDir::new(game.join(dir)).into_iter().flatten() {
                if e.file_name().eq_ignore_ascii_case(name) {
                    return Ok(e.into_path());
                }
            }
        }
    }
    Err(Error::Message(format!(
        "{name}. Install {key} or set the game and mod directories."
    )))
}
pub fn aircraft(path: &Path) -> Result<Aircraft> {
    Ok(aircraft_precise(path)?.0)
}
/// Surface grouping needs the sign of near-zero normal components before rounding.
pub fn aircraft_precise(path: &Path) -> Result<(Aircraft, Vec<[glam::DVec3; 3]>)> {
    aircraft_posed(path, &Default::default())
}
pub fn aircraft_posed(
    path: &Path,
    args: &std::collections::BTreeMap<usize, f64>,
) -> Result<(Aircraft, Vec<[glam::DVec3; 3]>)> {
    let f = std::fs::File::open(path)?;
    // SAFETY: read-only installation with no concurrent game updates.
    let map = unsafe { memmap2::Mmap::map(&f) }?;
    let mut a = edm::parse(&map, args)?;
    drop(map);
    visibility::filter(&mut a)?;
    let positions = std::mem::take(&mut a.p);
    Ok((a, positions))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn listed_aircraft_have_livery_folders_of_their_own() {
        let frames = &airframes().frames;
        let folders = |f: &Value| -> Vec<String> {
            serde_json::from_value(f["unit"].clone()).expect("folder names")
        };
        let mut seen = std::collections::BTreeSet::new();
        for (key, f) in frames {
            if let Some(same) = f["same"].as_str() {
                assert_eq!(folders(f), folders(&frames[same]), "{key}");
            } else {
                for folder in folders(f) {
                    assert!(seen.insert(folder.to_ascii_lowercase()), "{key}: {folder}");
                }
            }
        }
    }
}

#[test]
fn a_mod_is_found_by_its_model_in_any_version() {
    let root = std::env::temp_dir().join(format!("wt2dcs-mods-{}", std::process::id()));
    let game = root.join("game");
    let saved = root.join("saved");
    let add = |dir: PathBuf| {
        std::fs::create_dir_all(dir.join("Shapes")).unwrap();
        std::fs::write(dir.join("Shapes/su-35s.edm"), b"").unwrap();
    };
    let found = || {
        let path = find(&game, std::slice::from_ref(&saved), "su35").ok()?;
        let dir = path.parent()?.parent()?.file_name()?;
        Some(dir.to_string_lossy().into_owned())
    };
    std::fs::create_dir_all(saved.join("Su-35 without a model")).unwrap();
    assert_eq!(found(), None);
    add(game.join("Mods/aircraft/Su-35_EFM_V2.0.9"));
    assert_eq!(found().unwrap(), "Su-35_EFM_V2.0.9");
    add(saved.join("Su-35_EFM_V2.0.56b_CWS"));
    assert_eq!(found().unwrap(), "Su-35_EFM_V2.0.56b_CWS");
    add(saved.join("Su-35_EFM_V2.0.59b_CWS"));
    add(saved.join("Su-35_EFM_V2.1.0_CWS"));
    assert_eq!(found().unwrap(), "Su-35_EFM_V2.0.59b_CWS");
    std::fs::remove_dir_all(root).unwrap();
}
