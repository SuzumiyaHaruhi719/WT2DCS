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

pub fn find(game: &Path, mods: Option<&Path>, key: &str) -> Result<PathBuf> {
    let frame = airframes()
        .frames
        .get(key)
        .ok_or_else(|| Error::Message(format!("unknown aircraft {key}")))?;
    let name = frame["edm"].as_str().ok_or(Invalid)?;
    if let Some(m) = frame["mod"].as_str()
        && let Some(root) = mods
    {
        let path = root.join(m).join("Shapes").join(name);
        if path.is_file() {
            return Ok(path);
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
