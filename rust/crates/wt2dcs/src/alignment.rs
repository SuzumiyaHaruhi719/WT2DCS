use super::*;
use glam::DVec3;
use gpu::Card;
use shape::Fit;

/// Fit the supplied skin. The diagnostic command supplies every available material.
pub fn fit_skin(
    card: Option<&Card>,
    w: &wt_read::Model,
    d: &soup::Mesh,
    precise: &[[DVec3; 3]],
    targets: &dcs_read::Targets,
    key: &str,
    mut wm: Vec<String>,
) -> Result<fit::Fit> {
    let materials = |skin_only: bool| {
        targets
            .textures
            .iter()
            .filter(|t| !skin_only || t.skin)
            .flat_map(|t| t.materials.iter().cloned())
            .collect::<Vec<_>>()
    };
    let filter = |mut v: Vec<String>, pattern: &str| -> Result<Vec<String>> {
        let skip = regex::Regex::new(pattern)?;
        if v.iter().any(|m| !skip.is_match(m)) {
            v.retain(|m| !skip.is_match(m));
        }
        Ok(v)
    };
    let skin = filter(
        materials(true),
        "(?i)lopast|vtulka|rotor|blade|vint|prop|tire|wheel|cockpit|helmet|hgu|pilot|gear|shassi|pylon|rail|lau|podves|gun|seat",
    )?;
    if let Some(re) = airframes()
        .frames
        .get(key)
        .and_then(|a| a["fit_not"].as_str())
    {
        let skip = regex::RegexBuilder::new(re)
            .case_insensitive(true)
            .build()?;
        wm.retain(|m| !skip.is_match(m));
    }
    // A large area of cabin can pull the hull away from the skin.
    let wt = filter(wm, "(?i)inter?r?ior|inside|cockpit|iterr")?;
    let mats = fit::Materials {
        wt: &wt,
        skin: &skin,
        parts: &materials(false),
    };
    Ok(fit::fit(card, w, d, precise, mats)?)
}

pub(super) fn load(
    work: &Path,
    pair: &str,
    models: [usize; 2],
    build: impl FnOnce() -> Result<fit::Fit>,
) -> Result<Fit> {
    let stored: Option<&'static [u8]> = include!(concat!(env!("OUT_DIR"), "/fits.rs"));
    if let Some(bytes) = stored {
        let f = Fit::read_gz(bytes)?;
        if f.matches_models(models) {
            return Ok(f);
        }
    }
    let dir = work.join("fits");
    let path = dir.join(format!("{pair}.json"));
    if let Ok(bytes) = fs::read(&path)
        && let Ok(f) = Fit::read(&bytes)
        && f.matches_models(models)
    {
        return Ok(f);
    }
    eprintln!("No compatible stored alignment for {pair}. Fitting the installed models.");
    let bytes = serde_json::to_vec(&build()?)?;
    let f = Fit::read(&bytes)?;
    fs::create_dir_all(&dir)?;
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    file.write_all(&bytes)?;
    file.persist(path)?;
    Ok(f)
}

#[test]
fn model_changes() {
    let dir = tempfile::tempdir().unwrap();
    let pair = "f_86f2__f86f";
    let stored: Option<&'static [u8]> = include!(concat!(env!("OUT_DIR"), "/fits.rs"));
    assert!(Fit::read_gz(stored.unwrap()).is_ok());
    assert!(load(dir.path(), pair, [1, 1], || Err("need fit".into())).is_err());
    let cached = dir.path().join("fits");
    fs::create_dir(&cached).unwrap();
    fs::write(cached.join("test.json"),br#"{"made_for":[100,200],"xf":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],"back_p50_mm":1.0}"#).unwrap();
    assert!(load(dir.path(), "test", [111, 177], || panic!()).is_ok());
    assert!(load(dir.path(), "test", [112, 200], || Err("need fit".into())).is_err());
}
