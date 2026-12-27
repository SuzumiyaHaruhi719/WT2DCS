use crate::{
    install::{self, Receipt},
    queue, windows,
};
use serde_json::json;
use std::{
    fs, io,
    path::{Path, PathBuf},
};
use tempfile::tempdir;

#[test]
fn steam_and_standalone() -> io::Result<()> {
    let root = tempdir()?;
    let steam = root.path().join("Steam");
    let library = root.path().join("另一块盘");
    let common = library.join("steamapps/common");
    let game = common.join("War Thunder");
    let dcs = common.join("DCSWorld");
    let res = game.join("content/base/res");
    fs::create_dir_all(res.join("aircrafts"))?;
    fs::write(res.join("aircrafts/test.grp"), [])?;
    fs::write(res.join("dynModelDesc.bin"), [])?;
    fs::create_dir_all(dcs.join("Bazar"))?;
    fs::create_dir_all(dcs.join("CoreMods"))?;
    fs::create_dir_all(steam.join("steamapps"))?;
    fs::write(
        steam.join("steamapps/libraryfolders.vdf"),
        format!(
            "\"path\" \"{}\"",
            library.to_string_lossy().replace('\\', "\\\\")
        ),
    )?;
    let read = |_: &str, name: &str| {
        if name == "SteamPath" {
            vec![steam.clone()]
        } else {
            vec![]
        }
    };
    assert_eq!(windows::search("game", &[], read), game);
    assert_eq!(windows::search("dcs", &[], read), dcs);
    let launcher = |key: &str, name: &str| match (key, name) {
        (r"Gaijin\WarThunder", "InstallPath") => vec![game.clone()],
        (r"Eagle Dynamics\DCS World OpenBeta", "Path") => vec![dcs.clone()],
        _ => vec![],
    };
    assert_eq!(windows::search("game", &[], launcher), game);
    assert_eq!(windows::search("dcs", &[], launcher), dcs);
    fs::remove_file(res.join("dynModelDesc.bin"))?;
    assert_eq!(windows::search("game", &[], read), PathBuf::new());
    Ok(())
}

fn source(root: &Path) -> io::Result<(PathBuf, Receipt)> {
    let name = "雪地 #2 & 50% (WT)";
    let source = root.join("work/MiG-15bis").join(name);
    fs::create_dir_all(&source)?;
    fs::write(source.join("description.lua"), "livery = {}")?;
    Ok((
        source,
        Receipt::new(name.into(), "MiG-15bis".into(), String::new()),
    ))
}

#[test]
fn collision_and_two_editions() -> io::Result<()> {
    let root = tempdir()?;
    let (src, mut info) = source(root.path())?;
    let saved = root.path().join("Saved Games");
    let external = saved.join("DCS/Liveries/MiG-15bis").join(&info.name);
    fs::create_dir_all(&external)?;
    fs::write(external.join("mine"), "keep")?;
    fs::create_dir_all(saved.join("DCS.openbeta"))?;
    let record = root.path().join("a.json");
    let folder = info.install(&saved, &record, &src, || Ok(()))?;
    assert_eq!(
        folder.file_name().unwrap().to_string_lossy(),
        format!("{} (2)", info.name)
    );
    let copies = info.installed(&saved, &record)?;
    assert_eq!(copies.len(), 2);
    assert!(copies.iter().all(|p| p.join("description.lua").is_file()));
    Receipt::remove(&saved, &record)?;
    assert!(copies.iter().all(|p| !p.exists()));
    assert!(src.is_dir() && external.join("mine").exists());
    Ok(())
}

#[test]
fn changed_and_replaced_folders() -> io::Result<()> {
    let root = tempdir()?;
    let (src, mut receipt) = source(root.path())?;
    let saved = root.path().join("Saved Games");
    let record = root.path().join("a.json");
    let folder = receipt.install(&saved, &record, &src, || Ok(()))?;
    fs::write(folder.join("mine"), [])?;
    assert!(Receipt::remove(&saved, &record).is_err());
    fs::remove_file(folder.join("mine"))?;
    fs::remove_file(folder.join(".wt2dcs"))?;
    assert!(Receipt::remove(&saved, &record).is_err());
    assert!(folder.join("description.lua").is_file());
    Ok(())
}

#[test]
fn waits_for_dcs_and_cancels() {
    let mut attempts = 0;
    let mut notified = false;
    install::wait(
        || {
            attempts += 1;
            attempts == 1
        },
        || notified = true,
        || false,
    )
    .unwrap();
    assert!(notified);
    assert_eq!(attempts, 2);
    assert!(install::wait(|| true, || {}, || true).is_err());
}

#[test]
fn all_matching_aircraft() {
    let msg = json!({"result":{"mig15bis":["MiG-15bis"],"mig15fc":["MiG-15bis_FC"]}});
    assert_eq!(queue::catalog(&msg).unwrap().len(), 2);
    assert!(queue::catalog(&json!({"result":{"bad":[]}})).is_err());
}

#[test]
fn legacy_converter_is_discarded() {
    let old = json!({"lang":"zh","ready":true,"auto":false,"converter":["python.exe","-m","wt2dcs.serve"]});
    let migrated: crate::settings::Settings = serde_json::from_value(old).expect("legacy settings");
    assert_eq!(
        json!(migrated),
        json!({"lang":"zh","ready":true,"auto":false})
    );
}

#[test]
fn a_save_location_with_other_files_gets_its_own_folder() -> io::Result<()> {
    let root = tempdir()?;
    let own = crate::settings::own_folder;
    let dir = root.path().to_owned();
    assert_eq!(own(dir.clone()), dir);
    fs::write(dir.join("mine"), "keep")?;
    assert_eq!(own(dir.clone()), dir.join("WT2DCS"));
    fs::create_dir(dir.join("liveries"))?;
    assert_eq!(own(dir.clone()), dir);
    Ok(())
}
