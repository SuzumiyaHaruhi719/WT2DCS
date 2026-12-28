//! One command or a single window request per process.
mod alignment;
pub use alignment::fit_skin;
mod convert;
mod finish;
mod output;
mod painter;
mod progress;
use base64::{Engine, engine::general_purpose::STANDARD};
use clap::{Parser, Subcommand};
use dcs_read::airframes;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    io::{self, Write},
    path::{Path, PathBuf},
};
use walkdir::WalkDir;
use wt_read::Skin;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Use the same adapter selection for diagnostic exports and conversions.
pub fn selected_card() -> Result<Option<gpu::Card>> {
    use gpu::Card;
    Ok(match env::var("WT2DCS_CARD").as_deref() {
        Ok("cpu") => None,
        Ok(i) => Some(Card::open(
            Card::adapters(false)
                .get(i.parse::<usize>()?)
                .ok_or("adapter not found")?,
            None,
        )?),
        Err(_) => Card::best().ok(),
    })
}
#[derive(Parser)]
#[command(name = "wt2dcs")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    Setup {
        #[arg(long)]
        game: PathBuf,
        #[arg(long)]
        dcs: PathBuf,
        #[arg(long)]
        work: Option<PathBuf>,
        #[arg(long)]
        mods: Option<PathBuf>,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long, default_value_t = 0.)]
        card_gb: f64,
    },
    List,
    Detect {
        skin: PathBuf,
    },
    Convert {
        #[arg(required_unless_present = "default", conflicts_with = "default")]
        skin: Option<PathBuf>,
        #[arg(long, requires = "aircraft")]
        default: bool,
        #[arg(long)]
        aircraft: Option<String>,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        settings: Option<PathBuf>,
        #[arg(long)]
        no_repair: bool,
    },
    Serve,
}

#[derive(Deserialize, Serialize)]
struct Config {
    game: PathBuf,
    dcs: PathBuf,
    work: PathBuf,
    #[serde(default)]
    mods: PathBuf,
    threads: usize,
    card_gb: f64,
}
/// The settings file and the save location used until the user picks one. Both
/// stay beside the program, on the drive where it was unpacked. Local application
/// data is used when the program folder is read-only, as under Program Files.
pub fn places() -> (PathBuf, PathBuf) {
    if let Some(file) = env::var_os("WT2DCS_CONFIG").map(PathBuf::from) {
        let work = file.with_file_name("data");
        return (file, work);
    }
    if let Ok(exe) = env::current_exe()
        && let Some(dir) = exe.parent()
        && writable(&dir.join("settings"))
    {
        return (dir.join("settings/config.json"), dir.join("data"));
    }
    let dir = PathBuf::from(env::var_os("LOCALAPPDATA").unwrap_or_default()).join("wt2dcs");
    (dir.join("config.json"), dir.join("data"))
}
/// Create the folder if necessary and try a file in it.
pub fn writable(dir: &Path) -> bool {
    fs::create_dir_all(dir).is_ok() && tempfile::tempfile_in(dir).is_ok()
}
fn config() -> PathBuf {
    places().0
}
fn absolute(p: &Path) -> io::Result<PathBuf> {
    let mut path = std::path::absolute(p)?;
    let mut suffix = Vec::new();
    while !path.try_exists()? {
        suffix.push(
            path.file_name()
                .ok_or(io::ErrorKind::InvalidInput)?
                .to_owned(),
        );
        path.pop();
    }
    let mut path = path.canonicalize()?;
    path.extend(suffix.into_iter().rev());
    Ok(path)
}
/// DCS, DCS.openbeta and other profiles each have their own mods.
fn profile_mods(saved: &Path) -> Vec<PathBuf> {
    let mut dirs: Vec<_> = saved
        .read_dir()
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| {
            let name = e.file_name().to_string_lossy().to_ascii_lowercase();
            name == "dcs" || name.starts_with("dcs.")
        })
        .map(|e| e.path().join("Mods/aircraft"))
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    dirs
}
/// Saved Games of this account, also when Windows keeps it on another drive.
#[cfg(windows)]
pub fn saved_games() -> io::Result<PathBuf> {
    use std::{ffi::OsString, os::windows::ffi::OsStringExt, ptr};
    use windows_sys::Win32::{
        System::Com::CoTaskMemFree,
        UI::Shell::{FOLDERID_SavedGames, SHGetKnownFolderPath},
    };
    if let Some(dir) = env::var_os("WT2DCS_SAVED_GAMES") {
        return Ok(dir.into());
    }
    // SAFETY: the call returns a null-terminated string, which is copied and freed.
    unsafe {
        let mut raw = ptr::null_mut();
        let hr = SHGetKnownFolderPath(&FOLDERID_SavedGames, 0, ptr::null_mut(), &mut raw);
        if hr < 0 {
            return Err(io::Error::from_raw_os_error(hr));
        }
        let mut n = 0;
        while *raw.add(n) != 0 {
            n += 1;
        }
        let path = OsString::from_wide(std::slice::from_raw_parts(raw, n));
        CoTaskMemFree(raw.cast());
        Ok(path.into())
    }
}
#[cfg(not(windows))]
pub fn saved_games() -> io::Result<PathBuf> {
    env::var_os("WT2DCS_SAVED_GAMES")
        .map(PathBuf::from)
        .ok_or_else(|| io::ErrorKind::NotFound.into())
}
fn cpus() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
}
impl Config {
    fn load() -> Result<Self> {
        let path = config();
        if !path.is_file() {
            return Err("Run wt2dcs setup --game GAME --dcs DCS first.".into());
        }
        let c: Self = serde_json::from_reader(fs::File::open(path)?)?;
        c.validate()?;
        Ok(c)
    }
    fn validate(&self) -> Result<()> {
        let res = self.game.join("content/base/res");
        if !res.join("dynModelDesc.bin").is_file()
            || !res
                .join("aircrafts")
                .read_dir()
                .into_iter()
                .flatten()
                .flatten()
                .any(|f| {
                    f.path()
                        .extension()
                        .is_some_and(|e| e.eq_ignore_ascii_case("grp"))
                })
        {
            return Err("War Thunder packs missing. Run setup with the game root.".into());
        }
        if !["Bazar", "CoreMods"]
            .iter()
            .all(|s| self.dcs.join(s).is_dir())
        {
            return Err("Run setup with the DCS World root.".into());
        }
        let work = absolute(&self.work)?;
        if work
            .components()
            .any(|s| s.as_os_str().eq_ignore_ascii_case("saved games"))
            || work.starts_with(self.game.canonicalize()?)
            || work.starts_with(self.dcs.canonicalize()?)
        {
            return Err("Choose a staging folder outside Saved Games and both games.".into());
        }
        if !(1..=cpus()).contains(&self.threads) || !(0.0..1024.).contains(&self.card_gb) {
            return Err("Use a valid thread count and GPU budget.".into());
        }
        Ok(())
    }
    /// The folder from the settings, then the mods of every DCS profile.
    fn mods(&self) -> Vec<PathBuf> {
        let chosen = (!self.mods.as_os_str().is_empty()).then(|| self.mods.clone());
        let saved = saved_games().ok();
        chosen
            .into_iter()
            .chain(saved.iter().flat_map(|dir| profile_mods(dir)))
            .collect()
    }
}
fn open(path: &Path) -> Result<Skin> {
    if !path.is_dir()
        && !path
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("zip"))
    {
        return Err("Select a skin folder or ZIP.".into());
    }
    Ok(Skin::open(path)?)
}
fn detect(s: &Skin, c: &Config) -> Result<indexmap::IndexMap<String, Vec<String>>> {
    Ok(wt_read::detect(s, &c.game, &airframes().frames)?)
}
fn names(frame: &Value) -> impl Iterator<Item = &str> {
    frame["wt"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
}
fn catalog(c: &Config, skin: Option<&Skin>, print: bool) -> Result<Value> {
    let mut out = json!({});
    let units = if let Some(s) = skin {
        detect(s, c)?.into_keys().collect::<BTreeSet<_>>()
    } else {
        wt_read::units(&c.game)?.into_keys().collect()
    };
    let files: BTreeSet<_> = ["CoreMods", "Mods", "Bazar/World/Shapes"]
        .into_iter()
        .flat_map(|d| WalkDir::new(c.dcs.join(d)).into_iter().flatten())
        .filter(|e| {
            e.file_type().is_file()
                && e.path()
                    .extension()
                    .is_some_and(|x| x.eq_ignore_ascii_case("edm"))
        })
        .map(|e| e.file_name().to_string_lossy().to_ascii_lowercase())
        .collect();
    let mods = c.mods();
    for (k, f) in &airframes().frames {
        // DCS reads the liveries of this variant from the folder of the other one
        if f["same"].is_string() {
            continue;
        }
        let found = names(f).filter(|n| units.contains(*n)).collect::<Vec<_>>();
        let installed = if f["mod"].is_string() {
            dcs_read::find(&c.dcs, &mods, k).is_ok()
        } else {
            f["edm"]
                .as_str()
                .is_some_and(|x| files.contains(&x.to_ascii_lowercase()))
        };
        if print {
            println!(
                "{k}\t{}\t{}",
                if installed { "installed" } else { "missing" },
                if found.is_empty() {
                    "no WT model".into()
                } else {
                    found.join(", ")
                }
            )
        }
        if installed && !found.is_empty() {
            out[k] = f["unit"].clone()
        }
    }
    Ok(out)
}
fn preview(path: &Path) -> Option<String> {
    let f = WalkDir::new(path)
        .into_iter()
        .flatten()
        .filter(|e| {
            e.file_type().is_file()
                && e.path().extension().is_some_and(|s| {
                    matches!(
                        s.to_ascii_lowercase().to_str(),
                        Some("bmp" | "png" | "tga" | "dds" | "jpg" | "jpeg")
                    )
                })
        })
        .max_by_key(|e| {
            let name = e
                .path()
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .to_lowercase();
            (
                !["_n", "_dmg", "_normal", "_decal"]
                    .iter()
                    .any(|s| name.ends_with(s)),
                e.metadata().map_or(0, |m| m.len()),
            )
        })?;
    let p = wt_read::decode_skin(f.path(), 0, &[]).ok()?;
    let i = image::RgbImage::from_raw(p.width, p.height, bytemuck::allocation::cast_vec(p.px))?;
    let thumb = image::DynamicImage::ImageRgb8(i).resize_to_fill(
        256,
        160,
        image::imageops::FilterType::Triangle,
    );
    let mut data = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut data, 86)
        .encode_image(&thumb)
        .ok()?;
    Some(format!("data:image/jpeg;base64,{}", STANDARD.encode(data)))
}
#[derive(Deserialize)]
struct Request {
    op: String,
    path: Option<PathBuf>,
    aircraft: Option<String>,
    name: Option<String>,
}
fn serve() -> Result<Value> {
    let r: Request = serde_json::from_reader(io::stdin().lock())?;
    let c = Config::load()?;
    match r.op.as_str() {
        "list" => Ok(json!({"result":catalog(&c,None,false)?,"image":""})),
        "detect" => {
            let s = open(r.path.as_deref().ok_or("Select a skin folder or ZIP.")?)?;
            Ok(
                json!({"result":catalog(&c,Some(&s),false)?,"image":preview(&s.root).unwrap_or_default()}),
            )
        }
        "convert" => {
            let out = convert::run(&c, r.path, r.aircraft, r.name, None, true, true)?;
            Ok(json!({"result":out,"image":preview(&out).unwrap_or_default()}))
        }
        _ => Err("Unknown operation".into()),
    }
}
pub fn command() -> Result<()> {
    match Cli::parse().command {
        Command::Setup {
            game,
            dcs,
            work,
            mods,
            threads,
            card_gb,
        } => {
            let c = Config {
                game: std::path::absolute(game)?,
                dcs: std::path::absolute(dcs)?,
                work: std::path::absolute(work.unwrap_or_else(|| places().1))?,
                mods: mods
                    .map(std::path::absolute)
                    .transpose()?
                    .unwrap_or_default(),
                threads: threads.unwrap_or(cpus().min(8)),
                card_gb,
            };
            c.validate()?;
            fs::create_dir_all(&c.work)?;
            let path = config();
            let dir = path.parent().ok_or("Invalid config path")?;
            fs::create_dir_all(dir)?;
            let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
            serde_json::to_writer_pretty(&mut tmp, &c)?;
            tmp.persist(&path)?;
            println!("Saved {}", path.display())
        }
        Command::List => {
            catalog(&Config::load()?, None, true)?;
        }
        Command::Detect { skin } => {
            for (n, v) in detect(&open(&skin)?, &Config::load()?)? {
                let keys = if v.is_empty() {
                    "no DCS match".into()
                } else {
                    v.join(", ")
                };
                println!("{n}\t{keys}")
            }
        }
        Command::Serve => {
            let answer = serve().unwrap_or_else(|e| {
                let code = if matches!(e.downcast_ref::<fill::Error>(), Some(fill::Error::Download))
                {
                    "network"
                } else {
                    "conversion"
                };
                json!({"error":code,"details":e.to_string()})
            });
            println!("{answer}")
        }
        Command::Convert {
            skin,
            aircraft,
            name,
            settings,
            no_repair,
            ..
        } => {
            let out = convert::run(
                &Config::load()?,
                skin,
                aircraft,
                name,
                settings,
                !no_repair,
                false,
            )?;
            println!("{}", out.display())
        }
    }
    Ok(())
}
#[test]
fn arguments() {
    for tail in [
        vec!["convert"],
        vec!["convert", "--default"],
        vec!["convert", "skin", "--default", "--aircraft", "x"],
    ] {
        assert!(Cli::try_parse_from(std::iter::once("wt2dcs").chain(tail)).is_err())
    }
    assert!(
        Cli::try_parse_from([
            "wt2dcs",
            "convert",
            "--default",
            "--aircraft",
            "x",
            "--no-repair"
        ])
        .is_ok()
    )
}

#[test]
fn mods_of_every_dcs_profile_are_searched() {
    let root = tempfile::tempdir().unwrap();
    for dir in ["DCS", "DCS.openbeta", "DCS_F14", "Other"] {
        fs::create_dir_all(root.path().join(dir).join("Mods/aircraft")).unwrap();
    }
    fs::create_dir_all(root.path().join("DCS.server")).unwrap();
    let names: Vec<_> = profile_mods(root.path())
        .iter()
        .map(|p| p.strip_prefix(root.path()).unwrap().to_owned())
        .collect();
    assert_eq!(
        names,
        ["DCS/Mods/aircraft", "DCS.openbeta/Mods/aircraft"].map(PathBuf::from)
    );
}
