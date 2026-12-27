use crate::{install::store, windows};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    env, fs, io,
    path::{Path, PathBuf},
};

#[derive(Serialize, Deserialize)]
pub struct Settings {
    #[serde(default)]
    pub ready: bool,
    #[serde(default = "language")]
    pub lang: String,
    #[serde(default = "yes")]
    pub auto: bool,
}

fn language() -> String {
    windows::language().into()
}
fn yes() -> bool {
    true
}

#[derive(Serialize)]
pub struct Paths {
    pub game: PathBuf,
    pub dcs: PathBuf,
}

pub struct Config {
    pub paths: Paths,
    pub options: Settings,
    pub work: PathBuf,
    pub saved: PathBuf,
    pub records: PathBuf,
    config: PathBuf,
    prefs: PathBuf,
}

fn read(path: &Path) -> io::Result<Value> {
    match fs::File::open(path) {
        Ok(file) => Ok(serde_json::from_reader(file)?),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(json!({})),
        Err(e) => Err(e),
    }
}

impl Config {
    pub fn load() -> io::Result<Self> {
        let (config, data) = wt2dcs::places();
        let dir = config.parent().ok_or(io::ErrorKind::InvalidInput)?;
        let prefs = dir.join("window.json");
        let records = dir.join("installed");
        fs::create_dir_all(&records)?;
        let settings = read(&prefs)?;
        let migrate = settings.get("converter").is_some();
        let mut options: Settings = serde_json::from_value(settings)?;
        let cfg = read(&config)?;
        let mut location = |kind: &str| {
            let path = PathBuf::from(cfg[kind].as_str().unwrap_or(""));
            if windows::valid(kind, &path) {
                path
            } else {
                options.ready = false;
                windows::find(kind)
            }
        };
        let paths = Paths {
            game: location("game"),
            dcs: location("dcs"),
        };
        let work = cfg["work"]
            .as_str()
            .map(PathBuf::from)
            .filter(|p| fs::create_dir_all(p).is_ok())
            .unwrap_or(data);
        let saved = if fake() {
            dir.join("demo")
        } else if let Some(test) = env::var_os("WT2DCS_SAVED_GAMES") {
            PathBuf::from(test)
        } else {
            windows::saved_games()?
        };
        fs::create_dir_all(&work)?;
        if !prefs.exists() || migrate {
            store(&prefs, &options)?
        }
        Ok(Self {
            paths,
            options,
            work,
            saved,
            records,
            config,
            prefs,
        })
    }

    /// Converted files must stay out of both games and Saved Games.
    pub fn can_save_in(&self, dir: &Path) -> bool {
        let parts = |p: &Path| -> Vec<String> {
            p.components()
                .map(|c| c.as_os_str().to_string_lossy().to_lowercase())
                .collect()
        };
        let own = parts(dir);
        let Paths { game, dcs } = &self.paths;
        dir.is_absolute()
            && !own.iter().any(|part| part == "saved games")
            && ![game, dcs, &self.saved]
                .iter()
                .any(|p| !p.as_os_str().is_empty() && own.starts_with(&parts(p)))
            && wt2dcs::writable(dir)
    }

    pub fn preferences(&self) -> io::Result<()> {
        store(&self.prefs, &self.options)
    }

    pub fn start(&mut self) -> io::Result<()> {
        let Paths { game, dcs } = &self.paths;
        if !windows::valid("game", game)
            || !windows::valid("dcs", dcs)
            || !self.can_save_in(&self.work)
        {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let mut cfg = read(&self.config)?;
        let path = |p: &Path| p.to_string_lossy().replace('\\', "/");
        cfg["work"] = json!(path(&self.work));
        cfg["game"] = json!(path(game));
        cfg["dcs"] = json!(path(dcs));
        if cfg["threads"].is_null() {
            cfg["threads"] =
                json!(std::thread::available_parallelism().map_or(1, |n| n.get().min(8)))
        }
        if cfg["card_gb"].is_null() {
            cfg["card_gb"] = json!(0)
        }
        if cfg["mods"].is_null() {
            cfg["mods"] = json!("")
        }
        store(&self.config, &cfg)?;
        self.options.ready = true;
        self.preferences()
    }
}

/// A folder with other files in it gets a subfolder of its own.
pub fn own_folder(picked: PathBuf) -> PathBuf {
    let empty = fs::read_dir(&picked).is_ok_and(|mut files| files.next().is_none());
    if empty || picked.join("liveries").is_dir() || picked.ends_with("WT2DCS") {
        picked
    } else {
        picked.join("WT2DCS")
    }
}

pub fn fake() -> bool {
    env::var_os("WT2DCS_FAKE").is_some_and(|v| v == "1")
}
