use crate::{
    install::{self, Receipt},
    process::Engine,
    settings::{Config, fake},
    windows,
};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs, io,
    path::PathBuf,
    sync::{Arc, Mutex, mpsc},
    thread,
    time::Duration,
};

pub type Shared = Arc<Mutex<App>>;
pub type Planes = BTreeMap<String, Vec<String>>;

#[derive(Default, Serialize)]
pub struct Row {
    pub id: u64,
    pub name: String,
    pub plane: String,
    pub status: String,
    image: String,
    progress: f64,
    error: String,
    details: String,
    seconds: u64,
    #[serde(skip)]
    pub output: Option<(PathBuf, Option<PathBuf>)>,
}

pub struct App {
    pub config: Config,
    pub engine: Arc<Engine>,
    pub planes: Planes,
    pub rows: BTreeMap<u64, Row>,
    pub notice: String,
    pub writing: Arc<Mutex<()>>,
    tx: mpsc::Sender<Input>,
    next: u64,
}
struct Input {
    id: u64,
    path: Option<PathBuf>,
    stock: Option<(String, Vec<String>)>,
}
struct Job {
    id: u64,
    path: Option<PathBuf>,
    key: String,
    units: Vec<String>,
}

impl App {
    pub fn new(config: Config) -> io::Result<Shared> {
        let engine = Arc::new(Engine::new(config.work.clone())?);
        let (tx, requests) = mpsc::channel();
        let (jobs, rx) = mpsc::channel();
        let mut app = Self {
            config,
            engine,
            planes: Planes::new(),
            rows: BTreeMap::new(),
            notice: String::new(),
            writing: Arc::default(),
            tx,
            next: 0,
        };
        for item in app.config.records.read_dir()?.flatten() {
            let record = item.path();
            if record.extension().is_none_or(|ext| ext != "json") {
                continue;
            }
            if let Ok(file) = fs::File::open(&record)
                && let Ok(receipt) = serde_json::from_reader::<_, Receipt>(file)
                && let Ok(paths) = receipt.installed(&app.config.saved, &record)
                && let Some(path) = paths.first()
            {
                let row = app.add(receipt.name);
                row.plane = receipt.plane;
                row.image = receipt.image;
                row.status = "installed".into();
                row.output = Some((path.clone(), Some(record)));
            }
        }
        let shared = Arc::new(Mutex::new(app));
        let state = Arc::downgrade(&shared);
        thread::spawn(move || {
            for input in requests {
                let Some(state) = state.upgrade() else { break };
                if state.lock().unwrap().engine.stopped() {
                    break;
                }
                let id = input.id;
                if let Err(e) = detect(&state, input, &jobs) {
                    fail(&state, id, "badSkin", e)
                }
            }
        });
        let state = Arc::downgrade(&shared);
        thread::spawn(move || {
            for job in rx {
                let Some(state) = state.upgrade() else { break };
                if state.lock().unwrap().engine.stopped() {
                    break;
                }
                let id = job.id;
                if let Err(e) = run(&state, job) {
                    fail(&state, id, "conversion", e)
                }
            }
        });
        Ok(shared)
    }

    fn add(&mut self, name: String) -> &mut Row {
        self.next += 1;
        self.rows.entry(self.next).or_insert(Row {
            id: self.next,
            name,
            status: "checking".into(),
            ..Row::default()
        })
    }

    pub fn busy(&self) -> bool {
        self.rows
            .values()
            .any(|r| !matches!(r.status.as_str(), "installed" | "saved" | "failed"))
    }

    pub fn enqueue(&mut self, path: Option<PathBuf>, key: Option<String>) {
        if !self.config.options.ready {
            return;
        }
        let stock = key.and_then(|key| self.planes.get(&key).cloned().map(|units| (key, units)));
        let name = if let Some(p) = &path {
            let zip = p.extension().is_some_and(|s| s.eq_ignore_ascii_case("zip")) && !p.is_dir();
            let Some(name) = (if zip { p.file_stem() } else { p.file_name() }) else {
                return;
            };
            name.to_string_lossy().into_owned()
        } else if let Some((_, units)) = &stock {
            units[0].clone()
        } else {
            return;
        };
        let id = self.add(format!("{name} (WT)")).id;
        let _ = self.tx.send(Input { id, path, stock });
    }

    pub fn state(&self) -> Value {
        let cfg = &self.config;
        let mut rows: Vec<_> = self.rows.values().map(|row| json!(row)).collect();
        for row in &mut rows {
            if row["status"] == "download"
                && let Ok(m) = fs::read_dir(cfg.work.join("models")).and_then(|mut entries| {
                    entries
                        .find_map(|e| {
                            let e = e.ok()?;
                            let n = e.file_name();
                            let n = n.to_string_lossy();
                            (n.starts_with("big-lama.") && n.ends_with(".part"))
                                .then(|| e.metadata())
                        })
                        .unwrap_or(Err(io::ErrorKind::NotFound.into()))
                })
            {
                row["progress"] = json!((m.len() as f64 / 205803670.).min(0.99))
            }
        }
        json!({"lang":cfg.options.lang,"auto":cfg.options.auto,"ready":cfg.options.ready,
               "paths":{"game":cfg.paths.game,"dcs":cfg.paths.dcs,"work":cfg.work},"rows":rows,"busy":self.busy(),"notice":self.notice})
    }
}

fn edit(state: &Shared, id: u64, f: impl FnOnce(&mut Row)) {
    if let Some(row) = state.lock().unwrap().rows.get_mut(&id) {
        f(row)
    }
}

fn fail(state: &Shared, id: u64, code: &str, details: impl ToString) {
    edit(state, id, |row| {
        row.error = code.into();
        row.details = details.to_string();
        row.status = "failed".into()
    })
}

pub fn catalog(msg: &Value) -> io::Result<Planes> {
    if let Some(details) = msg["details"].as_str() {
        return Err(io::Error::other(details.to_string()));
    }
    let planes: Planes = serde_json::from_value(msg["result"].clone())?;
    if planes.values().any(|units| units.is_empty()) {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(planes)
}

fn detect(state: &Shared, input: Input, jobs: &mpsc::Sender<Job>) -> io::Result<()> {
    let (matches, image) = if let Some((key, units)) = input.stock {
        (Planes::from([(key, units)]), String::new())
    } else {
        let engine = state.lock().unwrap().engine.clone();
        let msg = engine.run(json!({"op":"detect","path":input.path}), |_, _, _| {})?;
        (catalog(&msg)?, msg["image"].as_str().unwrap_or("").into())
    };
    if matches.is_empty() {
        fail(
            state,
            input.id,
            "noPlane",
            input.path.unwrap_or_default().display(),
        );
        return Ok(());
    }
    let mut app = state.lock().unwrap();
    let name = app.rows[&input.id].name.clone();
    for (i, (key, units)) in matches.into_iter().enumerate() {
        let row = if i == 0 {
            app.rows.get_mut(&input.id).unwrap()
        } else {
            app.add(name.clone())
        };
        row.status = "queued".into();
        row.plane = units[0].clone();
        row.image = image.clone();
        let _ = jobs.send(Job {
            id: row.id,
            key,
            units,
            path: input.path.clone(),
        });
    }
    Ok(())
}

fn run(state: &Shared, job: Job) -> io::Result<()> {
    let id = job.id;
    let (engine, name, work, saved, records, auto, writing) = {
        let mut app = state.lock().unwrap();
        app.rows.get_mut(&id).unwrap().status = "checking".into();
        let cfg = &app.config;
        (
            app.engine.clone(),
            app.rows[&id].name.clone(),
            cfg.work.clone(),
            cfg.saved.clone(),
            cfg.records.clone(),
            cfg.options.auto,
            app.writing.clone(),
        )
    };
    let progress = |step: &str, done: f64, seconds: u64| {
        let mut app = state.lock().unwrap();
        if step == "cpu" {
            app.notice = "cpu".into();
            return;
        }
        if let Some(row) = app.rows.get_mut(&id) {
            row.status = match step {
                "download" | "repair" | "save" | "paint" | "project" | "align" | "models" => step,
                "done" => "save",
                _ => "checking",
            }
            .into();
            row.progress = done;
            row.seconds = seconds;
        }
    };
    let out = if fake() {
        for i in 0..20 {
            if engine.stopped() {
                return Ok(());
            }
            progress(if i == 16 { "repair" } else { "paint" }, i as f64 / 20., 0);
            thread::sleep(Duration::from_millis(250))
        }
        for unit in &job.units {
            let out = work.join("fake").join(unit).join(&name);
            fs::create_dir_all(&out)?;
            fs::write(out.join("description.lua"), "livery = {}")?;
        }
        work.join("fake").join(&job.units[0]).join(&name)
    } else {
        for dir in [&work, &saved] {
            if (dir == &work || auto) && !windows::disk_ok(dir) {
                fail(state, id, "disk", dir.display());
                return Ok(());
            }
        }
        let msg = engine.run(
            json!({"op":"convert","path":job.path,"aircraft":job.key,"name":name}),
            progress,
        )?;
        if let Some(code) = msg["error"].as_str() {
            fail(
                state,
                id,
                if code == "network" {
                    code
                } else {
                    "conversion"
                },
                msg["details"].as_str().unwrap_or(code),
            );
            return Ok(());
        }
        if let Some(image) = msg["image"].as_str().filter(|s| !s.is_empty()) {
            edit(state, id, |row| row.image = image.into())
        }
        PathBuf::from(msg["result"].as_str().ok_or(io::ErrorKind::InvalidData)?)
    };
    let mut folder = out.clone();
    let mut receipt = None;
    if auto {
        let _guard = writing.lock().unwrap();
        if engine.stopped() {
            return Ok(());
        }
        let record = records.join(format!(
            "{}-{id}.json",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut info = {
            let mut app = state.lock().unwrap();
            let row = app.rows.get_mut(&id).unwrap();
            row.status = "save".into();
            Receipt::new(name.clone(), row.plane.clone(), row.image.clone())
        };
        for (i, unit) in job.units.iter().enumerate() {
            let source = if i == 0 {
                out.clone()
            } else {
                out.ancestors()
                    .nth(2)
                    .ok_or(io::ErrorKind::InvalidData)?
                    .join(unit)
                    .join(&name)
            };
            match info.install(&saved, &record, &source, || {
                install::wait(
                    windows::running,
                    || edit(state, id, |row| row.status = "waiting".into()),
                    || engine.stopped(),
                )
            }) {
                Ok(path) if i == 0 => folder = path,
                Ok(_) => (),
                Err(e) => {
                    fail(state, id, "copyError", e);
                    return Ok(());
                }
            }
        }
        receipt = Some(record);
    }
    edit(state, id, |row| {
        row.output = Some((folder, receipt));
        row.status = if auto { "installed" } else { "saved" }.into();
    });
    Ok(())
}
