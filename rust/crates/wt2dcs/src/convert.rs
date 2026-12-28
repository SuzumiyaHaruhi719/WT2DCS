use super::*;
use glam::{DVec2, DVec3};
use gpu::Card;
use progress::{Progress, event};
use rayon::prelude::*;
use regex::Regex;
use shape::{Cast, Fit};
use soup::Mesh;

pub fn valid_name(name: &str) -> bool {
    wt_read::safe(name)
        && !name.contains(['<', '>', '"', '/', '\\', '|', '?', '*'])
        && !name.chars().any(|x| x < ' ')
}
#[derive(Default, Deserialize)]
#[serde(default)]
struct Settings {
    wt: Option<String>,
    args: BTreeMap<usize, f64>,
    fix: Vec<wt_read::Fix>,
    nudge: Vec<Value>,
}
fn settings(path: Option<PathBuf>) -> Result<Value> {
    let Some(path) = path else {
        return Ok(json!({}));
    };
    let raw = fs::read_to_string(path)?;
    let v: Value = serde_json::from_str(raw.trim_start_matches('\u{feff}'))?;
    for (k, value) in v
        .as_object()
        .ok_or("Expected a JSON object of livery settings")?
    {
        match k.as_str() {
            "wt" if value.is_string() => (),
            "args" if value.is_object() => (),
            "flat" | "nudge" | "touch" | "retint" | "tint" | "fix" if value.is_array() => (),
            _ => {
                return Err(format!(
                    "Invalid livery setting {k}. Use arrays for corrections and an object for args."
                )
                .into());
            }
        }
    }
    Ok(v)
}
struct Job<'a> {
    cfg: &'a Config,
    key: &'a str,
    unit: &'a str,
    frame: &'a Value,
    edm: PathBuf,
    model: PathBuf,
    name: String,
    opts: Value,
    args: BTreeMap<usize, f64>,
    fix: Vec<wt_read::Fix>,
    nudge: Vec<Value>,
    folder: Option<PathBuf>,
    repair: bool,
    serve: bool,
}
fn gpu_error(mut e: &(dyn std::error::Error + 'static)) -> bool {
    loop {
        if e.is::<gpu::Error>()
            || matches!(e.downcast_ref::<shape::Error>(), Some(shape::Error::Gpu(_)))
            || matches!(
                e.downcast_ref::<paint::Error>(),
                Some(paint::Error::Gpu(_) | paint::Error::Fill(fill::Error::Device(_)))
            )
            || matches!(
                e.downcast_ref::<project::Error>(),
                Some(project::Error::Gpu(_))
            )
            || matches!(
                e.downcast_ref::<repair::Error>(),
                Some(repair::Error::Rays(_))
            )
            || matches!(
                e.downcast_ref::<fill::Error>(),
                Some(fill::Error::Device(_))
            )
        {
            return true;
        }
        let Some(next) = e.source() else { return false };
        e = next;
    }
}
pub fn run(
    c: &Config,
    path: Option<PathBuf>,
    key: Option<String>,
    name: Option<String>,
    file: Option<PathBuf>,
    repair: bool,
    serve: bool,
) -> Result<PathBuf> {
    event(serve, "checking", 0., 0);
    let opts = settings(file)?;
    let mut settings: Settings = serde_json::from_value(opts.clone())?;
    let path = path.map(std::path::absolute).transpose()?;
    let skin = path.as_deref().map(open).transpose()?;
    let found = skin.as_ref().map(|s| detect(s, c)).transpose()?;
    let choices = found
        .iter()
        .flat_map(|v| v.values().flatten())
        .collect::<BTreeSet<_>>();
    let key = match key {
        Some(k) => k,
        None if choices.len() == 1 => choices.first().ok_or("Specify --aircraft")?.to_string(),
        None => {
            return Err(format!(
                "Specify --aircraft. Matching keys: {}",
                choices.into_iter().cloned().collect::<Vec<_>>().join(", ")
            )
            .into());
        }
    };
    let frame = airframes()
        .frames
        .get(&key)
        .ok_or_else(|| format!("Unknown aircraft {key}. Run wt2dcs list."))?;
    let edm = dcs_read::find(&c.dcs, &c.mods(), &key)?;
    let units = if let Some(f) = found {
        f.into_keys().collect::<BTreeSet<_>>()
    } else {
        wt_read::units(&c.game)?.into_keys().collect()
    };
    let unit = names(frame)
        .find(|n| units.contains(*n) && settings.wt.as_deref().is_none_or(|k| k == *n))
        .ok_or_else(|| format!("Choose a skin for {key} matching one of {}", frame["wt"]))?;
    let name = name.unwrap_or_else(|| {
        format!(
            "{} (WT)",
            path.as_ref()
                .and_then(|p| if p.is_dir() {
                    p.file_name()
                } else {
                    p.file_stem()
                })
                .and_then(|n| n.to_str())
                .unwrap_or(unit)
        )
    });
    if !valid_name(&name) {
        return Err("Use a valid single folder name for the livery.".into());
    }
    let folder = if let Some(s) = &skin {
        let norm = wt_read::norm(unit);
        let folders = s
            .blocks()
            .into_iter()
            .filter(|p| {
                p.file_stem()
                    .is_some_and(|n| wt_read::norm(&n.to_string_lossy()) == norm)
            })
            .filter_map(|p| p.parent().map(Path::to_owned))
            .collect::<BTreeSet<_>>();
        if folders.len() != 1 {
            return Err("Select a single skin folder for this aircraft.".into());
        }
        folders.into_iter().next()
    } else {
        None
    };
    if settings.args.is_empty() && frame["args"].is_object() {
        settings.args = serde_json::from_value(frame["args"].clone())?
    }
    fs::create_dir_all(&c.work)?;
    let model = fill::repair_model(&c.work, || event(serve, "download", 0., 0))?;
    let job = Job {
        cfg: c,
        key: &key,
        unit,
        frame,
        edm,
        model,
        name,
        opts,
        args: settings.args,
        fix: settings.fix,
        nudge: settings.nudge,
        folder,
        repair,
        serve,
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(c.threads)
        .build_global()?;
    if job.limit() >= 1 << 30
        && let Some(card) = selected_card()?
        && card.free_memory().is_none_or(|b| b >= 1 << 30)
    {
        match job.attempt(Some(&card)) {
            Err(e) if gpu_error(e.as_ref()) || card.check().is_err() => {
                eprintln!("Graphics device failed: {e}")
            }
            result => return result,
        }
    }
    event(serve, "cpu", 0., 0);
    job.attempt(None)
}
impl Job<'_> {
    fn limit(&self) -> u64 {
        let gb = self.cfg.card_gb;
        if gb == 0. {
            2_000_000_000
        } else {
            ((gb * 1073741824.) as u64).min(2_000_000_000)
        }
    }
    fn attempt(&self, card: Option<&Card>) -> Result<PathBuf> {
        let mut progress = Progress::new(self.serve, self.cfg, self.key, self.repair, card);
        std::thread::scope(|scope| {
            let (tx, rx) = std::sync::mpsc::channel();
            if let Some(c) = card {
                let peak = progress.video.clone();
                let limit = self.limit();
                scope.spawn(move || Progress::monitor(&peak, c, limit, rx));
            }
            let result = self.convert(card, &mut progress);
            drop(tx);
            result
        })
    }
    fn convert(&self, card: Option<&Card>, progress: &mut Progress) -> Result<PathBuf> {
        let cfg = self.cfg;
        progress.next("models");
        let (a, precise) = dcs_read::aircraft_posed(&self.edm, &self.args)?;
        let mut tg = dcs_read::targets(
            &cfg.dcs,
            &cfg.mods(),
            self.key,
            &dcs_read::Stock::scan(&cfg.dcs),
            &a,
        )?;
        let d = a.mesh;
        tg.textures = dcs_read::split(tg.textures, &d);
        if !tg.textures.iter().any(|t| t.skin) {
            return Err("No skin texture found for this DCS aircraft.".into());
        }
        let w = wt_read::model(&cfg.game, self.unit)?;
        let sources = self.sources(&w)?;
        progress.next("align");
        let pair = format!("{}__{}", self.unit, self.key);
        let mut fit = alignment::load(&cfg.work, &pair, [d.len(), w.f.len()], || {
            let wm = shape::materials(&w.mtl)
                .into_iter()
                .zip(&sources.paths)
                .filter_map(|(m, p)| p.is_some().then_some(m))
                .collect();
            fit_skin(card, &w, &d, &precise, &tg, self.key, wm)
        })?;
        fit.nudges.clone_from(&self.nudge);
        let (below, buried) = self.below(&fit, card, &w)?;
        let atlas = paint::Atlas {
            mesh: &below,
            corners: &w.f,
            buried: &buried,
        };
        let finish = sources.finish(cfg, &w.mtl)?;
        let mut skins = sources.read(&atlas, &self.fix)?;
        let dcs = Cast::new(card, &d.p, &d.hidden)?;
        let surf = shape::surfaces(&d, &precise, &dcs)?;
        let wt = shape::place(card, &fit, w, &d, &pair, shape::Grids::Build(&tg, &precise))?;
        drop((precise, fit));
        let scene = painter::scene(&d, &wt, &surf, a.ctl, below, buried, self.frame)?;
        let plan = painter::plan(self.frame, &self.opts, &tg, &a.mats, &wt.mesh, &skins)?;
        for (name, _, skin) in &tg.no_texture {
            if *skin {
                eprintln!("No readable DCS texture for {name}. Keeping the existing fill.");
            }
        }
        let proj = project::Projector::new(card, &d, &surf, &wt, dcs)?;
        if let Some(dir) = env::var_os("WT2DCS_FINISH") {
            let dir = PathBuf::from(dir);
            self.only_finish(&tg, &proj, finish, &dir)?;
            return Ok(dir);
        }
        let (mut sheets, layers) = painter::Paint {
            card,
            targets: &tg,
            proj,
            model: &self.model,
        }
        .run(&scene, plan, &mut skins, finish, progress)?;
        drop(scene);
        drop((
            surf, wt.open, wt.poses, wt.sheets, wt.relief, wt.skin, wt.store, wt.n,
        ));
        if self.repair {
            progress.next("repair");
            let count = sheets
                .iter()
                .take_while(|s| {
                    s.alpha.is_some() || tg.textures.iter().any(|t| t.skin && t.out == s.name)
                })
                .count();
            output::improve(
                card,
                &d,
                &wt.mesh,
                &skins,
                &tg,
                &mut sheets[..count],
                progress,
            )?;
        }
        drop((skins, d, wt.mesh));
        if let Some(c) = card {
            c.wait()?
        }
        progress.next("save");
        let units: Vec<String> = serde_json::from_value(self.frame["unit"].clone())?;
        let dir = output::stage(
            &cfg.work,
            &self.name,
            &units,
            &tg,
            &a.mats,
            (sheets, layers),
            progress,
        )?;
        progress.next("done");
        Ok(dir)
    }
    /// Development aid: the RoughMet pictures and lines for a livery that was
    /// painted before.
    fn only_finish(
        &self,
        tg: &dcs_read::Targets,
        proj: &project::Projector,
        mut finish: finish::Finish,
        dir: &Path,
    ) -> Result<()> {
        fs::create_dir_all(dir)?;
        for t in tg.textures.iter().filter(|t| t.skin) {
            let size = [t.w, t.h];
            let tex = project::Texture::new(proj.d, proj.surf, &t.materials, size, false, true)?;
            for g in 0..4 {
                if tex.ids.iter().any(|&i| proj.surf.group[i] == g) {
                    let map = proj.bake(&tex, Some(g))?;
                    finish.add(&t.out, size, &map.rows, &proj.wt.mesh)
                }
            }
        }
        let own = output::finish(tg, &finish.into_layers(), dir)?;
        let all: Vec<_> = tg
            .textures
            .iter()
            .map(|t| (t.out.as_str(), t.materials.as_slice()))
            .collect();
        let lines = output::rough_lines(tg, &all, &own);
        fs::write(dir.join("rough.lua"), lines.join("\r\n"))?;
        let info: BTreeMap<_, _> = tg
            .textures
            .iter()
            .map(|t| {
                (
                    &t.out,
                    json!([t.skin, t.area, t.rough, t.rough_name, t.w, t.h]),
                )
            })
            .collect();
        fs::write(dir.join("rough.json"), serde_json::to_vec(&info)?)?;
        Ok(())
    }
    fn below(
        &self,
        fit: &Fit,
        card: Option<&Card>,
        w: &wt_read::Model,
    ) -> Result<(Mesh, Vec<bool>)> {
        let buried = {
            let p =
                w.f.iter()
                    .map(|f| f.map(|i| DVec3::from(w.v[i as usize])))
                    .collect::<Vec<_>>();
            let n = p
                .iter()
                .map(|[a, b, c]| (*b - *a).cross(*c - *a).normalize_or_zero())
                .collect::<Vec<_>>();
            let raw = p.iter().map(|f| f.map(|v| v.as_vec3())).collect::<Vec<_>>();
            let s = Cast::new(card, &raw, &[])?;
            drop(raw);
            shape::openness(&s, &p, &n, false)?
                .into_iter()
                .map(|q| q[0].max(q[1]) < 0.45)
                .collect()
        };
        let mats = shape::materials(&w.mtl);
        let ids = w
            .mats
            .iter()
            .map(|m| {
                mats.iter()
                    .position(|n| n == m)
                    .map_or(u16::MAX, |i| i as u16)
            })
            .collect::<Vec<_>>();
        let v =
            w.v.par_iter()
                .map(|&p| fit.place(p).as_vec3())
                .collect::<Vec<_>>();
        let moved = w.grps.iter().map(|g| fit.moved(g)).collect::<Vec<_>>();
        Ok((
            Mesh {
                p: w.f.iter().map(|f| f.map(|i| v[i as usize])).collect(),
                uv: w
                    .f
                    .iter()
                    .map(|f| f.map(|i| DVec2::from(w.vt[i as usize]).as_vec2()))
                    .collect(),
                part: w.fgrp.clone(),
                parts: w.grps.clone(),
                mat: w.fmat.iter().map(|&k| ids[k as usize]).collect(),
                mats,
                hidden: w.fgrp.iter().map(|&p| moved[p as usize]).collect(),
                ..Default::default()
            },
            buried,
        ))
    }
    fn sources(&self, w: &wt_read::Model) -> Result<Sources> {
        let mut rules = vec![];
        let stock = if let Some(dir) = &self.folder {
            for (pat, path) in wt_read::rules(dir)? {
                let re = regex::escape(&pat).replace(r"\*", ".*").replace(r"\?", ".");
                rules.push((Regex::new(&format!("^{re}$"))?, path))
            }
            None
        } else {
            Some(wt_read::Textures::open(
                &self.cfg.game,
                Some(&self.cfg.work),
            )?)
        };
        let mut name = "";
        let mut files = BTreeMap::new();
        for line in w.mtl.lines() {
            if let Some(n) = line.strip_prefix("newmtl ") {
                name = n.trim()
            } else if let Some(t) = line.trim_start().strip_prefix("map_Kd textures/") {
                files.entry(name).or_insert(t.trim_end_matches(".dds"));
            }
        }
        let normal = Regex::new(r"_n\.\w+$")?;
        let mut area = BTreeMap::new();
        for (f, &m) in w.f.iter().zip(&w.fmat) {
            let [a, b, c] = f.map(|i| DVec3::from(w.v[i as usize]));
            *area.entry(&w.mats[m as usize]).or_insert(0.) += (b - a).cross(c - a).length();
        }
        let mut total = 0.;
        let mut painted = 0.;
        let mut paths = vec![];
        for mat in shape::materials(&w.mtl) {
            let t = files
                .get(mat.as_str())
                .ok_or("Missing diffuse material")?
                .to_string();
            let path = if let Some(st) = &stock {
                st.find(&t).map(|_| PathBuf::from(t))
            } else {
                rules
                    .iter()
                    .find(|(p, _)| p.is_match(&t.to_lowercase()))
                    .map(|(_, path)| path.clone())
                    .filter(|p| {
                        !normal.is_match(&p.to_string_lossy())
                            && p.metadata().is_ok_and(|m| m.len() > 0)
                    })
            };
            let a = area.get(&mat).copied().unwrap_or_default();
            total += a;
            if path.is_some() {
                painted += a
            }
            paths.push(path)
        }
        if painted == 0. {
            return Err(format!(
                "No diffuse textures match {}. Check the skin rules or installed packs.",
                self.unit
            )
            .into());
        }
        if painted < 0.25 * total {
            return Err(format!(
                "The skin repaints only {:.0}% of {}. Check the aircraft variant.",
                painted * 100. / total,
                self.unit
            )
            .into());
        }
        Ok(Sources {
            paths,
            stock,
            rules,
        })
    }
}
struct Sources {
    paths: Vec<Option<PathBuf>>,
    stock: Option<wt_read::Textures>,
    rules: Vec<(Regex, PathBuf)>,
}
impl Sources {
    /// Most skins name `_n` textures without bringing them. War Thunder then
    /// shows its own, and so does this.
    fn finish(&self, cfg: &Config, mtl: &str) -> Result<finish::Finish> {
        let open;
        let game = match &self.stock {
            Some(t) => t,
            None => {
                open = wt_read::Textures::open(&cfg.game, Some(&cfg.work))?;
                &open
            }
        };
        let painted: Vec<_> = self.paths.iter().map(Option::is_some).collect();
        Ok(finish::Finish::new(mtl, &painted, |name| {
            let low = name.to_lowercase();
            self.rules
                .iter()
                .find(|(p, f)| p.is_match(&low) && f.is_file())
                .and_then(|(_, f)| wt_read::read_image(f).ok())
                .or_else(|| game.read(name).ok())
        }))
    }
    fn read(self, atlas: &paint::Atlas, fix: &[wt_read::Fix]) -> Result<paint::Skins> {
        self.paths
            .into_iter()
            .enumerate()
            .map(|(id, p)| {
                let Some(p) = p else { return Ok(None) };
                let image = match &self.stock {
                    Some(t) => wt_read::correct(
                        t.read(p.to_str().ok_or("Invalid texture name")?)?,
                        id,
                        fix,
                    ),
                    None => wt_read::decode_skin(&p, id, fix)?,
                };
                Ok(Some(atlas.skin(id, image)?))
            })
            .collect()
    }
}
#[test]
fn filenames() {
    for n in [
        "..", "a/b", r"a\b", "CON.txt", "s:", "a.", "a\n", "NUL", "LPT2",
    ] {
        assert!(!valid_name(n))
    }
    assert!(valid_name("Tiger (WT)"))
}
#[test]
fn user_settings() {
    let opts = json!({"wt":"test", "args":{"9":0.25},"nudge":[["Wing",[0,1,-1,1],[0,2,0]]],"fix":[[0,[0,0,1,1],null,[255,127,0]]],"touch":[["a",[0,0,1,1],[0,0,0]]],"tint":[["a","wing",[0,0,0]]],"flat":[["a","wing","wt"]],"retint":[[[0,0,0],[0,0,0],1]]});
    let cfg: Settings = serde_json::from_value(opts.clone()).expect("source");
    assert_eq!(cfg.args[&9], 0.25);
    assert_eq!(cfg.fix.len(), 1);
    let plan: paint::Plan = serde_json::from_value(opts).expect("paint");
    assert_eq!(
        plan.touch.len()
            + plan.flat.expect("flat").len()
            + plan.tint.expect("tint").len()
            + plan.retint.len(),
        4
    );
}
#[test]
fn device_errors() {
    let failure = paint::Error::Fill(fill::Error::Device("lost".into()));
    assert!(gpu_error(&failure));
    assert!(gpu_error(&shape::Error::Gpu(gpu::Error::Limit)));
    assert!(!gpu_error(&shape::Error::Fit));
}
