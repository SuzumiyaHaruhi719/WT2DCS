use super::*;
use gpu::Card;
use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

pub struct Progress {
    serve: bool,
    start: Instant,
    step: String,
    path: PathBuf,
    history: BTreeMap<String, f64>,
    observed: BTreeMap<String, f64>,
    steps: Vec<String>,
    pub video: std::sync::Arc<AtomicU64>,
}
impl Progress {
    pub fn new(serve: bool, c: &Config, key: &str, repair: bool, card: Option<&Card>) -> Self {
        let path = c.work.join(format!(
            "time-{key}-{}-{}-{}.json",
            c.threads,
            card.is_some(),
            repair
        ));
        let history = fs::File::open(&path)
            .ok()
            .and_then(|f| serde_json::from_reader(f).ok())
            .unwrap_or_default();
        let mut steps = vec![
            "models".into(),
            "align".into(),
            "project".into(),
            "paint".into(),
        ];
        if repair {
            steps.push("repair".into())
        }
        steps.push("save".into());
        Self {
            serve,
            start: Instant::now(),
            step: String::new(),
            path,
            history,
            steps,
            observed: BTreeMap::new(),
            video: Default::default(),
        }
    }
    pub fn monitor(video: &AtomicU64, c: &Card, limit: u64, stop: std::sync::mpsc::Receiver<()>) {
        while let Err(std::sync::mpsc::RecvTimeoutError::Timeout) =
            stop.recv_timeout(Duration::from_millis(100))
        {
            if let Some((budget, usage)) = c.memory() {
                c.check_budget(usage, limit.min(budget));
                video.fetch_max(usage, Ordering::Relaxed);
            }
        }
    }
    pub fn next(&mut self, step: &str) {
        if !self.step.is_empty() {
            let secs = self.start.elapsed().as_secs_f64();
            eprintln!(
                "{} {:.3}s peak_commit={} gpu={}",
                self.step,
                secs,
                gpu::peak_commit(),
                self.video.swap(0, Ordering::Relaxed)
            );
            self.observed.insert(self.step.clone(), secs);
        }
        self.step = step.into();
        self.start = Instant::now();
        if step == "done"
            && let Ok(mut temp) =
                tempfile::NamedTempFile::new_in(self.path.parent().unwrap_or(Path::new(".")))
            && serde_json::to_writer(&mut temp, &self.observed).is_ok()
        {
            let _ = temp.persist(&self.path);
        }
        self.update(0, 1);
    }
    pub fn update(&self, i: usize, n: usize) {
        self.fraction(i as f64 / n.max(1) as f64);
    }
    pub fn fraction(&self, part: f64) {
        let index = self.observed.len();
        let measured = self.steps.iter().all(|s| {
            self.history
                .get(s)
                .is_some_and(|&v| v > 0. && v.is_finite())
        });
        let (done, seconds) = if measured {
            let total = self.steps.iter().map(|s| self.history[s]).sum::<f64>();
            let left = self.steps[index..]
                .iter()
                .map(|s| {
                    if s == &self.step {
                        (1. - part) * self.history[s]
                    } else {
                        self.history[s]
                    }
                })
                .sum::<f64>();
            (1. - left / total, left.round() as u64)
        } else {
            ((index as f64 + part) / self.steps.len() as f64, 0)
        };
        event(self.serve, &self.step, done, seconds)
    }
}
pub fn event(serve: bool, step: &str, done: f64, seconds: u64) {
    if serve {
        println!("{}", json!({"step":step,"done":done,"seconds":seconds}))
    } else if step == "cpu" {
        eprintln!("No usable DirectX 12 or Vulkan card. Conversion will be slower on the CPU.")
    } else {
        println!("{:3.0}% {step}", 100. * done)
    }
    let _ = io::stdout().flush();
}
