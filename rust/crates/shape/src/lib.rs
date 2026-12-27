//! Stored fit, WT surface placement and DCS paint groups, in metres.
use glam::{DVec2, DVec3, Vec3};
use gpu::Card;
use rayon::prelude::*;
use regex::Regex;
use soup::Mesh;
mod fit;
mod outline;
mod ray;
pub use fit::{Fit, Warp, materials};
pub use outline::{Plane, Sheet};
pub use ray::*;
#[derive(thiserror::Error, Debug)]
pub enum Error {
    #[error("Stored fit is invalid or for a different mesh. Generate a new fit.")]
    Fit,
    #[error(transparent)]
    Gpu(#[from] gpu::Error),
    #[error("Cannot read fit: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid fit data: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Invalid selection pattern: {0}")]
    Pattern(#[from] regex::Error),
}
pub type Result<T> = std::result::Result<T, Error>;
#[derive(Default, Clone, Copy)]
struct Face {
    p: [DVec3; 3],
    n: [DVec3; 3],
    uv: [DVec2; 3],
    raw: [Vec3; 3],
    part: u32,
    id: u16,
}
fn unit(v: DVec3) -> DVec3 {
    v / (v.length() + 1e-12)
}
pub struct Side {
    pub plane: Plane,
    pub sign: f64,
    pub width: usize,
    pub od: Vec<f32>,
    pub hd: Vec<f32>,
    pub ow: Vec<f32>,
    pub hw: Vec<f32>,
    pub md: Vec<bool>,
    pub mw: Vec<bool>,
    pub ty: Vec<i16>,
    pub tx: Vec<i16>,
}
pub struct Pose {
    pub p: Vec<[Vec3; 3]>,
    pub n: Vec<Vec3>,
}
pub struct Placed {
    pub mesh: Mesh,
    pub n: Vec<Vec3>,
    pub poses: [Pose; 2],
    pub open: Vec<[f32; 4]>,
    pub store: Vec<bool>,
    pub skin: Vec<u32>,
    pub sheets: Vec<Sheet>,
    pub relief: Vec<Side>,
}
impl Placed {
    pub fn mixed(&self, i: usize) -> bool {
        let o = self.open[i];
        (o[0] >= 0.45 && o[2] < 0.45) || (o[1] >= 0.45 && o[3] < 0.45)
    }
    pub fn skin_only(&self) -> bool {
        !self.skin.is_empty() && self.skin.len() < self.mesh.len()
    }
}
mod contour;
mod plate;
mod relief;
mod sheet;
/// Verification can substitute saved grids to isolate placement from sampling.
pub enum Grids<'a> {
    Build(&'a dcs_read::Targets, &'a [[DVec3; 3]]),
    Saved(Vec<Sheet>, Vec<Side>),
}
pub fn place(
    card: Option<&Card>,
    fit: &Fit,
    mut w: wt_read::Model,
    d: &Mesh,
    key: &str,
    grids: Grids,
) -> Result<Placed> {
    let mats = materials(&w.mtl);
    let mut faces = fit::placed(card, fit, &w, d.len(), &mats, key)?;
    let parts = std::mem::take(&mut w.grps);
    drop(w);
    let re = store_pattern()?;
    let flags = |names: &[String]| names.iter().map(|x| re.is_match(x)).collect::<Vec<_>>();
    let groups = flags(&parts);
    let materials = flags(&mats);
    let runs = if matches!(grids, Grids::Saved(..)) {
        1
    } else {
        plate::RUNS
    };
    let (sheets, relief, dt) = match grids {
        Grids::Saved(s, r) => (s, r, None),
        Grids::Build(targets, p) => {
            let dt = sheet::painted(d, p, targets)?;
            let mut skin: Vec<_> = faces
                .iter()
                .enumerate()
                .filter_map(|(i, f)| {
                    (!groups[f.part as usize] && !materials[f.id as usize]).then_some(i)
                })
                .collect();
            if skin.is_empty() {
                skin.extend(0..faces.len())
            }
            if dt.is_empty() {
                (vec![], vec![], None)
            } else {
                let painted = Cast::new(
                    card,
                    &dt.iter()
                        .map(|t| t.map(|v| v.as_vec3()))
                        .collect::<Vec<_>>(),
                    &[],
                )?;
                let s = plate::build(&painted, d, &dt, &faces, &skin)?;
                (s, vec![], Some((dt, painted)))
            }
        }
    };
    let mut moved = outline::refine(&mut faces, &sheets, runs, parts.len());
    let part = faces.iter().map(|x| x.part).collect::<Vec<_>>();
    fit::nudge(&mut moved, &part, &parts, key, &fit.nudges)?;
    let n: Vec<_> = moved
        .iter()
        .map(|&[a, b, c]| unit((b - a).cross(c - a)))
        .collect();
    let mesh = Mesh {
        p: moved.iter().map(|t| t.map(|x| x.as_vec3())).collect(),
        uv: faces.iter().map(|t| t.uv.map(|x| x.as_vec2())).collect(),
        mat: faces.iter().map(|f| f.id).collect(),
        mats,
        part,
        parts,
        ..Default::default()
    };
    let poses = [false, true].map(|raw| {
        let p: Vec<_> = faces
            .iter()
            .map(|x| if raw { x.raw } else { x.p.map(|p| p.as_vec3()) })
            .collect();
        let n = p.iter().copied().map(normal).collect();
        Pose { p, n }
    });
    drop(faces);
    let store: Vec<_> = (0..mesh.len())
        .map(|i| groups[mesh.part[i] as usize] || materials[mesh.mat[i] as usize])
        .collect();
    let skin: Vec<_> = (0..mesh.len())
        .filter(|&i| !store[i])
        .map(|i| i as u32)
        .collect();
    let scene = Cast::new(card, &mesh.p, &store)?;
    let open = ray::openness_on(card, &scene, &moved, &n, !skin.is_empty())?;
    drop(moved);
    let relief = if let Some((dt, painted)) = dt {
        relief::build(card, &dt, &painted, &scene, !skin.is_empty())?
    } else {
        relief
    };
    Ok(Placed {
        mesh,
        n: n.into_iter().map(|x| x.as_vec3()).collect(),
        poses,
        open,
        store,
        skin,
        sheets,
        relief,
    })
}
mod distance;
pub use distance::nearest;

/// Repeatable probes on the visible painted DCS skin for fit comparisons.
pub fn probes(d: &Mesh, p: &[[DVec3; 3]], targets: &dcs_read::Targets) -> Result<Vec<gpu::Ray>> {
    let dt = sheet::painted(d, p, targets)?;
    Ok(sheet::Rng::seed()
        .sample(&dt, 50000)
        .into_iter()
        .map(|(p, n)| ray(p.as_vec3(), n.as_vec3(), 100.))
        .collect())
}

pub fn store_pattern() -> Result<Regex> {
    Ok(Regex::new(
        r"(?i)pylon|_pod|^pod|launcher|^lau|_lau_|rail|adapter|rack|^prop\d+_|gpu_|litening|sniper|^an_a|_tank|fuel_tank|rocket|missile|bomb|bazooka|gun_?pod|sta(tion)?_?\d|cannon_r\d|210mm|m61_gun|_container|opo212|(^|_)(apu|aku|bdz|mbd3?|dz|etc|jdc\d*a?)(_|\d|$)|(^|_)er_\d",
    )?)
}
