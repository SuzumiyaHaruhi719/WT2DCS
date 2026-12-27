//! Fit a WT airframe to a DCS skin in metres. No previous fit is consulted.
mod lattice;
mod math;
mod parts;
mod sample;
mod solve;
mod tree;
use glam::{DMat3 as M, DVec3 as V};
use gpu::Card;
use math::*;
use rayon::prelude::*;
use regex::Regex;
use sample::*;
use serde::Serialize;
use std::collections::BTreeMap;
use tree::Tree;
use wt_read::Model;

type Tri = [V; 3];
type Matrix = [[f64; 4]; 4];
type Result<T> = std::result::Result<T, Error>;

#[derive(thiserror::Error, Debug)]
pub enum Error {
    #[error(
        "alignment failed: the skins are {0:.0} mm apart (median); check the aircraft pair and skin materials"
    )]
    Apart(f64),
    #[error(
        "alignment failed: no usable matching skin. Check the aircraft and material selections."
    )]
    Skin,
    #[error("alignment failed: the lattice did not converge. Check the meshes.")]
    Solve,
    #[error(transparent)]
    Gpu(#[from] gpu::Error),
    #[error(transparent)]
    Shape(#[from] shape::Error),
    #[error("Invalid material pattern: {0}")]
    Pattern(#[from] regex::Error),
}
#[derive(Serialize)]
pub struct Fit {
    pub xf: Matrix,
    pub scale: f64,
    pub p50_mm: f64,
    pub p90_mm: f64,
    pub back_p50_mm: f64,
    pub back_p90_mm: f64,
    pub per_group_mm: BTreeMap<String, (usize, f64, f64)>,
    pub warp: Option<shape::Warp>,
    pub part_xf: BTreeMap<String, Matrix>,
    pub made_for: [usize; 2],
}
pub struct Materials<'a> {
    pub wt: &'a [String],
    pub skin: &'a [String],
    pub parts: &'a [String],
}
#[derive(Clone, Copy)]
struct Point {
    p: V,
    n: V,
    face: usize,
}
fn unit(p: V) -> V {
    p / (p.length() + 1e-12)
}
fn wt_tri(w: &Model, i: usize) -> Tri {
    w.f[i].map(|v| V::from(w.v[v as usize]))
}

fn select(w: &Model, names: &[String]) -> Result<Vec<usize>> {
    let loose = Regex::new(r"(?i)prop\d|rotor|blade|_dmg|gear|wheel|hook|nozzle|pylon")?;
    let skip = w.grps.iter().map(|x| loose.is_match(x)).collect::<Vec<_>>();
    let mats = w.mats.iter().map(|x| names.contains(x)).collect::<Vec<_>>();
    let mut ids = (0..w.f.len())
        .filter(|&i| mats[w.fmat[i] as usize])
        .collect::<Vec<_>>();
    // Mi-24 blades can use the hull material at arbitrary angles.
    let fixed = |&i: &usize| !skip[w.fgrp[i] as usize];
    if ids.iter().filter(|i| fixed(i)).count() * 10 > ids.len() {
        ids.retain(fixed)
    }
    let mut area = vec![0.; mats.len()];
    for &i in &ids {
        area[w.fmat[i] as usize] += cross(wt_tri(w, i)).length();
    }
    let cut = 0.25 * area.iter().copied().fold(0., f64::max);
    ids.retain(|&i| area[w.fmat[i] as usize] >= cut);
    Ok(ids)
}

fn outside(
    card: Option<&Card>,
    count: usize,
    geom_at: impl Fn(usize) -> Tri + Sync,
    include: impl Fn(usize) -> bool + Sync,
    ids: &[usize],
    rng: &mut Rng,
) -> Result<(Vec<Point>, f64)> {
    let blockers = (0..count)
        .into_par_iter()
        .filter(|&i| include(i))
        .map(|i| geom_at(i).map(|p| p.as_vec3()))
        .collect::<Vec<_>>();
    let scene = shape::Cast::new(card, &blockers, &[])?;
    drop(blockers);
    let mut visible = vec![];
    let mut flip = vec![];
    for batch in ids.chunks(32768) {
        let tri = batch.iter().map(|&i| geom_at(i)).collect::<Vec<_>>();
        let normals = tri.iter().map(|&t| unit(cross(t))).collect::<Vec<_>>();
        let open = shape::openness(&scene, &tri, &normals, false)?;
        for (&i, o) in batch.iter().zip(open) {
            if o[0].max(o[1]) > 0.45 {
                visible.push(i);
                flip.push(o[1] > o[0]);
            }
        }
    }
    drop(scene);
    let (mut p, area) = sample(&visible, geom_at, 90000, rng)?;
    for q in &mut p {
        if flip[visible.partition_point(|&i| i < q.face)] {
            q.n = -q.n
        }
    }
    Ok((p, area))
}

fn groups(w: &Model, p: &[Point], d: &[Point], x: Xf) -> BTreeMap<String, (usize, f64, f64)> {
    let t = Tree::xyz(d);
    let mut by = vec![vec![]; w.grps.len()];
    for v in p {
        by[w.fgrp[v.face] as usize].push(t.dist(x.at(v.p)).0 * 1000.)
    }
    w.grps
        .iter()
        .zip(by)
        .filter(|(_, a)| !a.is_empty())
        .map(|(name, mut a)| {
            let mm = |p: f64| (p * 10.).round_ties_even() / 10.;
            (
                name.clone(),
                (
                    a.len(),
                    mm(quantile(&mut a, 0.5)),
                    mm(quantile(&mut a, 0.9)),
                ),
            )
        })
        .collect()
}

/// Pass DCS triangles in the same order as the material and visibility arrays.
/// The caller chooses the painted WT materials, DCS skin and DCS part targets.
pub fn fit(
    card: Option<&Card>,
    w: &Model,
    d: &soup::Mesh,
    precise: &[Tri],
    mats: Materials<'_>,
) -> Result<Fit> {
    if w.f.len() != w.fmat.len()
        || w.f.len() != w.fgrp.len()
        || w.fmat.iter().any(|&i| i as usize >= w.mats.len())
        || w.fgrp.iter().any(|&i| i as usize >= w.grps.len())
        || w.f.iter().flatten().any(|&i| i as usize >= w.v.len())
        || w.v.iter().flatten().any(|x| !(*x as f32).is_finite())
        || precise.len() != d.mat.len()
        || (!d.hidden.is_empty() && d.hidden.len() != precise.len())
        || precise.iter().flatten().any(|x| !x.as_vec3().is_finite())
        || d.mat.iter().any(|&i| i as usize >= d.mats.len())
    {
        return Err(Error::Skin);
    }
    let mut rng = Rng::new();
    let visible = |i: usize| d.hidden.is_empty() || !d.hidden[i];
    let select_d = |names: &[String]| {
        let mask = d.mats.iter().map(|m| names.contains(m)).collect::<Vec<_>>();
        (0..precise.len())
            .filter(|&i| visible(i) && mask[d.mat[i] as usize])
            .collect::<Vec<_>>()
    };
    let ds = select_d(mats.skin);
    let ws = select(w, mats.wt)?;
    // Su-27 gunfire is on the right: raw WT (forward,up,right) -> DCS (forward,left,up).
    let seed = Xf {
        r: M::from_cols(V::X, V::Z, -V::Y),
        ..Xf::ID
    };
    let (mut x, per_group_mm) = {
        let (dp, _) = sample(&ds, |i| precise[i], 80000, &mut rng)?;
        let (wp, _) = sample(&ws, |i| wt_tri(w, i).map(|p| seed.at(p)), 80000, &mut rng)?;
        let x = start(&wp, &dp, &mut rng)?;
        (x.after(seed), groups(w, &wp, &dp, x))
    };
    let store = shape::store_pattern()?;
    let loose = Regex::new("(?i)gear|hook|nozzle|door|antenna|pitot")?;
    let skip = w
        .grps
        .iter()
        .map(|s| store.is_match(s) || loose.is_match(s))
        .collect::<Vec<_>>();
    let skin = ws
        .iter()
        .copied()
        .filter(|&i| !skip[w.fgrp[i] as usize])
        .collect::<Vec<_>>();
    let (mut wp, _) = outside(
        card,
        w.f.len(),
        |i| wt_tri(w, i).map(|p| x.at(p)),
        |_| true,
        &skin,
        &mut rng,
    )?;
    let (dp, area) = outside(card, precise.len(), |i| precise[i], visible, &ds, &mut rng)?;
    let (warp, before, after) = lattice::smooth(&mut wp, &dp, area, &mut x)?;
    // The F-86F on a Mi-24P must fail before an unusable fit reaches the painter.
    if after[0] > 60. {
        return Err(Error::Apart(after[0]));
    }
    drop(wp);
    drop(dp);
    let v =
        w.v.par_iter()
            .map(|&v| {
                let p = x.at(V::from(v));
                p + warp.as_ref().map_or(V::ZERO, |w| w.shift(p))
            })
            .collect::<Vec<_>>();
    let (parts, _) = sample(&select_d(mats.parts), |i| precise[i], 80000, &mut rng)?;
    let part_xf = parts::refine(w, &ws, &v, &parts, &mut rng)?;
    Ok(Fit {
        xf: x.matrix(),
        scale: x.s,
        p50_mm: before[0],
        p90_mm: before[1],
        back_p50_mm: after[0],
        back_p90_mm: after[1],
        per_group_mm,
        warp,
        part_xf,
        made_for: [precise.len(), w.f.len()],
    })
}
