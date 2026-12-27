//! One covered row per DCS texel, in image order.
use glam::{Vec2, Vec3};
use gpu::{Card, Hit, Query, Ray};
use rayon::prelude::*;
use shape::{Cast, Placed, Surfaces, ray};
use soup::Mesh;
use std::sync::atomic::{AtomicU64, Ordering};
mod chain;
mod expand;
mod generated;
mod raster;
mod refine;
pub use expand::*;
pub use raster::{Sample, Texture};
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Gpu(#[from] gpu::Error),
    #[error("Choose a nonzero texture size of at most 8192 per side.")]
    Size,
    #[error(transparent)]
    Pattern(#[from] regex::Error),
}
pub type Result<T> = std::result::Result<T, Error>;
pub struct Projector<'a> {
    primary_rays: AtomicU64,
    primary_ns: AtomicU64,
    pub d: &'a Mesh,
    pub surf: &'a Surfaces,
    pub wt: &'a Placed,
    dcs: Cast<'a>,
    scene: Cast<'a>,
    poses: [Cast<'a>; 2],
    moving: Vec<bool>,
    geometry: Option<chain::Geometry>,
    pose_faces: Option<[gpu::wgpu::Buffer; 2]>,
    card: Option<&'a Card>,
}
pub struct Map {
    pub size: [u32; 2],
    pub rows: Vec<Row>,
}
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub px: u32,
    pub tri: u32,
    pub b: [u16; 2],
    pub wt: u32,
    pub w: [u16; 2],
    pub sure: bool,
    pub open: half::f16,
}
fn fixed(w: [f32; 2]) -> [u16; 2] {
    w.map(|x| (x.clamp(0., 1.) * 65535.).round_ties_even() as u16)
}
fn uv(h: Hit) -> [f32; 2] {
    [h.w[1], 1. - h.w[0] - h.w[1]]
}
fn pos([a, b, c]: [Vec3; 3], [u, v]: [f32; 2]) -> Vec3 {
    u * a + v * b + (1. - (u + v)) * c
}
fn mix([a, b, c]: [Vec3; 3], [u, v]: [f32; 2]) -> Vec3 {
    (1. - u - v) * a + u * b + v * c
}
fn sign(x: f32) -> f32 {
    if x == 0. { 0. } else { x.signum() }
}
#[derive(Clone, Copy)]
struct Point {
    p: Vec3,
    n: Vec3,
}
fn redirect(z: &shape::Side, p: Vec3, hit: Option<Vec3>) -> (bool, Option<Ray>) {
    let at = |v: Vec3| {
        let q = z.plane.local(v.as_dvec3());
        let g = (q.truncate() - z.plane.o) / 0.005;
        (g.min_element() >= 0. && g.x < z.width as f64 && g.y < (z.md.len() / z.width) as f64)
            .then(|| (g.y as usize * z.width + g.x as usize, q.z * z.sign))
    };
    let Some((i, h)) = at(p) else {
        return (false, None);
    };
    if !(z.md[i] || z.mw[i]) || h >= z.hd[i] as f64 + 0.004 || h <= z.od[i] as f64 - 0.02 {
        return (false, None);
    }
    let on = z.md[i] && h - z.od[i] as f64 > 0.004;
    let hon = hit
        .and_then(at)
        .is_some_and(|(k, a)| z.mw[k] && a - z.ow[k] as f64 > 0.004);
    if on != hon && z.ty[i] >= 0 && (on || !z.md[i]) {
        let x = z.tx[i] as usize;
        let y = z.ty[i] as usize;
        let xy = z.plane.o + (glam::DVec2::new(x as f64, y as f64) + 0.5) * 0.005;
        let o = z
            .plane
            .world(xy.extend(z.sign * (z.hw[y * z.width + x] as f64 + 0.02)));
        return (
            false,
            Some(ray(
                o.as_vec3(),
                (-z.sign * z.plane.axes.z_axis).as_vec3(),
                0.06,
            )),
        );
    }
    (on && hon, None)
}
const CHUNK: usize = 400_000;
impl<'a> Projector<'a> {
    pub fn new(
        card: Option<&'a Card>,
        d: &'a Mesh,
        surf: &'a Surfaces,
        wt: &'a Placed,
        dcs: Cast<'a>,
    ) -> Result<Self> {
        let re = regex::Regex::new(
            "(?i)flap|aileron|flaperon|elev|rudder|slat|lef|tef|canard|pgo|stab|airbrake",
        )?;
        let mov: Vec<_> = wt.mesh.parts.iter().map(|x| re.is_match(x)).collect();
        let moving: Vec<_> = wt.mesh.part.iter().map(|&i| mov[i as usize]).collect();
        let cast = |p: &[[Vec3; 3]]| Cast::new(card, p, &wt.store);
        let scene = cast(&wt.mesh.p)?;
        let poses = [cast(&wt.poses[0].p)?, cast(&wt.poses[1].p)?];
        let geometry = card
            .map(|c| chain::Geometry::new(c, d, surf, wt, &moving))
            .transpose()?
            .flatten();
        Ok(Self {
            primary_rays: AtomicU64::new(0),
            primary_ns: AtomicU64::new(0),
            card,
            d,
            surf,
            wt,
            dcs,
            pose_faces: card
                .filter(|_| geometry.is_some())
                .map(|c| generated::poses(c, &poses, &wt.poses))
                .transpose()?,
            geometry,
            moving,
            scene,
            poses,
        })
    }
    /// Nominal WT and DCS primary throughput (two rays per sample). The device
    /// chain can skip thickness and includes the thin-edge decision in this time.
    pub fn primary_rates(&self) -> (u64, f64) {
        let rays = self.primary_rays.load(Ordering::Relaxed);
        let ns = self.primary_ns.load(Ordering::Relaxed);
        (rays, rays as f64 * 1000. / ns.max(1) as f64)
    }
    fn points(&self, s: &[Sample]) -> Vec<Point> {
        s.par_iter()
            .map(|r| {
                let i = r.face as usize;
                Point {
                    p: pos(self.d.p[i], r.b),
                    n: self.surf.n[i],
                }
            })
            .collect()
    }
    fn look(&self, h: Hit, p: Point) -> f32 {
        self.wt.n[h.face as usize].dot(p.n)
    }
    fn primary(&self, s: &[Sample], p: &[Point]) -> Result<Vec<Hit>> {
        let (mut hits, thickness) = if let (Some(c), Cast::Gpu(w), Cast::Gpu(d)) =
            (self.card, &self.scene, &self.dcs)
        {
            let t = std::time::Instant::now();
            let out = generated::primary(c, w, d, s, p, self.wt)?;
            self.primary_ns
                .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            self.primary_rays
                .fetch_add(2 * s.len() as u64, Ordering::Relaxed);
            out
        } else {
            let rays: Vec<_> = p
                .iter()
                .map(|x| ray(x.p + x.n * 0.12, -x.n, 0.36))
                .collect();
            let mut hits = self.scene.cast(&rays, Query::First, false)?;
            let mut ids = Vec::new();
            let mut retry = Vec::new();
            if self.wt.skin_only() {
                for (i, h) in hits.iter().enumerate() {
                    if h.found() && self.wt.store[h.face as usize] {
                        ids.push(i);
                        retry.push(rays[i]);
                    }
                }
                for (&i, v) in ids.iter().zip(self.scene.cast(&retry, Query::First, true)?) {
                    if v.found() && (v.t - 0.12).abs() < 0.06 && self.look(v, p[i]).abs() > 0.6 {
                        hits[i] = v
                    }
                }
            }
            drop(rays);
            ids.clear();
            retry.clear();
            let outward = self.outward(&hits, p);
            // Thickness is nonnegative. The thin test cannot remove a
            // hit less than 1.5 mm below DCS, or a protected cowling.
            for (i, (&h, x)) in hits.iter().zip(p).enumerate() {
                if h.found()
                    && h.t - 0.12 > 0.5 * 0.003
                    && !(outward && self.look(h, *x) > 0.8 && h.t - 0.12 < 0.03)
                {
                    ids.push(i);
                    retry.push(ray(x.p - x.n * 0.003, -x.n, 0.36))
                }
            }
            let mut depth = vec![Hit::MISS; p.len()];
            for (i, v) in ids
                .into_iter()
                .zip(self.dcs.cast(&retry, Query::First, true)?)
            {
                depth[i] = v
            }
            (hits, depth)
        };
        // Thin trailing edges can take the opposite paint. Preserve the second
        // cowling sheet on outward-facing models, and WT parts thinner than DCS.
        let outward = self.outward(&hits, p);
        let mut ids = vec![];
        let mut rays = vec![];
        for (i, ((&h, x), d)) in hits.iter().zip(p).zip(thickness).enumerate() {
            if h.found()
                && d.found()
                && h.t - 0.12 > 0.5 * (d.t + 0.003)
                && !(outward && self.look(h, *x) > 0.8 && h.t - 0.12 < 0.03)
            {
                ids.push(i);
                rays.push(ray(x.p + x.n * (0.12 - h.t - 0.002), -x.n, 0.3));
            }
        }
        for (i, h) in ids
            .into_iter()
            .zip(self.scene.cast(&rays, Query::Any, false)?)
        {
            if !h.found() {
                hits[i] = Hit::MISS
            }
        }
        Ok(hits)
    }
    fn outward(&self, h: &[Hit], p: &[Point]) -> bool {
        let mut hits = 0;
        let mut turned = 0;
        for (&v, x) in h.iter().zip(p) {
            if v.found() {
                hits += 1;
                turned += usize::from(self.look(v, *x) < -0.3)
            }
        }
        turned * 5 < hits.max(1)
    }
    fn backs(&self, h: &mut [Hit], p: &[Point]) -> Result<()> {
        // Up to six overlapping F-14 glove seal backs before a painted face.
        let mut active: Vec<_> = (0..h.len())
            .filter(|&i| h[i].found() && self.look(h[i], p[i]) < -0.3)
            .map(|i| (i, h[i].t))
            .collect();
        for _ in 0..6 {
            if active.is_empty() {
                break;
            }
            let rays: Vec<_> = active
                .iter_mut()
                .map(|(i, t)| {
                    *t += 0.0003;
                    let x = p[*i];
                    ray(x.p + x.n * (0.12 - *t), -x.n, 0.025)
                })
                .collect();
            let mut next = self.scene.cast(&rays, Query::First, false)?.into_iter();
            active.retain_mut(|&mut (i, ref mut t)| {
                let Some(mut v) = next.next() else {
                    return false;
                };
                *t += v.t;
                if !v.found() || *t >= h[i].t + 0.025 {
                    return false;
                }
                if self.look(v, p[i]) > 0.8 {
                    v.t = *t;
                    h[i] = v;
                    false
                } else {
                    true
                }
            });
        }
        Ok(())
    }
    fn above(&self, h: &mut [Hit], p: &[Point], pose: usize, straight: bool) -> Result<()> {
        let q = &self.wt.poses[pose];
        let s = &self.poses[pose];
        let mut ids: Vec<_> = (0..h.len())
            .filter(|&i| h[i].found() && (!straight || self.moving[h[i].face as usize]))
            .collect();
        for _ in 0..3 {
            if ids.is_empty() {
                break;
            }
            let mut active = vec![];
            for &i in &ids {
                let f = h[i].face as usize;
                let n = q.n[f];
                let dot = n.dot(p[i].n);
                let mut up = n * sign(if dot.abs() > 0.3 {
                    dot
                } else {
                    self.look(h[i], p[i])
                });
                if straight {
                    let a = if up.z.abs() >= up.y.abs() { 2 } else { 1 };
                    if up[a].abs() <= 0.1 {
                        continue;
                    }
                    up = Vec3::AXES[a] * up[a].signum()
                }
                active.push((i, mix(q.p[f], uv(h[i])), up, 0.));
            }
            ids.clear();
            for _ in 0..4 {
                if active.is_empty() {
                    break;
                }
                let rays: Vec<_> = active
                    .iter_mut()
                    .map(|(_, o, up, t)| {
                        *t += 0.0004;
                        ray(*o + *up * *t, *up, 0.04)
                    })
                    .collect();
                let mut next = s
                    .cast(&rays, Query::First, self.wt.skin_only())?
                    .into_iter();
                active.retain_mut(|(i, _, up, t)| {
                    let Some(mut v) = next.next() else {
                        return false;
                    };
                    *t += v.t;
                    if !v.found() || *t >= 0.04 {
                        return false;
                    }
                    let dot = q.n[v.face as usize].dot(*up);
                    if dot > if straight { 0.5 } else { 0.8 } {
                        v.t = h[*i].t;
                        h[*i] = v;
                        ids.push(*i)
                    }
                    dot < -0.3
                });
            }
        }
        Ok(())
    }
    fn finish(&self, s: &[Sample], h: &mut [Hit], outward: bool) -> Result<Vec<Row>> {
        let points = self.points(s);
        if outward {
            self.backs(h, &points)?
        }
        // In each untouched pose look through undersides, also straight up on hinges.
        for pose in 0..2 {
            for straight in [false, true] {
                self.above(h, &points, pose, straight)?
            }
        }
        let mut sure = vec![false; s.len()];
        if !self.wt.relief.is_empty() {
            let checks: Vec<_> = points
                .par_iter()
                .zip(h.par_iter())
                .map(|(p, v)| {
                    let hit = v.found().then(|| p.p + p.n * (0.12 - v.t));
                    let mut right = false;
                    for z in &self.wt.relief {
                        let (ok, r) = redirect(z, p.p, hit);
                        if r.is_some() {
                            return (false, r);
                        }
                        right |= ok
                    }
                    (right, None)
                })
                .collect();
            let mut ids = vec![];
            let mut rays = vec![];
            for (i, (ok, r)) in checks.into_iter().enumerate() {
                sure[i] = ok;
                if let Some(v) = r {
                    rays.push(v);
                    ids.push(i)
                }
            }
            for (i, x) in
                ids.into_iter()
                    .zip(self.scene.cast(&rays, Query::First, self.wt.skin_only())?)
            {
                if x.found() {
                    h[i] = x;
                    sure[i] = true
                }
            }
        }
        let mut rows = Vec::with_capacity(s.len());
        let mut ids = vec![];
        let mut mixed = vec![];
        for (i, (x, &v)) in s.iter().zip(h.iter()).enumerate() {
            let w = if v.found() { uv(v) } else { [0.; 2] };
            if v.found() && self.wt.mixed(v.face as usize) {
                let f = v.face as usize;
                let n = self.wt.n[f];
                let p = mix(self.wt.mesh.p[f], w);
                ids.push(i);
                mixed.push((
                    p.as_dvec3(),
                    (if n.dot(points[i].n) >= 0. { n } else { -n }).as_dvec3(),
                ))
            }
            rows.push(Row {
                px: x.px,
                tri: x.face,
                b: fixed(x.b),
                wt: v.face,
                w: fixed(w),
                sure: sure[i],
                open: half::f16::NEG_ONE,
            })
        }
        for (i, v) in ids.into_iter().zip(shape::open_at(
            &self.scene,
            &mixed,
            0.25,
            self.wt.skin_only(),
        )?) {
            rows[i].open = half::f16::from_f32(v)
        }
        Ok(rows)
    }
    pub fn bake(&self, t: &Texture, group: Option<u8>) -> Result<Map> {
        let samples = t.samples(self.d, self.surf, group);
        if let (Some(c), Some(geo), Some(faces)) = (self.card, &self.geometry, &self.pose_faces)
            && (samples.len() + samples.len().min(CHUNK)) * 16
                <= (c.limits.max_storage_buffer_binding_size as usize).min(128 << 20)
            && matches!(self.dcs, Cast::Gpu(_))
        {
            return Ok(Map {
                size: t.size,
                rows: self.chain(c, geo, &samples, faces)?,
            });
        }
        let mut hits = Vec::with_capacity(samples.len().div_ceil(CHUNK));
        let mut count = 0;
        let mut turned = 0;
        for s in samples.chunks(CHUNK) {
            let p = self.points(s);
            let h = self.primary(s, &p)?;
            for (&v, x) in h.iter().zip(p) {
                if v.found() {
                    count += 1;
                    turned += usize::from(self.look(v, x) < -0.3)
                }
            }
            hits.push(h)
        }
        let mut rows = Vec::with_capacity(samples.len());
        for (s, mut h) in samples.chunks(CHUNK).zip(hits) {
            rows.extend(self.finish(s, &mut h, turned * 5 < count)?)
        }
        Ok(Map { size: t.size, rows })
    }
}
