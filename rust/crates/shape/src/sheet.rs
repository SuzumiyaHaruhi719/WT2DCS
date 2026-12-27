//! Area-weighted surface sampling, thin connected components and height fields.
use super::*;
use glam::{DMat3, IVec3};

pub(super) const RES: f64 = 0.005;
pub(super) const HG: f64 = 0.05;
pub(super) struct Rng(u128);
impl Rng {
    // PCG64 state and stream for the reference's default_rng(5).
    pub fn seed() -> Self {
        Self(304397142111423816445458517940380168174)
    }
    /// Other random numbers for each k, those of the reference for 0.
    pub fn nth(k: usize) -> Self {
        let mut r = Self(Self::seed().0 ^ (k as u128) << 70);
        for _ in 0..k.min(1) * 8 {
            r.next();
        }
        r
    }
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(47026247687942121848144207491837523525)
            .wrapping_add(233193750087604940414945475171846202189);
        let x = ((self.0 >> 64) as u64 ^ self.0 as u64).rotate_right((self.0 >> 122) as u32);
        (x >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn sample(&mut self, t: &[[DVec3; 3]], n: usize) -> Vec<(DVec3, DVec3)> {
        let mut sum = 0.;
        let mut cdf: Vec<_> = t
            .iter()
            .map(|&[a, b, c]| {
                let v = (b - a).cross(c - a);
                sum += v.length();
                (sum, unit(v))
            })
            .collect();
        if sum == 0. {
            return vec![];
        }
        for x in &mut cdf {
            x.0 /= sum
        }
        let mut ids: Vec<_> = (0..n)
            .map(|_| {
                let r = self.next();
                (cdf.partition_point(|x| x.0 <= r), 0.)
            })
            .collect();
        for x in &mut ids {
            x.1 = self.next().sqrt()
        }
        ids.into_iter()
            .map(|(i, s)| {
                let r = self.next();
                let [a, b, c] = t[i];
                (a * (1. - s) + b * s * (1. - r) + c * s * r, cdf[i].1)
            })
            .collect()
    }
}
#[test]
fn stream() {
    assert!((Rng::seed().next() - 0.8050029237453802).abs() < 1e-15)
}
pub(super) fn painted(
    d: &Mesh,
    p: &[[DVec3; 3]],
    targets: &dcs_read::Targets,
) -> Result<Vec<[DVec3; 3]>> {
    if p.len() != d.len() {
        return Err(Error::Fit);
    }
    let skip = Regex::new(
        "(?i)lopast|vtulka|rotor|blade|vint|prop|tire|wheel|cockpit|helmet|hgu|pilot|gear|shassi|pylon|rail|lau|podves|gun|seat",
    )?;
    let allow: Vec<_> = d
        .mats
        .iter()
        .map(|m| !skip.is_match(m) && targets.textures.iter().any(|t| t.materials.contains(m)))
        .collect();
    Ok((0..d.len())
        .filter(|&i| allow[d.mat[i] as usize] && !d.hidden.get(i).copied().unwrap_or(false))
        .map(|i| p[i])
        .collect())
}
pub(super) struct Grid {
    pub plane: Plane,
    pub width: usize,
    pub len: usize,
    pub hw: usize,
    pub lo: Vec<f32>,
    pub hi: Vec<f32>,
    pub away: Vec<f32>,
}
fn root(p: &mut [usize], mut i: usize) -> usize {
    while i != p[i] {
        p[i] = p[p[i]];
        i = p[i]
    }
    i
}
// Both signs solve the eigenproblem, but reversing the sheet moves the
// sampling grid. Use the same outer axis as a symmetric tridiagonal solve.
fn orient(m: DMat3, w: DVec3) -> DVec3 {
    let [a, b, c] = m.x_axis.to_array();
    let last = if c == 0. {
        DVec3::Z
    } else {
        DVec3::new(0., c, -b) / (-b.hypot(c).copysign(b))
    };
    let pivot = if last.dot(m * last) < a {
        -DVec3::X
    } else {
        last
    };
    if w.dot(pivot) < 0. { -w } else { w }
}
#[test]
fn grid_axes() {
    let m = DMat3::from_cols_array(&[
        0.001, 0.002, -0.007, 0.002, 0.992, 0.003, -0.007, 0.003, 0.007,
    ]);
    let w = DVec3::new(0.00199671, 0.99999341, 0.00303144);
    assert_eq!(orient(m, -w), w);
    let m = DMat3::from_cols_array(&[0.99, 0.02, 0.01, 0.02, 0.006, 0.001, 0.01, 0.001, 0.004]);
    let w = DVec3::new(-0.99974196, -0.02031979, -0.01015475);
    assert_eq!(orient(m, -w), w);
}
pub(super) fn sheets(
    painted: &Cast,
    dt: &[[DVec3; 3]],
    rng: &mut Rng,
    pad: f64,
) -> Result<Vec<Grid>> {
    let area = dt
        .iter()
        .map(|&[a, b, c]| (b - a).cross(c - a).length() * 0.5)
        .sum::<f64>();
    let count = (area * 320.).clamp(40000., 400000.) as usize;
    let dens = area / count as f64;
    if area <= 0. {
        return Ok(vec![]);
    }
    let samples = rng.sample(dt, count);
    let rays: Vec<_> = samples
        .iter()
        .map(|&(c, n)| ray((c - n * 0.003).as_vec3(), -n.as_vec3(), 0.35))
        .collect();
    let hits = painted.cast(&rays, gpu::Query::First, false)?;
    let p: Vec<_> = samples
        .into_iter()
        .zip(hits)
        .filter_map(|(x, h)| {
            (h.found()
                && normal(dt[h.face as usize].map(|v| v.as_vec3()))
                    .as_dvec3()
                    .dot(x.1)
                    .abs()
                    > 0.5)
                .then_some(x)
        })
        .collect();
    let radius = (2.2 * dens.sqrt()).max(0.06);
    let mut buckets = vec![usize::MAX; (p.len() * 4).next_power_of_two()];
    let mut next = Vec::<(IVec3, usize)>::with_capacity(p.len());
    let mask = buckets.len() - 1;
    let hash = |v: IVec3| {
        (v.x.wrapping_mul(73856093) ^ v.y.wrapping_mul(19349663) ^ v.z.wrapping_mul(83492791))
            as usize
            & mask
    };
    let mut parent: Vec<_> = (0..p.len()).collect();
    for (i, &(v, n)) in p.iter().enumerate() {
        let cell = (v / radius).floor().as_ivec3();
        let mut a = i;
        for z in -1..=1 {
            for y in -1..=1 {
                for x in -1..=1 {
                    let key = cell + IVec3::new(x, y, z);
                    let mut j = buckets[hash(key)];
                    while j != usize::MAX {
                        if next[j].0 == key
                            && v.distance_squared(p[j].0) <= radius * radius
                            && n.dot(p[j].1).abs() > 0.95
                        {
                            let b = root(&mut parent, j);
                            parent[a.max(b)] = a.min(b);
                            a = a.min(b)
                        }
                        j = next[j].1;
                    }
                }
            }
        }
        let k = hash(cell);
        next.push((cell, buckets[k]));
        buckets[k] = i
    }
    let mut cc = vec![vec![]; p.len()];
    for (i, x) in p.into_iter().enumerate() {
        cc[root(&mut parent, i)].push(x)
    }
    cc.retain(|v| v.len() as f64 * dens > 0.12);
    cc.sort_by_key(|v| std::cmp::Reverse(v.len()));
    let mut out = vec![];
    for points in cc {
        let mut m = DMat3::ZERO;
        let mut c = DVec3::ZERO;
        for &(v, n) in &points {
            m += DMat3::from_cols(n * n.x, n * n.y, n * n.z);
            c += v
        }
        c /= points.len() as f64;
        m *= 1. / points.len() as f64;
        // The accepted eigenvalue exceeds 0.85 and the other two sum to at most 0.15.
        let mut w = if m.z_axis.z > m.y_axis.y {
            DVec3::Z
        } else {
            DVec3::Y
        };
        if m.x_axis.x > 0.5 {
            w = DVec3::X
        }
        for _ in 0..24 {
            w = (m * w).normalize_or_zero()
        }
        if w.dot(m * w) <= 0.85 {
            continue;
        }
        let w = orient(m, w);
        let u = if w.x.abs() < 0.8 { DVec3::X } else { DVec3::Z };
        let u = (u - w * u.dot(w)).normalize();
        let axes = DMat3::from_cols(u, w.cross(u), w);
        let q: Vec<_> = points
            .iter()
            .map(|x| axes.transpose() * (x.0 - c))
            .collect();
        let o = q
            .iter()
            .map(|v| v.truncate())
            .fold(DVec2::INFINITY, DVec2::min)
            - pad;
        let sz = q
            .iter()
            .map(|v| v.truncate())
            .fold(DVec2::NEG_INFINITY, DVec2::max)
            + pad
            - o;
        let [width, height] = sz.to_array().map(|v| (v / RES).ceil() as usize);
        if width.saturating_mul(height) > 24000000 {
            return Err(Error::Fit);
        }
        let [hw, hh] = sz.to_array().map(|v| (v / HG).ceil() as usize + 1);
        let mut g = Grid {
            plane: Plane { axes, c, o },
            width,
            len: width * height,
            hw,
            lo: vec![],
            hi: vec![],
            away: vec![0.; hw * hh],
        };
        (g.lo, g.hi, g.away) = g.height(q.into_iter());
        out.push(g)
    }
    Ok(out)
}
impl Grid {
    pub fn cell(&self, xy: DVec2) -> usize {
        let v = (xy - self.plane.o) / HG;
        let h = self.away.len() / self.hw;
        (v.y as usize).min(h - 1) * self.hw + (v.x as usize).min(self.hw - 1)
    }
    pub fn height(&self, q: impl Iterator<Item = DVec3>) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let len = self.away.len();
        let mut lo = vec![f32::INFINITY; len];
        let mut hi = vec![f32::NEG_INFINITY; len];
        for v in q {
            let i = self.cell(v.truncate());
            lo[i] = lo[i].min(v.z as f32);
            hi[i] = hi[i].max(v.z as f32)
        }
        let (mut dist, label) = nearest(
            self.hw,
            lo.iter()
                .map(|x| if x.is_finite() { 0. } else { f32::INFINITY })
                .collect(),
        );
        let mut low = vec![f32::INFINITY; len];
        let mut high = vec![f32::NEG_INFINITY; len];
        for i in 0..len {
            dist[i] *= HG as f32;
            for j in neighbours(i, self.hw, len, 1) {
                let k = label[j] as usize;
                low[i] = low[i].min(lo[k]);
                high[i] = high[i].max(hi[k])
            }
        }
        (low, high, dist)
    }
}
pub(super) fn neighbours(i: usize, w: usize, len: usize, r: usize) -> impl Iterator<Item = usize> {
    let x = i % w;
    let y = i / w;
    (y.saturating_sub(r)..=(y + r).min(len / w - 1))
        .flat_map(move |v| v * w + x.saturating_sub(r)..=v * w + (x + r).min(w - 1))
}
pub(super) fn morph(a: &[bool], w: usize, r: usize, expand: bool, disk: bool) -> Vec<bool> {
    let mut out = a.to_vec();
    let mut spans = vec![];
    for dy in 0..=r {
        spans.push(if disk {
            ((r * r - dy * dy) as f64).sqrt().round() as usize
        } else {
            r
        })
    }
    // Only boundary pixels can change their neighbours.
    for i in 0..a.len() {
        if a[i] != expand {
            continue;
        }
        let x = i % w;
        let y = i / w;
        if x > 0
            && x + 1 < w
            && i >= w
            && i + w < a.len()
            && [a[i - 1], a[i + 1], a[i - w], a[i + w]]
                .iter()
                .all(|&b| b == expand)
        {
            continue;
        }
        for v in y.saturating_sub(r)..=(y + r).min(a.len() / w - 1) {
            let n = spans[y.abs_diff(v)];
            out[v * w + x.saturating_sub(n)..=v * w + (x + n).min(w - 1)].fill(expand)
        }
    }
    out
}
