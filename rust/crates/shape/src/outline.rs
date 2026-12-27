use super::*;
use glam::DMat3;
use std::collections::HashMap;

#[derive(Clone, Copy)]
pub struct Plane {
    pub axes: DMat3,
    pub c: DVec3,
    pub o: DVec2,
}
impl Plane {
    pub fn local(&self, p: DVec3) -> DVec3 {
        self.axes.transpose() * (p - self.c)
    }
    pub fn world(&self, q: DVec3) -> DVec3 {
        self.axes * q + self.c
    }
}
pub struct Sheet {
    /// Which of the runs with different random points found it.
    pub run: usize,
    pub plane: Plane,
    pub step: f64,
    pub width: usize,
    pub heights_width: usize,
    pub field: Vec<[f32; 2]>,
    pub weight: Vec<f32>,
    pub edge: Vec<f32>,
    pub root: Vec<f32>,
    pub lo: Vec<f32>,
    pub hi: Vec<f32>,
}
struct Sample {
    index: usize,
    x: f64,
    y: f64,
    gap: f64,
}
impl Sheet {
    fn sample(&self, p: DVec3) -> Option<Sample> {
        let q = self.plane.local(p);
        let xy = q.truncate() - self.plane.o;
        let g = xy / self.step - 0.5;
        let w = self.width;
        let h = self.weight.len() / w;
        if g.min_element() <= -1. || g.x >= w as f64 || g.y >= h as f64 {
            return None;
        }
        let [x, y] = g
            .clamp(DVec2::ZERO, DVec2::new(w as f64, h as f64) - 1.001)
            .to_array();
        let u = self.heights_width;
        let m = xy / 0.05;
        let i = (m.x as usize).min(u - 1) + u * (m.y as usize).min(self.lo.len() / u - 1);
        Some(Sample {
            index: y as usize * w + x as usize,
            x: x.fract(),
            y: y.fract(),
            gap: (self.lo[i] as f64 - q.z).max(q.z - self.hi[i] as f64),
        })
    }
    fn interp(&self, s: &Sample, f: impl Fn(usize) -> f32) -> f64 {
        let row = |i| f(i) as f64 * (1. - s.x) + f(i + 1) as f64 * s.x;
        row(s.index) * (1. - s.y) + row(s.index + self.width) * s.y
    }
    fn strangers(&self, faces: &[Face], groups: usize) -> Vec<(bool, bool)> {
        let mut area = vec![[0.; 2]; groups];
        for t in faces {
            let [a, b, c] = t.p;
            let v = (b - a).cross(c - a);
            let ar = v.length();
            let g = &mut area[t.part as usize];
            g[0] += ar;
            if v.dot(self.plane.axes.z_axis).abs() > 0.8 * (ar + 1e-12)
                && let Some(s) = self.sample((a + b + c) / 3.)
                && s.gap < 0.03
                && self.interp(&s, |i| self.weight[i]) > 0.5
            {
                g[1] += ar
            }
        }
        let total = area.iter().map(|x| x[1]).sum::<f64>();
        area.into_iter()
            .map(|[own, f]| {
                (
                    f < 0.03 * total && f < 0.1 * own,
                    f > 0.5 * own && f > 0.02 * total,
                )
            })
            .collect()
    }
}
fn six<T: Copy + std::ops::Add<Output = T> + std::ops::Mul<f64, Output = T>>(
    [a, b, c]: [T; 3],
) -> [T; 6] {
    [a, b, c, (a + b) * 0.5, (b + c) * 0.5, (a + c) * 0.5]
}
fn needs_split(t: &Face, shift: &(impl Fn(DVec3, DVec3, u32) -> DVec3 + Sync)) -> bool {
    let [a, b, c] = t.p;
    let len = a.distance(b).max(b.distance(c)).max(c.distance(a));
    if len <= 0.07 {
        return false;
    }
    let p = six(t.p);
    let n = six(t.n);
    let d: [_; 6] = std::array::from_fn(|i| shift(p[i], n[i], t.part));
    d.iter().any(|x| x.length() > 0.002)
        && (len > 0.4
            || (0..3).any(|i| ((d[i] + d[(i + 1) % 3]) * 0.5 - d[3 + i]).length() > 0.0015))
}
fn children(t: Face) -> [Face; 4] {
    let p = six(t.p);
    let n = six(t.n);
    let uv = six(t.uv);
    let raw = six(t.raw.map(|p| p.as_dvec3()));
    [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]].map(|j| Face {
        p: j.map(|i| p[i]),
        n: j.map(|i| n[i]),
        uv: j.map(|i| uv[i]),
        raw: j.map(|i| raw[i].as_vec3()),
        ..t
    })
}
#[derive(Clone, Copy, Default)]
struct Pull {
    sum: [DVec3; 2],
    weights: [f64; 2],
    owned: bool,
}
impl Pull {
    // A crossing fairing must not drag skin that already belongs to a sheet.
    fn shift(&self) -> DVec3 {
        let ([a, b], [x, y]) = (self.sum, self.weights);
        if self.owned {
            a / x.max(1.)
        } else {
            (a + b) / (x + y).max(1.)
        }
    }
}
/// The middle value of each axis. A plate that a run missed counts as not moved there.
fn middle(v: &mut [DVec3]) -> DVec3 {
    DVec3::from_array(std::array::from_fn(|c| {
        let k = v.len() / 2;
        v.select_nth_unstable_by(k, |a, b| a[c].total_cmp(&b[c])).1[c]
    }))
}
#[test]
fn one_wrong_run_does_not_count() {
    let mut v = [
        DVec3::new(0.01, 0., 0.),
        DVec3::new(0.35, 0.2, 0.),
        DVec3::new(0.012, 0., 0.001),
        DVec3::ZERO,
        DVec3::new(0.011, 0., 0.),
    ];
    assert_eq!(middle(&mut v), DVec3::new(0.011, 0., 0.));
}
pub(super) fn refine(
    faces: &mut Vec<Face>,
    sheets: &[Sheet],
    runs: usize,
    groups: usize,
) -> Vec<[DVec3; 3]> {
    if sheets.is_empty() {
        return faces.iter().map(|x| x.p).collect();
    }
    let mut sums = HashMap::<_, DVec3>::with_capacity(faces.len());
    let key = |p: DVec3| (p * 2000.).to_array().map(|v| v.round_ties_even() as i64);
    for t in faces.iter() {
        let [a, b, c] = t.p;
        let v = (b - a).cross(c - a);
        for p in t.p {
            *sums.entry(key(p)).or_default() += v
        }
    }
    sums.values_mut().for_each(|v| *v = unit(*v));
    faces
        .par_iter_mut()
        .for_each(|t| t.n = t.p.map(|p| sums[&key(p)]));
    drop(sums);
    let tags: Vec<_> = sheets
        .par_iter()
        .map(|s| s.strangers(faces, groups))
        .collect();
    // Filter whole sheets by a conservative world box before the local transform.
    let bounds: Vec<_> = sheets
        .iter()
        .map(|s| {
            let z0 = s.lo.iter().copied().fold(f32::INFINITY, f32::min) as f64 - 0.071;
            let z1 = s.hi.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64 + 0.071;
            let lo = (s.plane.o - s.step).extend(z0);
            let hi = (s.plane.o
                + (DVec2::new(s.width as f64, (s.weight.len() / s.width) as f64) + 1.) * s.step)
                .extend(z1);
            let c = s.plane.world((lo + hi) * 0.5);
            let r = s.plane.axes.abs() * ((hi - lo) * 0.5);
            (c, r)
        })
        .collect();
    let shift = |p: DVec3, n: DVec3, g: u32| {
        let mut pull = [Pull::default(); plate::RUNS];
        for ((s, parts), &(c, r)) in sheets.iter().zip(&tags).zip(&bounds) {
            if (p - c).abs().cmpgt(r).any() {
                continue;
            }
            let Some(k) = s.sample(p) else { continue };
            if k.gap >= 0.07 {
                continue;
            }
            let (far, whole) = parts[g as usize];
            let lies = if whole {
                1.
            } else {
                ((n.dot(s.plane.axes.z_axis).abs() - 0.7) / 0.2).clamp(0., 1.)
            };
            if far && lies < 0.5 {
                continue;
            }
            let pull = &mut pull[s.run];
            let at = |a: &[f32]| s.interp(&k, |i| a[i]);
            let mut w = at(&s.weight) * ((0.07 - k.gap) / 0.05).min(1.);
            if w <= 0. {
                continue;
            }
            pull.owned |= lies > 0.5 && w > 0.5;
            w *= lies
                .max((0.08 - at(&s.edge)) / 0.04)
                .max((at(&s.root) - 0.12) / 0.12)
                .min(1.);
            let f = DVec3::new(
                s.interp(&k, |i| s.field[i][0]),
                s.interp(&k, |i| s.field[i][1]),
                0.,
            );
            let j = usize::from(lies < 0.5);
            pull.sum[j] += s.plane.axes * (f * w);
            pull.weights[j] += w;
        }
        middle(&mut pull.map(|x| x.shift())[..runs])
    };
    let mut start = 0;
    for _ in 0..7 {
        let split: Vec<_> = faces[start..]
            .par_iter()
            .enumerate()
            .filter_map(|(i, t)| needs_split(t, &shift).then_some((start + i, *t)))
            .collect();
        if split.is_empty() {
            break;
        }
        let mut remove = split.iter().map(|(i, _)| *i).peekable();
        let mut index = 0;
        faces.retain(|_| {
            let keep = remove.next_if_eq(&index).is_none();
            index += 1;
            keep
        });
        start = faces.len();
        faces.reserve_exact(split.len() * 4);
        faces.extend(split.into_iter().flat_map(|(_, t)| children(t)))
    }
    faces
        .par_iter()
        .map(|t| std::array::from_fn(|i| t.p[i] + shift(t.p[i], t.n[i], t.part)))
        .collect()
}
