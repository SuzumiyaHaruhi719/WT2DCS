//! The picture classifier in judge.py. Features are in the training file's column order.
use crate::{
    Pixel, delta,
    mask::{Mask, reflect},
};
use glam::Vec3;
use std::io::{self, Cursor};

const NAMES: [&str; 35] = [
    "bad0", "bad1", "d0", "d1", "extra0", "extra1", "miss0", "miss1", "dark", "darkW", "blind",
    "size", "ragged", "left", "area", "sure", "wide", "cut1", "cut0", "new", "gone", "tidy",
    "purple", "pstd", "nstd", "light", "own", "corr", "darkown", "stockstd", "gain", "ratio",
    "dgain", "edge", "emiss",
];
pub struct Forest {
    roots: Vec<i32>,
    feature: Vec<i16>,
    cut: Vec<f32>,
    left: Vec<i32>,
    right: Vec<i32>,
    value: Vec<f32>,
}
impl Forest {
    pub fn load() -> io::Result<Self> {
        Self::from_bytes(include_bytes!("../../../../src/wt2dcs/judge.npz"))
    }
    pub fn load_near() -> io::Result<Self> {
        Self::from_bytes(include_bytes!("../../../../src/wt2dcs/judge2.npz"))
    }
    fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        let mut z = npyz::npz::NpzArchive::new(Cursor::new(bytes))?;
        let invalid = || {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "restore judge.npz and judge2.npz from the same release",
            )
        };
        macro_rules! read {
            ($key:literal) => {{
                let x = z.by_name($key)?.ok_or_else(invalid)?.into_vec()?;
                x
            }};
        }
        let names: Vec<String> = read!("names");
        if names != NAMES {
            return Err(invalid());
        }
        let f = Self {
            roots: read!("root"),
            feature: read!("feature"),
            cut: read!("cut"),
            left: read!("left"),
            right: read!("right"),
            value: read!("value"),
        };
        let n = f.left.len();
        if f.roots.is_empty()
            || f.roots.iter().any(|&i| i as usize >= n)
            || [f.right.len(), f.value.len(), f.feature.len(), f.cut.len()]
                .iter()
                .any(|&len| len != n)
            || (0..n).any(|i| {
                f.left[i] >= 0
                    && (f.feature[i] as usize >= 35
                        || [f.left[i], f.right[i]]
                            .iter()
                            .any(|&j| j as usize <= i || j as usize >= n))
            })
        {
            return Err(invalid());
        }
        Ok(f)
    }
    pub fn chance(&self, x: &[f32; 35]) -> f32 {
        let mut sum = 0.;
        for &root in &self.roots {
            let mut i = root as usize;
            while self.left[i] >= 0 {
                i = if x[self.feature[i] as usize] <= self.cut[i] {
                    self.left[i]
                } else {
                    self.right[i]
                } as usize;
            }
            sum += self.value[i] as f64;
        }
        (sum / self.roots.len() as f64) as f32
    }
}
pub fn accept(f: &[f32; 35], p: f32, near: bool) -> bool {
    let vent = f[28] > 0.12 && ((f[29] > 14. && f[4] > 0.28) || (f[29] > 9. && f[26] > 0.5));
    if near {
        !vent && p > 0.7 && f[21] > -0.9
    } else {
        !vent && p > 0.55 && (f[21] >= 0.03 || p > 0.7 && f[21] > -0.6)
    }
}
pub(crate) fn own(pairs: impl Iterator<Item = (Pixel, Pixel)>) -> [f32; 4] {
    let mut sum = [0.; 8];
    for (a, b) in pairs {
        let mean = |p: Pixel| p.iter().map(|&x| x as f64).sum::<f64>() / 3.;
        let (x, y) = (mean(a), mean(b));
        let d = delta(a, b);
        for (s, t) in sum.iter_mut().zip([
            1.,
            x,
            y,
            x * x,
            y * y,
            x * y,
            (d < 30) as u8 as f64,
            (x < 90. && d < 40) as u8 as f64,
        ]) {
            *s += t
        }
    }
    let [_, x, y, xx, yy, xy, similar, dark] = sum.map(|s| s / sum[0].max(1.));
    let (a, b) = ((xx - x * x).max(0.).sqrt(), (yy - y * y).max(0.).sqrt());
    [
        similar as f32,
        if a > 2. && b > 2. {
            ((xy - x * y) / (a * b)) as f32
        } else {
            0.
        },
        dark as f32,
        b as f32,
    ]
}
fn edges(pic: &[Pixel], n: usize) -> Mask {
    let mut g: Vec<_> = pic
        .iter()
        .map(|p| Vec3::from_array(p.map(|v| v as f32 / 255.)))
        .collect();
    let mut tmp = vec![Vec3::ZERO; pic.len()];
    for vertical in [false, true] {
        for (i, p) in tmp.iter_mut().enumerate() {
            let at = |d| {
                if vertical {
                    g[reflect((i / n) as isize + d, n) * n + i % n]
                } else {
                    g[i / n * n + reflect((i % n) as isize + d, n)]
                }
            };
            *p = g[i] * 0.49867645
                + (at(1) + at(-1)) * 0.22831072
                + (at(2) + at(-2)) * 0.021910314
                + (at(3) + at(-3)) * 0.00044074337;
        }
        std::mem::swap(&mut g, &mut tmp);
    }
    Mask::from_fn(n, n, |i| {
        let at =
            |dx, dy| g[reflect((i / n) as isize + dy, n) * n + reflect((i % n) as isize + dx, n)];
        let a = at(1, 1) - at(-1, -1);
        let b = at(1, -1) - at(-1, 1);
        (a + b + (at(1, 0) - at(-1, 0)) * 2.)
            .abs()
            .max((a - b + (at(0, 1) - at(0, -1)) * 2.).abs())
            .max_element()
            > 0.35
    })
}

pub struct Proposal {
    pub before: f32,
    pub after: f32,
    pub size: f32,
    pub sure: bool,
    pub own: [f32; 4],
}
/// Three square pictures, RGB, row-major: WT, DCS, DCS after the proposal.
pub fn features([w, a, b]: [&[Pixel]; 3], q: &Proposal) -> [f32; 35] {
    let n = w.len().isqrt();
    assert!(n > 0 && [w, a, b].iter().all(|v| v.len() == n * n));
    let changed = Mask::from_fn(n, n, |i| delta(a[i], b[i]) >= 13);
    let near = changed.clone().grow(6);
    let far = changed.clone().grow(12);
    let outer = changed.clone().grow(1);
    let inner = changed.clone().shrink(1);
    let [ew, en, ep] = [w, a, b].map(|v| edges(v, n));
    let [wide, wn, wp] = [&ew, &en, &ep].map(|m| m.clone().grow(2));
    let mut f = [0f64; 35];
    let (mut c, mut m, mut ring) = (0usize, 0usize, 0usize);
    let (mut sum, mut sq) = ([0f64; 2], [0f64; 2]);
    let high = |p: Pixel| p[0].max(p[1]).max(p[2]);
    for i in far.ones() {
        let ok = delta(w[i], [90, 51, 113]) > 5
            && delta(w[i], [128; 3]) > 2
            && delta(a[i], [128; 3]) > 2;
        f[22] += (!ok) as u8 as f64;
        if !near.at(i) {
            continue;
        }
        if changed.at(i) {
            c += 1;
            f[8] += (high(b[i]) < 51 && high(a[i]) >= 77) as u8 as f64;
            f[9] += (high(w[i]) < 51) as u8 as f64;
            f[10] += (!ok) as u8 as f64;
            for (j, p) in [b[i], a[i]].iter().enumerate() {
                for &x in p {
                    sum[j] += x as f64;
                    sq[j] += (x as f64).powi(2)
                }
            }
        }
        if outer.at(i) && !inner.at(i) {
            ring += 1;
            f[17] += (ep.at(i) && !wide.at(i)) as u8 as f64;
            f[18] += (en.at(i) && !wide.at(i)) as u8 as f64;
        }
        f[19] += (ep.at(i) && !wn.at(i)) as u8 as f64;
        f[20] += (en.at(i) && !wp.at(i)) as u8 as f64;
        if !ok {
            continue;
        }
        m += 1;
        for (j, (p, e, d)) in [(a[i], &en, &wn), (b[i], &ep, &wp)].iter().enumerate() {
            let diff = delta(w[i], *p);
            if diff >= 36
                && !(-2..=2).any(|dy| {
                    let y = (i / n + n).wrapping_add_signed(dy) % n;
                    (-2..=2).any(|dx| {
                        delta(*p, w[y * n + (i % n + n).wrapping_add_signed(dx) % n]) < 36
                    })
                })
            {
                f[j] += 1.
            }
            f[j + 2] += diff as f64 / 255.;
            f[j + 4] += (e.at(i) && !wide.at(i)) as u8 as f64;
            f[j + 6] += (ew.at(i) && !d.at(i)) as u8 as f64;
        }
    }
    let c = c.max(1) as f64;
    for x in &mut f[..8] {
        *x /= m.max(1) as f64
    }
    for x in &mut f[8..11] {
        *x /= c
    }
    f[11] = (c / (n * n) as f64 + 1e-4).ln();
    f[12] = ring as f64 / c.sqrt();
    f[13] = q.after as f64 / (q.before as f64).max(1e-9);
    f[14] = (q.before as f64 + 1e-5).ln();
    f[15] = q.sure as u8 as f64;
    f[16] = q.size as f64;
    for x in &mut f[17..21] {
        *x /= ring.max(1) as f64
    }
    f[21] = f[20] - f[19];
    f[22] /= c;
    for j in 0..2 {
        f[23 + j] = (sq[j] / (3. * c) - (sum[j] / (3. * c)).powi(2))
            .max(0.)
            .sqrt()
            / 255.
    }
    f[25] = (sum[0] - sum[1]) / (3. * c * 255.);
    f[26..30].copy_from_slice(&q.own.map(f64::from));
    f[30] = f[0] - f[1];
    f[31] = f[1] / (f[0] + 0.01);
    f[32] = f[2] - f[3];
    f[33] = f[5] - f[4];
    f[34] = f[7] - f[6];
    f.map(|v| v as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn second_forest_matches_python() {
        let f: [f32; 35] = [
            0.42, 0.05, 0.28, 0.06, 0.04, 0.05, 0.18, 0.04, 0.01, 0.02, 0.0, -3.2, 4.1, 0.08, -4.5,
            1.0, 0.22, 0.06, 0.21, 0.05, 0.19, 0.14, 0.0, 0.11, 0.15, -0.04, 0.12, 0.15, 0.02, 6.5,
            0.37, 0.116, 0.22, 0.01, -0.14,
        ];
        let first = Forest::load().expect("judge.npz");
        let second = Forest::load_near().expect("judge2.npz");
        assert!((first.chance(&f) - 0.7528932).abs() < 1e-6);
        let p2 = second.chance(&f);
        assert!((p2 - 0.74734604).abs() < 1e-6);
        assert!(accept(&f, p2, true));

        let mut low_tidy = f;
        low_tidy[21] = -0.75;
        assert!(accept(&low_tidy, p2, true));
        assert!(!accept(&low_tidy, p2, false));
        assert!(!accept(&low_tidy, 0.65, true));
    }
}
