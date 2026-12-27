//! Per-aircraft caches. The reference harness loads the same tables from the pair.
use super::*;
use spatial::{Tree, sigma};
use std::collections::HashMap;

/// NumPy PCG64 states immediately after seeding. Surface sampling uses three consecutive streams.
#[derive(Clone, Copy)]
pub(crate) struct Random(u128, u128);
impl Random {
    pub const ZERO: Self = Self(
        35399562948360463058890781895381311971,
        87136372517582989555478159403783844777,
    );
    pub const SEVEN: Self = Self(
        208745520555909116978795849195383758904,
        261136684632268670825940853076396136793,
    );
    fn word(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(47026247687942121848144207491837523525)
            .wrapping_add(self.1);
        ((self.0 >> 64) as u64 ^ self.0 as u64).rotate_right((self.0 >> 122) as u32)
    }
    pub fn next(&mut self) -> f64 {
        (self.word() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn indices(mut self, count: usize) -> impl Iterator<Item = usize> {
        let n = count as u32;
        let threshold = n.wrapping_neg() % n;
        std::iter::repeat_with(move || self.word())
            .flat_map(|v| [v as u32, (v >> 32) as u32])
            .filter_map(move |v| {
                let x = v as u64 * n as u64;
                ((x as u32) >= threshold).then_some((x >> 32) as usize)
            })
    }
}
#[test]
fn numpy_stream() {
    assert_eq!(
        Random::ZERO.indices(720092).take(9).collect::<Vec<_>>(),
        [
            612527, 458671, 368065, 194271, 221665, 29504, 54179, 11901, 126208
        ]
    );
    let mut r = Random::SEVEN;
    for x in [0.625095466604667, 0.8972138009695755, 0.7756856902451935] {
        assert!((r.next() - x).abs() < 1e-14)
    }
}
/// Sample each large object's nearest control-surface boundary on two grids.
/// The control flags supplied here are the dump's original per-face flags.
pub fn hinge_cloud(d: &Mesh, control: &[bool]) -> Result<(Vec<Vec3>, Vec<f32>)> {
    if d.part.len() != d.len()
        || d.part.iter().any(|&o| o as usize >= d.parts.len())
        || (!control.is_empty() && control.len() != d.len())
    {
        return Err(Error::Input("check DCS objects and controls".into()));
    }
    let mut area = vec![0.; d.parts.len()];
    let mut ctl = vec![control.is_empty(); d.parts.len()];
    let all = d.hidden.iter().all(|x| *x);
    let mut faces = Vec::new();
    for (i, &[a, b, c]) in d.p.iter().enumerate() {
        if !all && d.hidden.get(i) == Some(&true) {
            continue;
        }
        let o = d.part[i] as usize;
        let ar = (b - a).cross(c - a).length() * 0.5;
        area[o] += ar;
        ctl[o] |= control.get(i) == Some(&true);
        faces.push((i, o, ar))
    }
    let mut rng = Random::ZERO;
    let mut cloud = |size: f32, cap: usize, coarse: bool| {
        let mut p = Vec::new();
        let mut obj = Vec::new();
        for &(i, o, ar) in &faces {
            let [a, b, c] = d.p[i];
            for _ in 0..=((ar / (size * size)).ceil() as usize).min(cap) {
                let mut u = rng.next() as f32;
                let mut v = rng.next() as f32;
                if u + v > 1. {
                    u = 1. - u;
                    v = 1. - v
                }
                if coarse && area[o] < 0.15 {
                    continue;
                }
                p.push(a + (b - a) * u + (c - a) * v);
                obj.push(o)
            }
        }
        (p, obj)
    };
    let (fine, objects) = cloud(0.015, 4000, false);
    let (coarse, parts) = cloud(0.03, 1000, true);
    let tree = Tree::new(&coarse, 0..coarse.len());
    let d = fine
        .par_iter()
        .zip(objects)
        .map(|(&p, o)| {
            if area[o] < 0.15 {
                return 0.1;
            }
            tree.near::<64>(p, 0.1)
                .indices()
                .find(|&j| parts[j] != o && (ctl[parts[j]] || ctl[o]))
                .map_or(0.1, |j| coarse[j].distance(p))
        })
        .collect();
    Ok((fine, d))
}
/// Duct and wheel-well interiors receive less weight in diffuse choices.
pub fn exposure(d: &Mesh) -> Result<Vec<f32>> {
    let shown: Vec<_> =
        d.p.iter()
            .enumerate()
            .filter(|(i, _)| d.hidden.get(*i) != Some(&true))
            .map(|(_, p)| *p)
            .collect();
    let bvh = gpu::Bvh::new(&shown, None, None).map_err(|e| Error::Input(e.to_string()))?;
    drop(shown);
    let mut seen = vec![0.1f32; d.len()];
    let (sa, ca) = 50f32.to_radians().sin_cos();
    for start in (0..d.len()).step_by(8192) {
        let end = (start + 8192).min(d.len());
        let mut rays = Vec::with_capacity((end - start) * 36);
        for i in start..end {
            let n = d.normal(i);
            let u = n
                .cross(if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Z })
                .normalize_or_zero();
            let v = n.cross(u);
            let [a, b, c] = d.p[i];
            let mid = (a + b + c) / 3.;
            for p in [mid, (mid + a) * 0.5, (mid + b) * 0.5, (mid + c) * 0.5] {
                for j in 0..9 {
                    let (s, c) = (j as f32 * std::f32::consts::FRAC_PI_4).sin_cos();
                    let dir = if j == 8 {
                        n
                    } else {
                        ca * n + sa * (c * u + s * v)
                    };
                    rays.push(gpu::Ray {
                        origin: p + dir * 0.002,
                        direction: dir,
                        near: 0.,
                        far: 3.,
                    })
                }
            }
        }
        let hits = gpu::cpu::cast(&bvh, &rays, gpu::Query::First, gpu::Filter::default())
            .map_err(|e| Error::Input(e.to_string()))?;
        for (v, chunk) in seen[start..end].iter_mut().zip(hits.chunks(36)) {
            let best = chunk
                .chunks(9)
                .map(|q| q.iter().filter(|h| !h.found()).count())
                .max()
                .unwrap_or(0);
            *v = (best as f32 / 3.6).clamp(0.1, 1.)
        }
    }
    Ok(seen)
}
/// WT island classification uses the original shared texture vertex indices, before placement.
pub struct Atlas<'a> {
    pub mesh: &'a Mesh,
    pub corners: &'a [[u32; 3]],
    pub buried: &'a [bool],
}
impl Atlas<'_> {
    pub fn skin(&self, id: usize, image: Rgb) -> Result<Skin> {
        let m = self.mesh;
        if self.corners.len() != m.len()
            || self.buried.len() != m.len()
            || m.uv.len() != m.len()
            || m.part.len() != m.len()
            || m.mat.len() != m.len()
            || m.part.iter().any(|&i| i as usize >= m.parts.len())
        {
            return Err(Error::Input(
                "check WT corner indices, groups and openness".into(),
            ));
        }
        let g = Grid::of(&image);
        if g.is_empty() || g.len() != image.px.len() {
            return Err(Error::Input("empty WT skin".into()));
        }
        let re = regex::Regex::new(
            "flap|aileron|flaperon|elev|rudder|slat|lef|tef|canard|pgo|stab|airbrake",
        )?;
        let hinge: Vec<_> = m.parts.iter().map(|s| re.is_match(s)).collect();
        let is_hinge = |i: usize| hinge[m.part[i] as usize];
        let ids: Vec<_> = (0..m.len()).filter(|&i| m.mat[i] as usize == id).collect();
        let mut parents: Vec<_> = (0..m.len()).collect();
        let mut first = HashMap::new();
        fn find(a: &mut [usize], mut i: usize) -> usize {
            while a[i] != i {
                a[i] = a[a[i]];
                i = a[i]
            }
            i
        }
        for &i in &ids {
            for k in self.corners[i] {
                let j = *first.entry(k).or_insert(i);
                let a = find(&mut parents, i);
                let b = find(&mut parents, j);
                parents[a.max(b)] = a.min(b)
            }
        }
        let mut groups = std::collections::BTreeMap::new();
        for &i in &ids {
            groups
                .entry(find(&mut parents, i))
                .or_insert_with(Vec::new)
                .push(i)
        }
        let draw = |g: Grid, i: usize, f: &mut dyn FnMut(usize)| {
            parts::draw(g, m.uv[i].map(|v| v - v.floor()), false, f)
        };
        let mut attached = vec![0u16; UV.len()];
        let mut noses = vec![0u16; UV.len()];
        let mut next = 0u16;
        for faces in groups.values() {
            let control = faces.iter().filter(|&&i| is_hinge(i)).count() * 2 > faces.len();
            if !control && faces.len() < 8 {
                continue;
            }
            let sd = sigma(&faces.iter().flat_map(|&i| m.p[i]).collect::<Vec<_>>());
            let labels = if control {
                if sd.y >= 0.10 || sd.z <= 0.25 {
                    continue;
                }
                let mut area = 0.;
                let mut hidden = 0.;
                for &i in faces {
                    let [a, b, c] = m.p[i];
                    let size = (b - a).cross(c - a).length() * 0.5;
                    area += size;
                    if self.buried[i] {
                        hidden += size
                    }
                }
                if hidden < 0.5 * area.max(1e-9) {
                    continue;
                }
                &mut noses
            } else {
                if sd.x <= 0.008 || sd.y >= 0.06 {
                    continue;
                }
                &mut attached
            };
            next = next
                .checked_add(1)
                .ok_or_else(|| Error::Input("too many WT islands".into()))?;
            for &i in faces {
                draw(UV, i, &mut |p| labels[p] = next)
            }
        }
        let cover = |g: Grid| {
            let mut c = vec![0; g.len()];
            for h in [false, true] {
                for &i in &ids {
                    if h == is_hinge(i) {
                        draw(g, i, &mut |p| c[p] = 1 + h as u8)
                    }
                }
            }
            c
        };
        let q = 2048usize.div_ceil(g.w);
        let full = Grid {
            w: g.w * q,
            h: g.h * q,
        };
        if full.w > 16384 || full.h > 16384 {
            return Err(Error::Input("check WT aspect ratio".into()));
        }
        Skin::new(image, &cover(UV), cover(full), &noses, &attached)
    }
}
