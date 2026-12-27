use super::*;
use glam::DVec2;

#[repr(C)]
#[derive(Default, Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Sample {
    pub px: u32,
    pub face: u32,
    pub b: [f32; 2],
}
// A texture group usually paints only a small part of its atlas. Allocate
// covered spans lazily and preserve scan order when compacting the winners.
const BLOCK: usize = 256;
type Pixel = (u32, [f32; 2]);
struct Winners {
    blocks: Vec<Option<Box<[Pixel; BLOCK]>>>,
    count: usize,
}
impl Winners {
    fn new(len: usize) -> Self {
        Self {
            blocks: vec![None; len.div_ceil(BLOCK)],
            count: 0,
        }
    }
    fn put(&mut self, i: usize, face: usize, weights: [f32; 2], overwrite: bool) {
        let block =
            self.blocks[i / BLOCK].get_or_insert_with(|| Box::new([(u32::MAX, [0.; 2]); BLOCK]));
        let slot = &mut block[i % BLOCK];
        if slot.0 == u32::MAX {
            self.count += 1
        } else if !overwrite {
            return;
        }
        *slot = (face as u32, weights);
    }
    fn samples(self) -> Vec<Sample> {
        let mut out = Vec::with_capacity(self.count);
        for (j, block) in self.blocks.into_iter().enumerate() {
            let Some(block) = block else { continue };
            for (i, &(face, b)) in block.iter().enumerate() {
                if face != u32::MAX {
                    out.push(Sample {
                        px: (j * BLOCK + i) as u32,
                        face,
                        b,
                    })
                }
            }
        }
        out
    }
}
#[test]
fn thin_texels_only_fill_holes() {
    let mut a = Winners::new(2 * BLOCK + 1);
    a.put(2 * BLOCK, 1, [0., 1.], true);
    a.put(4, 2, [0., 1.], true);
    a.put(4, 3, [1., 0.], true);
    a.put(4, 4, [0., 0.], false);
    let s = a.samples();
    assert_eq!(s.len(), 2);
    assert_eq!(
        (s[0].face, s[0].b, s[1].px),
        (3, [1., 0.], (2 * BLOCK) as u32)
    );
}
pub struct Texture<'a> {
    pub uv: &'a [[Vec2; 3]],
    pub size: [u32; 2],
    pub ids: Vec<usize>,
    weak: Vec<bool>,
    shown: Vec<bool>,
    // Only disputed texels have an owner. All others keep the stable winner order.
    owners: Vec<Option<Box<[u32; BLOCK]>>>,
}
fn weak(d: &Mesh, surf: &Surfaces, uv: &[[Vec2; 3]], ids: &[usize]) -> Vec<bool> {
    let mut out = if d.hidden.is_empty() {
        vec![false; d.len()]
    } else {
        d.hidden.clone()
    };
    let ratio = |i: usize| {
        let [a, b, c] = uv[i].map(|v| v.as_dvec2());
        let world = surf.area[i];
        let tex = (b - a).perp_dot(c - a).abs() * 0.5;
        (world, tex, world / tex.max(1e-12))
    };
    let mut v = vec![];
    for &i in ids {
        let (a, b, q) = ratio(i);
        if !out[i] && a > 1e-7 && b > 1e-10 {
            v.push((q, a))
        }
    }
    v.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let half = v.iter().map(|x| x.1).sum::<f64>() * 0.5;
    let mut sum = 0.;
    if let Some(&(med, _)) = v.iter().find(|x| {
        sum += x.1;
        sum >= half
    }) {
        // Flanker UV specks stretched over the wing must yield to real surfaces.
        for &i in ids {
            let (_, b, q) = ratio(i);
            out[i] |= b > 0. && q < med / 25.
        }
    }
    out
}
fn screen(t: [Vec2; 3], [w, h]: [u32; 2]) -> [DVec2; 3] {
    t.map(|v| DVec2::new(v.x as f64 * w as f64, (1. - v.y as f64) * h as f64))
}
fn raster(t: [Vec2; 3], size: [u32; 2], put: impl FnMut(usize, [f32; 2])) {
    band(t, size, 0..size[1] as i32, put)
}
fn band(
    t: [Vec2; 3],
    size: [u32; 2],
    rows: std::ops::Range<i32>,
    mut put: impl FnMut(usize, [f32; 2]),
) {
    let [a, b, c] = screen(t, size);
    let d = (a - c).perp_dot(b - c);
    if d.abs() <= 1e-12 {
        return;
    }
    let [w, h] = size.map(|x| x as i32);
    let lo = (a.min(b).min(c) - 0.5).floor().as_ivec2();
    let hi = (a.max(b).max(c) + 0.5).ceil().as_ivec2();
    if hi.x.saturating_sub(lo.x) > 2 * w || hi.y.saturating_sub(lo.y) > 2 * h {
        return;
    }
    let edges = [(a, b), (b, c), (c, a)].map(|(p, q)| (p, (q.x - p.x) / (q.y - p.y)));
    for y in lo.y..=hi.y {
        let row = y.rem_euclid(h);
        if !rows.contains(&row) {
            continue;
        }
        let (mut begin, mut end) = (lo.x, hi.x);
        // Bound the scan by the three oriented half-planes. Keep a spare
        // pixel on each side and use the original f64 test for every winner.
        if hi.x - lo.x > 16 {
            let mid = y as f64 + 0.5;
            for (p, slope) in edges {
                if !slope.is_finite() {
                    continue;
                }
                let crossing = p.x + (mid - p.y) * slope;
                let pad = 1. + 0.04 * slope.abs();
                let side = (a + b + c) / 3.;
                if side.x - p.x > (side.y - p.y) * slope {
                    begin = begin.max((crossing - pad).floor() as i32)
                } else {
                    end = end.min((crossing + pad).ceil() as i32)
                }
            }
        }
        let base = row * w;
        let nowrap = begin >= 0 && end < w;
        for x in begin..=end {
            let q = DVec2::new(x as f64 + 0.5, y as f64 + 0.5) - c;
            let u = q.perp_dot(b - c) / d;
            let v = (a - c).perp_dot(q) / d;
            if u >= -1e-6 && v >= -1e-6 && 1. - u - v >= -1e-6 {
                put(
                    (base + if nowrap { x } else { x.rem_euclid(w) }) as usize,
                    [u as f32, v as f32],
                )
            }
        }
    }
}
// The lower bound between the two triangles leaves shared edges alone.
fn separate(a: [Vec3; 3], b: [Vec3; 3]) -> bool {
    let bounds = |[x, y, z]: [Vec3; 3]| (x.min(y).min(z), x.max(y).max(z));
    let (lo, hi) = bounds(a);
    let (p, q) = bounds(b);
    (lo - q).max(p - hi).max(Vec3::ZERO).length_squared() > 0.2 * 0.2
}

fn exterior_area(
    d: &Mesh,
    ids: &[usize],
    weak: &[bool],
    surf: &Surfaces,
    salience: &[f32],
) -> Vec<f64> {
    // Link only corners shared in both spaces. Identical UVs alone can be
    // metres apart. Quantisation joins duplicated vertices along a smooth seam.
    let mut at = std::collections::HashMap::new();
    let mut link: Vec<_> = (0..d.len()).collect();
    fn root(link: &mut [usize], mut i: usize) -> usize {
        while link[i] != i {
            link[i] = link[link[i]];
            i = link[i];
        }
        i
    }
    for &i in ids {
        if weak[i] {
            continue;
        }
        for (p, uv) in d.p[i].iter().zip(d.uv[i]) {
            let key = (
                (p * 10000.).round().as_ivec3(),
                (uv * 100000.).round().as_ivec2(),
            );
            if let Some(&j) = at.get(&key) {
                let a = root(&mut link, i);
                let b = root(&mut link, j);
                link[a.max(b)] = a.min(b);
            } else {
                at.insert(key, i);
            }
        }
    }
    drop(at);
    let mut area = vec![0.; d.len()];
    for &i in ids {
        if !weak[i] {
            let exposed = salience[i] / surf.sal[i].max(f32::EPSILON);
            area[root(&mut link, i)] += surf.area[i] * exposed.clamp(0., 1.) as f64;
        }
    }
    for &i in ids {
        area[i] = area[root(&mut link, i)];
    }
    area
}

impl<'a> Texture<'a> {
    pub fn new(
        d: &'a Mesh,
        surf: &Surfaces,
        names: &[String],
        size: [u32; 2],
        decal: bool,
        grouped: bool,
    ) -> Result<Self> {
        Self::build(d, surf, names, size, decal, grouped, None)
    }
    pub fn skin(
        d: &'a Mesh,
        surf: &Surfaces,
        names: &[String],
        size: [u32; 2],
        salience: &[f32],
    ) -> Result<Self> {
        Self::build(d, surf, names, size, false, true, Some(salience))
    }
    fn build(
        d: &'a Mesh,
        surf: &Surfaces,
        names: &[String],
        size: [u32; 2],
        decal: bool,
        grouped: bool,
        salience: Option<&[f32]>,
    ) -> Result<Self> {
        let [w, h] = size;
        if w == 0 || h == 0 || w > 8192 || h > 8192 {
            return Err(Error::Size);
        }
        let uv = if decal { &d.uv1 } else { &d.uv };
        let allowed: Vec<_> = d.mats.iter().map(|m| names.contains(m)).collect();
        let mut ids: Vec<_> = (0..uv.len())
            .filter(|&i| allowed[d.mat[i] as usize] && uv[i].iter().all(|v| v.is_finite()))
            .collect();
        let weak = if grouped {
            weak(d, surf, uv, &ids)
        } else if d.hidden.is_empty() {
            vec![false; d.len()]
        } else {
            d.hidden.clone()
        };
        let mut shown = vec![];
        if grouped && salience.is_none() && ids.iter().any(|&i| weak[i]) {
            shown.resize((w * h) as usize, false);
            for &i in &ids {
                if !weak[i] {
                    raster(uv[i], size, |j, _| shown[j] = true)
                }
            }
        }
        if decal {
            ids.retain(|&i| {
                uv[i]
                    .iter()
                    .all(|v| v.min_element() > -0.01 && v.max_element() < 1.01)
            })
        }
        let mut t = Self {
            size,
            uv,
            ids,
            weak,
            shown,
            owners: vec![],
        };
        if let Some(weights) = salience {
            t.prefer_exterior(d, surf, weights);
        }
        Ok(t)
    }
    /// Resolve overlapping charts once, before projecting the four groups. A
    /// hidden equipment face should not overwrite a larger exterior panel,
    /// even when the two projections end up in different colour groups.
    fn prefer_exterior(&mut self, d: &Mesh, surf: &Surfaces, salience: &[f32]) {
        let area = exterior_area(d, &self.ids, &self.weak, surf, salience);
        let len = (self.size[0] * self.size[1]) as usize;
        let mut best = vec![u32::MAX; len];
        self.owners = vec![None; len.div_ceil(BLOCK)];
        for &i in &self.ids {
            if self.weak[i] {
                continue;
            }
            raster(self.uv[i], self.size, |k, _| {
                let j = best[k] as usize;
                if j == u32::MAX as usize {
                    best[k] = i as u32;
                } else if (area[i] - area[j]).abs() > 1e-6 && separate(d.p[i], d.p[j]) {
                    if area[i] > area[j] {
                        best[k] = i as u32;
                    }
                    self.owners[k / BLOCK].get_or_insert_with(|| Box::new([u32::MAX; BLOCK]))
                        [k % BLOCK] = best[k];
                }
            });
        }
        // Reuse the owner raster to suppress hidden faces in all four groups.
        if self.ids.iter().any(|&i| self.weak[i]) {
            self.shown = best.into_iter().map(|v| v != u32::MAX).collect();
        }
    }
    fn allows(&self, k: usize, i: usize) -> bool {
        self.owners
            .get(k / BLOCK)
            .and_then(Option::as_ref)
            .is_none_or(|b| {
                let owner = b[k % BLOCK];
                owner == u32::MAX || owner == i as u32
            })
    }
    pub fn samples(&self, d: &Mesh, surf: &Surfaces, group: Option<u8>) -> Vec<Sample> {
        let mut order: Vec<_> = self
            .ids
            .iter()
            .copied()
            .filter(|&i| group.is_none_or(|g| surf.group[i] == g))
            .collect();
        if order.is_empty() {
            return vec![];
        }
        order.sort_by_key(|&i| (!self.weak[i], (surf.sal[i] * 2.) as u8));
        let [w, h] = self.size;
        // Disjoint row bands keep the stable winner order even at UV wraps.
        let mut bins = vec![Vec::new(); (h as usize).div_ceil(BLOCK)];
        for &i in &order {
            let [a, b, c] = screen(self.uv[i], self.size);
            let lo = (a.y.min(b.y).min(c.y) - 0.5).floor() as i32;
            let hi = (a.y.max(b.y).max(c.y) + 0.5).ceil() as i32;
            if lo >= 0 && hi < h as i32 {
                for bin in &mut bins[lo as usize / BLOCK..=hi as usize / BLOCK] {
                    bin.push(i)
                }
            } else {
                for bin in &mut bins {
                    bin.push(i)
                }
            }
        }
        let bands: Vec<_> = bins
            .into_par_iter()
            .enumerate()
            .map(|(j, bin)| {
                let lo = j * BLOCK;
                let hi = (lo + BLOCK).min(h as usize);
                let mut local = Winners::new((hi - lo) * w as usize);
                for i in bin {
                    band(self.uv[i], self.size, lo as i32..hi as i32, |k, v| {
                        if (!self.weak[i] || self.shown.is_empty() || !self.shown[k])
                            && self.allows(k, i)
                        {
                            local.put(k - lo * w as usize, i, v, true)
                        }
                    })
                }
                local
            })
            .collect();
        let mut winners = Winners {
            blocks: Vec::with_capacity((w * h) as usize / BLOCK + 1),
            count: 0,
        };
        for b in bands {
            winners.count += b.count;
            winners.blocks.extend(b.blocks)
        }
        let mut got = vec![false; d.len()];
        for &(i, _) in winners.blocks.iter().flatten().flat_map(|b| b.iter()) {
            if i != u32::MAX {
                got[i as usize] = true
            }
        }
        // The narrow strip between Hornet nose gear doors may miss every centre.
        order.retain(|&i| !self.weak[i] && !got[i] && surf.area[i] > 5e-6);
        order.sort_by(|&a, &b| surf.area[b].total_cmp(&surf.area[a]));
        for f in order {
            let t = screen(self.uv[f], self.size);
            let mut i = 0;
            let mut len = -1.;
            for e in 0..3 {
                let l = t[e].distance(t[(e + 1) % 3]);
                if l > len {
                    i = e;
                    len = l
                }
            }
            if len >= 2. * w as f64 {
                continue;
            }
            let count = (2. * len) as usize + 2;
            for j in 0..count {
                let a = (j as f64 + 0.5) / count as f64;
                let mut weights = [0.1; 3];
                weights[i] = 0.9 * (1. - a);
                weights[(i + 1) % 3] = 0.9 * a;
                let [u, v, z] = weights;
                let q = (u * t[0] + v * t[1] + z * t[2]).floor().as_ivec2();
                let k = (q.y.rem_euclid(h as i32) * w as i32 + q.x.rem_euclid(w as i32)) as usize;
                if self.allows(k, f) {
                    winners.put(k, f, [u as f32, v as f32], false)
                }
            }
        }
        winners.samples()
    }
}
#[test]
fn wrap_and_shared_edge() {
    let mut hits = vec![];
    raster([Vec2::X, Vec2::new(2., 0.), Vec2::ONE], [2, 2], |j, _| {
        hits.push(j)
    });
    assert_eq!(hits, [0, 2, 3]);
}

#[test]
fn disputed_texels_prefer_exposed_area_across_groups() {
    let face = [Vec3::ZERO, Vec3::X, Vec3::Y];
    let mut d = Mesh {
        p: vec![face, face.map(|v| v + 3. * Vec3::X)],
        uv: vec![[Vec2::ZERO, Vec2::X, Vec2::Y]; 2],
        mat: vec![0, 0],
        mats: vec!["skin".into()],
        ..Default::default()
    };
    let mut s = Surfaces {
        area: vec![0.5, 0.5],
        n: vec![Vec3::Z; 2],
        sal: vec![3., 4.],
        group: vec![0, 1],
        fin: vec![false; 2],
    };
    let winner = |d: &Mesh, s: &Surfaces| {
        let t = Texture::skin(d, s, &d.mats, [8, 8], &[3., 0.4]).unwrap();
        [0, 1].map(|g| !t.samples(d, s, Some(g)).is_empty())
    };
    assert_eq!(winner(&d, &s), [true, false]);
    d.p[1] = face.map(|v| v + 0.1 * Vec3::Z);
    assert_eq!(winner(&d, &s), [true, true]);
    d.p[1] = face.map(|v| v + 3. * Vec3::X);
    d.hidden = vec![true, false];
    assert_eq!(winner(&d, &s), [false, true]);
    d.hidden.clear();
    s.group[1] = 0;
    let t = Texture::skin(&d, &s, &d.mats, [8, 8], &[3., 0.4]).unwrap();
    assert!(t.samples(&d, &s, Some(0)).iter().all(|r| r.face == 0));
}
