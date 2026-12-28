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
const SHARED: u32 = 1 << 31;

pub struct Texture<'a> {
    pub uv: &'a [[Vec2; 3]],
    pub size: [u32; 2],
    pub ids: Vec<usize>,
    weak: Vec<bool>,
    shown: Vec<bool>,
    local: Vec<bool>,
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

#[derive(Clone, Copy, Default)]
struct Footprint {
    area: f64,
    uv: f64,
    centroid: Vec3,
    root: u32,
}
impl Footprint {
    fn density(self) -> f64 {
        self.area / self.uv.max(1e-12)
    }
    // Resolve copies using chart statistics. A triangle near a bend can be
    // offset from the other side even when the charts are exact mirrors.
    fn beats(self, other: Self, multiple: bool, same_part: bool, lower: bool) -> Option<bool> {
        let (a, b) = (self, other);
        let d = a.centroid - b.centroid;
        let lateral = d.x * d.x + d.z * d.z < 0.2 * 0.2 && d.y.abs() > 0.2;
        let offset = lateral && ((a.centroid.y + b.centroid.y) * 0.5).abs() > 0.2;
        let opposite = a.centroid.y * b.centroid.y < 0.;
        let ratio = a.uv.min(b.uv) / a.uv.max(b.uv).max(1e-12);
        let repeated = ratio >= 1. / 1.001;
        let comparable = ratio >= 2. / 3.;
        let similar = a.area.min(b.area) >= 0.875 * a.area.max(b.area);
        let panel = a.area.min(b.area) > 0.2 * 0.2;
        let diagonal = d.x.abs() > 0.2 && d.z.abs() > 0.2;
        let (x, y) = (a.density(), b.density());
        let strong = x.max(y) > x.min(y) * 1.125;
        let copies = panel
            && !multiple
            && offset
            && (repeated || opposite && a.centroid.y.abs().min(b.centroid.y.abs()) > 0.2);
        let stacked = panel
            && !multiple
            && !similar
            && diagonal
            && a.area.max(b.area) <= 4. * a.area.min(b.area)
            && (0.25..=0.75).contains(&ratio);
        let fitting = !panel
            && same_part
            && !multiple
            && diagonal
            && d.y.abs() < 0.2
            && similar
            && ratio > 0.875
            && !repeated;
        if !strong && (copies && similar || stacked || fitting) {
            return None;
        }
        // Compare the exposed area per texel for repeated fittings. A tiny
        // compressed insert cannot displace a complete panel.
        let array = !panel
            && multiple
            && !repeated
            && comparable
            && (lateral && (!same_part || offset) && a.area.min(b.area) > 0.1 * 0.1
                || !same_part
                    && opposite
                    && similar
                    && ratio > 0.875
                    && !strong
                    && d.x.abs() > 0.2
                    && d.y.abs() > 0.2
                    && d.z.abs() < 0.2);
        // Keep the complete top chart across cut-outs. Both lower projections
        // must agree before a denser partial chart can take the overlap.
        if stacked || copies && !similar && comparable && lower || array {
            (x.max(y) > x.min(y) * 1.001).then_some(x > y)
        } else {
            Some(a.area > b.area)
        }
    }
}

fn footprints(
    d: &Mesh,
    ids: &[usize],
    weak: &[bool],
    surf: &Surfaces,
    salience: &[f32],
) -> Vec<Footprint> {
    // Link only corners shared in both spaces. Identical UVs alone can be
    // metres apart. Quantisation joins duplicated vertices along a smooth seam.
    let mut at = std::collections::HashMap::with_capacity(ids.len() / 2);
    // Adjacent faces usually reuse exact corners. Cache only exact matches,
    // leaving seams and collisions to the quantised lookup.
    let mut recent = [None; 256];
    let mut link: Vec<_> = (0..ids.len()).collect();
    fn root(link: &mut [usize], mut i: usize) -> usize {
        while link[i] != i {
            link[i] = link[link[i]];
            i = link[i];
        }
        i
    }
    for (id, &i) in ids.iter().enumerate() {
        if weak[i] {
            continue;
        }
        for (p, uv) in d.p[i].iter().zip(d.uv[i]) {
            let index = (p.x.to_bits() ^ uv.x.to_bits().rotate_right(5) ^ uv.y.to_bits()) as u8;
            let slot = &mut recent[index as usize];
            let j = match *slot {
                Some((pos, tex, j)) if *p == pos && uv == tex => j,
                _ => {
                    let key = (
                        (p * 10000.).round().as_ivec3(),
                        (uv * 100000.).round().as_ivec2(),
                    );
                    let j = *at.entry(key).or_insert(id);
                    *slot = Some((*p, uv, j));
                    j
                }
            };
            if id != j {
                let a = root(&mut link, id);
                let b = root(&mut link, j);
                link[a.max(b)] = a.min(b);
            }
        }
    }
    drop(at);
    let mut chart = vec![Footprint::default(); ids.len()];
    for (id, &i) in ids.iter().enumerate() {
        if !weak[i] {
            let exposed = salience[i] / surf.sal[i].max(f32::EPSILON);
            let k = root(&mut link, id);
            let [a, b, c] = d.uv[i].map(|v| v.as_dvec2());
            chart[k].uv += (b - a).perp_dot(c - a).abs() * 0.5;
            let area = surf.area[i] * exposed.clamp(0., 1.) as f64;
            let [p, q, r] = d.p[i];
            chart[k].centroid += (p + q + r) * (area / 3.) as f32;
            chart[k].area += area;
        }
    }
    for id in 0..ids.len() {
        let k = root(&mut link, id);
        if id == k {
            chart[k].root = k as u32;
            let area = chart[k].area.max(1e-12) as f32;
            chart[k].centroid /= area;
        } else {
            chart[id] = chart[k];
        }
    }
    chart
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
            local: vec![],
            owners: vec![],
        };
        if let Some(weights) = salience {
            t.prefer_exterior(d, surf, weights);
            t.local = t.local_tiles(d);
        }
        Ok(t)
    }
    /// Resolve overlapping charts once, before projecting the four groups. A
    /// hidden equipment face should not overwrite an exterior panel,
    /// even when the two projections end up in different colour groups.
    fn prefer_exterior(&mut self, d: &Mesh, surf: &Surfaces, salience: &[f32]) {
        let chart = footprints(d, &self.ids, &self.weak, surf, salience);
        let len = (self.size[0] * self.size[1]) as usize;
        let mut best = vec![u32::MAX; len];
        self.owners = vec![None; len.div_ceil(BLOCK)];
        for (id, &i) in self.ids.iter().enumerate() {
            if self.weak[i] {
                continue;
            }
            raster(self.uv[i], self.size, |k, _| {
                let prior = best[k];
                if prior == u32::MAX {
                    best[k] = id as u32;
                    return;
                }
                let j = (prior & !SHARED) as usize;
                if !separate(d.p[i], d.p[self.ids[j]]) {
                    return;
                }
                best[k] |= SHARED;
                let (a, b) = (chart[id], chart[j]);
                if (a.area - b.area).abs() <= 1e-6 {
                    return;
                }
                let slot = &mut self.owners[k / BLOCK]
                    .get_or_insert_with(|| Box::new([u32::MAX; BLOCK]))[k % BLOCK];
                // Both triangles at a shared edge can rasterize the same pixel.
                // Remember an undecided chart so it cannot break its own tie.
                if *slot == a.root | SHARED {
                    return;
                }
                let multiple = prior & SHARED != 0;
                let same = d.part.get(i) == d.part.get(self.ids[j]);
                let lower = surf.group[i] & surf.group[self.ids[j]] & 1 != 0;
                let Some(first) = a.beats(b, multiple, same, lower) else {
                    if !multiple {
                        *slot = a.root | SHARED;
                    }
                    return;
                };
                let winner = if first { id } else { j };
                best[k] = winner as u32 | SHARED;
                *slot = self.ids[winner] as u32;
            });
        }
        // Reuse the owner raster to suppress hidden faces in all four groups.
        if self.ids.iter().any(|&i| self.weak[i]) {
            self.shown = best.into_iter().map(|v| v != u32::MAX).collect();
        }
    }
    // A 35 mm nearest hit stays inside 20 cm for every face using this tile.
    // Bound the affine map of each cell and intersect with the face bounds.
    fn local_tiles(&self, d: &Mesh) -> Vec<bool> {
        let [w, h] = self.size.map(|n| n.min(256) as i32);
        let mut bounds = vec![(Vec3::INFINITY, Vec3::NEG_INFINITY); (w * h) as usize];
        for &i in &self.ids {
            let [a, b, c] = screen(self.uv[i], [w as u32, h as u32]).map(|p| p.as_vec2());
            let low = a.min(b).min(c).floor().as_ivec2();
            let high = a.max(b).max(c).floor().as_ivec2();
            let e = b - a;
            let f = c - a;
            let det = e.perp_dot(f);
            let [o, p, q] = d.p[i];
            let lo = o.min(p).min(q);
            let hi = o.max(p).max(q);
            let dx = ((p - o) * f.y - (q - o) * e.y) / det;
            let dy = ((q - o) * e.x - (p - o) * f.x) / det;
            let span = (dx.abs() + dy.abs()) * 0.5;
            let wraps = high.x.saturating_sub(low.x) >= w || high.y.saturating_sub(low.y) >= h;
            for y in low.y..=high.y.min(low.y.saturating_add(h - 1)) {
                let row = y.rem_euclid(h) * w;
                for x in low.x..=high.x.min(low.x.saturating_add(w - 1)) {
                    let (min, max) = if !wraps && det.abs() > 1e-12 {
                        let center = o + dx * (x as f32 + 0.5 - a.x) + dy * (y as f32 + 0.5 - a.y);
                        (lo.max(center - span), hi.min(center + span))
                    } else {
                        (lo, hi)
                    };
                    let (l, r) = &mut bounds[(row + x.rem_euclid(w)) as usize];
                    *l = l.min(min);
                    *r = r.max(max);
                }
            }
        }
        bounds
            .into_iter()
            .map(|(lo, hi)| lo.distance_squared(hi) <= 0.16 * 0.16)
            .collect()
    }

    /// Whether all faces in this texel lie in a single compact neighbourhood.
    pub fn local(&self, px: u32) -> bool {
        let [w, h] = self.size;
        let [cols, rows] = self.size.map(|n| n.min(256));
        let (x, y) = (px % w, px / w);
        // A boundary can cut a texel on non-power-of-two textures.
        if x * cols % w + cols > w || y * rows % h + rows > h {
            return false;
        }
        let index = (y * rows / h) * cols + x * cols / w;
        self.local.get(index as usize).copied().unwrap_or(false)
    }
    fn allows(&self, k: usize, i: usize) -> bool {
        self.owners
            .get(k / BLOCK)
            .and_then(Option::as_ref)
            .is_none_or(|b| {
                let owner = b[k % BLOCK];
                owner & SHARED != 0 || owner == i as u32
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

#[test]
fn shared_texel_uses_exterior_footprint_not_chart_extent() {
    let face = [Vec3::ZERO, Vec3::X, Vec3::Y];
    let mut d = Mesh {
        p: vec![
            face,
            face.map(|v| v + Vec3::splat(3.)),
            [Vec3::X, Vec3::X + Vec3::Y, Vec3::Y],
        ],
        uv: vec![[Vec2::ZERO, Vec2::X, Vec2::Y]; 3],
        mat: vec![0; 3],
        mats: vec!["skin".into()],
        ..Default::default()
    };
    d.uv[2] = [Vec2::X, Vec2::ONE, Vec2::Y];
    let mut s = Surfaces {
        area: vec![0.5; 3],
        n: vec![Vec3::Z; 3],
        sal: vec![1.; 3],
        group: vec![0, 1, 0],
        fin: vec![false; 3],
    };
    let picks = |d: &Mesh, s: &Surfaces| {
        let t = Texture::skin(d, s, &d.mats, [8, 8], &s.sal).unwrap();
        [0, 1].map(|group| t.samples(d, s, Some(group)).iter().any(|p| p.px == 56))
    };
    assert_eq!(picks(&d, &s), [true, true]);
    s.area[1] = 0.51;
    assert_eq!(picks(&d, &s), [true, true]);
    s.area[1] = 0.8;
    assert_eq!(picks(&d, &s), [false, true]);
}

#[test]
fn repeated_parts_keep_the_side_vote_for_lateral_copies() {
    let face = [Vec3::ZERO, Vec3::X, Vec3::Y];
    let mut d = Mesh {
        p: vec![face, face.map(|v| v + Vec3::Y * 3.)],
        uv: vec![[Vec2::ZERO, Vec2::X, Vec2::Y]; 2],
        mat: vec![0, 0],
        mats: vec!["skin".into()],
        ..Default::default()
    };
    let s = Surfaces {
        area: vec![0.5; 2],
        n: vec![Vec3::Z; 2],
        sal: vec![1.; 2],
        group: vec![0, 2],
        fin: vec![false; 2],
    };
    let exposed = |d: &Mesh, weights: &[f32]| {
        let t = Texture::skin(d, &s, &d.mats, [8, 8], weights).unwrap();
        [0, 2].map(|g| !t.samples(d, &s, Some(g)).is_empty())
    };
    assert_eq!(exposed(&d, &[0.95, 1.]), [true, true]);
    d.p[1] = face.map(|v| v + Vec3::X * 3.);
    assert_eq!(exposed(&d, &[0.95, 1.]), [false, true]);
    assert_eq!(exposed(&d, &[1., 1.]), [true, true]);
    d.p[0] = face.map(|v| v + 3. * Vec3::Y);
    d.p[1] = d.p[0].map(|v| Vec3::new(v.x, -v.y, v.z));
    assert_eq!(exposed(&d, &[0.95, 1.]), [false, true]);
}
#[test]
fn tiny_compressed_insert_cannot_take_a_panel() {
    let face = [Vec3::ZERO, Vec3::X, Vec3::Y];
    let tex = [Vec2::ZERO, Vec2::X, Vec2::Y];
    let d = Mesh {
        p: vec![face, face.map(|v| v * 0.1 + Vec3::X * 3.)],
        uv: vec![tex, tex.map(|uv| uv * 0.05)],
        mat: vec![0; 2],
        mats: vec!["skin".into()],
        ..Default::default()
    };
    let s = Surfaces {
        area: vec![0.5, 0.005],
        n: vec![Vec3::Z; 2],
        sal: vec![1.; 2],
        group: vec![0, 1],
        fin: vec![false; 2],
    };
    let t = Texture::skin(&d, &s, &d.mats, [64, 64], &s.sal).unwrap();
    assert!(t.samples(&d, &s, Some(1)).is_empty());
    assert!(t.samples(&d, &s, Some(0)).iter().any(|p| p.px == 4032));
}

#[test]
fn a_third_pylon_breaks_a_two_side_tie() {
    let face = [Vec3::ZERO, Vec3::X, Vec3::Y];
    let d = Mesh {
        p: (0..3)
            .map(|i| face.map(|v| v + Vec3::Y * (i as f32 * 3.)))
            .collect(),
        uv: vec![[Vec2::ZERO, Vec2::X, Vec2::Y]; 3],
        mat: vec![0; 3],
        mats: vec!["skin".into()],
        ..Default::default()
    };
    let s = Surfaces {
        area: vec![0.5; 3],
        n: vec![Vec3::Z; 3],
        sal: vec![1.; 3],
        group: vec![0, 2, 1],
        fin: vec![false; 3],
    };
    let t = Texture::skin(&d, &s, &d.mats, [8, 8], &[0.98, 0.95, 1.]).unwrap();
    assert_eq!(
        [0, 1, 2].map(|g| !t.samples(&d, &s, Some(g)).is_empty()),
        [false, true, false]
    );
}

#[test]
fn shared_corners_survive_exact_cache_collisions_and_rounded_seams() {
    let p = [Vec3::ZERO, Vec3::X, Vec3::Y];
    let t = [Vec2::ZERO, Vec2::X, Vec2::Y];
    let d = Mesh {
        p: vec![
            p,
            p.map(|v| v + 4. * Vec3::X),
            p,
            p.map(|v| v + 1e-6 * Vec3::X),
        ],
        uv: vec![t; 4],
        ..Default::default()
    };
    let s = Surfaces {
        area: vec![0.5; 4],
        n: vec![Vec3::Z; 4],
        sal: vec![1.; 4],
        group: vec![0; 4],
        fin: vec![false; 4],
    };
    let v = footprints(&d, &[0, 1, 2, 3], &[false; 4], &s, &s.sal);
    assert_eq!(
        v.iter().map(|x| x.area).collect::<Vec<_>>(),
        [1.5, 0.5, 1.5, 1.5]
    );
}

#[test]
fn wrapped_distant_faces_block_local_recovery() {
    let face = [Vec3::ZERO, Vec3::X * 0.08, Vec3::Y * 0.08];
    let uv = [Vec2::ZERO, Vec2::X * 0.5, Vec2::Y * 0.5];
    let mut d = Mesh {
        p: vec![face, face],
        uv: vec![uv, uv.map(|p| p + Vec2::X)],
        mat: vec![0, 0],
        mats: vec!["skin".into()],
        ..Default::default()
    };
    let surf = Surfaces {
        area: vec![0.0032; 2],
        n: vec![Vec3::Z; 2],
        sal: vec![1.; 2],
        group: vec![0, 1],
        fin: vec![false; 2],
    };
    let local = |mesh: &Mesh| {
        Texture::skin(mesh, &surf, &mesh.mats, [8, 8], &surf.sal)
            .unwrap()
            .local(56)
    };
    assert!(local(&d));
    d.p[1] = face.map(|p| p + Vec3::Z);
    assert!(!local(&d));
}

#[test]
fn lateral_copy_uses_the_same_chart_centre_on_both_triangles() {
    let a = [Vec3::ZERO, Vec3::X, Vec3::Y];
    let b = [Vec3::X, Vec3::X + Vec3::Y, Vec3::Y];
    let shift = |p: Vec3| p + Vec3::Y * 3. + Vec3::Z * (p.y * 0.9 - 0.35);
    let d = Mesh {
        p: vec![a, b, a.map(shift), b.map(shift)],
        uv: vec![a, b, a, b]
            .into_iter()
            .map(|t| t.map(|v| v.truncate()))
            .collect(),
        mat: vec![0; 4],
        mats: vec!["skin".into()],
        ..Default::default()
    };
    let s = Surfaces {
        area: vec![0.5; 4],
        n: vec![Vec3::Z; 4],
        sal: vec![1.; 4],
        group: vec![0, 0, 1, 1],
        fin: vec![false; 4],
    };
    let t = Texture::skin(&d, &s, &d.mats, [8, 8], &[1., 1., 0.95, 0.95]).unwrap();
    for g in [0, 1] {
        assert_eq!(t.samples(&d, &s, Some(g)).len(), 64);
    }
}

#[test]
fn partial_lateral_copy_keeps_the_top_outline() {
    let complete = Footprint {
        area: 1.,
        uv: 1.,
        centroid: Vec3::Y,
        ..Default::default()
    };
    let partial = Footprint {
        area: 0.8,
        uv: 0.7,
        centroid: -2. * Vec3::Y,
        ..Default::default()
    };
    assert_eq!(partial.beats(complete, false, true, false), Some(false));
    assert_eq!(partial.beats(complete, false, true, true), Some(true));
    assert_eq!(partial.beats(complete, true, true, true), Some(false));
}

#[test]
fn fittings_use_density_only_for_separate_copies() {
    let a = Footprint {
        area: 0.025,
        uv: 0.8,
        centroid: Vec3::Y,
        ..Default::default()
    };
    let b = Footprint {
        area: 0.026,
        uv: 1.,
        centroid: -Vec3::Y,
        ..Default::default()
    };
    assert_eq!(a.beats(b, false, false, false), Some(false));
    assert_eq!(a.beats(b, true, false, false), Some(true));
    assert_eq!(a.beats(b, true, true, false), Some(false));
    let side = Footprint {
        centroid: b.centroid + Vec3::X,
        ..b
    };
    let diagonal = Footprint {
        uv: 0.96,
        area: 0.0256,
        ..a
    };
    assert_eq!(diagonal.beats(side, true, false, false), Some(true));
    assert_eq!(diagonal.beats(side, true, true, false), Some(false));
    let bracket = Footprint {
        uv: 0.98,
        centroid: b.centroid + Vec3::X + Vec3::Z,
        ..a
    };
    assert_eq!(bracket.beats(b, false, true, false), None);
    assert_eq!(bracket.beats(b, false, false, false), Some(false));
}
