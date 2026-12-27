use super::*;
use spatial::*;
use std::collections::HashMap;
pub(crate) const OK: u8 = 1;
pub(crate) const OWN: u8 = 2;
pub(crate) const FP: u8 = 4;
pub(crate) const HOLE: u8 = 8;
pub(crate) const BAND: u8 = 16;
const CHANGED: u8 = 32;
pub(crate) struct Prep {
    pub hits: Vec<Hit>,
    pub flags: Vec<u8>,
    pub ends: Vec<(u32, Vec2, Vec2)>,
}
fn refined(m: &Rows) -> Vec<u8> {
    let g = m.g;
    let n = m.len();
    let loose = |i: usize| i < n && m.hit(i) && m.far[i] < 0.10 && m.dot[i].abs() > 0.35;
    let good = g.map(|p| {
        let i = m.row[p] as usize;
        (loose(i) && m.dot[i].abs() > 0.8) as u8
    });
    let candidate = g.map(|p| {
        let i = m.row[p] as usize;
        if !loose(i) {
            return 0;
        }
        if good[p] != 0 {
            return 1;
        }
        if m.dot[i].abs() < 0.8 && m.far[i] > 0.03 {
            return 0;
        }
        for j in g.window(p, 6).indices(g) {
            if good[j] == 0 {
                continue;
            }
            let x = (p % g.w).abs_diff(j % g.w);
            let y = (p / g.w).abs_diff(j / g.w);
            if 0.955 * x.max(y) as f32 + 0.4143 * x.min(y) as f32 <= 6. {
                return 0;
            }
        }
        1
    });
    drop(good);
    // Encode shut candidates with the keep decision instead of a full depth image.
    let mut keep = g.box_filter(
        15,
        |p| {
            let i = m.row[p] as usize;
            if loose(i) { [1., m.far[i]] } else { [0., 0.] }
        },
        |p, [cnt, d]| {
            if candidate[p] == 0 {
                return 0u8;
            }
            let i = m.row[p] as usize;
            let a = d / cnt.max(1.);
            if m.far[i] > a + 0.025 && m.far[i] > 2. * a {
                return 0;
            }
            if m.open[i] < 0.45 {
                return 2 * (m.open[i] >= 0.15 && m.far[i] < 0.008 && m.dot[i].abs() > 0.9) as u8;
            }
            1
        },
    );
    drop(candidate);
    if keep.contains(&2) {
        let c = g.close(&g.map(|i| keep[i] & 1), 20);
        for (x, y) in keep.iter_mut().zip(c) {
            if *x == 2 {
                *x = y;
            }
        }
    }
    let deep = m.mask(|i| keep[m.at(i)] != 0 && m.far[i] > 0.025);
    if deep.contains(&1) {
        let lab = g.cc(&m.mask(|i| deep[m.at(i)] != 0 || keep[m.at(i)] == 0));
        let rim = g.wide(&lab.ids, 4);
        let core = g.ero(&deep, 2);
        let mut sums = vec![[0f64; 6]; lab.boxes.len()];
        for i in 0..n {
            let p = m.at(i);
            if deep[p] != 0 {
                let s = &mut sums[lab.at(p)];
                s[0] += 1.;
                s[1] += m.open[i] as f64;
                if core[p] == 0 {
                    s[2] += 1.;
                    s[3] += m.far[i] as f64
                }
            } else if lab.at(p) == 0 && rim[p] > 0 {
                let s = &mut sums[rim[p] as usize];
                s[4] += 1.;
                s[5] += m.far[i] as f64
            }
        }
        for (p, x) in keep.iter_mut().enumerate() {
            if deep[p] != 0 {
                let [a, b, c, d, e, f] = sums[lab.at(p)];
                if a >= 30.
                    && e >= 30.
                    && a <= 0.25 * n as f64
                    && b < 0.8 * a
                    && d / c.max(1.) - f / e > 0.018
                {
                    *x = 0
                }
            }
        }
    }
    let far = g.map(|p| {
        let i = m.row[p] as usize;
        (i < n
            && m.hit(i)
            && (0.10..0.24).contains(&m.far[i])
            && m.dot[i].abs() > 0.9
            && m.open[i] >= 0.45) as u8
    });
    if far.contains(&1) {
        let a = g.cc(&far);
        if a.boxes.iter().any(|x| x.area >= 1500) {
            let near = g.wide(
                &g.map(|p| {
                    if keep[p] != 0 {
                        m.far[m.row[p] as usize]
                    } else {
                        0.
                    }
                }),
                3,
            );
            let mut count = vec![[0usize; 2]; a.boxes.len()];
            for (p, &v) in near.iter().enumerate() {
                if v > 0. && far[p] != 0 {
                    let c = &mut count[a.at(p)];
                    c[0] += 1;
                    c[1] += usize::from(v > 0.07)
                }
            }
            for (p, x) in keep.iter_mut().enumerate() {
                let k = a.at(p);
                let [s, d] = count[k];
                if a.boxes[k].area >= 1500 && s >= 30 && d * 5 >= s * 3 {
                    *x = 1
                }
            }
        }
    }
    keep
}
fn strip(m: &Rows, s: &Skins) -> Vec<u8> {
    let mut nose = Vec::new();
    for (i, h) in m.raw.iter().enumerate() {
        if !m.hit(i) {
            continue;
        }
        if skin(s, h.id).is_some_and(|t| !t.noses.is_empty() && t.noses[UV.repeat(h.uv)] != 0) {
            nose.push(i)
        }
    }
    if nose.is_empty() {
        return vec![0; m.g.len()];
    }
    let mut on = vec![false; m.len()];
    for &i in &nose {
        on[i] = true;
    }
    let hits: Vec<_> = (0..m.len()).filter(|&i| !on[i] && m.hit(i)).collect();
    let tree = Tree::new(&m.wt, nose.iter().copied());
    let near = nearby(&m.wt, &hits, &m.wt, &nose, 0.025);
    drop((hits, nose));
    let line: Vec<_> = near
        .par_iter()
        .filter_map(|&i| {
            let (d, j) = tree.near::<1>(m.wt[i], 0.025).first()?;
            let c = |k: usize| color(s, m.raw[k].id, m.raw[k].uv);
            let a = c(i);
            Some((
                i,
                (m.wt[i] / 0.05).floor().as_ivec3(),
                (a - c(j)).abs().max_element() < 0.08 || lum(a) < 0.11,
                if d < 0.008 { m.mult[i] as u32 } else { 0 },
            ))
        })
        .collect();
    let mut cells = HashMap::new();
    for &(_, p, yes, w) in &line {
        let a = cells.entry(p).or_insert([0u32; 2]);
        a[0] += w;
        a[1] += w * yes as u32
    }
    let mut more = vec![false; m.len()];
    let mut accepted = HashMap::new();
    for (i, p, yes, _) in line {
        if yes {
            more[i] = *accepted.entry(p).or_insert_with(|| {
                let (mut n, mut y) = (0, 0);
                for k in 0..27 {
                    if let Some([a, b]) =
                        cells.get(&(p + glam::IVec3::new(k / 9 - 1, k / 3 % 3 - 1, k % 3 - 1)))
                    {
                        n += a;
                        y += b
                    }
                }
                y * 5 > n * 4
            })
        }
    }
    let g = m.g;
    let near = g.dil(
        &g.map(|p| more.get(m.row[p] as usize).copied().unwrap_or(false) as u8),
        1,
    );
    g.map(|p| {
        let i = m.row[p] as usize;
        (i < m.len() && (on[i] || near[p] != 0 && m.hit(i))) as u8
    })
}
fn below(m: &Rows, s: &Scene, tex: &Skins, ids: &[usize], signed: bool) -> Vec<(usize, Hit)> {
    if ids.is_empty() {
        return vec![];
    }
    let r = if signed { 0.05 } else { 0.02 };
    let w = &s.below;
    let lo = ids
        .iter()
        .fold(Vec3::splat(f32::INFINITY), |a, &i| a.min(m.pos[i]))
        - Vec3::splat(r + 0.05);
    let hi = ids
        .iter()
        .fold(Vec3::splat(f32::NEG_INFINITY), |a, &i| a.max(m.pos[i]))
        + Vec3::splat(r + 0.05);
    let mut seed = 1u32;
    let mut rnd = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed as f32 / u32::MAX as f32
    };
    let mut pos = Vec::new();
    let mut hits = Vec::new();
    let mut normal = Vec::new();
    for (i, &[a, b, c]) in w.p.iter().enumerate() {
        let id = w.mat[i] as i16;
        let Some(t) = skin(tex, id) else { continue };
        if w.hidden[i] || a.max(b).max(c).cmplt(lo).any() || a.min(b).min(c).cmpgt(hi).any() {
            continue;
        }
        let [u, v, z] = w.uv[i];
        if t.attached_at((u + v + z) / 3.) > 0 {
            continue;
        }
        let n = (b - a).cross(c - a);
        let count = (n.length() / (2. * 0.008 * 0.008)).ceil().clamp(1., 4000.) as usize;
        for _ in 0..count {
            let (mut x, mut y) = (rnd(), rnd());
            if x + y > 1. {
                x = 1. - x;
                y = 1. - y
            }
            pos.push(a * (1. - x - y) + b * x + c * y);
            hits.push(Hit {
                uv: u * (1. - x - y) + v * x + z * y,
                id,
            });
            normal.push(n.normalize_or_zero())
        }
    }
    let tree = Tree::new(
        &pos,
        nearby(&pos, &(0..pos.len()).collect::<Vec<_>>(), &m.pos, ids, r),
    );
    ids.par_iter()
        .filter_map(|&i| {
            let q = tree.near::<16>(m.pos[i], r);
            let j = q.indices().find(|&j| {
                let d = normal[j].dot(m.normal(i));
                if signed { d > 0.9 } else { d.abs() > 0.7 }
            })?;
            Some((i, hits[j]))
        })
        .collect()
}
fn attached(m: &Rows, s: &Scene, tex: &Skins) -> Vec<(usize, Hit)> {
    let labels: Vec<_> = m
        .raw
        .iter()
        .enumerate()
        .map(|(i, h)| {
            if m.sure[i] {
                0
            } else {
                skin(tex, h.id).map_or(0, |t| {
                    let label = t.attached_at(h.uv);
                    if t.plain[label as usize] {
                        (h.id as u32) << 16 | label as u32
                    } else {
                        0
                    }
                })
            }
        })
        .collect();
    let a: Vec<_> = (0..m.len()).filter(|&i| labels[i] != 0).collect();
    if a.is_empty() {
        return Vec::new();
    }
    let skin: Vec<_> = (0..m.len())
        .filter(|&i| m.hit(i) && labels[i] == 0)
        .collect();
    let candidates: Vec<_> = skin
        .iter()
        .copied()
        .filter(|&i| m.lift[i] < -0.02)
        .collect();
    let ids = nearby(&m.pos, &candidates, &m.wt, &a, 0.30);
    if ids.is_empty() {
        return vec![];
    }
    let tree = Tree::new(
        &m.pos,
        skin.iter().copied().step_by((skin.len() / 400000).max(1)),
    );
    let proud: Vec<_> = ids
        .into_par_iter()
        .filter(|&i| {
            let q = tree.near_set::<64>(m.pos[i], 0.3);
            let mut v = [0.; 64];
            let mut n = 0;
            for j in q.indices() {
                if m.normal(i).dot(m.normal(j)) > 0.7 {
                    v[n] = m.lift[j];
                    n += 1;
                }
            }
            if n < 8 {
                return false;
            }
            let k = ((n - 1) as f32 * 0.75).round_ties_even() as usize;
            m.lift[i] < *v[..n].select_nth_unstable_by(k, f32::total_cmp).1 - 0.02
        })
        .collect();
    if proud.is_empty() {
        return vec![];
    }
    drop(tree);
    let tree = Tree::new(&m.pos, proud);
    let mut d = HashMap::new();
    for &i in &a {
        let v = tree
            .near::<1>(m.wt[i], 1.)
            .first()
            .map_or(f32::INFINITY, |x| x.0);
        d.entry(labels[i])
            .or_insert_with(Vec::new)
            .extend(std::iter::repeat_n(v, m.mult[i] as usize))
    }
    d.retain(|_, v| median(v) <= 0.25);
    let ids: Vec<_> = a
        .into_iter()
        .filter(|&i| d.contains_key(&labels[i]))
        .collect();
    let mut got = below(m, s, tex, &ids, false);
    if got.is_empty() {
        return got;
    }
    let targets: Vec<_> = got.iter().map(|&(i, _)| i).collect();
    let tree = Tree::new(&m.pos, nearby(&m.pos, &skin, &m.pos, &targets, 0.15));
    let mut parts = HashMap::new();
    for &(i, h) in &got {
        parts.entry(labels[i]).or_insert_with(Vec::new).push((i, h))
    }
    let mut keep = std::collections::HashSet::new();
    let mut light = HashMap::new();
    let c = |h: Hit| color(tex, h.id, h.uv);
    for (k, v) in parts {
        let v: Vec<_> = v.iter().step_by((v.len() / 4000).max(1)).collect();
        let normal = v
            .iter()
            .map(|&&(i, _)| m.normal(i))
            .sum::<Vec3>()
            .normalize_or_zero();
        let mut ring = std::collections::HashSet::new();
        for &&(i, _) in &v {
            ring.extend(
                tree.near::<4>(m.pos[i], 0.15)
                    .indices()
                    .filter(|&j| m.normal(j).dot(normal) > 0.7),
            )
        }
        if ring.len() > 20 {
            let center = med(&ring.into_iter().map(|j| c(m.raw[j])).collect::<Vec<_>>());
            let err = |own: bool| {
                (med(&v
                    .iter()
                    .map(|&&(i, h)| c(if own { m.raw[i] } else { h }))
                    .collect::<Vec<_>>())
                    - center)
                    .abs()
                    .element_sum()
                    / 3.
            };
            if err(false) > err(true) + 0.04 {
                keep.insert(k);
            }
            light.insert(k, center.max_element());
        }
    }
    let bright = |i: usize| light.get(&labels[i]).copied().unwrap_or(0.);
    let black = Tree::new(
        &m.pos,
        got.iter().filter_map(|&(i, h)| {
            let l = bright(i);
            (l > 0.15
                && c(h).max_element() < (0.35 * l).max(0.04)
                && c(m.raw[i]).max_element() > 0.6 * l.min(0.8))
            .then_some(i)
        }),
    );
    got.retain(|&(i, _)| {
        !keep.contains(&labels[i])
            && (bright(i) <= 0.15 || black.near::<1>(m.pos[i], 0.02).len() == 0)
    });
    got
}
pub(crate) fn prepare(m: &mut Rows, s: &Scene, tex: &Skins) -> Prep {
    if m.len() == 0 {
        return Prep {
            hits: Vec::new(),
            flags: Vec::new(),
            ends: Vec::new(),
        };
    }
    let st = strip(m, tex);
    let changes = attached(m, s, tex);
    m.wt = Vec::new();
    m.mult = Vec::new();
    m.sure = Vec::new();
    m.lift = Vec::new();
    let mut flags = vec![0; m.len()];
    for &(i, _) in &changes {
        flags[i] = OK | OWN | CHANGED
    }
    let good = refined(m);
    let mut hits = std::mem::take(&mut m.raw);
    for (i, h) in changes {
        hits[i] = h
    }
    m.open = Vec::new();
    m.far = Vec::new();
    let ring = if st.contains(&1) {
        m.g.dil(&st, 3)
    } else {
        st.clone()
    };
    let obl: Vec<_> = (0..m.len())
        .filter(|&i| {
            hits[i].id >= 0
                && good[m.at(i)] == 0
                && st[m.at(i)] == 0
                && flags[i] == 0
                && m.dot[i].abs() < 0.8
                && s.control[m.tri[i] as usize]
        })
        .collect();
    for (i, h) in below(m, s, tex, &obl, true) {
        hits[i] = h;
        flags[i] = OK | OWN | CHANGED
    }
    let mut src = Vec::with_capacity(m.len());
    let mut need = Vec::new();
    for (i, x) in flags.iter_mut().enumerate() {
        let p = m.at(i);
        if ring[p] == 0 && (good[p] != 0 || *x != 0) {
            *x = (*x & CHANGED) | OK | OWN;
            src.push(i)
        } else {
            *x = (*x & CHANGED) | (st[p] * BAND);
            if hits[i].id >= 0 {
                need.push(i)
            }
        }
    }
    drop(good);
    if need.is_empty() || src.is_empty() {
        return Prep {
            hits,
            flags,
            ends: Vec::new(),
        };
    }
    let rest = thin(m, &mut need);
    if src.len() > 400000 {
        src.retain(|&i| {
            let p = m.at(i);
            (p / m.g.w).is_multiple_of(2) && (p % m.g.w).is_multiple_of(2)
        })
    }
    let src = nearby(&m.pos, &src, &m.pos, &need, 0.15);
    if src.is_empty() {
        return Prep {
            hits,
            flags,
            ends: Vec::new(),
        };
    }
    let tree = Tree::new(&m.pos, spread::<false>(&m.pos, &src, 0.0015).0);
    let (unique, inv) = spread::<true>(&m.pos, &need, 0.0007);
    let changes: Vec<_> = need
        .par_iter()
        .enumerate()
        .filter_map(|(k, &i)| {
            let p = m.pos[i];
            let q = tree.near::<12>(m.pos[unique[inv[k]]], 0.15);
            let (da, j) = q.first()?;
            let a = hits[j];
            let dir = tangent(
                p - q.indices().map(|j| m.pos[j]).sum::<Vec3>() / q.len() as f32,
                m.normal(i),
            );
            let mut scales = [0.; 12];
            let mut size = 0;
            for v in q.indices().filter_map(|k| {
                let d = m.pos[k].distance(m.pos[j]);
                (d > 0.002 && hits[k].id == a.id).then(|| hits[k].uv.distance(a.uv) / d)
            }) {
                scales[size] = v;
                size += 1;
            }
            let scale = median(&mut scales[..size]);
            if scale.is_finite() {
                for step in STEPS {
                    if let Some((_, k)) = tree.near::<1>(p + dir * step, 0.008).first() {
                        let to = m.pos[k] - p;
                        if to.dot(dir) <= 0. {
                            continue;
                        }
                        let b = hits[k];
                        let d = da + to.length();
                        if b.id == a.id && b.uv.distance(a.uv) <= 2.5 * scale * d + 0.001 {
                            let uv = a.uv.lerp(b.uv, da / d.max(1e-9));
                            let free = ring[m.at(i)] != 0;
                            if free
                                || skin(tex, a.id).is_none_or(|t| {
                                    let island = |uv| t.island(uv);
                                    let l = island(uv);
                                    l != 0 && island(a.uv) == l && island(b.uv) == l
                                })
                            {
                                return Some((
                                    i,
                                    Hit { uv, id: a.id },
                                    OK | OWN | if free { FP } else { HOLE },
                                    free.then_some((a.uv, b.uv)),
                                ));
                            }
                        }
                        break;
                    }
                }
            }
            Some((i, a, OK | flags[i], None))
        })
        .collect();
    let mut ends = Vec::new();
    for (i, h, z, e) in changes {
        hits[i] = h;
        flags[i] = z | CHANGED;
        if let Some((a, b)) = e {
            ends.push((i as u32, a, b))
        }
    }
    for (i, j) in rest {
        if flags[j] & OK != 0 {
            hits[i] = hits[j];
            flags[i] = CHANGED
                | if flags[j] & OWN != 0 {
                    OK | OWN | if ring[m.at(i)] != 0 { FP } else { HOLE }
                } else {
                    OK | flags[i]
                }
        }
    }
    Prep { hits, flags, ends }
}

// The second projection regenerates raw hits in row order. Only overrides need storage.
pub(crate) struct Saved {
    pub len: usize,
    bytes: Vec<u8>,
}
impl Prep {
    pub fn store(self) -> Result<Saved> {
        let mut file = zstd::Encoder::new(Vec::new(), 1)?;
        file.write_all(&self.flags)?;
        for (flags, hits) in self.flags.chunks(65536).zip(self.hits.chunks(65536)) {
            let v: Vec<_> = flags
                .iter()
                .zip(hits)
                .filter(|(f, _)| **f & CHANGED != 0)
                .map(|(_, h)| [h.uv.x.to_bits(), h.uv.y.to_bits(), h.id as u32])
                .collect();
            file.write_all(bytemuck::cast_slice(&v))?;
        }
        let mut bytes = file.finish()?;
        bytes.shrink_to_fit();
        Ok(Saved {
            len: self.flags.len(),
            bytes,
        })
    }
}
impl Saved {
    pub fn restore(self, raw: &[Hit]) -> Result<Prep> {
        if self.len != raw.len() {
            return Err(Error::Input("projection size changed".into()));
        }
        let mut file = zstd::Decoder::new(&self.bytes[..])?;
        let mut flags = vec![0; self.len];
        file.read_exact(&mut flags)?;
        let mut hits = raw.to_vec();
        for (f, h) in flags.iter_mut().zip(&mut hits) {
            if *f & CHANGED != 0 {
                *f &= !CHANGED;
                let mut v = [0u32; 3];
                file.read_exact(bytemuck::cast_slice_mut(&mut v))?;
                *h = Hit {
                    uv: Vec2::new(f32::from_bits(v[0]), f32::from_bits(v[1])),
                    id: v[2] as i16,
                };
            }
        }
        Ok(Prep {
            flags,
            hits,
            ends: Vec::new(),
        })
    }
}
#[test]
fn overrides_round_trip() {
    let raw = Hit {
        uv: Vec2::ZERO,
        id: 4,
    };
    let moved = Hit {
        uv: Vec2::new(-0.5, 1.25),
        id: -1,
    };
    let p = Prep {
        hits: vec![raw, moved],
        flags: vec![OK, CHANGED | OWN],
        ends: vec![],
    };
    let q = p.store().unwrap().restore(&[raw, raw]).unwrap();
    assert_eq!(q.flags, [OK, OWN]);
    assert_eq!(q.hits[0].id, 4);
    assert_eq!(q.hits[1].id, -1);
    assert_eq!(q.hits[1].uv, moved.uv);
}
