use super::*;
use grid::Labels;

#[derive(Default)]
pub(crate) struct Layer {
    pub g: Grid,
    pub mask: Vec<u8>,
    pub cover: Vec<u8>,
    pub cols: [Vec<Color>; 4],
    pub flags: Vec<u8>,
    pub labels: Option<Labels>,
    pub bits: Vec<u8>,
    pub painted: Vec<bool>,
}
#[derive(Clone, Copy, Default)]
struct Sample {
    col: [Color; 4],
    mask: u8,
    cp: u32,
}
#[derive(Default)]
pub(crate) struct Vote {
    ti: usize,
    group: usize,
    w: f32,
    uv: Vec2,
    uv1: Vec2,
    density: f32,
    d: Sample,
    u: Sample,
    block: usize,
    on: bool,
}
impl Vote {
    fn target(&self) -> bool {
        self.d.mask & (1 << self.group) != 0
    }
    fn err(&self, s: Sample, k: usize) -> f32 {
        let a = self.d.col[self.group];
        let b = s.col[k];
        (0..3).map(|i| a[i].abs_diff(b[i]) as u32).sum::<u32>() as f32 / 3.
    }
    fn cost(&self, k: usize) -> f32 {
        if self.d.mask & (1 << k) == 0 {
            50.
        } else if self.target() && !self.on {
            self.err(self.d, k) * self.w
        } else {
            0.
        }
    }
}
fn pick(rank: [u8; 4], bits: u8) -> usize {
    rank.into_iter()
        .find(|&k| bits & (1 << k) != 0)
        .unwrap_or(0) as usize
}
const BASE: [u8; 4] = [0, 1, 2, 3];
impl Layer {
    pub fn components(&mut self, decal: bool) {
        let lab = self.g.cc(&self
            .g
            .map(|i| (self.mask[i].count_ones() >= if decal { 1 } else { 2 }) as u8));
        let mut bits = vec![0; lab.boxes.len()];
        for (i, &v) in self.mask.iter().enumerate() {
            bits[lab.at(i)] |= v
        }
        self.bits = bits;
        self.labels = Some(lab);
    }
    fn sample(&self, p: usize, off: u32) -> Sample {
        let cp = self.labels.as_ref().map_or(0, |l| l.ids[p]);
        Sample {
            mask: self.mask[p],
            cp: if cp == 0 { 0 } else { cp + off },
            col: std::array::from_fn(|k| self.cols[k].get(p).copied().unwrap_or_default()),
        }
    }
    pub fn collect(&self, s: &mut [Vote], ti: Option<usize>, off: u32) {
        s.par_iter_mut().for_each(|v| match ti {
            Some(k) if v.ti == k => v.d = self.sample(self.g.pixel(v.uv), off),
            None if v.density > 0. => {
                let p = self.g.pixel(v.uv1);
                v.u = self.sample(p, 0);
                v.block = (p / self.g.w / 16) * self.g.w.div_ceil(16) + p % self.g.w / 16
            }
            _ => (),
        })
    }
    pub fn rank_diffuse(&self, samples: Vec<(Vec2, u8, f32)>, times: &mut Times) -> Vec<[u8; 4]> {
        let mut votes: Vec<_> = samples
            .into_iter()
            .filter_map(|(uv, group, w)| {
                let p = self.g.pixel(uv);
                // A sole matching group has zero error in every ranking.
                if self.mask[p].count_ones() < 2 {
                    times.targets += usize::from(self.mask[p] == 1 << group);
                    return None;
                }
                Some(Vote {
                    group: group as usize,
                    w,
                    d: self.sample(p, 0),
                    ..Default::default()
                })
            })
            .collect();
        solve(&mut votes, &self.bits[1..], None, times).0
    }
    pub fn chosen(&self, rank: &[[u8; 4]]) -> (Rgb, Vec<u8>) {
        let known = self.g.map(|i| (self.mask[i] != 0) as u8);
        let pixels = self.g.map(|i| {
            if self.mask[i] == 0 {
                return [0; 3];
            }
            let cp = self.labels.as_ref().map_or(0, |l| l.at(i));
            self.cols[pick(if cp == 0 { BASE } else { rank[cp - 1] }, self.mask[i])][i]
        });
        (pic(self.g, pixels), known)
    }
    pub fn decal(self, blocks: &[u8]) -> Rgba {
        let g = self.g;
        let at = |p| blocks[(p / g.w / 16) * g.w.div_ceil(16) + p % g.w / 16] as usize;
        let on = g.map(|p| {
            let k = at(p);
            (k < 4 && self.mask[p] & (1 << k) != 0) as u8
        });
        if !on.contains(&1) {
            return Rgba {
                width: g.w as u32,
                height: g.h as u32,
                px: vec![[0; 4]; g.len()],
            };
        }
        let mut im = pic(
            g,
            g.map(|p| {
                if on[p] != 0 {
                    self.cols[at(p)][p]
                } else {
                    [0; 3]
                }
            }),
        );
        drop(self);
        holes::pull(&mut im, &on);
        Rgba {
            width: g.w as u32,
            height: g.h as u32,
            px: g.map(|p| {
                let [r, g, b] = im.px[p];
                [r, g, b, 255 * on[p]]
            }),
        }
    }
}
// A diffuse without a decal is final once that texture has been ranked.
pub(crate) struct Samples {
    pub joint: Vec<Vote>,
    pub diffuse: Vec<Vec<(Vec2, u8, f32)>>,
}
pub(crate) fn sample(s: &Scene, p: &Plan) -> Result<Samples> {
    let m = s.dcs;
    let tex: Vec<_> = m
        .mats
        .iter()
        .map(|n| p.textures.iter().rposition(|t| t.materials.contains(n)))
        .collect();
    let mut sum = 0.;
    let mut sel = Vec::new();
    for (i, &[a, b, c]) in m.p.iter().enumerate() {
        if let Some(t) = tex[m.mat[i] as usize] {
            let area = (b - a).cross(c - a).length();
            if area > 0. {
                sum += area as f64 * if m.hidden[i] { 0.02 } else { 1. };
                sel.push((sum, i, t, area))
            }
        }
    }
    if sel.is_empty() || p.samples > 10000000 {
        return Err(Error::Input(
            "check sample count and diffuse materials".into(),
        ));
    }
    let n = if p.samples == 0 { 3000000 } else { p.samples };
    let decal = m
        .mats
        .iter()
        .map(|v| p.decal.as_ref().is_some_and(|t| t.materials.contains(v)))
        .collect::<Vec<_>>();
    let mut triangle = geometry::Random::SEVEN;
    let mut radial = triangle;
    for _ in 0..n {
        radial.next();
    }
    let mut ratio = radial;
    for _ in 0..n {
        ratio.next();
    }
    let mut votes = Vec::with_capacity(if p.decal.is_some() { n } else { 0 });
    let mut diffuse = vec![Vec::new(); p.textures.len()];
    let mut densities = Vec::new();
    for _ in 0..n {
        let x = triangle.next() * sum;
        let (_, i, ti, area) = sel[sel.partition_point(|t| t.0 <= x).min(sel.len() - 1)];
        let r = radial.next().sqrt();
        let z = ratio.next();
        let mix = |[a, b, c]: [Vec2; 3]| {
            (a.as_dvec2() * (1. - r) + b.as_dvec2() * (r * (1. - z)) + c.as_dvec2() * (r * z))
                .as_vec2()
        };
        let mut v = Vote {
            ti,
            group: s.group[i] as usize,
            w: s.salience[i],
            uv: mix(m.uv[i]),
            ..Default::default()
        };
        if p.decal.is_none() {
            diffuse[ti].push((v.uv, s.group[i], v.w));
            continue;
        }
        if decal[m.mat[i] as usize]
            && let Some(&q) = m.uv1.get(i)
            && q.iter()
                .all(|v| v.is_finite() && v.min_element() > -0.01 && v.max_element() < 1.01)
        {
            v.uv1 = mix(q);
            v.density = (q[1] - q[0]).perp_dot(q[2] - q[0]).abs() / area.max(1e-9);
            densities.push(v.density)
        }
        votes.push(v)
    }
    let cut = median(&mut densities) * 0.1;
    for v in &mut votes {
        if v.density <= cut {
            v.density = 0.
        }
    }
    Ok(Samples {
        joint: votes,
        diffuse,
    })
}
fn total(x: f32) -> i64 {
    (x as f64 * 1048576.).round_ties_even() as i64
}
pub(crate) fn rank(s: &[Vote], valid: &[u8]) -> Vec<[u8; 4]> {
    let mut cost = vec![[0i64; 4]; valid.len()];
    for v in s {
        if v.d.cp > 0 {
            for (k, c) in cost[v.d.cp as usize - 1].iter_mut().enumerate() {
                *c += total(v.cost(k))
            }
        }
    }
    let mut order: Vec<_> = cost
        .iter()
        .zip(valid)
        .map(|(c, m)| {
            let mut o = BASE;
            o.sort_by_key(|&k| {
                if m & (1 << k) != 0 {
                    c[k as usize]
                } else {
                    i64::MAX
                }
            });
            o
        })
        .collect();
    let both = |m: u8| m & 3 != 0 && m & 12 != 0 && m & 5 != 0 && m & 10 != 0;
    let alternatives: Vec<_> = order
        .iter()
        .map(|&o| {
            let mut l = o;
            let mut r = o;
            l.sort_by_key(|x| x / 2);
            r.sort_by_key(|x| 1 - x / 2);
            [o, l, r]
        })
        .collect();
    let mut shown = vec![[0i64; 3]; valid.len()];
    for v in s {
        if v.d.cp == 0 {
            continue;
        }
        let i = v.d.cp as usize - 1;
        if !both(valid[i]) {
            continue;
        }
        for (k, o) in alternatives[i].iter().enumerate() {
            if let Some(x) = o.iter().map(|&g| v.cost(g as usize)).find(|&x| x < 50.) {
                shown[i][k] += total(x)
            }
        }
    }
    for (i, o) in order.iter_mut().enumerate() {
        if both(valid[i]) {
            let [now, l, r] = shown[i];
            if l.min(r) as f64 <= now as f64 * 1.05 + 1e-9 {
                *o = alternatives[i][if l <= r { 1 } else { 2 }]
            }
        }
    }
    order
}
#[derive(Default)]
struct Block {
    loss: [i64; 4],
    votes: [i64; 4],
    group: usize,
    good: i64,
    harm: i64,
    cost: i64,
    n: i64,
}
fn best(v: [i64; 4]) -> usize {
    (1..4).fold(0, |a, b| if v[b] > v[a] { b } else { a })
}
fn blocks(s: &[Vote], g: Grid, order: &[[u8; 4]]) -> Vec<u8> {
    let mut a: Vec<_> = (0..g.len()).map(|_| Block::default()).collect();
    let loss = |v: &Vote| {
        let k = pick(
            if v.d.cp > 0 {
                order[v.d.cp as usize - 1]
            } else {
                BASE
            },
            v.d.mask,
        );
        v.err(v.d, k) * v.w
    };
    for v in s {
        if v.target() && v.density > 0. && v.u.mask & (1 << v.group) != 0 {
            let b = &mut a[v.block];
            b.loss[v.group] += total(loss(v));
            b.votes[v.group] += 1
        }
    }
    for b in &mut a {
        b.group = best(b.loss)
    }
    for v in s {
        if v.target() && v.density > 0. {
            let b = &mut a[v.block];
            let k = b.group;
            let cost = if v.u.mask & (1 << k) != 0 {
                v.err(v.u, k)
            } else {
                50.
            } * v.w;
            let gain = total(loss(v) - cost);
            b.cost += total(cost);
            b.good += gain.max(0);
            b.harm += (-gain).max(0);
            b.n += 1
        }
    }
    let mut on = g.map(|i| {
        let b = &a[i];
        let k = b.group;
        (b.good > b.harm && b.votes[k] >= 6 && b.loss[k] > 20 * b.votes[k] * 1048576) as u8
    });
    let fat = g.dil(&on, 1);
    for (i, b) in a.iter_mut().enumerate() {
        if fat[i] > 0 && on[i] == 0 && b.cost <= 3 * 1048576 * b.n.max(1) {
            on[i] = 1;
            b.group = best(b.votes)
        }
    }
    let contested = g.cc(&g.map(|i| (on[i] != 0 && a[i].good < 4 * a[i].harm) as u8));
    let mut gain = vec![0i64; contested.boxes.len()];
    for (i, b) in a.iter().enumerate() {
        gain[contested.at(i)] += b.good - b.harm
    }
    let mut out = vec![255; g.len()];
    for k in 0..4 {
        let m = g.map(|i| {
            let l = contested.at(i);
            (on[i] != 0
                && a[i].group == k
                && (l == 0 || contested.boxes[l].area >= 150 && gain[l] > 0)) as u8
        });
        let c = g.labels(&g.close(&m, 1), false);
        for (i, x) in out.iter_mut().enumerate() {
            if *x == 255 && c.boxes[c.at(i)].area >= 24 {
                *x = k as u8
            }
        }
    }
    out
}
pub(crate) fn solve(
    s: &mut [Vote],
    valid: &[u8],
    decal: Option<Grid>,
    times: &mut Times,
) -> (Vec<[u8; 4]>, Vec<u8>) {
    let mut order = rank(s, valid);
    let mut choice = Vec::new();
    if let Some(g) = decal {
        let grid = Grid {
            w: g.w.div_ceil(16),
            h: g.h.div_ceil(16),
        };
        for it in 0..4 {
            if it != 0 {
                order = rank(s, valid)
            }
            choice = blocks(s, grid, &order);
            for v in &mut *s {
                let k = choice[v.block];
                v.on = v.target() && v.density > 0. && k < 4 && v.u.mask & (1 << k) != 0
            }
        }
    }
    for v in s {
        if v.target() {
            times.targets += 1;
            times.objective += if v.on {
                v.err(v.u, choice[v.block] as usize)
            } else {
                v.err(
                    v.d,
                    pick(
                        if v.d.cp == 0 {
                            BASE
                        } else {
                            order[v.d.cp as usize - 1]
                        },
                        v.d.mask,
                    ),
                )
            } as f64
        }
    }
    (order, choice)
}
#[test]
fn one_side() {
    let v = Vote {
        group: 2,
        w: 1.,
        d: Sample {
            cp: 1,
            mask: 15,
            col: [[30; 3], [30; 3], [0; 3], [0; 3]],
        },
        ..Default::default()
    };
    assert_eq!(rank(&[v], &[15])[0], [2, 3, 0, 1]);
}

#[test]
fn one_side_ignores_costs_at_or_above_miss() {
    let v = Vote {
        group: 2,
        w: 1.,
        d: Sample {
            cp: 1,
            mask: 15,
            col: [[180; 3], [180; 3], [0; 3], [0; 3]],
        },
        ..Default::default()
    };
    assert_eq!(rank(&[v], &[15])[0], BASE);
}
#[test]
fn decal_needs_a_whole_patch() {
    let g = Grid { w: 15, h: 15 };
    let mut votes = Vec::new();
    for y in 4..11 {
        for x in 4..11 {
            if y == 7 && x == 7 {
                continue;
            }
            for _ in 0..6 {
                votes.push(Vote {
                    group: 1,
                    w: 1.,
                    density: 1.,
                    block: y * g.w + x,
                    d: Sample {
                        mask: 3,
                        col: [[0; 3], [200; 3], [0; 3], [0; 3]],
                        cp: 1,
                    },
                    u: Sample {
                        mask: 2,
                        col: [[0; 3], [200; 3], [0; 3], [0; 3]],
                        cp: 0,
                    },
                    ..Default::default()
                })
            }
        }
    }
    let grid = blocks(&votes, g, &[BASE]);
    assert_eq!(grid.iter().filter(|&&x| x == 1).count(), 49);
    votes.truncate(6);
    assert!(blocks(&votes, g, &[BASE]).iter().all(|&x| x == 255));
}

#[test]
fn uncontested_votes_only_count_matching_targets() {
    let g = Grid { w: 2, h: 1 };
    let mut layer = Layer {
        g,
        mask: vec![1, 3],
        ..Default::default()
    };
    layer.cols[0] = vec![[20; 3]; 2];
    layer.cols[1] = vec![[220; 3]; 2];
    layer.components(false);
    let mut times = Times::default();
    let left = Vec2::new(0.25, 0.5);
    let right = Vec2::new(0.75, 0.5);
    let order = layer.rank_diffuse(
        vec![(left, 0, 1.), (left, 1, 1.), (right, 1, 1.)],
        &mut times,
    );
    assert_eq!(times.targets, 2);
    assert_eq!(times.objective, 0.);
    assert_eq!(order[0][0], 1);
}
