use super::*;

// PCG64 state after NumPy default_rng(1). Keep its batch order for reproducible comparisons.
pub(super) struct Rng {
    state: u128,
    spare: Option<u32>,
}
impl Rng {
    pub fn new() -> Self {
        Self {
            state: 207833532711051698738587646355624148094,
            spare: None,
        }
    }
    fn next(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(47026247687942121848144207491837523525)
            .wrapping_add(194290289479364712180083596243593368443);
        ((self.state ^ (self.state >> 64)) as u64).rotate_right((self.state >> 122) as u32)
    }
    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn bounded(&mut self, n: u32) -> usize {
        loop {
            let u = self.spare.take().unwrap_or_else(|| {
                let x = self.next();
                self.spare = Some((x >> 32) as u32);
                x as u32
            });
            let m = u as u64 * n as u64;
            if (m as u32) >= n.wrapping_neg() % n {
                return (m >> 32) as usize;
            }
        }
    }
    fn subset(&mut self, p: &[Point]) -> Vec<Point> {
        let mut ids: Vec<_> = (0..p.len()).collect();
        for i in (p.len() - 12000..p.len()).rev() {
            ids.swap(i, self.bounded((i + 1) as u32));
        }
        ids[p.len() - 12000..].iter().map(|&i| p[i]).collect()
    }
}
pub(super) fn cross([a, b, c]: Tri) -> V {
    (b - a).cross(c - a)
}
pub(super) fn sample(
    ids: &[usize],
    tri: impl Fn(usize) -> Tri,
    n: usize,
    rng: &mut Rng,
) -> Result<(Vec<Point>, f64)> {
    let mut sum = 0.;
    let cum = ids
        .iter()
        .map(|&i| {
            sum += cross(tri(i)).length();
            sum
        })
        .collect::<Vec<_>>();
    if !sum.is_finite() || sum <= 0. {
        return Err(Error::Skin);
    }
    let mut p = (0..n)
        .map(|_| {
            let x = rng.uniform() * sum;
            let face = ids[cum.partition_point(|&a| a <= x).min(ids.len() - 1)];
            Point {
                p: V::ZERO,
                n: V::ZERO,
                face,
            }
        })
        .collect::<Vec<_>>();
    for q in &mut p {
        q.p.x = rng.uniform().sqrt()
    }
    for q in &mut p {
        let s = q.p.x;
        let r = rng.uniform();
        let [a, b, c] = tri(q.face);
        q.p = a + (b - a) * (s * (1. - r)) + (c - a) * (s * r);
        q.n = unit((b - a).cross(c - a));
    }
    Ok((p, sum / 2.))
}
pub(super) fn bounds(p: &[Point]) -> (V, V) {
    p.iter()
        .fold((V::MAX, V::MIN), |(lo, hi), q| (lo.min(q.p), hi.max(q.p)))
}

fn icp(p: &[Point], d: &[Point], tree: &Tree<3>, mut x: Xf, coarse: bool) -> Result<Xf> {
    let mut matches = vec![];
    let mut dist = vec![];
    for it in 0..if coarse { 15 } else { 60 } {
        p.par_iter()
            .with_min_len(512)
            .map(|v| {
                let (r, j) = tree.dist(x.at(v.p));
                (r, j, (x.r * v.n).dot(d[j].n).abs() > 0.7)
            })
            .collect_into_vec(&mut matches);
        dist.clear();
        dist.extend(matches.iter().filter(|m| m.2).map(|m| m.0));
        let cut = quantile(
            &mut dist,
            if coarse {
                0.8
            } else if it > 5 {
                0.85
            } else {
                0.95
            },
        );
        let pairs = p
            .iter()
            .zip(&matches)
            .filter(|(_, m)| m.2 && m.0 < cut)
            .map(|(a, m)| (a.p, d[m.1].p));
        x = if coarse {
            similar(pairs, 0.93, 1.07)
        } else {
            similar(pairs, 0.9, 1.1)
        }?;
    }
    Ok(x)
}
pub(super) fn start(w: &[Point], d: &[Point], rng: &mut Rng) -> Result<Xf> {
    let (a, b) = bounds(d);
    let (c, e) = bounds(w);
    let t = (a + b - c - e) * 0.5;
    let q = rng.subset(d);
    let p = rng.subset(w);
    let td = Tree::xyz(&q);
    // A Mi-24 rotor or a long probe can move the box centre. Score starts both ways.
    let shifts = [0., -0.8, 0.8, -1.6, 1.6]
        .into_iter()
        .flat_map(|x| [0., -0.5, 0.5].map(|z| t + V::new(x, 0., z)))
        .collect::<Vec<_>>();
    let best = shifts
        .par_iter()
        .map(|&t| {
            let x = icp(&p, &q, &td, Xf { t, ..Xf::ID }, true).ok()?;
            let tw = Tree::new(p.iter().map(|v| x.at(v.p).to_array()));
            let mut f: Vec<_> = p.iter().map(|v| td.dist(x.at(v.p)).0).collect();
            let mut b: Vec<_> = q.iter().map(|v| tw.dist(v.p).0).collect();
            Some((quantile(&mut f, 0.5) + quantile(&mut b, 0.5), x))
        })
        .collect::<Vec<_>>()
        .into_iter()
        .flatten()
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .ok_or(Error::Skin)?;
    icp(w, d, &Tree::xyz(d), best.1, false)
}
#[test]
fn numpy_seed() {
    let mut rng = Rng::new();
    assert_eq!(rng.uniform(), 0.5118216247002567);
    for _ in 1..480000 {
        rng.next();
    }
    let p: Vec<_> = (0..80000)
        .map(|face| Point {
            p: V::ZERO,
            n: V::ZERO,
            face,
        })
        .collect();
    assert_eq!(rng.subset(&p)[0].face, 79459);
    assert_eq!(rng.subset(&p)[0].face, 72367);
    assert_eq!(rng.uniform(), 0.7874348448104997);
}
