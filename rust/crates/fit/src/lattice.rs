use super::*;
use shape::Warp;
use solve::{Block, System};

fn key(p: V, n: V) -> [f64; 6] {
    [p.x, p.y, p.z, n.x * 0.35, n.y * 0.35, n.z * 0.35]
}
fn index([a, b, c]: [usize; 3], n: [usize; 3]) -> usize {
    (a * n[1] + b) * n[2] + c
}

// The Mirage F1 fin needs its rare leading-edge samples to count as well as the sides.
fn rarity(p: &[Point], w: &Warp) -> Vec<f64> {
    let mut cov = vec![(M::ZERO, 0.); w.n.iter().product()];
    let cell = |v: &Point| index(w.nodes(v.p).0, w.n);
    for v in p {
        let e = &mut cov[cell(v)];
        e.0 += outer(v.n, v.n);
        e.1 += 1.;
    }
    for (c, n) in &mut cov {
        if *n > 0. {
            *c = (*c * (1. / *n) + M::IDENTITY * 0.02).inverse()
        }
    }
    p.iter()
        .map(|v| (v.n.dot(cov[cell(v)].0 * v.n) / 3.).min(12.))
        .collect()
}

fn measure(p: &[Point], q: &[V], d: &[Point]) -> [f64; 3] {
    let t = Tree::new(q.iter().map(|v| v.to_array()));
    let (mut plane, mut dist): (Vec<_>, Vec<_>) = d
        .par_iter()
        .map(|a| {
            let (r, j) = t.dist(a.p);
            ((a.p - q[j]).dot(p[j].n).abs() * 1000., r * 1000.)
        })
        .unzip();
    [
        quantile(&mut plane, 0.5),
        quantile(&mut plane, 0.9),
        quantile(&mut dist, 0.9),
    ]
}
struct Basis {
    b: [[f64; 4]; 3],
    i: usize,
}
struct Cell {
    ix: [usize; 64],
    range: std::ops::Range<usize>,
}
struct Match {
    a: Block,
    g: V,
    used: bool,
}
fn assemble(
    c: &Cell,
    order: &[usize],
    basis: &[Basis],
    matches: &[Match],
) -> Option<(Box<[Block; 1000]>, [V; 64])> {
    let mut h = Box::new([Block::default(); 1000]);
    let mut g = [V::ZERO; 64];
    let mut on = false;
    for &i in &order[c.range.clone()] {
        let m = &matches[i];
        if !m.used {
            continue;
        }
        on = true;
        let [x, y, z] = basis[i].b;
        for (a, &u) in x.iter().enumerate() {
            for (b, &v) in y.iter().enumerate() {
                for (j, t) in z.iter().enumerate() {
                    g[a * 16 + b * 4 + j] += m.g * (u * v * t)
                }
            }
        }
        // 64x64 products collapse to ten distinct pairs per axis.
        let [x, y, z] = basis[i].b.map(|f| {
            let mut r = [0.; 10];
            for a in 0..4 {
                for b in 0..=a {
                    r[a * (a + 1) / 2 + b] = f[a] * f[b];
                }
            }
            r
        });
        for (plane, a) in h.as_chunks_mut::<100>().0.iter_mut().zip(x) {
            for (row, b) in plane.as_chunks_mut::<10>().0.iter_mut().zip(y) {
                let k = a * b;
                for (v, t) in row.iter_mut().zip(z) {
                    v.add(m.a, k * t)
                }
            }
        }
    }
    on.then_some((h, g))
}
struct Fitted {
    warp: Warp,
    before: [f64; 3],
    after: [f64; 3],
}
fn fit(
    p: &[Point],
    d: &[Point],
    area: f64,
    cell: f64,
    steps: &[(f64, f64)],
    final_pass: bool,
) -> Result<Fitted> {
    let (a, b) = bounds(p);
    let (c, e) = bounds(d);
    let lo = a.min(c) - 0.3;
    let hi = b.max(e) + 0.3;
    let size = ((hi - lo) / cell).ceil() + 3.;
    // Bound both the node array and the Cholesky bandwidth on malformed meshes.
    let count = size.x * size.y * size.z;
    if !size.is_finite()
        || size.min_element() < 4.
        || count > 20000.
        || count * (3. * size.y * size.z + 3. * size.z + 4.) > 50000000.
    {
        return Err(Error::Skin);
    }
    let n = size.to_array().map(|v| v as usize);
    let mut w = Warp {
        o: lo.to_array(),
        c: cell,
        n,
        u: vec![],
    };
    let basis = p
        .iter()
        .map(|v| {
            let (ijk, b) = w.nodes(v.p);
            Basis {
                i: index(ijk, n),
                b,
            }
        })
        .collect::<Vec<_>>();
    let mut order = (0..p.len()).collect::<Vec<_>>();
    order.sort_by_key(|&i| basis[i].i);
    let mut start = 0;
    let cells = order
        .chunk_by(|&i, &j| basis[i].i == basis[j].i)
        .map(|s| {
            let range = start..start + s.len();
            start = range.end;
            Cell {
                range,
                ix: std::array::from_fn(|k| basis[s[0]].i + index([k / 16, k / 4 % 4, k % 4], n)),
            }
        })
        .collect::<Vec<_>>();
    let rw = rarity(p, &w);
    let rd = rarity(d, &w);
    let td = Tree::new(d.iter().map(|v| key(v.p, v.n)));
    let mut q = p.iter().map(|v| v.p).collect::<Vec<_>>();
    let before = if final_pass {
        measure(p, &q, d)
    } else {
        [0.; 3]
    };
    for &(reach, stiff) in steps {
        let tw = Tree::new(q.iter().zip(p).map(|(&v, a)| key(v, a.n)));
        let forward = p
            .par_iter()
            .enumerate()
            .map(|(i, a)| td.near(key(q[i], a.n), reach * 1.5).1)
            .collect::<Vec<_>>();
        let reverse = d
            .par_iter()
            .map(|a| tw.near(key(a.p, a.n), reach * 1.5).1)
            .collect::<Vec<_>>();
        let mut matches = (0..p.len())
            .map(|_| Match {
                a: Block::default(),
                g: V::ZERO,
                used: false,
            })
            .collect::<Vec<_>>();
        for (i, j) in forward
            .into_iter()
            .enumerate()
            .chain(reverse.into_iter().enumerate().map(|(j, i)| (i, j)))
        {
            if i == usize::MAX || j == usize::MAX {
                continue;
            }
            let dist = q[i].distance_squared(d[j].p);
            let cos = p[i].n.dot(d[j].n);
            if dist >= reach * reach || cos <= 0.6 {
                continue;
            }
            let wt = (1. - dist / (reach * reach)).powi(2) * cos * rw[i].min(rd[j]) * area
                / (p.len() + d.len()) as f64;
            let normal = (d[j].n + p[i].n).normalize();
            let t = d[j].p - p[i].p;
            let m = &mut matches[i];
            m.a.add(Block::plane(normal, wt), 1.);
            m.g += wt * (normal * normal.dot(t) + 0.04 * t);
            m.used = true;
        }
        let mut system = System::new(n);
        for chunk in cells.chunks(128) {
            let assembled = chunk
                .par_iter()
                .map(|c| assemble(c, &order, &basis, &matches))
                .collect::<Vec<_>>();
            for (c, result) in chunk.iter().zip(assembled) {
                if let Some((h, g)) = result {
                    system.scatter(&c.ix, &g, &h)
                }
            }
        }
        let u = system.solve(stiff)?;
        w.u = u.into_iter().flat_map(|v| v.to_array()).collect();
        q.par_iter_mut()
            .zip(p)
            .for_each(|(v, a)| *v = a.p + w.shift(a.p));
    }
    let after = if final_pass {
        measure(p, &q, d)
    } else {
        [0.; 3]
    };
    for v in &mut w.u {
        *v = (*v * 1e5).round_ties_even() / 1e5
    }
    Ok(Fitted {
        warp: w,
        before,
        after,
    })
}

pub(super) fn smooth(
    p: &mut [Point],
    d: &[Point],
    area: f64,
    x: &mut Xf,
) -> Result<(Option<Warp>, [f64; 3], [f64; 3])> {
    let (a, b) = bounds(d);
    let cell = ((b.x - a.x) / 16.).clamp(0.6, 1.25);
    // The J-15T slid 27 cm along its fuselage. Fold the stiff warp's similarity
    // into xf twice before solving the flexible Mirage fin pass.
    let stiff = [
        (0.8, 60.),
        (0.7, 40.),
        (0.6, 30.),
        (0.5, 20.),
        (0.4, 15.),
        (0.3, 10.),
    ];
    for _ in 0..2 {
        let w = fit(p, d, area, cell, &stiff, false)?.warp;
        let y = similar(
            p.iter().map(|v| (v.p, v.p + w.shift(v.p))),
            0.,
            f64::INFINITY,
        )?;
        for v in &mut *p {
            v.p = y.at(v.p);
            v.n = y.r * v.n;
        }
        *x = y.after(*x);
    }
    let steps = [
        (0.7, 20.),
        (0.6, 10.),
        (0.5, 5.),
        (0.4, 2.5),
        (0.3, 1.2),
        (0.22, 0.5),
        (0.17, 0.25),
        (0.13, 0.15),
    ];
    let Fitted {
        warp,
        before,
        after,
    } = fit(p, d, area, cell, &steps, true)?;
    Ok((
        (!(after[0] > before[0] && after[2] > before[2])).then_some(warp),
        before,
        after,
    ))
}
