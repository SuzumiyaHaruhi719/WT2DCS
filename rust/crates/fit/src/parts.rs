use super::*;

struct Pair {
    p: V,
    q: V,
    n: V,
    plane: f64,
}
fn resid(p: &[Point], d: &[Point], tree: &Tree<3>, x: Xf) -> Vec<Pair> {
    p.par_iter()
        .with_min_len(1024)
        .filter_map(|a| {
            let v = x.at(a.p);
            let b = d.get(tree.near(v.to_array(), 0.2).1)?;
            ((x.r * a.n).dot(b.n).abs() > 0.7).then(|| Pair {
                p: v,
                q: b.p,
                n: b.n,
                plane: (v - b.p).dot(b.n).abs(),
            })
        })
        .collect()
}
fn plane(rows: &[Pair], q: f64) -> f64 {
    quantile(&mut rows.iter().map(|r| r.plane).collect::<Vec<_>>(), q)
}

// Each column gives a rotation axis and translation direction about centre c.
fn step(rows: &[Pair], cut: f64, c: V, basis: &[(V, V)]) -> Xf {
    let n = basis.len();
    let mut h = [[0.; 7]; 6];
    for r in rows.iter().filter(|v| v.plane < cut) {
        let mut m = [V::ZERO; 6];
        for (v, (axis, t)) in m.iter_mut().zip(basis) {
            *v = axis.cross(r.p - c) + *t
        }
        for i in 0..n {
            let a = r.n * m[i].dot(r.n) + 0.05 * m[i];
            for j in 0..=i {
                h[i][j] += a.dot(m[j]);
            }
            h[i][6] += a.dot(r.q - r.p);
        }
    }
    for i in 0..n {
        h[i][i] += 1e-9;
        for j in 0..i {
            h[j][i] = h[i][j];
        }
    }
    for i in 0..n {
        let row = h[i];
        for (j, r) in h[..n].iter_mut().enumerate() {
            if i == j {
                continue;
            }
            let a = r[i] / row[i];
            for k in i..7 {
                r[k] -= row[k] * a
            }
        }
    }
    let (mut w, mut t) = (V::ZERO, V::ZERO);
    for (i, &(a, b)) in basis.iter().enumerate() {
        let u = h[i][6] / h[i][i];
        w += a * u;
        t += b * u;
    }
    let r = M::from_quat(glam::DQuat::from_scaled_axis(w));
    Xf {
        s: 1.,
        r,
        t: t + c - r * c,
    }
}

fn single(p: &[Point], d: &[Point], tree: &Tree<3>, hinge: bool) -> Option<Xf> {
    let first = resid(p, d, tree, Xf::ID);
    let fraction = |a: &[Pair]| a.len() as f64 / p.len() as f64;
    let old = fraction(&first);
    if old < 0.5 {
        return None;
    }
    let base = plane(&first, 0.5);
    let (c, axes, flat) = axes(p);
    let [normal, chord, span] = [axes.x_axis, axes.y_axis, axes.z_axis];
    let z = V::ZERO;
    let basis: &[(V, V)] = if hinge {
        // Su-27 and F-15 rudders slid 8 and 11 cm. No free override even on the F/A-18 flaps.
        &[(span, z), (z, normal)]
    } else if flat {
        // The swept F-15 wings slid 15 cm in plane: allow only tilt and lift.
        &[(span, z), (chord, z), (z, normal)]
    } else {
        &[
            (V::X, z),
            (V::Y, z),
            (V::Z, z),
            (z, V::X),
            (z, V::Y),
            (z, V::Z),
        ]
    };
    let mut centers = vec![c];
    if hinge {
        let (lo, hi) = p
            .iter()
            .map(|v| (v.p - c).dot(chord))
            .fold((0f64, 0f64), |(l, h), s| (l.min(s), h.max(s)));
        centers = vec![c + lo * chord, c, c + hi * chord];
    }
    let (new, x, now) = centers
        .into_iter()
        .filter_map(|center| {
            let mut x = Xf::ID;
            let mut rows = &first;
            let mut next;
            for _ in 0..30 {
                if rows.len() < 30 {
                    return None;
                }
                x = step(rows, plane(rows, 0.85).max(0.004), center, basis).after(x);
                next = resid(p, d, tree, x);
                rows = &next;
            }
            Some((plane(rows, 0.5), x, fraction(rows)))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))?;
    let ang = x.angle();
    let disp = p
        .iter()
        .map(|v| (x.at(v.p) - v.p).abs().max_element())
        .fold(0., f64::max);
    // F-18 ailerons stand 30 degrees down on the ground.
    let droop = hinge && ang < 45. && new < 0.2 * base && new < 0.015;
    let turned = hinge
        && ang < 40.
        && new < 0.5 * base
        && new < 0.025
        && now > old + if base > 0.015 { -0.05 } else { 0.02 };
    let good = ang < 12.
        && disp < 0.2
        && now >= old - 0.05
        && ((ang < 2. && new < 0.9 * base)
            || (ang < 5. && new < 0.8 * base)
            || (ang < 8. && new < 0.6 * base)
            || new < 0.5 * base);

    (droop || turned || good).then_some(x)
}

fn mirror_turn(p: &[Point], q: &[Point]) -> Option<Xf> {
    let t = Tree::xyz(q);
    let median = |x: Xf| {
        quantile(
            &mut p.iter().map(|v| t.dist(x.at(v.p)).0).collect::<Vec<_>>(),
            0.5,
        )
    };
    let r0 = median(Xf::ID);
    let (cp, a, _) = axes(p);
    let (cq, b, _) = axes(q);
    let mut best = (r0, Xf::ID);
    let rotations = (0..8).map(|k| {
        let sign = |i| if k & (1 << i) == 0 { 1. } else { -1. };
        b * M::from_diagonal(V::new(sign(2), sign(1), sign(0))) * a.transpose()
    });
    for r in std::iter::once(M::IDENTITY)
        .chain(rotations)
        .filter(|r| r.determinant() > 0.)
    {
        let mut x = Xf {
            s: 1.,
            r,
            t: cq - r * cp,
        };
        for _ in 0..40 {
            let rows = p
                .par_iter()
                .map(|v| {
                    let a = x.at(v.p);
                    let (d, j) = t.dist(a);
                    (a, q[j].p, d)
                })
                .collect::<Vec<_>>();
            let cut = quantile(&mut rows.iter().map(|v| v.2).collect::<Vec<_>>(), 0.9);
            x = similar(
                rows.iter().filter(|v| v.2 <= cut).map(|v| (v.0, v.1)),
                1.,
                1.,
            )
            .ok()?
            .after(x);
        }
        let m = median(x);
        if x.angle() < 100. && m < best.0 * 0.9 {
            best = (m, x)
        }
    }
    let (m, x) = best;
    (m < 0.02 && m < 0.4 * r0 && x.angle() > 8. && x.angle() < 80.).then_some(x)
}

pub(super) fn refine(
    w: &Model,
    ws: &[usize],
    v: &[V],
    d: &[Point],
    rng: &mut Rng,
) -> Result<BTreeMap<String, Matrix>> {
    let t = Tree::xyz(d);
    let hinge =
        Regex::new("flap|aileron|flaperon|elev|rudder|slat|lef|tef|canard|pgo|stab|airbrake")?;
    let spoiler = Regex::new("spoiler|interceptor")?;
    let mut by = vec![vec![]; w.grps.len()];
    for &i in ws {
        by[w.fgrp[i] as usize].push(i)
    }
    let tri = |i: usize| w.f[i].map(|j| v[j as usize]);
    let mut out = BTreeMap::new();
    let mut pts = BTreeMap::new();
    for (name, ids) in w.grps.iter().zip(by) {
        let area = ids.iter().map(|&i| cross(tri(i)).length()).sum::<f64>() * 0.5;
        if area < 0.05 {
            continue;
        }
        let (p, _) = sample(&ids, tri, ((area * 4000.) as usize).clamp(1500, 40000), rng)?;
        let hinged = hinge.is_match(name);
        if let Some(x) = single(&p, d, &t, hinged || name.contains("door")) {
            out.insert(name.clone(), x);
        }
        if (hinged || spoiler.is_match(name)) && !name.contains("_dmg") {
            pts.insert(name.as_str(), (p, area));
        }
    }
    // WT raises one spoiler 50-55 degrees on F-14, F-4E and Mirage F1.
    let lies = |p: &[Point], x: Xf| {
        p.iter()
            .filter(|a| t.near(x.at(a.p).to_array(), 0.025).1 != usize::MAX)
            .count() as f64
            / p.len() as f64
    };
    for (&name, (p, area)) in &pts {
        let stem = name.trim_end_matches(|c: char| c.is_ascii_digit());
        let Some((head, side)) = stem.rsplit_once('_') else {
            continue;
        };
        let other = match side {
            "l" => "r",
            "r" => "l",
            _ => continue,
        };
        let other = format!("{head}_{other}{}", &name[stem.len()..]);
        let Some((q, opposite)) = pts.get(other.as_str()) else {
            continue;
        };
        if area / opposite <= 0.8 || area / opposite >= 1.25 {
            continue;
        }
        let a = lies(p, *out.get(name).unwrap_or(&Xf::ID));
        let y = *out.get(&other).unwrap_or(&Xf::ID);
        if lies(q, y) < a + 0.2 {
            continue;
        }
        let mirror = q
            .iter()
            .map(|v| Point {
                p: y.at(v.p) * V::new(1., -1., 1.),
                ..*v
            })
            .collect::<Vec<_>>();
        if let Some(x) = mirror_turn(p, &mirror)
            && lies(p, x) > a + 0.15
        {
            out.insert(name.to_owned(), x);
        }
    }
    Ok(out.into_iter().map(|(k, x)| (k, x.matrix())).collect())
}
