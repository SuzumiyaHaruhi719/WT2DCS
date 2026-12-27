use super::*;
use contour::Edge;
use sheet::{Grid, RES, morph, neighbours};

// Banded Cholesky of R'R plus the held-point weights. Two displacement components share a factor.
fn solve(matrix: &[f64], stride: usize, mut b: Vec<DVec2>, fixed: &[bool]) -> Vec<DVec2> {
    let n = b.len();
    let mut a = matrix.to_vec();
    for i in 0..n {
        let (prev, row) = a.split_at_mut(i * stride);
        let row = &mut row[..stride];
        if fixed[i] {
            row[0] += 1.
        } else {
            b[i] = DVec2::ZERO
        }
        for j in (1..=i.min(stride - 1)).rev() {
            let lhs = &prev[(i - j) * stride..(i - j + 1) * stride];
            let mut v = row[j];
            let (x, tail) = row[j + 1..].as_chunks::<4>();
            let (y, last) = lhs[1..stride - j].as_chunks::<4>();
            let mut acc = glam::DVec4::ZERO;
            for (&a, &b) in x.iter().zip(y) {
                acc += glam::DVec4::from_array(a) * glam::DVec4::from_array(b)
            }
            v -= acc.element_sum();
            for (a, b) in tail.iter().zip(last) {
                v -= a * b
            }
            row[j] = v / lhs[0];
            row[0] -= row[j] * row[j];
            let y = b[i - j] * row[j];
            b[i] -= y
        }
        row[0] = row[0].sqrt();
        b[i] /= row[0]
    }
    for i in (0..n).rev() {
        let row = &a[i * stride..(i + 1) * stride];
        b[i] /= row[0];
        let v = b[i];
        for j in 1..=i.min(stride - 1) {
            b[i - j] -= v * row[j]
        }
    }
    b
}
fn spread(g: &Grid, m: &[bool], edges: &[Edge], step: f64) -> Option<Sheet> {
    let (w, h) = (g.width, g.len / g.width);
    let cols = (w as f64 * RES / step).ceil() as usize + 1;
    let rows = (h as f64 * RES / step).ceil() as usize + 1;
    let n = cols * rows;
    let mut mask = vec![false; n];
    let scaled = |s| (s as f64 * RES / step) as usize;
    let (sw, sh) = (scaled(w), scaled(h));
    // Area downsampling on the coarser displacement lattice.
    let sx = w as f64 / sw as f64;
    let sy = h as f64 / sh as f64;
    for y in 0..sh {
        for x in 0..sw {
            let (a, b, c, d) = (
                x as f64 * sx,
                (x + 1) as f64 * sx,
                y as f64 * sy,
                (y + 1) as f64 * sy,
            );
            let mut area = 0.;
            for j in c as usize..(d.ceil() as usize).min(h) {
                for i in a as usize..(b.ceil() as usize).min(w) {
                    if m[j * w + i] {
                        area += (((i + 1) as f64).min(b) - (i as f64).max(a))
                            * (((j + 1) as f64).min(d) - (j as f64).max(c))
                    }
                }
            }
            mask[y * cols + x] = area > 0.3 * sx * sy
        }
    }
    let mut counts = vec![0; n];
    let mut values = vec![DVec2::ZERO; n];
    let mut dist = [vec![f32::INFINITY; n], vec![f32::INFINITY; n]];
    for e in edges {
        let v = ((e.p - g.plane.o) / step - 0.5)
            .to_array()
            .map(f64::round_ties_even);
        let v = DVec2::from_array(v);
        let i = (v.y as usize).min(rows - 1) * cols + (v.x as usize).min(cols - 1);
        dist[e.free as usize][i] = 0.;
        if e.hit || e.zero {
            mask[i] = true;
            counts[i] += 1;
            if !e.zero {
                values[i] += e.d
            }
        }
    }
    let mut ids: Vec<_> = (0..n).filter(|&i| mask[i]).collect();
    if cols > rows {
        ids.sort_unstable_by_key(|&i| i % cols * rows + i / cols)
    }
    let mut ix = vec![usize::MAX; n];
    let mut fixed = vec![false; ids.len()];
    let mut rhs = vec![];
    for (j, &i) in ids.iter().enumerate() {
        ix[i] = j;
        fixed[j] = counts[i] > 0;
        rhs.push(values[i] / counts[i].max(1) as f64)
    }
    let total = fixed.iter().filter(|&&x| x).count();
    let stride = 2 * cols.min(rows) + 1;
    if ids.len() * stride > 16000000 {
        return None;
    }
    let mut mat = vec![0.; stride * ids.len()];
    for (j, &i) in ids.iter().enumerate() {
        mat[j * stride] += 1e-5;
        let mut stencil = |points: &[(usize, f64)]| {
            if points.iter().any(|&(k, _)| !mask[k]) {
                return;
            }
            for &(a, x) in points {
                for &(b, y) in points {
                    if ix[a] >= ix[b] {
                        mat[ix[a] * stride + (ix[a] - ix[b])] += x * y * (0.08 / step).powi(3)
                    }
                }
            }
        };
        if i % cols + 2 < cols {
            stencil(&[(i, 1.), (i + 1, -2.), (i + 2, 1.)])
        }
        if i + 2 * cols < n {
            stencil(&[(i, 1.), (i + cols, -2.), (i + 2 * cols, 1.)])
        }
        let t = 1414. / 1000.; // Rounded coefficient from outline._spread
        if i % cols + 1 < cols && i + cols < n {
            stencil(&[(i, t), (i + 1, -t), (i + cols, -t), (i + cols + 1, t)])
        }
    }
    let inner = morph(&mask, cols, 1, false, false);
    let mut field = vec![DVec2::ZERO; n];
    for _ in 0..6 {
        let result = solve(&mat, stride, rhs.clone(), &fixed);
        for (&i, x) in ids.iter().zip(result) {
            field[i] = x
        }
        let mut fold = vec![];
        let mut bad = 0;
        let mut inside = 0;
        for &i in &ids {
            if inner[i] && i >= cols && i + cols < n && i % cols > 0 && i % cols + 1 < cols {
                let x = (field[i + 1] - field[i - 1]) / (2. * step) + DVec2::X;
                let y = (field[i + cols] - field[i - cols]) / (2. * step) + DVec2::Y;
                let det = x.perp_dot(y);
                inside += 1;
                if det < 0.45 {
                    fold.push(i)
                }
                if det <= 0.15 {
                    bad += 1
                }
            }
        }
        if fold.len() <= 2 {
            if bad > 0 && bad * 200 >= inside {
                return None;
            }
            break;
        }
        let mut removed = false;
        for i in fold {
            for k in neighbours(i, cols, n, 4) {
                if mask[k] {
                    removed |= fixed[ix[k]];
                    fixed[ix[k]] = false
                }
            }
        }
        if !removed {
            if bad > 0 && bad * 200 >= inside {
                return None;
            }
            break;
        }
        if fixed.iter().filter(|&&x| x).count() * 5 <= total * 3 {
            return None;
        }
    }
    let (outside, label) = nearest(
        cols,
        mask.iter()
            .map(|&x| if x { 0. } else { f32::INFINITY })
            .collect(),
    );
    let [root, edge] = dist.map(|a| {
        distance::distance(cols, a)
            .into_iter()
            .map(|x| if x.is_finite() { x * step as f32 } else { 9. })
            .collect::<Vec<_>>()
    });
    let weight = outside
        .into_iter()
        .zip(&edge)
        .map(|(a, &e)| {
            let d = a * step as f32;
            if e < d + 2. * step as f32 {
                ((0.12 - d) / 0.07).clamp(0., 1.)
            } else {
                ((0.03 - d) / 0.02).clamp(0., 1.)
            }
        })
        .collect();
    Some(Sheet {
        run: 0,
        plane: g.plane,
        step,
        width: cols,
        heights_width: g.hw,
        field: label
            .into_iter()
            .map(|i| field[i as usize].as_vec2().to_array())
            .collect(),
        weight,
        edge,
        root,
        lo: vec![],
        hi: vec![],
    })
}
/// How often the plates are looked for, each time with other random points.
pub(super) const RUNS: usize = 5;
/// The random points decide near a threshold whether a plate finds its outline, and now and then they
/// find a wrong one: a few faces more or less in a model skewed a fin of the Su-27 or left the
/// F-16's wing where it was. `outline::refine` takes the middle of what the runs say.
pub(super) fn build(
    painted: &Cast,
    d: &Mesh,
    dt: &[[DVec3; 3]],
    faces: &[Face],
    wt: &[usize],
) -> Result<Vec<Sheet>> {
    let mut selected = vec![false; faces.len()];
    for &i in wt {
        selected[i] = true
    }
    let blocks = [
        contour::Blocks::new(dt.len(), |i| dt[i]),
        contour::Blocks::new(d.len(), |i| d.p[i].map(|p| p.as_dvec3())),
        contour::Blocks::new(faces.len(), |i| faces[i].p),
    ];
    let mut out = vec![];
    for k in 0..RUNS {
        let run = once(
            painted,
            d,
            dt,
            faces,
            &selected,
            &blocks,
            sheet::Rng::nth(k),
        )?;
        out.extend(run.into_iter().map(|s| Sheet { run: k, ..s }))
    }
    Ok(out)
}
fn once(
    painted: &Cast,
    d: &Mesh,
    dt: &[[DVec3; 3]],
    faces: &[Face],
    selected: &[bool],
    blocks: &[contour::Blocks; 3],
    mut rng: sheet::Rng,
) -> Result<Vec<Sheet>> {
    let mut cloud = contour::Cloud::new();
    for (p, n) in rng.sample(dt, 250000) {
        cloud
            .entry((p / 0.09).floor().as_ivec3())
            .or_default()
            .push((p, n))
    }
    let grids = sheet::sheets(painted, dt, &mut rng, 0.5)?;
    // Match independently, then consume the RNG and factor plates in sheet order.
    let matches: Vec<_> = grids
        .par_iter()
        .map(|g| contour::matched(g, d, dt, faces, selected, &cloud, blocks))
        .collect();
    drop(cloud);
    // The narrow WT mask already selected and transformed precisely these faces.
    let jobs: Vec<_> = grids
        .into_iter()
        .zip(matches)
        .filter_map(|(g, matched)| {
            let contour::Match {
                edges,
                mask,
                step,
                keep,
                local,
            } = matched?;
            let samples = rng.sample(&local, (local.len() * 4).clamp(4000, 60000));
            (keep && !samples.is_empty()).then_some((g, edges, mask, step, samples))
        })
        .collect();
    let out = jobs
        .into_par_iter()
        .filter_map(|(g, e, m, step, samples)| {
            let mut s = spread(&g, &m, &e, step)?;
            (s.lo, s.hi, _) = g.height(samples.into_iter().map(|x| x.0));
            Some(s)
        })
        .collect();
    Ok(out)
}
#[test]
fn factor() {
    let x = solve(
        &[2., 0., 2., -1.],
        2,
        vec![DVec2::X, DVec2::Y],
        &[true, true],
    );
    assert!(x[0].distance(DVec2::new(0.375, 0.125)) < 1e-12)
}
