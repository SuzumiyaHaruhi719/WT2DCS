use super::*;
use glam::IVec2;
use sheet::{Grid, HG, RES, morph, neighbours};

#[derive(Clone, Copy, Default)]
pub(super) struct Edge {
    pub p: DVec2,
    pub n: DVec2,
    pub free: bool,
    pub d: DVec2,
    pub hit: bool,
    pub zero: bool,
}
fn draw(a: &mut [bool], g: &Grid, q: [DVec3; 3]) {
    let t = q.map(|x| {
        ((x.truncate() - g.plane.o) / RES * 16.)
            .to_array()
            .map(|p| p.round_ties_even() as i32)
    });
    fill(a, g.width, t);
}

// The reference draws subpixel edges before filling scan lines. Its two
// roundings differ at the tips of thin or nearly horizontal triangles.
fn fill(a: &mut [bool], width: usize, t: [[i32; 2]; 3]) {
    let (w, h) = (width as i64, (a.len() / width) as i64);
    let mut t = t.map(|q| q.map(|x| (x as i64) << 12));
    let rounded = |x: i64| (x + 32768) >> 16;
    let mut put = |x: i64, y: i64| {
        if (0..w).contains(&x) && (0..h).contains(&y) {
            a[(y * w + x) as usize] = true
        }
    };
    for k in 0..3 {
        let [mut x, mut y] = t[k];
        let [mut u, mut v] = t[(k + 1) % 3];
        let swap = (u - x).abs() <= (v - y).abs();
        if swap {
            std::mem::swap(&mut x, &mut y);
            std::mem::swap(&mut u, &mut v)
        }
        if x > u {
            std::mem::swap(&mut x, &mut u);
            std::mem::swap(&mut y, &mut v)
        }
        let mut dot = |i, j| if swap { put(j, i) } else { put(i, j) };
        dot(rounded(u), rounded(v));
        let slope = ((v - y) << 16) / ((u - x) | 1);
        let start = rounded(x);
        let end = (start + ((u - x) >> 16)).min(if swap { h } else { w } - 1);
        for i in start.max(0)..=end {
            dot(i, rounded(y + (i - start) * slope))
        }
    }
    t.sort_unstable_by_key(|q| q[1]);
    let [top, mid, bot] = t;
    let edge = |[x, y]: [i64; 2], [u, v]: [i64; 2]| {
        let rise = (rounded(v) - rounded(y)).max(1);
        let step = (2 * (u - x) + rise) / (2 * rise);
        move |j| rounded(x + (j - rounded(y)) * step)
    };
    let long = edge(top, bot);
    for (p, q) in [(top, mid), (mid, bot)] {
        let short = edge(p, q);
        for j in rounded(p[1]).max(0)..rounded(q[1]).min(h) {
            let (l, r) = (long(j), short(j));
            let base = (j * w) as usize;
            a[base + l.min(r).clamp(0, w) as usize..base + (l.max(r) + 1).clamp(0, w) as usize]
                .fill(true)
        }
    }
}
#[test]
fn subpixel_edges() {
    let mut a = [false; 63];
    fill(&mut a, 9, [[45, 10], [119, 24], [5, 92]]);
    for (r, (lo, hi)) in
        a.as_chunks::<9>()
            .0
            .iter()
            .zip([(0, 0), (3, 8), (2, 8), (2, 7), (1, 5), (1, 3), (0, 1)])
    {
        for (i, &x) in r.iter().enumerate() {
            assert_eq!(x, (lo..hi).contains(&i))
        }
    }
}
fn mask(
    g: &Grid,
    t: impl Iterator<Item = [DVec3; 3]>,
    all: impl Iterator<Item = [DVec3; 3]>,
    reach: Option<&[bool]>,
    mut local: Option<&mut Vec<[DVec3; 3]>>,
) -> (Vec<bool>, Vec<bool>) {
    let dc = reach.is_none();
    let mut flat = vec![false; g.len];
    let mut round = flat.clone();
    let mut full = flat.clone();
    let pick = |v: [DVec3; 3], wide: bool| {
        let q = v.map(|x| g.plane.local(x));
        let [a, b, c] = q;
        let m = (a + b + c) / 3.;
        let xy = m.truncate();
        let cell = (xy - g.plane.o) / HG;
        if cell.min_element() < 0. || cell.x >= g.hw as f64 || cell.y >= (g.lo.len() / g.hw) as f64
        {
            return None;
        }
        let i = g.cell(xy);
        let dw = if !dc {
            0.10
        } else if wide {
            0.08
        } else {
            0.05
        };
        let low = g.lo[i] as f64 - dw;
        let high = g.hi[i] as f64 + dw;
        if g.away[i]
            >= if wide {
                0.5
            } else if dc {
                0.12
            } else {
                0.4
            }
            || a.z.max(b.z).max(c.z) <= low
            || a.z.min(b.z).min(c.z) >= high
        {
            return None;
        }
        let cos = unit((b - a).cross(c - a)).z.abs();
        if !wide && (m.z <= low || m.z >= high || cos <= 0.25) {
            return None;
        }
        Some((q, cos > 0.75 && (!dc || g.away[i] < 0.06)))
    };
    for v in t {
        if let Some((q, yes)) = pick(v, false) {
            if let Some(v) = &mut local {
                v.push(q);
            }
            draw(if yes { &mut flat } else { &mut round }, g, q)
        }
    }
    for v in all {
        if let Some((q, _)) = pick(v, true) {
            draw(&mut full, g, q)
        }
    }
    let w = g.width;
    let dil = morph(&flat, w, 6, true, true);
    for i in 0..g.len {
        flat[i] |= round[i] && dil[i];
        if !flat[i] {
            continue;
        }
        flat[i] = if let Some(r) = reach {
            r[i]
        } else {
            let x = (i % w) as f32 * 0.1 - 0.45;
            let y = (i / w) as f32 * 0.1 - 0.45;
            let j = y as usize * g.hw + x as usize;
            let a = x.fract();
            let b = y.fract();
            let row = |j| g.away[j] * (1. - a) + g.away[j + 1] * a;
            row(j) * (1. - b) + row(j + g.hw) * b < 0.12
        }
    }
    for (r, e) in [(2, true), (2, false), (3, false), (3, true)] {
        flat = morph(&flat, w, r, e, true)
    }
    for (x, &y) in full.iter_mut().zip(&flat) {
        *x |= y
    }
    (flat, full)
}
fn contours(g: &Grid, m: &[bool], all: &[bool]) -> Vec<Vec<Edge>> {
    let w = g.width;
    let h = g.len / w;
    let id =
        |v: IVec2| v.y.clamp(0, h as i32 - 1) as usize * w + v.x.clamp(0, w as i32 - 1) as usize;
    let dirs = [
        (-1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (1, 0),
        (1, -1),
        (0, -1),
        (-1, -1),
    ]
    .map(|(x, y)| IVec2::new(x, y));
    let gauss: [f64; 33] = std::array::from_fn(|i| (-((i as f64 - 16.).powi(2)) / 32.).exp());
    let mut visited = vec![false; g.len];
    let mut out = vec![];
    for i in 0..g.len {
        if visited[i] || !m[i] {
            continue;
        }
        let mut stack = vec![i];
        visited[i] = true;
        while let Some(k) = stack.pop() {
            for j in neighbours(k, w, g.len, 1) {
                if m[j] && !visited[j] {
                    visited[j] = true;
                    stack.push(j)
                }
            }
        }
        let start = IVec2::new((i % w) as i32, (i / w) as i32);
        let mut q = start;
        let mut dir = 0;
        let mut points = vec![];
        loop {
            points.push(q);
            let Some(a) = (0..8).map(|u| (dir + u) % 8).find(|&k| {
                let v = q + dirs[k];
                v.min_element() >= 0 && v.x < w as i32 && v.y < h as i32 && m[id(v)]
            }) else {
                break;
            };
            q += dirs[a];
            dir = (a + 5) % 8;
            if q == start || points.len() > g.len {
                break;
            }
        }
        if points.len() < 99 {
            continue;
        }
        let edge = points
            .into_iter()
            .step_by(2)
            .map(|q| {
                // Sobel of a Gaussian, evaluated only on the contour.
                let weight = |x: i32| gauss.get((x + 16) as usize).copied().unwrap_or(0.);
                let mut grad = DVec2::ZERO;
                for y in -17..=17 {
                    let a = weight(y + 1);
                    let b = weight(y - 1);
                    let smooth = a + b + 2. * weight(y);
                    let mut dx = 0.;
                    let mut dy = 0.;
                    for x in -17..=17 {
                        if m[id(q + IVec2::new(x, y))] {
                            dx += weight(x + 1) - weight(x - 1);
                            dy += weight(x + 1) + weight(x - 1) + 2. * weight(x)
                        }
                    }
                    grad += DVec2::new(dx * smooth, dy * (a - b))
                }
                let n = grad.normalize_or_zero();
                let free = [4., 7., 10.]
                    .into_iter()
                    .all(|s| !all[id((q.as_dvec2() + n * s).round().as_ivec2())]);
                Edge {
                    p: q.as_dvec2() * RES + g.plane.o,
                    n,
                    free,
                    ..Default::default()
                }
            })
            .collect();
        out.push(edge)
    }
    out
}
fn cost(a: &Edge, b: &Edge) -> f64 {
    a.p.distance_squared(b.p) + 0.0144 * a.n.distance_squared(b.n)
}
struct Tree(Vec<Edge>);
impl Tree {
    fn new(mut a: Vec<Edge>) -> Self {
        fn split(a: &mut [Edge], axis: usize) {
            if a.len() < 2 {
                return;
            }
            let (l, _, r) =
                a.select_nth_unstable_by(a.len() / 2, |a, b| a.p[axis].total_cmp(&b.p[axis]));
            split(l, axis ^ 1);
            split(r, axis ^ 1)
        }
        split(&mut a, 0);
        Self(a)
    }
    fn nearest(&self, q: Edge) -> Option<Edge> {
        fn visit(a: &[Edge], q: &Edge, i: usize, best: &mut (f64, Option<Edge>)) {
            if a.is_empty() {
                return;
            }
            let mid = a.len() / 2;
            let x = &a[mid];
            let d = cost(q, x);
            if d < best.0 {
                *best = (d, Some(*x))
            }
            let diff = q.p[i] - x.p[i];
            let mut l = &a[..mid];
            let mut r = &a[mid + 1..];
            if diff > 0. {
                std::mem::swap(&mut l, &mut r)
            }
            visit(l, q, i ^ 1, best);
            if diff * diff < best.0 {
                visit(r, q, i ^ 1, best)
            }
        }
        let mut best = (0.35 * 0.35, None);
        visit(&self.0, &q, 0, &mut best);
        best.1
    }
}
fn runs(k: &mut [Edge], least: usize, zero: bool) {
    let get = |x: &Edge| if zero { x.zero } else { x.hit };
    let n = k.len();
    let Some(start) = k.iter().position(|x| !get(x)) else {
        return;
    };
    let a: Vec<_> = (0..n).map(|i| get(&k[(i + start) % n])).collect();
    let window = |i: usize| i.saturating_sub(3)..=(i + 3).min(n - 1);
    let b: Vec<_> = (0..n).map(|i| window(i).any(|j| a[j])).collect();
    let mut lo = 0;
    for i in 0..=n {
        if i == n || !window(i).all(|j| b[j]) {
            if i - lo < least {
                for j in lo..i {
                    let x = &mut k[(j + start) % n];
                    if zero { x.zero = false } else { x.hit = false }
                }
            }
            lo = i + 1
        }
    }
}
fn align(c: &mut [Edge], tree: &Tree) {
    let n = c.len();
    let mut data = vec![DVec3::ZERO; n];
    for iter in 0..60 {
        let sigma = (0.5f64 * (0.03f64 / 0.5).powf(iter as f64 / 59.) / 0.0115).min(n as f64 / 6.);
        let r = (4. * sigma + 0.5) as usize;
        let kernel: Vec<_> = (0..=r)
            .map(|x| (-0.5 * (x as f64 / sigma).powi(2)).exp())
            .collect();
        for (x, y) in c.iter_mut().zip(&mut data) {
            let q = Edge { p: x.p + x.d, ..*x };
            let mut t = x.d * if x.free { 1. } else { 0.96 };
            x.hit = false;
            if x.free
                && let Some(e) = tree.nearest(q)
                && e.n.dot(x.n) > 0.6
                && (x.p - e.p).dot(e.n).abs() <= e.d.x
            {
                x.hit = true;
                let v = e.p - q.p;
                let normal = v.dot(e.n) * e.n;
                t = x.d + normal + 0.15 * (v - normal)
            }
            *y = t.extend(1.) * if x.hit { 1. } else { 0.06 };
        }
        for (i, x) in c.iter_mut().enumerate() {
            let mut v = data[i];
            for (j, &k) in kernel.iter().enumerate().skip(1) {
                let l = if j > i { i + n - j } else { i - j };
                let u = if i + j >= n { i + j - n } else { i + j };
                v += (data[l] + data[u]) * k
            }
            x.d = v.truncate() / v.z
        }
    }
    for x in c.iter_mut() {
        x.d = x.d.clamp_length_max(0.35)
    }
    runs(c, 26, false)
}
fn quantile(mut a: Vec<f64>, q: f64) -> f64 {
    if a.is_empty() {
        return f64::INFINITY;
    }
    let i = ((a.len() - 1) as f64 * q).round() as usize;
    *a.select_nth_unstable_by(i, f64::total_cmp).1
}
pub(super) type Cloud = std::collections::HashMap<glam::IVec3, Vec<(DVec3, DVec3)>>;
fn root_skin(g: &Grid, e: &Edge, cloud: &Cloud) -> bool {
    let xy = e.p + e.n * 0.05;
    let i = g.cell(xy);
    for h in [g.lo[i], g.hi[i]] {
        let q = g.plane.world(xy.extend(h as f64));
        let cell = (q / 0.09).floor().as_ivec3();
        let mut near = vec![];
        for z in -1..=1 {
            for y in -1..=1 {
                for x in -1..=1 {
                    if let Some(points) = cloud.get(&(cell + glam::IVec3::new(x, y, z))) {
                        for &(p, n) in points {
                            let d = q.distance_squared(p);
                            if d < 0.09 * 0.09 {
                                near.push((d, n.dot(g.plane.axes.z_axis).abs() > 0.9))
                            }
                        }
                    }
                }
            }
        }
        near.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
        if near.iter().take(6).filter(|a| a.1).count() >= 3 {
            return true;
        }
    }
    false
}
pub(super) struct Match {
    pub edges: Vec<Edge>,
    pub mask: Vec<bool>,
    pub step: f64,
    pub keep: bool,
    pub local: Vec<[DVec3; 3]>,
}
pub(super) struct Blocks(Vec<(DVec3, DVec3)>);
impl Blocks {
    pub fn new(len: usize, face: impl Fn(usize) -> [DVec3; 3]) -> Self {
        Self(
            (0..len)
                .step_by(64)
                .map(|i| {
                    let mut lo = DVec3::INFINITY;
                    let mut hi = DVec3::NEG_INFINITY;
                    for k in i..(i + 64).min(len) {
                        for p in face(k) {
                            lo = lo.min(p);
                            hi = hi.max(p)
                        }
                    }
                    ((lo + hi) * 0.5, (hi - lo) * 0.5)
                })
                .collect(),
        )
    }
    // Both mask passes test the centre against the height grid and
    // require at least one corner within (or across) its depth interval.
    fn candidates(&self, g: &Grid, len: usize) -> impl Iterator<Item = usize> {
        let low = g.lo.iter().copied().fold(f32::INFINITY, f32::min) as f64;
        let high = g.hi.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let lo = g.plane.o.extend(low - 0.10) - 1e-6;
        let hi = (g.plane.o + DVec2::new(g.hw as f64, (g.lo.len() / g.hw) as f64) * HG)
            .extend(high + 0.10)
            + 1e-6;
        let axes = g.plane.axes.transpose().abs();
        self.0
            .iter()
            .enumerate()
            .filter_map(move |(i, &(c, r))| {
                let p = g.plane.local(c);
                let extent = axes * r;
                ((p + extent).cmpge(lo).all() && (p - extent).cmple(hi).all())
                    .then_some(i * 64..(i * 64 + 64).min(len))
            })
            .flatten()
    }
}
pub(super) fn matched(
    g: &Grid,
    d: &Mesh,
    dt: &[[DVec3; 3]],
    faces: &[Face],
    wt: &[bool],
    cloud: &Cloud,
    blocks: &[Blocks; 3],
) -> Option<Match> {
    let (md, ad) = mask(
        g,
        blocks[0].candidates(g, dt.len()).map(|i| dt[i]),
        blocks[1]
            .candidates(g, d.len())
            .filter(|&i| !d.hidden.get(i).copied().unwrap_or(false))
            .map(|i| d.p[i].map(|x| x.as_dvec3())),
        None,
        None,
    );
    let ed: Vec<_> = contours(g, &md, &ad).into_iter().flatten().collect();
    let mut dc: Vec<_> = ed.iter().copied().filter(|x| x.free).collect();
    if dc.len() < 20 {
        return None;
    }
    let dist = |free| {
        let mut a = vec![f32::INFINITY; g.len];
        for e in &ed {
            if e.free == free {
                let v = ((e.p - g.plane.o) / RES).round().as_uvec2();
                a[v.y as usize * g.width + v.x as usize] = 0.
            }
        }
        distance::distance(g.width, a)
    };
    let df = dist(true);
    let dr = dist(false);
    let reach: Vec<_> = (0..g.len)
        .map(|i| md[i] || (df[i] < 80. && df[i] <= dr[i]) || dr[i] < 4.)
        .collect();
    let mut local = Vec::new();
    let (mw, aw) = mask(
        g,
        blocks[2]
            .candidates(g, faces.len())
            .filter(|&i| wt[i])
            .map(|i| faces[i].p),
        blocks[2].candidates(g, faces.len()).map(|i| faces[i].p),
        Some(&reach),
        Some(&mut local),
    );
    let mut ew = contours(g, &mw, &aw);
    let tree = Tree::new(ew.iter().flatten().copied().filter(|x| x.free).collect());
    if tree.0.len() < 20 {
        return None;
    }
    let mut paired = 0;
    for x in &mut dc {
        x.d.x = -1.;
        if let Some(y) = tree.nearest(*x)
            && x.n.dot(y.n) > 0.6
        {
            x.d.x = (y.p - x.p).dot(x.n).abs() * 1.35 + 0.015;
            paired += 1
        }
    }
    let eligible = paired * 5 > dc.len() * 3 && dc.len() * 5 > ed.len() * 2;
    let tree = Tree::new(dc);
    for c in &mut ew {
        align(c, &tree);
        for e in c.iter_mut() {
            e.zero = !e.free && root_skin(g, e, cloud)
        }
        runs(c, 15, true);
        for e in c {
            e.hit &= !e.zero
        }
    }
    if !ew.iter().flatten().any(|e| e.hit) {
        return None;
    }
    let all: Vec<_> = ew.into_iter().flatten().collect();
    let big = quantile(
        all.iter().filter(|x| x.hit).map(|x| x.d.length()).collect(),
        0.95,
    );
    let area = md.iter().filter(|&&x| x).count() as f64 * RES * RES;
    let eligible = eligible && big > 0.004 && (area > 0.2 || big < 0.1);
    let gaps = |moved: bool| {
        let t = Tree::new(
            all.iter()
                .map(|e| Edge {
                    p: if moved { e.p + e.d } else { e.p },
                    ..Default::default()
                })
                .collect(),
        );
        let gaps: Vec<_> = tree
            .0
            .iter()
            .map(|e| {
                t.nearest(Edge {
                    p: e.p,
                    ..Default::default()
                })
                .map_or(0.5, |f| f.p.distance(e.p))
            })
            .collect();
        (quantile(gaps.clone(), 0.5), quantile(gaps, 0.9))
    };
    let (a, b) = gaps(false);
    let (x, y) = gaps(true);
    let keep = eligible && (y < 0.85 * b || x < 0.5 * a) && a < 0.1 && x < 0.012 && y < 0.04;
    Some(Match {
        edges: all,
        mask: mw,
        step: if area < 4. { 0.02 } else { 0.03 },
        keep,
        local,
    })
}
