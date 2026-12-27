use super::*;
use group::{Paint, bounds};
use spatial::*;
use std::collections::HashMap;
fn distances(m: &Rows, tree: &Tree, s: &Scene) -> Vec<f32> {
    let key = |p: usize| (p / m.g.w / 4) * (m.g.w / 4 + 1) + p % m.g.w / 4;
    let mut first = vec![usize::MAX; (m.g.h / 4 + 1) * (m.g.w / 4 + 1)];
    for i in (0..m.len()).rev() {
        first[key(m.at(i))] = i
    }
    let hd: Vec<_> = first
        .par_iter()
        .map(|&i| {
            if i == usize::MAX {
                0.1
            } else {
                tree.near::<1>(m.pos[i], 0.1)
                    .first()
                    .or_else(|| tree.near::<1>(m.pos[i], 3.).first())
                    .map_or(0.1, |(_, j)| s.distance[j])
            }
        })
        .collect();
    m.px.iter().map(|&p| hd[key(p as usize)]).collect()
}
fn lines(a: &mut Paint, hd: &[f32]) -> Vec<u8> {
    let m = a.m;
    let mut edge = m.mask(|i| a.band[i] != 0);
    if hd.iter().all(|&d| d >= 0.08) {
        return edge;
    }
    // Count first on large maps so the full decal point list is never resident.
    const LIMIT: usize = 1_500_000;
    let candidates = (0..m.len()).filter(|&i| a.known[i] != 0 && hd[i] >= 0.08);
    let n = if m.len() > LIMIT {
        candidates.clone().count()
    } else {
        m.len()
    };
    let step = if n > LIMIT { 1 + n / LIMIT } else { 1 };
    let src: Vec<_> = candidates.step_by(step).collect();
    if src.is_empty() {
        return edge;
    }
    let mut highest = HashMap::new();
    let cell = |i: usize| (m.pos[i] / 0.18).floor().as_ivec3();
    for &i in &src {
        let z = highest.entry(cell(i)).or_insert(0f32);
        *z = z.max(grey(a.col[i]))
    }
    // Expand the sparse cell maxima once rather than probing 27 neighbours per texel.
    let mut bright = HashMap::new();
    for (p, h) in highest {
        for k in 0..27 {
            let v = bright
                .entry(p + glam::IVec3::new(k / 9 - 1, k / 3 % 3 - 1, k % 3 - 1))
                .or_insert(0f32);
            *v = v.max(h);
        }
    }
    let targets: Vec<_> = (0..m.len())
        .into_par_iter()
        .filter(|&i| {
            if a.known[i] == 0 || hd[i] >= 0.08 || a.keep[i] != 0 {
                return false;
            }
            let l = grey(a.col[i]);
            if l >= 0.5 {
                return false;
            }
            bright
                .get(&cell(i))
                .is_some_and(|&h| l < 0.5 * h && h - l > 0.2)
        })
        .collect();
    if targets.is_empty() {
        return edge;
    }
    let tree = Tree::new(&m.pos, nearby(&m.pos, &src, &m.pos, &targets, 0.18));
    let changes: Vec<_> = targets
        .par_iter()
        .filter_map(|&i| {
            let l = grey(a.col[i]);
            let q = tree.near_set::<96>(m.pos[i], 0.18);
            let (_, j) = q.first()?;
            let mut values = [0.; 96];
            let ls = &mut values[..q.len()];
            for (x, j) in ls.iter_mut().zip(q.indices()) {
                *x = grey(a.col[j]);
            }
            if ls.iter().filter(|&&v| v < l + 0.15).count() * 50 >= ls.len() {
                return None;
            }
            let r = median(ls);
            (l < r * 0.5 && r - l > 0.2).then_some((i, j))
        })
        .collect();
    if changes.is_empty() {
        return edge;
    }
    let mut streak = vec![0; m.g.len()];
    for &(i, _) in &changes {
        streak[m.at(i)] = 1
    }
    let c = m.g.cc(&m.g.close(&streak, 2));
    let mut keep = vec![false; c.boxes.len()];
    for (k, &b) in c.boxes.iter().enumerate().skip(1) {
        let [x, y] = clean::axes(m.g, b, &c.ids, k as u32);
        keep[k] = y >= 5. * x.max(1.)
    }
    for (i, j) in changes {
        if keep[c.at(m.at(i))] && a.col[i] != a.col[j] {
            a.col[i] = a.col[j];
            edge[m.at(i)] = 1
        }
    }
    edge
}
#[derive(Clone, Copy)]
struct Ends {
    a: Vec3,
    b: Vec3,
    da: f32,
    db: f32,
}
fn both(a: &Paint, i: usize, t: &Tree, r: f32) -> Option<Ends> {
    let m = a.m;
    let p = m.pos[i];
    let q = t.near::<32>(p, r);
    let (da, _) = q.first()?;
    let ca = q.indices().take(4).map(|j| rgb(a.col[j])).sum::<Vec3>() / q.len().min(4) as f32;
    let u = tangent(
        p - q.indices().map(|j| m.pos[j]).sum::<Vec3>() / q.len() as f32,
        m.normal(i),
    );
    for step in STEPS {
        // An empty ball around the target rules out the first few probes.
        if step + 0.00801 < da {
            continue;
        }
        let h = t.near::<4>(p + u * step, 0.008);
        if h.len() == 0 {
            continue;
        }
        let to = h.indices().map(|j| m.pos[j]).sum::<Vec3>() / h.len() as f32 - p;
        if to.dot(u) > 0. {
            let cb = h.indices().map(|j| rgb(a.col[j])).sum::<Vec3>() / h.len() as f32;
            return Some(Ends {
                a: ca,
                b: cb,
                da,
                db: to.length(),
            });
        }
    }
    Some(Ends {
        a: ca,
        b: ca,
        da,
        db: f32::INFINITY,
    })
}
fn reliable_retry(old: Ends, new: Ends) -> bool {
    // A one-sided retry can still lift a shadow, but should not overwrite matching paint.
    new.db.is_finite()
        || (old.a - old.b).abs().max_element() > 0.12
        || (old.a - new.a).abs().max_element() <= 0.14
        || lum(old.a) <= 0.12
        || lum(old.a) < 0.5 * lum(new.a)
}

#[test]
fn one_sided_retry_needs_support_to_replace_plain_paint() {
    let old = Ends {
        a: Vec3::Y,
        b: Vec3::Y,
        da: 0.01,
        db: 0.08,
    };
    let mut retry = Ends {
        a: Vec3::X,
        b: Vec3::X,
        da: 0.06,
        db: f32::INFINITY,
    };
    assert!(!reliable_retry(old, retry));
    assert!(reliable_retry(Ends { b: Vec3::X, ..old }, retry));
    let grey = Vec3::splat(0.18);
    assert!(reliable_retry(
        Ends {
            a: grey,
            b: grey,
            ..old
        },
        Ends {
            a: Vec3::ONE,
            b: Vec3::ONE,
            ..retry
        }
    ));
    retry.db = 0.08;
    assert!(reliable_retry(old, retry));
}
fn specks(a: &Paint, src: &[usize]) -> Vec<bool> {
    let (unique, inv) = spread::<true>(&a.m.pos, src, 0.02);
    let p: Vec<_> = unique.iter().map(|&i| a.m.pos[i]).collect();
    let n = p.len();
    if n < 2 {
        return vec![false; src.len()];
    }
    let mut mean = vec![Vec3::ZERO; n];
    let mut count = vec![0; n];
    for (&i, &k) in src.iter().zip(&inv) {
        mean[k] += rgb(a.col[i]);
        count[k] += 1
    }
    for (v, c) in mean.iter_mut().zip(count) {
        *v /= c as f32
    }
    let tree = Tree::new(&p, 0..n);
    let mid: Vec<_> = p
        .par_iter()
        .map(|&q| {
            let neighbours = tree.near_set::<96>(q, 0.25);
            let mut values = [[0.; 96]; 3];
            for (i, j) in neighbours.indices().enumerate() {
                for (v, c) in values.iter_mut().zip(mean[j].to_array()) {
                    v[i] = c;
                }
            }
            Vec3::from_array(values.map(|mut v| median(&mut v[..neighbours.len()])))
        })
        .collect();
    let mut todo: Vec<_> = (0..n)
        .map(|i| (mean[i] - mid[i]).abs().max_element() > 0.14)
        .collect();
    let mut big = vec![false; n];
    for i in 0..n {
        if !todo[i] {
            continue;
        }
        let mut stack = vec![i];
        todo[i] = false;
        let mut j = 0;
        while j < stack.len() {
            let q = tree.near_set::<128>(p[stack[j]], 0.036);
            for k in q.indices() {
                if todo[k] {
                    stack.push(k);
                    todo[k] = false
                }
            }
            j += 1
        }
        if stack.len() >= 50 {
            for k in stack {
                big[k] = true
            }
        }
    }
    src.iter()
        .zip(inv)
        .map(|(&i, j)| !big[j] && (rgb(a.col[i]) - mid[j]).abs().max_element() > 0.14)
        .collect()
}
fn plain(colors: impl Iterator<Item = Vec3> + Clone) -> bool {
    (0..3).all(|c| {
        let mut v: Vec<_> = colors.clone().map(|rgb| rgb[c]).collect();
        quant(&mut v, 0.95) - quant(&mut v, 0.05) < 0.10
    })
}
#[test]
fn isolated_rivets_do_not_require_plane_repair() {
    let mut colors = [Vec3::ONE; 100];
    colors[..4].fill(Vec3::ZERO);
    assert!(plain(colors.iter().copied()));
    colors[..10].fill(Vec3::Y);
    assert!(!plain(colors.iter().copied()));
}
fn plane(
    a: &Paint,
    src: &[usize],
    ids: &[usize],
    ends: &[Option<Ends>],
    flat: &[usize],
    new: &mut [Vec3],
    f: &mut Repair,
) -> Result<()> {
    let m = a.m;
    let targets: Vec<_> = flat.iter().map(|&k| ids[k]).collect();
    let full = nearby(&m.pos, src, &m.pos, &targets, 0.3);
    if full.len() < 1000 {
        return Ok(());
    }
    let cell = |k: usize| (m.pos[ids[k]] / 0.02).floor().as_ivec3();
    let (lo, hi) = bounds(flat.iter().map(|&i| cell(i).as_vec3()));
    if (hi - lo + Vec3::ONE).element_product() > 6e7 {
        return Ok(());
    }
    let mut bins = HashMap::new();
    for &k in flat {
        bins.entry(cell(k)).or_insert_with(Vec::new).push(k)
    }
    let tree = Tree::new(&m.pos, full.iter().copied());
    let mut d: Vec<_> = geometry::Random::ZERO
        .indices(full.len())
        .take(2000)
        .map(|i| {
            let p = m.pos[full[i]];
            tree.near::<4>(p, 0.05)
                .indices()
                .nth(3)
                .map_or(1., |j| m.pos[j].distance(p))
        })
        .collect();
    let res = (1.2 * quant(&mut d, 0.6)).clamp(0.002, 0.006);
    for &first in flat {
        if !bins.contains_key(&cell(first)) {
            continue;
        }
        let mut stack = vec![cell(first)];
        let mut block = Vec::new();
        let mut nc = 0;
        while let Some(x) = stack.pop() {
            if let Some(v) = bins.remove(&x) {
                nc += 1;
                block.extend(v);
                for i in 0..27 {
                    stack.push(x + glam::IVec3::new(i / 9 - 1, i / 3 % 3 - 1, i % 3 - 1))
                }
            }
        }
        if block.len() < 200 || nc < 8 {
            continue;
        }
        // Rivets at isolated endpoints can trigger an uneven repair across plain paint.
        let edges = block
            .iter()
            .filter_map(|&k| ends[k])
            .flat_map(|e| [e.a, e.b]);
        if plain(edges) || plain(block.iter().map(|&k| new[k])) {
            continue;
        }
        let avg = |x: &[Vec3]| block.iter().map(|&k| x[ids[k]]).sum::<Vec3>() / block.len() as f32;
        let n = block.iter().map(|&k| m.normal(ids[k])).sum::<Vec3>() / block.len() as f32;
        if n.length() < 0.9 {
            continue;
        }
        let n = n.normalize();
        let u = tangent([Vec3::X, Vec3::Y, Vec3::Z][n.abs().min_position()], n);
        let v = n.cross(u);
        let origin = avg(&m.pos);
        let project = |i: usize| {
            let q = m.pos[i] - origin;
            Vec3::new(q.dot(u), q.dot(v), q.dot(n))
        };
        let (lo, hi) = bounds(block.iter().map(|&k| project(ids[k])));
        let lo = lo - Vec3::new(0.3, 0.3, 0.05);
        let hi = hi + Vec3::new(0.3, 0.3, 0.05);
        let r = res.max((hi - lo).truncate().max_element() / 2600.);
        let size = ((hi - lo) / r).ceil().as_uvec3();
        let g = Grid {
            w: size.x as usize,
            h: size.y as usize,
        };
        let at = |q: Vec3| {
            let p = ((q - lo) / r).as_uvec3();
            p.y.min(size.y - 1) as usize * g.w + p.x.min(size.x - 1) as usize
        };
        let radius = block
            .iter()
            .map(|&k| project(ids[k]).truncate().length())
            .fold(0., f32::max)
            + 0.45;
        let mut near = Vec::new();
        tree.visit_overlapping_leaves(
            origin - Vec3::splat(radius),
            origin + Vec3::splat(radius),
            &mut |i| {
                let q = project(i);
                if q.length() < radius
                    && q.cmpgt(lo).all()
                    && q.cmplt(hi).all()
                    && m.normal(i).dot(n) > 0.7
                {
                    near.push(i);
                }
            },
        );
        // Preserve source order for floating point accumulation.
        near.sort_unstable();
        if near.len() < 1000 {
            continue;
        }
        let mut acc = vec![glam::Vec4::ZERO; g.len()];
        for i in near {
            acc[at(project(i))] += rgb(a.col[i]).extend(1.)
        }
        let mut gap = vec![0; g.len()];
        for &k in &block {
            gap[at(project(ids[k]))] = 1
        }
        let mut gap = g.dil(&g.close(&gap, 3), 1);
        let known = g.map(|i| (acc[i].w > 0. && gap[i] == 0) as u8);
        let mut im = pic(g, g.map(|i| byte(acc[i].truncate() / acc[i].w.max(1.))));
        drop(acc);
        let context = g.close(&known, 4);
        let wide = g.dil(&gap, 30);
        for i in 0..gap.len() {
            gap[i] |= wide[i] & (context[i] ^ 1)
        }
        holes::pull(&mut im, &known);
        f.run(&mut im, &gap, 96)?;
        for k in block {
            new[k] = rgb(im.px[at(project(ids[k]))])
        }
    }
    Ok(())
}
fn bridge(a: &mut Paint, region: &[bool], hd: Option<&[f32]>, f: &mut Repair) -> Result<()> {
    let m = a.m;
    let mut need = Vec::new();
    for (i, &x) in region.iter().enumerate() {
        if x && a.known[i] != 0 {
            need.push(i)
        }
    }
    if need.is_empty() {
        return Ok(());
    }
    let mut all = Vec::with_capacity(m.len() - need.len());
    for (i, &x) in region.iter().enumerate() {
        if !x && a.known[i] != 0 {
            all.push(i)
        }
    }
    if all.is_empty() {
        return Ok(());
    }
    let rest = thin(m, &mut need);
    let src = spread::<false>(&m.pos, &nearby(&m.pos, &all, &m.pos, &need, 0.15), 0.0015).0;
    if src.is_empty() {
        return Ok(());
    }
    let (ids, inv) = spread::<true>(&m.pos, &need, 0.0007);
    let tree = Tree::new(&m.pos, src.iter().copied());
    let mut ends: Vec<_> = ids.par_iter().map(|&i| both(a, i, &tree, 0.15)).collect();
    drop(tree);
    if let Some(hd) = hd {
        let wide: Vec<_> = ends
            .iter()
            .enumerate()
            .filter_map(|(k, x)| {
                x.filter(|e| e.da + e.db > 0.08 || e.da + e.db > 0.012 && hd[ids[k]] > 0.09)
                    .map(|_| k)
            })
            .collect();
        if wide.len() > 200 {
            let odd = specks(a, &src);
            if odd.contains(&true) && odd.iter().filter(|&&x| !x).count() > 50 {
                let tree = |yes| {
                    Tree::new(
                        &m.pos,
                        src.iter()
                            .zip(&odd)
                            .filter_map(|(&i, &x)| (x == yes).then_some(i)),
                    )
                };
                let good = tree(false);
                let bad = tree(true);
                let replacement: Vec<_> = wide
                    .into_par_iter()
                    .filter_map(|k| {
                        let i = ids[k];
                        if bad.near::<1>(m.pos[i], 0.2).len() != 0
                            && let Some(e) = both(a, i, &good, 0.25)
                            && let Some(old) = ends[k]
                            && reliable_retry(old, e)
                            && (lum(e.a) > 0.12 && lum(e.b) > 0.12 || lum(e.a) > lum(old.a) - 0.03)
                        {
                            Some((k, e))
                        } else {
                            None
                        }
                    })
                    .collect();
                for (k, e) in replacement {
                    ends[k] = Some(e);
                }
            }
        }
    }
    drop(src);
    let mut new: Vec<_> = ids
        .iter()
        .enumerate()
        .map(|(k, &i)| {
            if hd.is_some()
                && let Some(e) = ends[k]
            {
                let mut w = if e.db.is_finite() {
                    e.db / (e.da + e.db).max(1e-6)
                } else {
                    1.
                };
                if (e.a - e.b).abs().max_element() > 0.12 {
                    w = ((w - 0.5) * 8. + 0.5).clamp(0., 1.)
                }
                return e.b.lerp(e.a, w);
            }
            rgb(a.col[i])
        })
        .collect();
    if hd.is_some() {
        let p: Vec<_> = ids.iter().map(|&i| m.pos[i]).collect();
        let tree = Tree::new(&p, 0..p.len());
        new = p
            .par_iter()
            .map(|&x| {
                let q = tree.near::<16>(x, 0.01);
                q.indices().map(|j| new[j]).sum::<Vec3>() / q.len() as f32
            })
            .collect()
    }
    let flat: Vec<_> = ends
        .iter()
        .enumerate()
        .filter_map(|(i, x)| {
            x.filter(|e| e.db.is_finite() && e.da + e.db > 0.04)
                .map(|_| i)
        })
        .collect();
    if flat.len() > 200 {
        plane(a, &all, &ids, &ends, &flat, &mut new, f)?
    }
    for (i, k) in need.into_iter().zip(inv) {
        a.col[i] = byte(new[k])
    }
    for (i, j) in rest {
        a.col[i] = a.col[j]
    }
    Ok(())
}
pub(crate) fn finish(
    a: &mut Paint,
    flags: &[u8],
    tree: &Tree,
    s: &Scene,
    f: &mut Repair,
) -> Result<()> {
    let m = a.m;
    let g = m.g;
    let hd = distances(m, tree, s);
    let edge = lines(a, &hd);
    let edge = if edge.contains(&1) {
        g.dil(&edge, 3)
    } else {
        edge
    };
    let mut region: Vec<_> = (0..m.len())
        .map(|i| (a.own[i] == 0 || edge[m.at(i)] != 0) && a.known[i] != 0 && a.keep[i] == 0)
        .collect();
    if region.contains(&true) {
        let lab = g.cc(&m.mask(|i| a.known[i] != 0 && !region[i]));
        let near = g.dil(&m.mask(|i| region[i]), 1);
        let mut by = vec![false; lab.boxes.len()];
        for (p, &v) in near.iter().enumerate() {
            if v != 0 {
                by[lab.at(p)] = true
            }
        }
        for (i, x) in region.iter_mut().enumerate() {
            let l = lab.at(m.at(i));
            if l != 0 && lab.boxes[l].area < 40 && by[l] {
                *x = true
            }
        }
        drop((lab, near, edge));
        bridge(a, &region, Some(&hd), f)?;
    }
    if flags.iter().filter(|&&x| x & prep::FP != 0).count() > 500 {
        let gap = g.dil(&m.mask(|i| flags[i] & (prep::FP | prep::BAND) != 0), 1);
        for (i, x) in region.iter_mut().enumerate() {
            *x = gap[m.at(i)] != 0 && a.keep[i] == 0
        }
        bridge(a, &region, None, f)?
    }
    Ok(())
}
