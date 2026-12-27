use super::*;
use group::{Context, bounds};
use regex::Regex;
use spatial::Tree;
use std::collections::{BTreeMap, HashSet};
pub(crate) struct Surface<'a> {
    pub t: &'a Texture,
    pub out: &'a mut Rgb,
    pub stock: Option<&'a Rgb>,
    pub known: &'a [u8],
    pub cover: &'a [u8],
    pub flags: &'a [u8],
}
const RACK: &str = r"pylon|pilon|podves_|missile_rack|lau_?129|apu-?60|p_62";
const NOT: &str = r"bdz|adapt|mau_?12|light|bano|damage|_dem|rocket|plug|launcher_hous|phoenix";
const STORE: &str = r"(?i)pylon|_pod|^pod|launcher|^lau|_lau_|rail|adapter|rack|^prop\d+_|gpu_|litening|sniper|^an_a|_tank|fuel_tank|rocket|missile|bomb|bazooka|gun_?pod|sta(tion)?_?\d|cannon_r\d|210mm|m61_gun|_container|opo212|(^|_)(apu|aku|bdz|mbd3?|dz|etc|jdc\d*a?)(_|\d|$)|(^|_)er_\d";
fn area([a, b, c]: [Vec3; 3]) -> f32 {
    (b - a).cross(c - a).length() * 0.5
}
fn center([a, b, c]: [Vec3; 3]) -> Vec3 {
    (a + b + c) / 3.
}
fn uv([a, b, c]: [Vec2; 3]) -> Vec2 {
    (a + b + c) / 3.
}
fn moved(q: [Vec2; 3]) -> [Vec2; 3] {
    let shift = uv(q).floor();
    q.map(|v| v - shift)
}
fn inside(p: Vec3, lo: Vec3, hi: Vec3) -> bool {
    p.cmpge(lo).all() && p.cmple(hi).all()
}
fn faces(d: &Mesh, t: &Texture, shown: bool) -> Vec<usize> {
    let use_mat: Vec<_> = d.mats.iter().map(|x| t.materials.contains(x)).collect();
    (0..d.len())
        .filter(|&i| {
            use_mat[d.mat[i] as usize]
                && (!shown || !d.hidden[i])
                && d.uv[i].iter().all(|v| v.is_finite())
        })
        .collect()
}
pub(crate) fn draw(g: Grid, q: [Vec2; 3], wrap: bool, mut put: impl FnMut(usize)) {
    let q = moved(q);
    for dx in -1..=1 {
        for dy in -1..=1 {
            if !wrap && (dx != 0 || dy != 0) {
                continue;
            }
            let p = q.map(|v| {
                let xy = Vec2::new(
                    (v.x + dx as f32) * g.w as f32,
                    (1. - v.y - dy as f32) * g.h as f32,
                );
                (xy * 16.).round() / 16.
            });
            let [a, b, c] = p;
            let bottom = (a.y.max(b.y).max(c.y) + 0.5) as isize;
            let top = (a.y.min(b.y).min(c.y) + 0.5).floor() as isize;
            if bottom < 0
                || top >= g.h as isize
                || a.x.max(b.x).max(c.x) < -0.5
                || a.x.min(b.x).min(c.x) >= g.w as f32
            {
                continue;
            }
            for y in top.max(0)..=bottom.min(g.h as isize - 1) {
                let mut lo = f32::INFINITY;
                let mut hi = f32::NEG_INFINITY;
                for (a, b) in [(a, b), (b, c), (c, a)] {
                    if y as f32 + 0.5 < a.y.min(b.y) || y as f32 - 0.5 > a.y.max(b.y) {
                        continue;
                    }
                    if (a.y - b.y).abs() < 1e-6 {
                        lo = lo.min(a.x.min(b.x));
                        hi = hi.max(a.x.max(b.x))
                    } else {
                        let x = a.x + ((y as f32 - a.y) / (b.y - a.y)).clamp(0., 1.) * (b.x - a.x);
                        lo = lo.min(x);
                        hi = hi.max(x)
                    }
                }
                if lo <= hi && hi >= -0.5 {
                    for x in ((lo + 0.5) as usize)..=((hi + 0.5) as usize).min(g.w - 1) {
                        put(y as usize * g.w + x)
                    }
                }
            }
        }
    }
}
fn raster(g: Grid, d: &Mesh, ids: impl IntoIterator<Item = usize>) -> Vec<u8> {
    let mut mask = vec![0; g.len()];
    for i in ids {
        draw(g, d.uv[i], true, |p| mask[p] = 1)
    }
    mask
}
fn mode(it: impl IntoIterator<Item = (Vec3, f32)>, scale: f32) -> (Vec3, f32) {
    let mut bins = BTreeMap::new();
    let mut total = 0.;
    for (c, w) in it {
        let k = (c * scale).map(f32::round_ties_even).as_ivec3().to_array();
        let a = bins.entry(k).or_insert((Vec3::ZERO, 0f32));
        a.0 += c * w;
        a.1 += w;
        total += w
    }
    let (v, w) = bins
        .into_values()
        .rev()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or_default();
    (v / w.max(1e-12), w / total.max(1e-12))
}
fn reference(st: Option<&Rgb>, idx: &[usize]) -> f32 {
    st.map_or(1., |s| {
        quant(
            &mut idx.iter().map(|&i| grey(s.px[i])).collect::<Vec<_>>(),
            0.7,
        )
        .max(0.05)
    })
}
fn shade(st: Option<&Rgb>, p: usize, r: f32, low: f32) -> f32 {
    st.map_or(1., |s| (grey(s.px[p]) / r).clamp(low, 1.15))
}
fn wt_color(w: &Mesh, i: usize, tex: &Skins) -> Vec3 {
    skin(tex, w.mat[i] as i16).map_or(Vec3::ZERO, |t| sample::<true>(&t.image, uv(w.uv[i])))
}
fn skin_faces(ctx: &Context, plain: bool) -> Result<Vec<usize>> {
    let w = &ctx.s.below;
    let store = Regex::new(STORE)?;
    let group: Vec<_> = w
        .parts
        .iter()
        .map(|s| !store.is_match(s) && (plain || !s.contains("_dmg")))
        .collect();
    Ok((0..w.len())
        .filter(|&i| {
            if !group[w.part[i] as usize]
                || ctx.s.buried[i]
                || skin(ctx.tex, w.mat[i] as i16).is_none()
            {
                return false;
            }
            let [a, b, c] = w.p[i];
            let n = (b - a).cross(c - a);
            let ar = n.length() / 2.;
            ar > 1e-5 && n.z.abs() > ar * if plain { 1.7 } else { 1.6 }
        })
        .collect())
}
impl Context<'_> {
    fn protected(&self, x: &Surface, ids: &[usize]) -> Result<Vec<u8>> {
        let d = self.s.dcs;
        let g = Grid::of(x.out);
        let w = &self.s.below;
        let p = self.plan;
        let mut mask = vec![0; g.len()];
        if p.stock_nozzles
            && Regex::new(&format!("(?i){}", p.nozzle_tex.as_deref().unwrap_or("")))?
                .is_match(&x.t.name)
        {
            let mut xs: Vec<_> = p
                .textures
                .iter()
                .flat_map(|t| faces(d, t, true))
                .flat_map(|i| d.p[i].map(|p| p.x))
                .collect();
            let x0 = quant(&mut xs, 0.0005);
            let cut = x0 + p.nozzle_aft.unwrap_or(0.2) * (quant(&mut xs, 0.9995) - x0);
            let mut boxes = BTreeMap::new();
            let re = Regex::new(r"^nozzle\d+(_|$)")?;
            let names: Vec<_> = w
                .parts
                .iter()
                .map(|n| re.find(n).map(|m| m.as_str().trim_end_matches('_')))
                .collect();
            for (i, &part) in w.part.iter().enumerate() {
                if let Some(name) = names[part as usize] {
                    let (lo, hi) = boxes
                        .entry(name)
                        .or_insert((Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)));
                    for q in w.p[i] {
                        *lo = lo.min(q);
                        *hi = hi.max(q)
                    }
                }
            }
            boxes.retain(|_, (_, hi)| hi.x < cut);
            if !boxes.is_empty() {
                let mut hit = vec![false; d.len()];
                let mut around = vec![false; d.len()];
                let mut cnt = vec![[0usize; 2]; d.parts.len()];
                for (i, t) in d.p.iter().enumerate() {
                    hit[i] = t.iter().all(|&v| {
                        boxes
                            .values()
                            .any(|&(a, b)| inside(v, a - Vec3::new(0.65, 0.15, 0.15), b + 0.15))
                    });
                    around[i] = boxes
                        .values()
                        .any(|&(a, b)| t.iter().all(|&v| inside(v, a - 1.5, b + 1.5)));
                    let a = &mut cnt[d.part[i] as usize];
                    a[0] += 1;
                    a[1] += hit[i] as usize
                }
                let petal = |i: usize| {
                    let [n, y] = cnt[d.part[i] as usize];
                    around[i] && y * 100 >= 95 * n
                };
                let mats: HashSet<_> = (0..d.len())
                    .filter(|&i| petal(i))
                    .map(|i| d.mat[i])
                    .collect();
                let nz = raster(
                    g,
                    d,
                    ids.iter()
                        .copied()
                        .filter(|&i| petal(i) || hit[i] && mats.contains(&d.mat[i])),
                );
                if nz.contains(&1) {
                    let near = raster(
                        g,
                        d,
                        ids.iter().copied().filter(|&i| around[i] && !d.hidden[i]),
                    );
                    let far = raster(
                        g,
                        d,
                        ids.iter().copied().filter(|&i| !around[i] && !d.hidden[i]),
                    );
                    let isl = g.cc(&g.map(|i| near[i] | far[i] | nz[i]));
                    let count = holes::counts(&isl, &nz);
                    mask = g.dil(
                        &g.map(|i| {
                            let k = isl.at(i);
                            (k != 0
                                && count[k] * 5 >= 2 * isl.boxes[k].area
                                && (far[i] == 0 || near[i] != 0)) as u8
                        }),
                        2,
                    )
                }
            }
        }
        if let Some(rx) = &p.stock_objects {
            let rx = Regex::new(rx)?;
            let tip = p
                .stock_tip
                .as_ref()
                .map(|(s, a)| Regex::new(s).map(|r| (r, *a)))
                .transpose()?;
            let hit = |i: usize| {
                let o = d.part[i] as usize;
                let n = &d.parts[o];
                rx.is_match(n)
                    || rx.is_match(&format!("{n} @{o}"))
                    || tip.as_ref().is_some_and(|(r, y)| {
                        r.is_match(n) && d.p[i].iter().all(|p| p.y.abs() > *y)
                    })
            };
            let chosen = g.dil(&raster(g, d, ids.iter().copied().filter(|&i| hit(i))), 2);
            let other = g.dil(&raster(g, d, ids.iter().copied().filter(|&i| !hit(i))), 2);
            for (i, x) in mask.iter_mut().enumerate() {
                *x |= chosen[i] & (other[i] ^ 1)
            }
        }
        Ok(mask)
    }
    fn plain(&self, x: &mut Surface, ids: &[usize]) -> Result<()> {
        let Some(rx) = &self.plan.plain_objects else {
            return Ok(());
        };
        let rx = Regex::new(rx)?;
        let d = self.s.dcs;
        let w = &self.s.below;
        let g = Grid::of(x.out);
        let pick: Vec<_> = ids
            .iter()
            .copied()
            .filter(|&i| {
                rx.is_match(&d.parts[d.part[i] as usize]) || rx.is_match(&d.mats[d.mat[i] as usize])
            })
            .collect();
        if pick.is_empty() {
            return Ok(());
        }
        let (lo, hi) = bounds(pick.iter().flat_map(|&i| d.p[i]));
        let (tone, share) = mode(
            skin_faces(self, true)?
                .into_iter()
                .filter(|&i| inside(center(w.p[i]), lo - 0.4, hi + 0.4))
                .map(|i| (wt_color(w, i, self.tex), area(w.p[i]))),
            14.,
        );
        if share == 0. {
            return Ok(());
        }
        let mask = g.dil(&raster(g, d, pick), 4);
        if let (Some(light), Some(st)) = (self.plan.plain_light, x.stock) {
            let mut idx: Vec<_> = (0..g.len())
                .filter(|&i| mask[i] != 0 && grey(st.px[i]) > light)
                .collect();
            let base =
                median(&mut idx.iter().map(|&i| grey(st.px[i])).collect::<Vec<_>>()).max(0.001);
            for i in idx.drain(..) {
                x.out.px[i] = byte(tone * (grey(st.px[i]) / base).clamp(0.6, 1.25))
            }
        } else {
            for (v, &k) in x.out.px.iter_mut().zip(&mask) {
                if k != 0 {
                    *v = byte(tone)
                }
            }
        }
        Ok(())
    }
    fn small(
        &self,
        x: &mut Surface,
        io: &dyn Source,
        lab: grid::Labels,
        n: Vec<usize>,
    ) -> Result<()> {
        let Some(st) = x.stock else { return Ok(()) };
        let g = Grid::of(x.out);
        let d = self.s.dcs;

        let bad = |i: usize| n[lab.at(i)] * 100 < 35 * lab.boxes[lab.at(i)].area;
        if !lab
            .boxes
            .iter()
            .enumerate()
            .any(|(i, b)| n[i] * 100 < b.area * 35)
        {
            return Ok(());
        }
        let step = (n[1..].iter().sum::<usize>() / 600000).max(1);
        let good: Vec<_> = (0..g.len())
            .filter(|&i| x.known[i] != 0 && x.cover[i] != 0)
            .step_by(step)
            .collect();
        // Map the sampled good pixels and small islands into a compact position table.
        let mut slot = vec![u32::MAX; g.len()];
        let mut pos = Vec::with_capacity(good.len());
        for &i in &good {
            slot[i] = pos.len() as u32;
            pos.push(Vec3::NAN);
        }
        for (i, id) in slot.iter_mut().enumerate() {
            if bad(i) && *id == u32::MAX {
                *id = pos.len() as u32;
                pos.push(Vec3::NAN);
            }
        }
        for k in 0..4 {
            if let Some(m) = io.surface(x.t, Some(k))? {
                m.check_surface(g, d.len())?;
                for ((p, t), b) in m.px.into_iter().zip(m.tri).zip(m.b) {
                    let i = p as usize;
                    let j = t as usize;
                    let i = slot[i] as usize;
                    if i < pos.len() && !d.hidden[j] && !pos[i].is_finite() {
                        let [a, b] = b.map(|x| x as f32 / 65535.);
                        let [p, q, r] = d.p[j];
                        pos[i] = p * a + q * b + r * (1. - (a + b))
                    }
                }
            }
        }
        let good_ids: Vec<_> = (0..good.len()).filter(|&i| pos[i].is_finite()).collect();
        if good_ids.len() < 100 {
            return Ok(());
        }
        let tree = Tree::new(&pos, good_ids);
        let at = |i: usize| pos[slot[i] as usize];
        for (k, b) in lab.boxes.iter().enumerate().skip(1) {
            if n[k] * 100 >= 35 * b.area || b.area < 6 {
                continue;
            }
            let ids: Vec<_> = b
                .indices(g)
                .filter(|&i| lab.at(i) == k && at(i).is_finite())
                .collect();
            if ids.len() < 6 {
                continue;
            }
            let (lo, hi) = bounds(ids.iter().map(|&i| at(i)));
            if lo.distance(hi) > 0.6 {
                continue;
            }
            let mut nearby = Vec::new();
            let mut colors = Vec::new();
            let mut found = Vec::new();
            for &i in &ids {
                let q = tree.near::<8>(at(i), 0.15);
                let mut acc = Vec3::ZERO;
                let mut sum = 0.;
                for j in q.indices() {
                    nearby.push(rgb(st.px[good[j]]));
                    let w = 1. / (at(i).distance(pos[j]) + 0.01);
                    acc += w * rgb(x.out.px[good[j]]);
                    sum += w
                }
                colors.push((sum > 0.).then(|| acc / sum));
                if sum > 0. {
                    found.push(acc / sum)
                }
            }
            if found.len() * 2 < ids.len() {
                continue;
            }
            let stock = med(&ids.iter().map(|&i| rgb(st.px[i])).collect::<Vec<_>>());
            if (stock - med(&nearby)).abs().max_element() > 0.14 {
                continue;
            }
            let mid = med(&found);
            for (i, c) in ids.into_iter().zip(colors) {
                x.out.px[i] = byte(
                    c.unwrap_or(mid) * (grey(st.px[i]) / lum(stock).max(0.05)).clamp(0.6, 1.25),
                )
            }
        }
        Ok(())
    }
}

fn copies(d: &Mesh, ids: &[usize]) -> Vec<u8> {
    let mut n = vec![0u8; 1024 * 1024];
    let mut last = vec![[Vec3::ZERO; 6]; n.len()];
    for &i in ids {
        let [a, b, c] = d.uv[i].map(|v| glam::DVec2::new(v.x as f64, 1. - v.y as f64) * 1024.);
        let det = (a - c).perp_dot(b - c);
        let lo = (a.min(b).min(c) - 0.5).floor().as_ivec2();
        let hi = (a.max(b).max(c) + 0.5).ceil().as_ivec2();
        if det.abs() <= 1e-12 || (hi - lo).max_element() > 2048 {
            continue;
        }
        let v = center(d.p[i]);
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let p = glam::DVec2::new(x as f64 + 0.5, y as f64 + 0.5) - c;
                let u = p.perp_dot(b - c) / det;
                let w = (a - c).perp_dot(p) / det;
                if u >= -1e-6 && w >= -1e-6 && 1. - u - w >= -1e-6 {
                    let j = (y.rem_euclid(1024) * 1024 + x.rem_euclid(1024)) as usize;
                    let k = n[j] as usize;
                    if k < 6 && last[j][..k].iter().all(|p| p.distance_squared(v) >= 0.0016) {
                        last[j][k] = v;
                        n[j] += 1
                    }
                }
            }
        }
    }
    n
}
fn repeats(ctx: &Context, x: &mut Surface, nz: &[u8], ids: &[usize]) -> Result<()> {
    let Some(st) = x.stock else { return Ok(()) };
    let d = ctx.s.dcs;
    let g = Grid::of(x.out);
    let rack = Regex::new(&format!("(?i){RACK}"))?;
    let special = ctx.plan.racks.as_deref().map(Regex::new).transpose()?;
    let n = copies(d, ids);
    if !n.iter().any(|&k| k >= 4) {
        return Ok(());
    }
    let at = |i: usize| {
        let v = uv(d.uv[i]);
        (v.x.rem_euclid(1.) * 1024.) as usize % 1024
            + 1024 * (((1. - v.y).rem_euclid(1.) * 1024.) as usize % 1024)
    };
    let mut by = BTreeMap::new();
    for &i in ids {
        by.entry(d.part[i]).or_insert_with(Vec::new).push(i)
    }
    let mut done = vec![false; g.len()];
    for (o, k) in by {
        let part = &d.parts[o as usize];
        let a = k.iter().map(|&i| area(d.p[i])).sum::<f32>();
        let shared = |n: &[u8]| {
            k.iter()
                .filter(|&&i| n[at(i)] >= 4)
                .map(|&i| area(d.p[i]))
                .sum::<f32>()
        };
        if a < 0.03
            || shared(&n) < 0.8 * a
            || k.iter()
                .filter(|&&i| {
                    let [a, b, c] = d.p[i];
                    a.distance(b).max(b.distance(c)).max(a.distance(c)) > 0.35
                })
                .map(|&i| area(d.p[i]))
                .sum::<f32>()
                > 0.05 * a
            || k.iter()
                .any(|&i| rack.is_match(&format!("{part} {}", d.mats[d.mat[i] as usize])))
        {
            continue;
        }
        if !special
            .as_ref()
            .is_some_and(|r| r.is_match(&format!("{part} ")))
            && shared(&copies(d, &k)) < 0.8 * a
        {
            continue;
        }
        let mut m = raster(g, d, k);
        let mut idx = Vec::new();
        for (j, v) in m.iter_mut().enumerate() {
            *v &= x.cover[j];
            if *v != 0 {
                idx.push(j)
            }
        }
        let l = idx.len();
        if l < 50
            || idx.iter().filter(|&&i| done[i]).count() * 5 > l
            || idx.iter().filter(|&&i| x.known[i] != 0).count() * 2 < l
            || idx.iter().filter(|&&i| nz[i] != 0).count() * 10 > 3 * l
        {
            continue;
        }
        let colors: Vec<_> = idx
            .iter()
            .filter(|&&i| x.known[i] != 0)
            .step_by((l / 20000).max(1))
            .map(|&i| rgb(x.out.px[i]))
            .collect();
        let first = mode(colors.iter().map(|&c| (c, 1.)), 12.).0;
        let same: Vec<_> = colors
            .into_iter()
            .filter(|&c| (c - first).abs().max_element() < 0.08)
            .collect();
        let tone = same.iter().copied().sum::<Vec3>() / same.len().max(1) as f32;
        let base = reference(Some(st), &idx);
        for (i, &v) in g.dil(&m, 3).iter().enumerate() {
            if v != 0 && (m[i] != 0 || x.cover[i] == 0) {
                x.out.px[i] = byte(tone * shade(Some(st), i, base, 0.6))
            }
        }
        for i in idx {
            done[i] = true
        }
    }
    Ok(())
}
fn bases(w: &Mesh, tex: &Skins, ids: &[usize]) -> Vec<Vec3> {
    let mut bins = BTreeMap::new();
    let mut total = 0.;
    for &i in ids {
        let c = wt_color(w, i, tex);
        let a = area(w.p[i]);
        let key = (c * 24.).map(f32::round_ties_even).as_ivec3().to_array();
        let q = bins.entry(key).or_insert((Vec3::ZERO, 0f32));
        q.0 += a * c;
        q.1 += a;
        total += a
    }
    let mut left: Vec<_> = bins.into_values().map(|(v, a)| (v / a, a)).collect();
    let mut found = Vec::new();
    while !left.is_empty() && found.len() < 12 {
        let Some(&(m, _)) = left.iter().rev().max_by(|a, b| a.1.total_cmp(&b.1)) else {
            break;
        };
        let mut sum = Vec3::ZERO;
        let mut wt = 0.;
        left.retain(|&(c, w)| {
            if (c - m).abs().max_element() < 0.05 {
                sum += c * w;
                wt += w;
                false
            } else {
                true
            }
        });
        found.push((wt / total, sum / wt))
    }
    found.sort_by(|a, b| b.0.total_cmp(&a.0));
    let cut = found.first().map_or(0., |x| (0.3 * x.0).max(0.08));
    found
        .into_iter()
        .enumerate()
        .filter_map(|(k, (a, c))| (k == 0 || a >= cut).then_some(c))
        .collect()
}
fn weak(d: &Mesh, k: &mut Vec<usize>) {
    let ratio = |i: usize| {
        let [a, b, c] = d.uv[i];
        let v = (b - a).perp_dot(c - a).abs() / 2.;
        let a = area(d.p[i]);
        (a / v.max(1e-12), a, v)
    };
    let mut v: Vec<_> = k
        .iter()
        .map(|&i| ratio(i))
        .filter(|x| x.1 > 1e-7 && x.2 > 1e-10)
        .collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut left = v.iter().map(|x| x.1).sum::<f32>() / 2.;
    if let Some(q) = v.iter().find(|x| {
        left -= x.1;
        left <= 0.
    }) {
        k.retain(|&i| {
            let (r, _, b) = ratio(i);
            b <= 0. || r >= q.0 / 25.
        })
    }
}
type RackPatch = (HashSet<usize>, Vec<usize>);

fn rack_coverage(
    patches: &mut BTreeMap<u32, RackPatch>,
    allow: &mut [bool],
    drawn: &[bool],
    part: u32,
    p: usize,
) {
    // UV scan conversion can miss a covered row along a shallow edge.
    if let Some((mask, _)) = patches.get_mut(&part) {
        if !drawn[p] {
            mask.insert(p);
        }
    } else {
        allow[p] = false;
    }
}

#[test]
fn projected_rack_edges_respect_shared_texels() {
    let mut patches = BTreeMap::from([(1, (HashSet::from([0]), vec![0]))]);
    let mut allow = [true; 3];
    rack_coverage(&mut patches, &mut allow, &[true, false, false], 2, 2);
    for p in [1, 2] {
        rack_coverage(&mut patches, &mut allow, &[true, false, false], 1, p);
    }
    assert!(patches[&1].0.contains(&1));
    assert_eq!(allow, [true, true, false]);
}

impl Context<'_> {
    fn racks(&self, x: &mut Surface, io: &dyn Source, ids: &[usize]) -> Result<bool> {
        let d = self.s.dcs;
        let w = &self.s.below;
        let g = Grid::of(x.out);
        let rx = Regex::new(&format!(
            "(?i){RACK}|{}",
            self.plan.racks.as_deref().unwrap_or(RACK)
        ))?;
        let skip = Regex::new(&format!("(?i){NOT}"))?;
        let exclude = Regex::new(&format!(
            "(?i){NOT}|glass|cockpit|pit|seat|wheel|gear|prop|blade|rotor|engine|nozz|sopl"
        ))?;
        let mut groups = BTreeMap::new();
        for &i in ids {
            groups
                .entry((d.part[i], d.mat[i]))
                .or_insert_with(Vec::new)
                .push(i)
        }
        let mut shades = Vec::new();
        if let Some(st) = x.stock
            && !x.known.is_empty()
        {
            let mut hist = [0usize; 1331];
            for i in (0..g.len())
                .filter(|&i| x.known[i] != 0 && x.cover[i] != 0)
                .step_by(17)
            {
                let q = (rgb(st.px[i]) * 10.)
                    .map(f32::round_ties_even)
                    .as_ivec3()
                    .to_array();
                hist[((q[0] * 11 + q[1]) * 11 + q[2]) as usize] += 1
            }
            let mut v: Vec<_> = hist
                .into_iter()
                .enumerate()
                .filter(|&(_, n)| n > 0)
                .collect();
            v.sort_by_key(|q| std::cmp::Reverse(q.1));
            shades.extend(v.into_iter().take(4).map(|(c, _)| {
                Vec3::new((c / 121) as f32, (c / 11 % 11) as f32, (c % 11) as f32) / 10.
            }))
        }
        let mut selected = vec![false; g.len()];
        let mut sel = Vec::new();
        for ((o, m), k) in groups {
            let name = format!("{} {} @{o}", d.parts[o as usize], d.mats[m as usize]);
            if rx.is_match(&name) && !skip.is_match(&name) {
                sel.extend(k);
                continue;
            }
            if let Some(st) = x.stock
                && !shades.is_empty()
                && !exclude.is_match(&name)
                && k.iter().map(|&i| area(d.p[i])).sum::<f32>() > 0.15
            {
                let mut idx = Vec::new();
                for &i in &k {
                    draw(g, d.uv[i], true, |p| {
                        if x.cover[p] != 0 && !selected[p] {
                            idx.push(p);
                            selected[p] = true;
                        }
                    });
                }
                for &i in &idx {
                    selected[i] = false;
                }
                if idx.len() < 200
                    || idx.iter().filter(|&&i| x.known[i] != 0).count() * 10 > idx.len() * 3
                {
                    continue;
                }
                let c = med(&idx.iter().map(|&i| rgb(st.px[i])).collect::<Vec<_>>());
                if shades.iter().any(|&q| (c - q).abs().max_element() < 0.12) {
                    sel.extend(k)
                }
            }
        }
        weak(d, &mut sel);
        if sel.is_empty() {
            return Ok(false);
        }
        let skin = skin_faces(self, false)?;
        let base = bases(w, self.tex, &skin);
        let pylon = Regex::new("(?i)pylon|pilon")?;
        let under =
            Regex::new(r"(?i)apu|aku|lau_|adapter|dbz|bdz|bd\d|rail|rack|launcher|holder|_pod")?;
        let pylons: Vec<_> = (0..w.len())
            .filter(|&i| {
                let name = &w.parts[w.part[i] as usize];
                pylon.is_match(name)
                    && !name.contains("_dmg")
                    && area(w.p[i]) > 1e-6
                    && super::skin(self.tex, w.mat[i] as i16).is_some()
            })
            .collect();
        let mut by = BTreeMap::<u32, RackPatch>::new();
        for i in sel {
            let (mask, tris) = by.entry(d.part[i]).or_default();
            tris.push(i);
            draw(g, d.uv[i], true, |p| {
                mask.insert(p);
                selected[p] = true;
            });
        }
        let mut allow = vec![true; g.len()];
        for k in 0..if x.known.is_empty() { 1 } else { 4 } {
            if let Some(m) = io.surface(x.t, (!x.known.is_empty()).then_some(k))? {
                m.check_surface(g, d.len())?;
                for (p, t) in m.px.into_iter().zip(m.tri) {
                    rack_coverage(
                        &mut by,
                        &mut allow,
                        &selected,
                        d.part[t as usize],
                        p as usize,
                    );
                }
            }
        }
        let mut patches: Vec<RackPatch> = Vec::new();
        for (mut m, mut k) in by.into_values() {
            let mut merge = Vec::new();
            for (i, (o, _)) in patches.iter().enumerate() {
                if m.intersection(o).count() * 5 > m.len().min(o.len()) {
                    merge.push(i)
                }
            }
            for i in merge.into_iter().rev() {
                let (o, q) = patches.remove(i);
                m.extend(o);
                k.extend(q)
            }
            patches.push((m, k))
        }
        let mut done = vec![false; g.len()];
        let mut changed = false;
        for (m, k) in patches {
            let mut idx: Vec<_> = m.into_iter().filter(|&i| allow[i]).collect();
            idx.sort_unstable();
            if idx.is_empty() {
                continue;
            }
            let seen = idx.iter().filter(|&&i| x.cover[i] != 0).count().max(1);
            let same =
                |bit| idx.iter().filter(|&&p| x.flags[p] & bit != 0).count() as f32 / seen as f32;
            let ref_l = reference(x.stock, &idx);
            if same(1) > 0.5 {
                if let Some(st) = x.stock {
                    let rest: Vec<_> = idx
                        .iter()
                        .copied()
                        .filter(|&p| {
                            x.cover[p] != 0
                                && if x.known.is_empty() {
                                    (rgb(x.out.px[p]) - rgb(st.px[p])).abs().max_element() <= 0.004
                                } else {
                                    x.known[p] == 0
                                }
                        })
                        .collect();
                    if rest.len() * 100 > idx.len() * 3 {
                        let tone = mode(
                            idx.iter()
                                .filter(|&&p| x.flags[p] & 1 != 0)
                                .step_by(7)
                                .map(|&p| (rgb(x.out.px[p]), 1.)),
                            12.,
                        )
                        .0;
                        for p in rest {
                            x.out.px[p] = byte(tone * shade(x.stock, p, ref_l, 0.45));
                            done[p] = true;
                            changed = true
                        }
                    }
                }
                continue;
            }
            let mut near = HashSet::new();
            let objects: HashSet<_> = k.iter().map(|&i| d.part[i]).collect();
            for o in objects {
                let (lo, hi) = bounds(k.iter().filter(|&&i| d.part[i] == o).flat_map(|&i| d.p[i]));
                for r in [0.35, 0.8, 1.6] {
                    let z: Vec<_> = skin
                        .iter()
                        .copied()
                        .filter(|&i| {
                            let c = center(w.p[i]);
                            inside(c, lo - r, hi + r)
                                || inside(c * Vec3::new(1., -1., 1.), lo - r, hi + r)
                        })
                        .collect();
                    if r == 1.6 || z.iter().map(|&i| area(w.p[i])).sum::<f32>() > 0.25 {
                        near.extend(z);
                        break;
                    }
                }
            }
            let weight = |q: &[usize]| q.iter().map(|&i| area(w.p[i])).sum::<f32>();
            let mut near: Vec<_> = near.into_iter().collect();
            near.sort_unstable();
            if weight(&near) < 0.05 {
                continue;
            }
            let (lo, hi) = bounds(k.iter().flat_map(|&i| d.p[i]));
            let size = k.iter().map(|&i| area(d.p[i])).sum::<f32>();
            let mut theirs: Vec<_> = pylons
                .iter()
                .copied()
                .filter(|&i| inside(center(w.p[i]), lo - 0.1, hi + 0.1))
                .collect();
            let bare: Vec<_> = theirs
                .iter()
                .copied()
                .filter(|&i| !under.is_match(&w.parts[w.part[i] as usize]))
                .collect();
            if weight(&bare) > 0.3 * size {
                theirs = bare
            }
            let mut like = weight(&theirs) > 0.3 * size;
            let total = weight(&theirs);
            theirs.retain(|&i| wt_color(w, i, self.tex).max_element() > 0.02);
            like &= weight(&theirs) > 0.5 * total;
            let colors = if like { &theirs } else { &near };
            let mut tone = mode(
                colors
                    .iter()
                    .map(|&i| (wt_color(w, i, self.tex), area(w.p[i]))),
                12.,
            )
            .0;
            if !like && !base.is_empty() {
                let mut share = vec![0.; base.len()];
                for &i in &near {
                    let c = wt_color(w, i, self.tex);
                    if let Some((j, d)) = base
                        .iter()
                        .map(|&q| (q - c).abs().max_element())
                        .enumerate()
                        .min_by(|x, y| x.1.total_cmp(&y.1))
                        && d < 0.07
                    {
                        share[j] += area(w.p[i])
                    }
                }
                let j = (0..share.len())
                    .rev()
                    .max_by(|&a, &b| share[a].total_cmp(&share[b]))
                    .unwrap_or(0);
                tone = base[if share[j] > weight(&near) * 0.03 {
                    j
                } else {
                    0
                }]
            }
            if same(2) > 0.45 {
                let mut c: Vec<_> = idx
                    .iter()
                    .filter(|&&p| x.flags[p] & 2 != 0)
                    .step_by(7)
                    .map(|&p| rgb(x.out.px[p]))
                    .collect();
                if c.iter().any(|v| v.max_element() > 0.02) {
                    c.retain(|v| v.max_element() > 0.02)
                }
                let (main, share) = mode(c.into_iter().map(|c| (c, 1.)), 12.);
                if share > 0.4 {
                    tone = main
                }
            }
            let mut mask = vec![0; g.len()];
            for i in idx {
                mask[i] = 1
            }
            for (i, &v) in g.dil(&mask, 4).iter().enumerate() {
                if v != 0 && !done[i] && (mask[i] != 0 || x.cover[i] == 0) {
                    x.out.px[i] = byte(tone * shade(x.stock, i, ref_l, 0.45));
                    done[i] = true;
                    changed = true
                }
            }
        }
        Ok(changed)
    }
}

fn selected(d: &Mesh, ids: &[usize], part: &Part, side: Option<&str>) -> Result<Vec<usize>> {
    let rx = match part {
        Part::Pattern(r) => Some(Regex::new(r)?),
        _ => None,
    };
    Ok(ids
        .iter()
        .copied()
        .filter(|&i| {
            let y = center(d.p[i]).y;
            if side.is_some_and(|s| if s == "L" { y <= 0. } else { y >= 0. }) {
                return false;
            }
            match part {
                Part::Pattern(_) => rx
                    .as_ref()
                    .is_some_and(|r| r.is_match(&d.parts[d.part[i] as usize])),
                Part::Box([x, y, a, b]) => moved(d.uv[i])
                    .iter()
                    .all(|q| q.x >= *x && q.x <= *a && q.y >= *y && q.y <= *b),
            }
        })
        .collect())
}
fn outward(d: &Mesh) -> f32 {
    let mut z = 0.;
    let mut a = 0.;
    let mut signed = 0.;
    let mut sum = 0.;
    for (i, &[p, q, r]) in d.p.iter().enumerate() {
        if d.hidden[i] {
            continue;
        }
        let n = (q - p).cross(r - p).z as f64;
        let h = center(d.p[i]).z as f64;
        z += h * (n.abs() + 1e-12);
        a += n.abs() + 1e-12;
        signed += n;
        sum += h * n
    }
    if sum - signed * z / a > 0. { 1. } else { -1. }
}
fn interpolate(d: &Mesh, g: Grid, i: usize, j: usize) -> Vec3 {
    let [p, q, r] = moved(d.uv[i]);
    let x = Vec2::new(
        ((j % g.w) as f32 + 0.5) / g.w as f32,
        1. - ((j / g.w) as f32 + 0.5) / g.h as f32,
    );
    let mut det = (q - p).perp_dot(r - p);
    if det.abs() < 1e-14 {
        det = 1e-14
    }
    let u = (x - p).perp_dot(r - p) / det;
    let v = (q - p).perp_dot(x - p) / det;
    let k = Vec3::new(1. - u - v, u, v).clamp(Vec3::ZERO, Vec3::ONE);
    let [a, b, c] = d.p[i];
    (a * k.x + b * k.y + c * k.z) / k.element_sum()
}
impl Context<'_> {
    fn patches(&self, x: &mut Surface, ids: &[usize]) -> Result<()> {
        let d = self.s.dcs;
        let g = Grid::of(x.out);
        let image = &mut x.out.px;
        for Touch(name, [x0, y0, x1, y1], c, bare) in &self.plan.touch {
            if name != &x.t.name {
                continue;
            }
            let at = |v: f32, n: usize| ((v * n as f32) as usize).min(n);
            for y in at(1. - y1, g.h)..at(1. - y0, g.h) {
                for i in y * g.w + at(*x0, g.w)..y * g.w + at(*x1, g.w) {
                    if bare.is_none()
                        || x.stock.is_none_or(|s| {
                            (rgb(image[i]) - rgb(s.px[i])).abs().max_element() < 0.016
                        })
                    {
                        image[i] = *c
                    }
                }
            }
        }
        if let Some(st) = x.stock {
            for &(old, new, off) in &self.plan.retint {
                let old = rgb(old);
                let new = rgb(new);
                image.par_iter_mut().enumerate().for_each(|(i, c)| {
                    let s = rgb(st.px[i]);
                    let k = s.dot(old) / old.length_squared();
                    if k > 0.4
                        && x.known[i] == 0
                        && (s - rgb(*c)).abs().max_element() < 0.016
                        && (s - k * old).abs().max_element() < off * k.max(0.4)
                    {
                        *c = byte(k * new)
                    }
                })
            }
        }
        for Flat(name, part, view, side, how) in self.plan.flat.iter().flatten() {
            if name != &x.t.name {
                continue;
            }
            let dir = match view.as_str() {
                "left" => Vec3::NEG_Y,
                "right" => Vec3::Y,
                "top" => Vec3::NEG_Z,
                "bottom" => Vec3::Z,
                "near" => Vec3::ZERO,
                _ => return Err(Error::Input(view.clone())),
            };
            let mut k = selected(d, ids, part, side.as_deref())?;
            let lighter = how.as_deref() == Some("lighter");
            let sign = outward(d);
            k.retain(|&i| {
                dir == Vec3::ZERO
                    || d.normal(i).dot(dir) * sign < if lighter { -0.05 } else { -0.3 }
            });
            if k.is_empty() {
                continue;
            }
            let mut own = vec![u32::MAX; g.len()];
            for &i in &k {
                draw(g, d.uv[i], false, |j| own[j] = i as u32)
            }
            let w = self.s.wt;
            let wt: Vec<_> = (0..w.len())
                .filter(|&i| skin(self.tex, w.mat[i] as i16).is_some())
                .collect();
            if wt.is_empty() {
                continue;
            }
            let geom: Vec<_> = wt.iter().map(|&i| w.p[i]).collect();
            let bvh = gpu::Bvh::new(&geom, None, None).map_err(|e| Error::Input(e.to_string()))?;
            drop(geom);
            let query = if dir == Vec3::ZERO {
                gpu::Query::Nearest
            } else {
                gpu::Query::First
            };
            let mut new = vec![0; g.len()];
            let mut shifts = vec![Vec3::ZERO];
            if lighter {
                for axis in [Vec3::X, Vec3::Y] {
                    shifts.extend([axis * 0.015, axis * (-0.015)])
                }
            }
            let target: Vec<_> = (0..g.len()).filter(|&j| own[j] != u32::MAX).collect();
            for ids in target.chunks(200000) {
                let mut best = vec![None; ids.len()];
                for &shift in &shifts {
                    let rays: Vec<_> = ids
                        .iter()
                        .map(|&j| gpu::Ray {
                            origin: interpolate(d, g, own[j] as usize, j) + shift - dir * 3.,
                            near: 0.,
                            direction: dir,
                            far: if dir == Vec3::ZERO { 0.5 } else { 6. },
                        })
                        .collect();
                    let hits = gpu::cpu::cast(&bvh, &rays, query, gpu::Filter::default())
                        .map_err(|e| Error::Input(e.to_string()))?;
                    let mut count = vec![0; self.tex.len()];
                    for h in hits.iter().filter(|h| h.found()) {
                        count[w.mat[wt[h.face as usize]] as usize] += 1
                    }
                    for (q, h) in hits.iter().enumerate() {
                        if !h.found() {
                            continue;
                        }
                        let i = wt[h.face as usize];
                        let id = w.mat[i] as usize;
                        let [a, b, c] = w.uv[i];
                        let [u, v] = h.w;
                        let uv = a * u + b * v + c * (1. - u - v);
                        if let Some(t) = &self.tex[id] {
                            let size = Grid::of(&t.image);
                            let c = if count[id] >= 32000 {
                                let p = uv - uv.floor();
                                rgb(t.image.px[((p.x * size.w as f32) as usize % size.w)
                                    + size.w * (((1. - p.y) * size.h as f32) as usize % size.h)])
                            } else {
                                let ext = Vec2::new(size.w as f32, size.h as f32);
                                let z = (uv - uv.floor()) * ext - 0.5;
                                let uv = ((z * 32.).round() / 32. + 0.5)
                                    .clamp(Vec2::splat(0.5), ext - 0.5)
                                    / ext;
                                look(&t.image, uv)
                            };
                            if best[q].is_none_or(|prev: Vec3| prev.element_sum() < c.element_sum())
                            {
                                best[q] = Some(c)
                            }
                        }
                    }
                }
                for (&j, c) in ids.iter().zip(best) {
                    if let Some(c) = c
                        && (!lighter || c.element_sum() > rgb(image[j]).element_sum() + 0.24)
                    {
                        image[j] = byte(c);
                        new[j] = 1
                    }
                }
            }
            if !new.contains(&1) {
                continue;
            }
            let mut other = vec![false; g.len()];
            for &i in ids {
                if k.binary_search(&i).is_err() {
                    draw(g, d.uv[i], false, |p| other[p] = true)
                }
            }
            let (_, near) = g.near(&new);
            for (i, &v) in g.dil(&new, 2).iter().enumerate() {
                if v != 0 && new[i] == 0 && !other[i] {
                    image[i] = image[near[i] as usize]
                }
            }
        }
        if let Some(st) = x.stock {
            for (name, part, c) in self.plan.tint.iter().flatten() {
                if name != &x.t.name {
                    continue;
                }
                let mut m = vec![0; g.len()];
                for i in selected(d, ids, part, None)? {
                    draw(g, d.uv[i], false, |p| m[p] = 1)
                }
                let m = g.dil(&m, 2);
                let light = |i: usize| rgb(st.px[i]).element_sum() / 3.;
                let mid = median(
                    &mut (0..g.len())
                        .filter(|&j| m[j] != 0)
                        .map(light)
                        .collect::<Vec<_>>(),
                )
                .max(0.001);
                for (i, &v) in m.iter().enumerate() {
                    if v != 0 {
                        image[i] = byte(rgb(*c) * (light(i) / mid).clamp(0., 1.25))
                    }
                }
            }
        }
        Ok(())
    }
    pub fn finish(
        &self,
        x: &mut Surface,
        io: &dyn Source,
        lab: grid::Labels,
        n: Vec<usize>,
    ) -> Result<()> {
        let ids = faces(self.s.dcs, x.t, false);
        let stock = self.protected(x, &ids)?;
        let restore = |x: &mut Surface| {
            if let Some(st) = x.stock {
                for (j, &v) in stock.iter().enumerate() {
                    if v != 0 {
                        x.out.px[j] = st.px[j]
                    }
                }
            }
        };
        restore(x);
        self.plain(x, &ids)?;
        self.small(x, io, lab, n)?;
        let ids = faces(self.s.dcs, x.t, true);
        repeats(self, x, &stock, &ids)?;
        self.racks(x, io, &ids)?;
        restore(x);
        self.patches(x, &ids)
    }
    pub fn detail(&self, d: &Detail, io: &mut dyn Source) -> Result<()> {
        let t = &d.texture;
        if d.alpha
            && !(d.opaque && Regex::new(&format!("(?i){RACK}"))?.is_match(&t.materials.join(" ")))
        {
            return Ok(());
        }
        let Some(map) = io.map(t, None)? else {
            return Ok(());
        };
        let g = map.size;
        let Some(st) = io.stock(t, g)? else {
            return Ok(());
        };
        if st.px.len() != g.len() {
            return Err(Error::Input(t.name.clone()));
        }
        let m = Rows::expand(map, self.s, false)?;
        let mut count = 0;
        let mut flags = vec![0; g.len()];
        for i in 0..m.len() {
            if skin(self.tex, m.raw[i].id).is_some() {
                flags[m.at(i)] = m.contact[i].flags();
                if m.contact[i].has(Contact::DETAIL) {
                    count += 1
                }
            }
        }
        let mut out = pic(
            g,
            g.map(|p| {
                let i = m.row[p] as usize;
                if i < m.len()
                    && m.contact[i].has(Contact::DETAIL)
                    && let Some(q) = skin(self.tex, m.raw[i].id)
                {
                    return byte(look(&q.image, m.raw[i].uv));
                }
                st.px[p]
            }),
        );
        let cover = m.mask(|_| true);
        let n = m.len();
        drop(m);
        let mut x = Surface {
            t,
            out: &mut out,
            stock: Some(&st),
            known: &[],
            cover: &cover,
            flags: &flags,
        };
        let changed = self.racks(&mut x, io, &faces(self.s.dcs, t, true))?;
        if count * 50 >= n.max(1) || changed {
            io.save(t, Picture::Diffuse(out))?
        }
        Ok(())
    }
}
