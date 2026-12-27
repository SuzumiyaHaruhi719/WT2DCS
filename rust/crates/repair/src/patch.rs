use super::*;
use gpu::Ray;
use mask::Mask;
use std::collections::HashMap;
use views::{Input, Scores, Votes};

fn root(p: &mut [usize], mut i: usize) -> usize {
    while p[i] != i {
        p[i] = p[p[i]];
        i = p[i]
    }
    i
}
// A shared vertex counts only at matching UV, winding and material.
fn pieces(d: &Surface, layer: bool) -> Vec<usize> {
    let mut parent: Vec<_> = (0..d.mesh.len()).collect();
    let mut first = HashMap::new();
    for i in 0..d.mesh.len() {
        if d.hidden[i] != 0 {
            continue;
        }
        let uv = d.coords(i, layer);
        let positive = (uv[1] - uv[0]).perp_dot(uv[2] - uv[0]) > 0.;
        let turn = (d.tex[i] as i32 as i64) * 4 + positive as i64 * 2;
        for (p, t) in d.mesh.p[i].into_iter().zip(uv) {
            let [x, y, z] = (p * 5000.).to_array().map(|a| a.round_ties_even() as i64);
            let [u, v] = (t * 16384.).to_array().map(|a| a.round_ties_even() as i64);
            let key = [x, y, z, u, v, turn]
                .into_iter()
                .zip([73856093, 19349663, 83492791, 2654435761, 40503, 6700417])
                .fold(0i64, |s, (x, b)| s.wrapping_add(x.wrapping_mul(b)));
            let j = *first.entry(key).or_insert(i);
            let (a, b) = (root(&mut parent, i), root(&mut parent, j));
            parent[a.max(b)] = a.min(b);
        }
    }
    for i in 0..parent.len() {
        parent[i] = root(&mut parent, i)
    }
    parent
}
fn components(m: &Mask, labels: &mut [u32]) -> usize {
    labels.fill(0);
    let w = m.w;
    let mut stack = Vec::new();
    let mut n = 1;
    for start in m.ones() {
        if labels[start] != 0 {
            continue;
        }
        stack.push(start);
        labels[start] = n;
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            for v in y.saturating_sub(1)..=(y + 1).min(labels.len() / w - 1) {
                for u in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let k = v * w + u;
                    if labels[k] == 0 && m.at(k) {
                        labels[k] = n;
                        stack.push(k)
                    }
                }
            }
        }
        n += 1;
    }
    n as usize
}
fn median(x: &mut [f32]) -> f32 {
    *x.select_nth_unstable_by((x.len() - 1) / 2, f32::total_cmp)
        .1
}
#[derive(Clone, Copy)]
pub struct Change {
    pub at: usize,
    pub was: Pixel,
    pub new: Pixel,
    pub cell: usize,
}
#[derive(Default)]
pub struct Patch {
    pub texture: usize,
    pub changes: Vec<Change>,
}
impl Patch {
    pub fn apply(&self, pics: &mut [Texture], new: bool) {
        for c in &self.changes {
            pics[self.texture].pixels[c.at] = if new { c.new } else { c.was }
        }
    }
    pub fn location(&self, d: &Surface, v: &Votes) -> (usize, Vec3, f32) {
        let mut hist = [0; 18];
        for c in &self.changes {
            let a = v.get(c.cell);
            if a.face().is_some() {
                hist[a.look()] += 1
            }
        }
        let side = argmax(&hist);
        let center = |i| {
            let [a, b, c] = d.mesh.p[i];
            (a + b + c) / 3.
        };
        let mut pts: Vec<_> = self
            .changes
            .iter()
            .filter_map(|c| {
                let a = v.get(c.cell);
                a.face().filter(|_| a.look() == side).map(center)
            })
            .collect();
        if pts.is_empty() {
            pts.push(center(0))
        }
        let mid = Vec3::from_array(std::array::from_fn(|j| {
            median(&mut pts.iter().map(|p| p[j]).collect::<Vec<_>>())
        }));
        let mut dist: Vec<_> = pts.iter().map(|p| p.distance(mid)).collect();
        dist.sort_unstable_by(f32::total_cmp);
        let q = (dist.len() - 1) as f32 * 0.95;
        let a = dist[q.floor() as usize];
        let b = dist[(q.ceil() as usize).min(dist.len() - 1)];
        (side, mid, a + (b - a) * q.fract())
    }
}
fn argmax<T: PartialOrd>(a: &[T]) -> usize {
    (1..a.len()).fold(0, |k, i| if a[i] > a[k] { i } else { k })
}
pub fn fine(b: &Scores, a: &Scores, near: bool) -> Option<(usize, bool)> {
    if b[0] <= if near { 0.001 } else { 0.003 } {
        return None;
    }
    for k in [0, 6] {
        if a[k] < b[k] * 0.5
            && a[k + 3] < b[k + 3] * 0.7
            && (a[k + 1] <= b[k + 1].max(b[k + 2] * 1.15) + 1e-5 || (near && a[k] < b[k] * 0.03))
        {
            return Some((k, a[k + 4] <= b[k + 4].max(b[k + 5]) * 1.1 + 1e-5));
        }
    }
    None
}

pub fn repaint(
    m: &Input,
    votes: &Votes,
    labels: &mut views::Labels,
    sheets: &mut [Option<Vec<usize>>; 2],
    mut progress: impl FnMut(f64),
) -> Result<Vec<Patch>> {
    let mut patches = vec![Patch::default()];
    for (id, &l) in m.layout.iter().enumerate() {
        progress(id as f64 / m.layout.len() as f64);
        let layer = m.dcs.layer == Some(id);
        let (w, h) = (l.w / 2, l.h / 2);
        let base = l.base as usize;
        let v = |i: usize| votes.get(base + i);
        if !(0..w * h).any(|i| v(i).yes > v(i).no) {
            continue;
        }
        let label = &mut vec![0; w * h][..];
        let guard = &m.guards[id];
        let seed = Mask::from_fn(w, h, |i| v(i).yes > v(i).no && !guard.at(i));
        let mut more = Mask::from_fn(w, h, |i| v(i).run.max(v(i).yes) > v(i).no && !guard.at(i));
        let n = components(&more.clone().grow(1), label);
        let mut has = vec![false; n];
        for i in seed.ones() {
            has[label[i] as usize] = true
        }
        let mut mm = Vec::new();
        for i in more.ones() {
            if !has[label[i] as usize] {
                continue;
            }
            if let Some(f) = v(i).face() {
                let [a, b, c] = m.dcs.mesh.p[f];
                let [s, t, u] = m.dcs.coords(f, layer);
                let area = (b - a).cross(c - a).length();
                let uv = (t - s).perp_dot(u - s).abs() * h as f32 * w as f32;
                mm.push((area / uv.max(1e-9)).sqrt());
            }
        }
        if mm.is_empty() {
            label.fill(0);
            continue;
        }
        more = Mask::from_fn(w, h, |i| has[label[i] as usize] && more.at(i));
        let mm = median(&mut mm).clamp(0.0005, 0.03) as f64;
        let c = ((0.008 / mm).round_ties_even() as usize).clamp(1, 16);
        let g = ((0.015 / mm).round_ties_even() as usize).clamp(1, 24);
        let full = more.clone().grow(c).shrink(c).or(&more).grow(g);
        let n = components(&full, label);
        let sheet = sheets[layer as usize].get_or_insert_with(|| pieces(m.dcs, layer));
        let mut tally = HashMap::new();
        for i in seed.ones() {
            if let Some(f) = v(i).face() {
                *tally.entry((label[i] as usize, sheet[f])).or_insert(0.) += v(i).yes
            }
        }
        let mut top = vec![(0., 0); n];
        for ((j, k), s) in tally {
            if (s, k) > top[j] {
                top[j] = (s, k)
            }
        }
        let mut main = Mask::empty(w, h);
        let mut lab = vec![NONE; w * h];
        for i in full.ones() {
            if let Some(f) = v(i).face()
                && top[label[i] as usize].1 == sheet[f]
            {
                lab[i] = i as u32;
                main.set(i)
            }
        }
        // First extend the dominant sheet. Only fill the remainder from other sheets.
        let mut updates = Vec::new();
        for rest in [false, true] {
            if rest {
                for (i, slot) in lab.iter_mut().enumerate() {
                    let a = v(i);
                    if *slot == NONE && a.face().is_some() {
                        *slot = i as u32
                    }
                }
            }
            for _ in 0..((0.006 / mm).round_ties_even() as usize).max(2) {
                for k in 0..4 {
                    for i in full.ones().filter(|&i| lab[i] == NONE) {
                        let (x, y) = (i % w, i / w);
                        let j = match k {
                            0 => y * w + (x + w - 1) % w,
                            1 => y * w + (x + 1) % w,
                            2 => (y + h - 1) % h * w + x,
                            _ => (y + 1) % h * w + x,
                        };
                        if lab[j] != NONE {
                            updates.push((i, lab[j]))
                        }
                    }
                    for (i, j) in updates.drain(..) {
                        lab[i] = j
                    }
                }
            }
        }
        let full = Mask::from_fn(w, h, |i| lab[i] != NONE && full.at(i) && !guard.at(i));
        let n = components(&full, label);
        let mut side = vec![[0.; 18]; n];
        for i in seed.ones().filter(|&i| main.at(i)) {
            side[label[i] as usize][v(i).look()] += v(i).yes
        }
        let side: Vec<_> = side.iter().map(|t| dirs()[argmax(t)].as_vec3()).collect();
        let start = patches.len() - 1;
        patches.resize_with(start + n, || Patch {
            texture: id,
            ..Default::default()
        });
        let mut rays = Vec::new();
        let mut indices = Vec::new();
        let mut flush = |rays: &mut Vec<Ray>, indices: &mut Vec<(usize, usize)>| -> Result<()> {
            if rays.is_empty() {
                return Ok(());
            }
            for ((i, at), hit) in indices.drain(..).zip(m.wt.cast(rays)?) {
                if let Some(new) = m.wt.paint(m.paints, hit, true) {
                    patches[start + label[i] as usize].changes.push(Change {
                        at,
                        was: m.pics[id].pixels[at],
                        new,
                        cell: base + i,
                    })
                }
            }
            rays.clear();
            Ok(())
        };
        for i in full.ones() {
            let d = side[label[i] as usize];
            let Some(f) = v(lab[i] as usize).face() else {
                continue;
            };
            if m.dcs.normals[f].dot(d).abs() <= 0.3 {
                continue;
            }
            let [a, b, c] = m.dcs.coords(f, layer);
            let (e1, e2) = (b - a, c - a);
            let det = e1.perp_dot(e2);
            if det.abs() <= 1e-12 {
                continue;
            }
            let [x, y, z] = m.dcs.mesh.p[f];
            for k in 0..4 {
                let at = l.texel(i, k);
                let p = glam::Vec2::new(
                    ((at % l.w) as f32 + 0.5) / l.w as f32,
                    1. - ((at / l.w) as f32 + 0.5) / l.h as f32,
                );
                let offset = ((a + b + c) / 3. - p).to_array().map(f32::round_ties_even);
                let h = p + glam::Vec2::from_array(offset) - a;
                let pt = x + (y - x) * (h.perp_dot(e2) / det) + (z - x) * (e1.perp_dot(h) / det);
                indices.push((i, at));
                rays.push(Ray {
                    origin: pt - d * 0.04,
                    direction: d,
                    near: 0.,
                    far: 0.08,
                });
                if rays.len() == 65536 {
                    flush(&mut rays, &mut indices)?
                }
            }
        }
        flush(&mut rays, &mut indices)?;
        for i in full.ones() {
            labels.insert(base + i, label[i] + start as u32)
        }
    }
    Ok(patches)
}
