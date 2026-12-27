use super::*;
use prep::*;
use spatial::*;

fn slots(m: &Rows, p: &Prep, k: i16, plan: &Plan, known: &[u8], stock: &Rgb) -> Vec<bool> {
    let g = m.g;
    let select = |i: usize| p.flags[i] & OK != 0 && p.hits[i].id == k;
    let mut mask = m.mask(select);
    let thick = g.dil(&g.open(&mask, 15), 4);
    for i in 0..m.len() {
        if thick[m.at(i)] != 0 && m.contact[i].has(Contact::SLOT) {
            mask[m.at(i)] = 0
        }
    }
    drop(thick);
    if !mask.contains(&1) {
        return vec![false; m.len()];
    }
    let lab = g.cc(&mask);
    let ring = g.dil(&mask, 3);
    let mut a = vec![[0f64; 4]; lab.boxes.len()];
    for i in 0..g.len() {
        let l = lab.at(i);
        if l != 0 {
            a[l][0] += grey(stock.px[i]) as f64;
            continue;
        }
        if ring[i] == 0 {
            continue;
        }
        // Only ring pixels need the highest nearby label.
        let j = g
            .window(i, 3)
            .indices(g)
            .map(|p| lab.at(p))
            .max()
            .unwrap_or(0);
        let r = m.row[i] as usize;
        if m.covered(i) {
            if p.flags[r] & OK == 0 || plan.stores.contains(&(p.hits[r].id as usize)) {
                continue;
            }
            a[j][1] += known[r] as f64
        }
        a[j][2] += 1.;
        a[j][3] += grey(stock.px[i]) as f64
    }
    (0..m.len())
        .map(|i| {
            let l = lab.at(m.at(i));
            let [c, n, d, b] = a[l];
            l != 0 && n >= 0.7 * d.max(1.) && c / (lab.boxes[l].area as f64) > 0.65 * b / d.max(1.)
        })
        .collect()
}
pub(crate) struct Paint<'a> {
    pub col: Vec<Color>,
    pub known: Vec<u8>,
    pub own: Vec<u8>,
    pub band: Vec<u8>,
    pub keep: Vec<u8>,
    pub m: &'a Rows,
}
impl Paint<'_> {
    fn openings(
        &mut self,
        raw: &(impl Fn(usize) -> Option<Color> + Sync),
        blank: &[bool],
        stock: Option<&Rgb>,
        vents: bool,
    ) {
        let m = self.m;
        let g = m.g;
        let trusted = |i: usize| self.known[i] != 0 && self.own[i] != 0;
        let mut tests = Vec::new();
        if vents {
            if let Some(st) = stock {
                let mask = m.mask(|i| grey(st.px[m.at(i)]) < 0.2);
                tests.push((2, g.close(&mask, 7)))
            }
        } else {
            let sel = |i: usize| !blank[i] && m.hit(i) && self.own[i] == 0;
            if (0..m.len()).any(|i| sel(i) && m.contact[i].has(Contact::RECESSED)) {
                let a = |p: usize| m.covered(p) && trusted(m.row[p] as usize);
                let hole = g.box_filter(
                    128,
                    |p| {
                        if a(p) {
                            [1., grey(self.col[m.row[p] as usize])]
                        } else {
                            [0., 0.]
                        }
                    },
                    |p, [count, sum]| {
                        let i = m.row[p] as usize;
                        (m.covered(p)
                            && sel(i)
                            && m.contact[i].has(Contact::RECESSED)
                            && raw(i)
                                .is_some_and(|c| grey(c) < (sum / count.max(1.) - 0.22).max(0.2)))
                            as u8
                    },
                );
                if hole.contains(&1) {
                    tests.push((0, g.close(&hole, 2)));
                    tests.push((3, hole))
                }
            }
            if (0..m.len()).filter(|&i| sel(i)).take(800).count() == 800 {
                let rej = m.mask(sel);
                let near = g.dil(&rej, 1);
                let q = g.box_filter(
                    20,
                    |p| {
                        let cover = m.covered(p);
                        [
                            cover as u8 as f32,
                            (cover && near[p] != 0 && rej[p] == 0) as u8 as f32,
                            rej[p] as f32,
                        ]
                    },
                    |p, [den, a, b]| {
                        (m.covered(p) && a > 0.1 * den.max(1.681) && b > 0.2 * den.max(1.681)) as u8
                    },
                );
                if q.contains(&1) {
                    tests.push((1, g.open(&g.close(&q, 10), 10)))
                }
            }
        }
        let holes = tests.iter().find(|q| q.0 == 3).map(|q| &q.1);
        for (kind, test) in &tests {
            if *kind == 3 {
                continue;
            }
            let lab = g.cc(test);
            let kind = *kind;
            for (k, &b) in lab.boxes.iter().enumerate().skip(1) {
                if b.area < [60, 2000, 400][kind]
                    || kind == 2 && (b.area * 10 > m.len() || b.area * 100 < b.grid().len() * 35)
                {
                    continue;
                }
                let win = b.expand(g, [9, 20, 12][kind]);
                let h = win.grid();
                let at = |j| win.at(g, j);

                let rows: Vec<_> = b
                    .indices(g)
                    .filter(|&p| lab.at(p) == k && m.covered(p))
                    .map(|p| m.row[p] as usize)
                    .collect();
                let points: Vec<_> = rows
                    .iter()
                    .copied()
                    .filter(|&i| kind != 0 || holes.is_some_and(|x| x[m.at(i)] != 0))
                    .map(|i| m.pos[i])
                    .collect();
                if points.len() < [40, 2, 200][kind] {
                    continue;
                }
                let sd = sigma(&points);
                if kind == 0 {
                    let (lo, hi) = bounds(points.iter().copied());
                    if (hi - lo).length() > 0.6 || sd.y < 0.22 * sd.z {
                        continue;
                    }
                } else if sd.y * 3.46 <= [0., 0.06, 0.04][kind]
                    || sd.z * 3.46 >= [0., 0.8, 0.7][kind]
                {
                    continue;
                }
                if kind < 2
                    && rows.iter().filter(|&&i| self.band[i] != 0).count() as f32
                        > [0.3, 0.1][kind] * b.area as f32
                {
                    continue;
                }
                let me = h.map(|j| (lab.at(at(j)) == k) as u8);
                let outer = h.dil(&me, [7, 15, 8][kind]);
                let inner = h.dil(&me, [0, 4, 3][kind]);
                let ring: Vec<_> = (0..h.len())
                    .filter(|&j| outer[j] != 0 && inner[j] == 0 && m.covered(at(j)))
                    .map(|j| m.row[at(j)] as usize)
                    .filter(|&i| kind == 2 || self.known[i] != 0 && self.own[i] != 0)
                    .collect();
                if ring.len() < [30, 100, 100][kind] {
                    continue;
                }
                let mut around: Vec<_> = ring
                    .iter()
                    .filter(|&&i| self.known[i] != 0)
                    .map(|&i| grey(self.col[i]))
                    .collect();
                let hit = |i: usize| {
                    m.hit(i)
                        && !blank[i]
                        && (kind != 0 || self.own[i] == 0 && m.contact[i].has(Contact::RECESSED))
                };
                if let Some(st) = stock.filter(|_| kind == 2) {
                    let hue = |c: Color| {
                        let v = rgb(c);
                        v.max_element() - v.min_element()
                    };
                    let lum = |v: &[usize]| {
                        median(&mut v.iter().map(|&i| grey(st.px[m.at(i)])).collect::<Vec<_>>())
                    };
                    if lum(&ring) < lum(&rows) + 0.12
                        || rows.iter().filter(|&&i| hue(st.px[m.at(i)]) > 0.15).count() * 5
                            > rows.len()
                        || around.is_empty()
                        || median(&mut around) < 0.35
                    {
                        continue;
                    }
                    let total = rows.iter().filter(|&&i| hit(i)).count();
                    let dark = rows
                        .iter()
                        .filter(|&&i| {
                            hit(i) && raw(i).is_none_or(|c| grey(c) < 0.25 && hue(c) < 0.15)
                        })
                        .count();
                    if dark * 10 < 3 * total.max(1) {
                        continue;
                    }
                    for (j, &x) in h.dil(&me, 2).iter().enumerate() {
                        let p = at(j);
                        if x != 0 && m.covered(p) {
                            let i = m.row[p] as usize;
                            self.col[i] = st.px[p];
                            self.known[i] = 1
                        }
                    }
                } else {
                    let mut colors = Vec::new();
                    let mut total = 0;
                    for &i in &rows {
                        if hit(i) {
                            total += 1;
                            if let Some(c) = raw(i)
                                && (kind != 0 || holes.is_some_and(|x| x[m.at(i)] != 0))
                            {
                                colors.push(grey(c))
                            }
                        }
                    }
                    if colors.is_empty()
                        || kind == 1 && colors.len() * 10 < 6 * total
                        || median(&mut around) < median(&mut colors) + [0.15, 0.1][kind]
                    {
                        continue;
                    }
                    for &i in &rows {
                        if hit(i)
                            && let Some(c) = raw(i)
                        {
                            self.col[i] = c;
                            self.known[i] = 1;
                            self.keep[i] = 1
                        }
                    }
                }
            }
        }
    }
    fn next_door(&mut self, s: &Scene, edge: &serde_json::Value) {
        let m = self.m;
        let g = m.g;
        if self.known.iter().filter(|&&x| x == 0).take(50).count() < 50 {
            return;
        }
        let cover = m.mask(|_| true);
        let lab = g.cc(&cover);
        let good = m.mask(|i| self.known[i] != 0);
        let n = holes::counts(&lab, &good);
        let bad = |k: usize| 100 * n[k] < 35 * lab.boxes[k].area;
        let (miss, edge_mask) = holes::rims(g, &m.mask(|i| self.known[i] == 0), &cover);
        let todo: Vec<_> = (0..m.len())
            .filter(|&i| {
                self.known[i] == 0 && (bad(lab.at(m.at(i))) || edge_mask[miss.at(m.at(i))])
            })
            .collect();
        if todo.len() < 50 {
            return;
        }
        let (lo, hi) = bounds(todo.iter().map(|&i| m.pos[i]));
        drop(cover);
        let mut near = vec![None; todo.len()];
        let mut deep = if edge == true {
            vec![None; todo.len()]
        } else {
            Vec::new()
        };
        for (r, d) in [(30, 0.18), (10, 0.10), (2, 0.10)] {
            if r == 30 && edge != true || r == 2 && near.iter().all(Option::is_some) {
                continue;
            }
            let core = g.ero(&good, r);
            let src: Vec<_> = (0..m.len())
                .filter(|&i| {
                    core[m.at(i)] != 0
                        && m.pos[i].cmpge(lo - 0.18).all()
                        && m.pos[i].cmple(hi + 0.18).all()
                })
                .collect();
            if src.len() < 50 {
                continue;
            }
            let step = if src.len() > 1500000 {
                1 + src.len() / 1500000
            } else {
                1
            };
            let tree = Tree::new(&m.pos, src.into_iter().step_by(step));
            let obj = |i: usize| s.dcs.part[m.tri[i] as usize];
            let out = if r == 30 { &mut deep } else { &mut near };
            out.par_iter_mut().zip(&todo).for_each(|(q, &i)| {
                if q.is_some() {
                    return;
                }
                *q = tree.near::<6>(m.pos[i], d).indices().find(|&j| {
                    let a = m.normal(j).dot(m.normal(i));
                    obj(j) == obj(i) && a > 0.7
                        || a > 0.95 && (m.pos[j] - m.pos[i]).dot(m.normal(i)).abs() < 0.015
                })
            })
        }
        let soft = |p| {
            holes::soft(g, p, |j| {
                (good[j] != 0).then(|| self.col[m.row[j] as usize])
            })
        };
        if edge == true {
            let spread = |v: &[Option<usize>]| {
                let mut z = vec![(Vec3::ZERO, Vec3::ZERO, 0usize); miss.boxes.len()];
                for (&i, &q) in todo.iter().zip(v) {
                    if let Some(j) = q {
                        let c = soft(m.at(j)) * 255.;
                        let a = &mut z[miss.at(m.at(i))];
                        a.0 += c;
                        a.1 += c * c;
                        a.2 += 1
                    }
                }
                z.into_iter()
                    .map(|(a, b, n)| {
                        let d = n.max(1) as f32;
                        ((b / d - a * a / (d * d)).max_element().max(0.).sqrt(), n)
                    })
                    .collect::<Vec<_>>()
            };
            let e = spread(&near);
            let d = spread(&deep);
            for (a, &i) in todo.iter().enumerate() {
                let k = miss.at(m.at(i));
                let (sd, nd) = d[k];
                let (se, ne) = e[k];
                if sd < 18.
                    && se > (1.3 * sd).max(14.)
                    && nd * 5 >= 4 * ne
                    && ne > 0
                    && deep[a].is_some()
                {
                    near[a] = deep[a]
                }
            }
        }
        let mut cnt = vec![[0; 2]; n.len()];
        for (&i, v) in todo.iter().zip(&near) {
            let q = &mut cnt[lab.at(m.at(i))];
            q[0] += 1;
            q[1] += v.is_some() as usize
        }
        let changes: Vec<_> = todo
            .par_iter()
            .zip(near)
            .filter_map(|(&i, j)| {
                let p = m.at(j?);
                let k = lab.at(m.at(i));
                if bad(k) && cnt[k][1] * 5 < 3 * cnt[k][0] {
                    return None;
                }
                let c = if edge == "main" {
                    let mut list = [Vec3::ZERO; 225];
                    let mut used = 0;
                    for y in (-42..=42).step_by(6) {
                        for x in (-42..=42).step_by(6) {
                            let j = ((p / g.w) as i32 + y).clamp(0, g.h as i32 - 1) as usize * g.w
                                + ((p % g.w) as i32 + x).clamp(0, g.w as i32 - 1) as usize;
                            if good[j] != 0 && lab.at(j) == lab.at(p) {
                                list[used] = soft(j);
                                used += 1;
                            }
                        }
                    }
                    let list = &mut list[..used];
                    let mid = (list.len() - 1) / 2;
                    *list
                        .select_nth_unstable_by(mid, |a, b| {
                            a.element_sum().total_cmp(&b.element_sum())
                        })
                        .1
                } else {
                    soft(p)
                };
                Some((i, byte(c)))
            })
            .collect();
        for (i, c) in changes {
            self.col[i] = c;
            self.known[i] = 1
        }
    }
}
pub(crate) fn bounds(points: impl Iterator<Item = Vec3>) -> (Vec3, Vec3) {
    points.fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(lo, hi), p| (lo.min(p), hi.max(p)),
    )
}
pub(crate) struct Context<'a> {
    pub s: &'a Scene<'a>,
    pub plan: &'a Plan,
    pub tex: &'a Skins,
    pub hd: Tree,
}
impl Context<'_> {
    pub fn group(
        &self,
        m: &Rows,
        p: Prep,
        stock: Option<&Rgb>,
        decal: bool,
        f: &mut Repair,
    ) -> Result<(Vec<Color>, Vec<u8>)> {
        let tex = self.tex;
        let plan = self.plan;
        let g = m.g;
        let n = m.len();
        let mut a = Paint {
            m,
            col: vec![[0; 3]; n],
            known: vec![0; n],
            own: p
                .flags
                .iter()
                .map(|v| ((v & OWN != 0) && (v & (FP | HOLE) == 0)) as u8)
                .collect(),
            band: p.flags.iter().map(|v| (v & BAND != 0) as u8).collect(),
            keep: vec![0; n],
        };
        let raw = |i: usize| {
            let h = m.raw[i];
            skin(tex, h.id)
                .filter(|_| !plan.stores.contains(&(h.id as usize)))
                .map(|t| byte(look(&t.image, h.uv)))
        };
        a.col
            .par_iter_mut()
            .zip(&mut a.known)
            .enumerate()
            .for_each(|(i, (x, v))| {
                let h = p.hits[i];
                if p.flags[i] & OK != 0
                    && let Some(t) = skin(tex, h.id)
                {
                    *x = byte(look(&t.image, h.uv));
                    *v = 1
                }
            });
        if let Some(st) = stock {
            let mut visible = vec![false; tex.len()];
            for (h, flag) in p.hits.iter().zip(&p.flags) {
                if *flag & OK != 0
                    && let Some(v) = visible.get_mut(h.id as usize)
                {
                    *v = true;
                }
            }
            for (k, t) in tex.iter().enumerate() {
                if t.is_some() || plan.stores.contains(&k) || !visible[k] {
                    continue;
                }
                let reject = slots(m, &p, k as i16, plan, &a.known, st);
                for (i, h) in p.hits.iter().enumerate() {
                    if h.id == k as i16 && p.flags[i] & OK != 0 && !reject[i] {
                        a.col[i] = st.px[m.at(i)];
                        a.known[i] = 1
                    }
                }
            }
        }
        drop(p.hits);
        let mut blank = vec![false; n];
        if m.inside.contains(&true) {
            let dark = |i: usize| a.known[i] != 0 && grey(a.col[i]) < 0.2;
            let mut dim = m.mask(|i| dark(i) && m.inside[i]);
            let near = g.dil(&dim, 25);
            for i in 0..n {
                if dark(i) && p.flags[i] & HOLE != 0 {
                    dim[m.at(i)] |= near[m.at(i)]
                }
            }
            let dim = g.dil(&dim, 3);
            for (i, b) in blank.iter_mut().enumerate() {
                if dim[m.at(i)] != 0 && a.known[i] != 0 {
                    *b = true;
                    a.own[i] = 0
                }
            }
        }
        a.openings(&raw, &blank, None, false);
        for (i, x) in a.own.iter_mut().enumerate() {
            *x = (p.flags[i] & OWN != 0 && !blank[i]) as u8
        }
        bridge::finish(&mut a, &p.flags, &self.hd, self.s, f)?;
        if stock.is_some() {
            a.openings(&raw, &blank, stock, true)
        }
        if !decal {
            a.next_door(self.s, &plan.edge_lines)
        }
        Ok((a.col, a.known))
    }
}
