use super::*;
use grid::Bounds;

fn plain(im: &Rgb, idx: &[usize], tol: f32, share: f32) -> bool {
    if idx.is_empty() {
        return false;
    }
    let mut hist = [[0usize; 256]; 3];
    for &i in idx {
        for (h, c) in hist.iter_mut().zip(im.px[i]) {
            h[c as usize] += 1
        }
    }
    let center = hist.map(|h| {
        let mut n = 0;
        let mut lo = None;
        for (i, v) in h.into_iter().enumerate() {
            n += v;
            if 2 * n >= idx.len() {
                lo.get_or_insert(i);
            }
            if 2 * n > idx.len() {
                return (lo.unwrap_or(i) + i) as f32 / 2.;
            }
        }
        0.
    });
    idx.iter()
        .filter(|&&i| (0..3).all(|k| (im.px[i][k] as f32 - center[k]).abs() < tol * 255.))
        .count() as f32
        >= share * idx.len() as f32
}
/// Min-area rectangle of a connected component, from its convex hull.
pub(crate) fn axes(g: Grid, b: Bounds, l: &[u32], id: u32) -> [f32; 2] {
    let mut pts = Vec::new();
    for y in b.y..b.bottom {
        let mut row = (b.x..b.right).filter(|&x| l[y * g.w + x] == id);
        if let Some(x) = row.next() {
            pts.push(Vec2::new(x as f32, y as f32));
            if let Some(x) = row.next_back() {
                pts.push(Vec2::new(x as f32, y as f32))
            }
        }
    }
    let mut hull: Vec<Vec2> = Vec::new();
    for _ in 0..2 {
        let base = hull.len();
        for &p in &pts {
            while hull.len() >= base + 2 {
                let a = hull[hull.len() - 2];
                let q = hull[hull.len() - 1];
                if (q - a).perp_dot(p - a) > 0. {
                    break;
                }
                hull.pop();
            }
            hull.push(p)
        }
        hull.pop();
        pts.reverse()
    }
    let mut best = f32::INFINITY;
    let mut sides = [0.; 2];
    for i in 0..hull.len() {
        let e = (hull[(i + 1) % hull.len()] - hull[i]).normalize_or_zero();
        let span = |u: Vec2| {
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for p in &hull {
                let a = p.dot(u);
                lo = lo.min(a);
                hi = hi.max(a)
            }
            hi - lo
        };
        let a = span(e);
        let c = span(e.perp());
        if a * c < best {
            best = a * c;
            sides = [a.min(c), a.max(c)]
        }
    }
    sides
}
pub(crate) fn upscale(im: &Rgb) -> Rgb {
    let g = Grid::of(im);
    let q = 2048usize.div_ceil(g.w);
    let h = Grid {
        w: g.w * q,
        h: g.h * q,
    };
    let axis = |x: usize, n: usize| {
        let u = (x as f32 + 0.5) / q as f32 - 0.5;
        let a = u - u.floor();
        let cubic = |t: f32| {
            if t <= 1. {
                (1.25 * t - 2.25) * t * t + 1.
            } else {
                ((-0.75 * t + 3.75) * t - 6.) * t + 3.
            }
        };
        [-1, 0, 1, 2].map(|k| {
            (
                (u.floor() as isize + k).clamp(0, n as isize - 1) as usize,
                cubic((a - k as f32).abs()),
            )
        })
    };
    let px = h.map(|i| {
        let mut v = Vec3::ZERO;
        for (y, b) in axis(i / h.w, g.h) {
            for (x, a) in axis(i % h.w, g.w) {
                v += rgb(im.px[y * g.w + x]) * (a * b)
            }
        }
        byte(v)
    });
    pic(h, px)
}
#[derive(Default)]
pub(crate) struct Footprint {
    pub holes: Vec<u32>,
    pub ends: Vec<[u32; 3]>,
}
// A wider square close can fuse a seam with an adjacent blob and lose both.
fn seam_bands(im: &Rgb, dark: &[u8], seam: &[u8], r: usize) -> grid::Labels {
    let g = Grid::of(im);
    let mut joined = g.close(dark, 2 * r);
    let labels = g.cc(&joined);
    let mut changed = false;
    for &b in labels.boxes.iter().skip(1) {
        let size = b.grid();
        let (step, room) = if size.h == 1 {
            (1, g.w - b.right)
        } else if size.w == 1 {
            (g.w, g.h - b.bottom)
        } else {
            continue;
        };
        let length = size.w.max(size.h);
        if length > 50 * r || room <= 4 * r + 1 {
            continue;
        }
        let i = (b.bottom - 1) * g.w + b.right - 1;
        let color = rgb(im.px[i]);
        for k in 1..=room.min(12 * r + 1) {
            let j = i + k * step;
            if seam[j] == 0 || (rgb(im.px[j]) - color).abs().max_element() >= 0.08 {
                break;
            }
            let other = labels.at(j);
            if other == 0 {
                continue;
            }
            let q = labels.boxes[other].grid();
            let len = q.w.max(q.h);
            if (if step == 1 { q.h == 1 } else { q.w == 1 })
                && len <= 50 * r
                && length + k + len - 2 >= 50 * r
            {
                for t in 1..k {
                    joined[i + t * step] = 1;
                }
                changed = true;
            }
            break;
        }
    }
    if changed {
        drop(labels);
        g.cc(&joined)
    } else {
        labels
    }
}
#[test]
fn seam_gaps_need_continuous_colour() {
    let g = Grid { w: 90, h: 90 };
    let mut im = pic(g, vec![[59; 3]; g.len()]);
    let dark = g.map(|i| {
        let (x, y) = (i % g.w, i / g.w);
        let line = |p: usize, n: usize| (5..30).contains(&p) || (30 + n..70).contains(&p);
        ((y == 5 && line(x, 12)) || (y == 32 && line(x, 13)) || (x == 80 && line(y, 10))) as u8
    });
    let seam = vec![1; g.len()];
    let joined = seam_bands(&im, &dark, &seam, 1);
    assert_ne!(joined.at(5 * g.w + 35), 0);
    assert_eq!(joined.at(32 * g.w + 35), 0);
    assert_ne!(joined.at(35 * g.w + 80), 0);
    im.px[5 * g.w + 36] = [255; 3];
    assert_eq!(seam_bands(&im, &dark, &seam, 1).at(5 * g.w + 35), 0);
}
pub(crate) fn clean(
    id: usize,
    t: &mut Skin,
    footprint: Footprint,
    f: &mut Repair,
    io: &dyn Source,
) -> Result<()> {
    if footprint.holes.is_empty() && footprint.ends.is_empty() {
        // Python leaves the original path in the texture plan in this case.
        if let Some(original) = t.small.take() {
            t.image = original;
        }
        return Ok(());
    }
    let g = Grid::of(&t.image);
    let r = (g.w / 2048).max(1);
    let part = &zstd::bulk::decompress(&t.cover, g.len())?;
    if part.len() != g.len() {
        return Err(Error::Input("WT coverage dimensions".into()));
    }
    let mut fp = vec![0; g.len()];
    let mut fh = vec![0; g.len()];
    let mut refs = std::collections::HashMap::new();
    for i in footprint.holes {
        fh[i as usize] = 1
    }
    for [j, a, b] in footprint.ends {
        let (j, a, b) = (j as usize, a as usize, b as usize);
        fp[j] = 1;
        let [lo, hi] = [a, b].map(|i| grey(t.image.px[i]));
        let z = refs.entry(j).or_insert((0f32, 0f32, 0, 0));
        z.0 = z.0.max(lo.min(hi));
        z.1 = z.1.max(lo.max(hi));
        z.2 = a;
        z.3 = b;
    }
    if !refs.is_empty() {
        let c = g.cc(&g.dil(&fp, 3 * r));
        let mut count = vec![0; c.boxes.len()];
        for &i in refs.keys() {
            count[c.at(i)] += 1
        }
        for &i in refs.keys() {
            let b = c.boxes[c.at(i)];
            let q = b.grid();
            if q.w.max(q.h) < 40 * r || count[c.at(i)] * 10 < b.area {
                fp[i] = 0
            }
        }
    }
    let grow = |m: &[u8]| g.dil(&g.close(m, 2 * r), r);
    fp = grow(&fp);
    fh = grow(&fh);
    let mut dark = vec![0; g.len()];
    if !refs.is_empty() {
        let high = g.wide(part, 1);
        let low = g.wide(&g.map(|i| 2 - part[i]), 1);
        let seam = g.dil(&g.map(|i| (high[i] + low[i] > 2) as u8), 8 * r);
        drop((high, low));
        let mut seed = vec![0; g.len()];
        // Process both maxima one horizontal strip at a time, with the full dilation halo.
        for &i in refs.keys() {
            seed[i] = (refs[&i].0 > 0.) as u8
        }
        let halo = 4 * r;
        for y in (0..g.h).step_by(512) {
            let y0 = y.saturating_sub(halo);
            let end = (y + 512).min(g.h);
            let h = Grid {
                w: g.w,
                h: (end + halo).min(g.h) - y0,
            };
            let mut low = vec![0f32; h.len()];
            let mut high = vec![0f32; h.len()];
            for (&i, &(a, b, _, _)) in &refs {
                if i >= y0 * g.w && i < y0 * g.w + h.len() {
                    low[i - y0 * g.w] = a;
                    high[i - y0 * g.w] = b
                }
            }
            let lo = h.wide(&low, halo);
            let hi = h.wide(&high, halo);
            for i in y * g.w..end * g.w {
                if seam[i] != 0 {
                    let a = grey(t.image.px[i]);
                    let j = i - y0 * g.w;
                    dark[i] = ((a < 0.3 && a < 0.55 * lo[j] && lo[j] - a > 0.15)
                        || (hi[j] > 0. && a > hi[j] + 0.25)) as u8
                }
            }
        }
        if seed.contains(&1) && dark.contains(&1) {
            let (_, at) = g.near(&seed);
            let islands = g.cc(part);
            for (i, x) in dark.iter_mut().enumerate() {
                if *x == 0 || part[i] == 0 {
                    continue;
                }
                if let Some(&(_, _, a, b)) = refs.get(&(at[i] as usize))
                    && islands.at(i) != islands.at(a)
                    && islands.at(i) != islands.at(b)
                {
                    *x = 0
                }
            }
        }
        drop((seed, refs));
        // Only measured endpoints count towards density, colour and repair seeds.
        let c = seam_bands(&t.image, &dark, &seam, r);
        let mut bands = Vec::new();
        let mut keep = vec![false; c.boxes.len()];
        for (k, &b) in c.boxes.iter().enumerate().skip(1) {
            if b.grid().w + b.grid().h < 50 * r {
                continue;
            }
            let [a, d] = axes(g, b, &c.ids, k as u32);
            if d < (50 * r) as f32 || d < 4. * a {
                continue;
            }
            let idx: Vec<_> = b
                .indices(g)
                .filter(|&i| dark[i] != 0 && c.at(i) == k)
                .collect();
            if idx.len() as f32 >= 0.4 * a * d && plain(&t.image, &idx, 0.10, 0.75) {
                bands.push(b);
                keep[k] = true
            }
        }
        for (i, x) in dark.iter_mut().enumerate() {
            *x &= keep[c.at(i)] as u8
        }
        drop(c);
        // RETR_EXTERNAL visits later contours first. Earlier windows see the extended seeds.
        for b in bands.into_iter().rev() {
            let b = b.expand(g, 200 * r);
            let h = b.grid();
            let px: Vec<_> = b
                .indices(g)
                .filter(|&i| dark[i] != 0)
                .map(|i| rgb(t.image.px[i]))
                .collect();
            let center = med(&px);
            let c = h.cc(&h.map(|j| {
                let i = b.at(g, j);
                dark[i]
                    | (seam[i] != 0 && (rgb(t.image.px[i]) - center).abs().max_element() < 0.08)
                        as u8
            }));
            let mut yes = vec![0; c.boxes.len()];
            for (j, i) in b.indices(g).enumerate() {
                yes[c.at(j)] |= dark[i]
            }
            for (j, i) in b.indices(g).enumerate() {
                dark[i] |= yes[c.at(j)]
            }
        }
    }
    let mut mask = g.map(|i| fp[i] & (part[i] == 1) as u8);
    let step = 64 * r;
    for y in (0..g.h).step_by(step) {
        for x in (0..g.w).step_by(step) {
            let b = Bounds {
                x,
                y,
                right: (x + step).min(g.w),
                bottom: (y + step).min(g.h),
                area: 0,
            };
            let idx: Vec<_> = b.indices(g).filter(|&i| mask[i] != 0).collect();
            if !plain(&t.image, &idx, 0.08, 0.7) {
                for i in idx {
                    mask[i] = 0
                }
            }
        }
    }
    for i in 0..mask.len() {
        mask[i] |= dark[i] | ((fp[i] | fh[i]) & (part[i] == 0) as u8)
    }
    drop((fp, fh));
    let pad = g.dil(&mask, 12 * r);
    for i in 0..mask.len() {
        if part[i] == 0 {
            mask[i] |= pad[i]
        }
    }
    drop(pad);
    let mask = g.dil(&g.close(&mask, r), r);
    let restore: Vec<_> = mask
        .iter()
        .enumerate()
        .filter(|&(i, &v)| v != 0 && part[i] != 0 && (dark[i] == 0 || grey(t.image.px[i]) <= 0.3))
        .map(|(i, _)| (i as u32, t.image.px[i]))
        .collect();
    if t.small.is_none() {
        t.replaced = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &x)| (x != 0).then_some((i as u32, t.image.px[i])))
            .collect()
    }
    f.run(&mut t.image, &mask, 48 * r)?;
    for (i, c) in restore {
        let x = &mut t.image.px[i as usize];
        if grey(*x) < grey(c) - 0.12 {
            *x = c
        }
    }
    io.clean(id, &t.image, &mask)
}
