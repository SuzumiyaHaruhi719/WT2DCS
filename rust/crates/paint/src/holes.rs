use super::*;
use glam::Vec4;
use grid::{Labels, invert};

fn weights(n: usize, i: usize) -> [(usize, f32); 3] {
    let scale = n as f64 / n.div_ceil(2) as f64;
    let lo = i as f64 * scale;
    std::array::from_fn(|k| {
        let j = (lo + 1e-9) as usize + k;
        (
            j.min(n - 1),
            (((lo + scale).min(j as f64 + 1.) - lo.max(j as f64)).max(0.) / scale) as f32,
        )
    })
}
fn pyramid(g: Grid, src: &(dyn Fn(usize) -> Vec4 + Sync)) -> (Grid, Vec<Vec3>) {
    let h = Grid {
        w: g.w.div_ceil(2),
        h: g.h.div_ceil(2),
    };
    let level = h.map(|i| {
        let x = i % h.w;
        let y = i / h.w;
        if g.w.is_multiple_of(2) && g.h.is_multiple_of(2) {
            let j = y * 2 * g.w + x * 2;
            return (src(j) + src(j + 1) + src(j + g.w) + src(j + g.w + 1)) * 0.25;
        }
        let mut v = Vec4::ZERO;
        let xs = weights(g.w, x);
        for (y, b) in weights(g.h, y) {
            if b == 0. {
                continue;
            }
            for (x, a) in xs {
                if a * b > 0. {
                    v += src(y * g.w + x) * (a * b)
                }
            }
        }
        v
    });
    if h.w == 1 || h.h == 1 {
        return (
            h,
            level
                .into_iter()
                .map(|v| v.truncate() / v.w.max(1e-8))
                .collect(),
        );
    }
    let (up, prev) = pyramid(h, &|i| level[i]);
    (
        h,
        h.map(|i| {
            let q = level[i];
            if q.w >= 1. {
                return q.truncate();
            }
            let smooth = interp(h, up, &prev, i);
            q.truncate() + smooth * (1. - q.w.clamp(0., 1.))
        }),
    )
}
fn interp(g: Grid, h: Grid, a: &[Vec3], i: usize) -> Vec3 {
    let axis = |x: usize, n: usize, k: usize| {
        let u = ((x as f32 + 0.5) * k as f32 / n as f32 - 0.5).max(0.);
        (u as usize, ((u as usize) + 1).min(k - 1), u.fract())
    };
    let (x, b, u) = axis(i % g.w, g.w, h.w);
    let (y, c, v) = axis(i / g.w, g.h, h.h);
    let row = |j: usize| a[j * h.w + x].lerp(a[j * h.w + b], u);
    row(y).lerp(row(c), v)
}
pub(crate) fn pull(im: &mut Rgb, known: &[u8]) {
    let g = Grid::of(im);
    if !known.contains(&1) {
        im.px.fill([0; 3]);
        return;
    }
    if g.w == 1 || g.h == 1 {
        return;
    }
    let (h, q) = pyramid(g, &|i| {
        if known[i] != 0 {
            rgb(im.px[i]).extend(1.)
        } else {
            Vec4::ZERO
        }
    });
    im.px.par_iter_mut().enumerate().for_each(|(i, x)| {
        if known[i] == 0 {
            *x = byte(interp(g, h, &q, i))
        }
    })
}
pub(crate) fn soft(g: Grid, i: usize, f: impl Fn(usize) -> Option<Color>) -> Vec3 {
    let mut c = Vec3::ZERO;
    let mut n = 0;
    for y in -2..=2 {
        let row = Grid::reflect((i / g.w) as isize + y, g.h) * g.w;
        for x in -2..=2 {
            let p = row + Grid::reflect((i % g.w) as isize + x, g.w);
            if let Some(a) = f(p) {
                c += rgb(a);
                n += 1
            }
        }
    }
    c / n.max(1) as f32
}
pub(crate) fn rims(g: Grid, missing: &[u8], cover: &[u8]) -> (Labels, Vec<bool>) {
    let c = g.cc(missing);
    let mut edge = vec![false; c.boxes.len()];
    let rim = g.dil(&invert(cover), 1);
    for (i, &x) in missing.iter().enumerate() {
        if x == 0 {
            continue;
        }
        let k = c.at(i);
        if rim[i] != 0 && c.boxes[k].area >= 40 {
            edge[k] = true
        }
    }
    (c, edge)
}
pub(crate) fn counts(isl: &Labels, known: &[u8]) -> Vec<usize> {
    let mut n = vec![0; isl.boxes.len()];
    for (i, &v) in known.iter().enumerate() {
        if v != 0 {
            n[isl.at(i)] += v as usize
        }
    }
    n
}
pub(crate) fn island(
    im: &mut Rgb,
    known: &[u8],
    cover: &[u8],
    f: &mut Repair,
    only: Option<&[u8]>,
    (isl, n): (&Labels, &[usize]),
    support: Option<&[u8]>,
) -> Result<()> {
    let g = Grid::of(im);
    let region = support.unwrap_or(cover);
    let mut missing = g.map(|i| region[i] & (known[i] ^ 1));
    if !missing.contains(&1) {
        return Ok(());
    }
    let (holes, rim) = rims(g, &missing, cover);
    // Retain two decisions per gap in the existing mask, so the full
    // component image can be released before model inference.
    const EDGE: u8 = 2;
    const LARGE: u8 = 4;
    let kind: Vec<_> = holes
        .boxes
        .iter()
        .zip(rim)
        .map(|(b, edge)| {
            let large = b.area >= 400 && b.grid().w.min(b.grid().h) <= 600;
            1 | ((edge as u8) * EDGE) | ((large as u8) * LARGE)
        })
        .collect();
    let mut hit = vec![false; n.len()];
    for (i, v) in missing.iter_mut().enumerate() {
        if only.map_or(*v, |mask| mask[i]) != 0 {
            hit[isl.at(i)] = true
        }
        if *v != 0 {
            *v = kind[holes.at(i)];
        }
    }
    drop((holes, kind));
    let mut redo = false;
    for (k, &b) in isl.boxes.iter().enumerate().skip(1) {
        let h = b.grid();
        if !hit[k] || n[k] == 0 || n[k] == b.area {
            continue;
        }
        let at = |j| b.at(g, j);
        let src = h.map(|j| known[at(j)] & (isl.at(at(j)) == k) as u8);
        if h.w.min(h.h) < 4 {
            if support.is_none() {
                continue;
            }
            let (_, near) = h.near(&src);
            for (j, &q) in near.iter().enumerate() {
                let p = at(j);
                if isl.at(p) == k && missing[p] != 0 && q != u32::MAX {
                    im.px[p] = im.px[at(q as usize)];
                }
            }
            continue;
        }
        let mut edge = h.map(|j| {
            let p = at(j);
            (isl.at(p) == k && known[p] == 0 && missing[p] & EDGE != 0) as u8
        });
        if edge.contains(&1) {
            let core = h.ero(&src, 2);
            let core = if core.contains(&1) { &core } else { &src };
            let near = h.within(core, 110, |i| edge[i] != 0);
            for (j, v) in edge.iter_mut().enumerate() {
                if *v == 0 {
                    continue;
                }
                if near[j] == u32::MAX {
                    *v = 0;
                    continue;
                }
                im.px[at(j)] = byte(soft(h, near[j] as usize, |q| {
                    (core[q] != 0).then(|| im.px[at(q)])
                }));
                redo = true
            }
        }
        let hole = |j: usize| isl.at(at(j)) == k && edge[j] == 0 && missing[at(j)] != 0;
        if !(0..h.len()).any(hole) {
            continue;
        }
        let big = h.map(|j| (hole(j) && missing[at(j)] & LARGE != 0) as u8);
        if !big.contains(&1) {
            // Only the holes consume the pyramid. Avoid reconstructing the whole rectangle.
            let (up, prev) = pyramid(h, &|j| {
                if src[j] != 0 {
                    rgb(im.px[at(j)]).extend(1.)
                } else {
                    Vec4::ZERO
                }
            });
            for j in 0..h.len() {
                if hole(j) {
                    im.px[at(j)] = byte(interp(h, up, &prev, j));
                }
            }
            continue;
        }
        let mut view = pic(h, h.map(|j| im.px[at(j)]));
        pull(&mut view, &src);
        for j in 0..h.len() {
            if hole(j) {
                im.px[at(j)] = view.px[j]
            } else if edge[j] != 0 {
                view.px[j] = im.px[at(j)]
            }
        }
        {
            let mut mask = h.dil(&big, 4);
            for (j, x) in mask.iter_mut().enumerate() {
                *x &= (isl.at(at(j)) == k && edge[j] == 0) as u8
            }
            drop((src, big, edge));
            f.run(&mut view, &mask, 96)?;
            for (j, x) in mask.iter().enumerate() {
                if *x != 0 && only.is_none_or(|need| need[at(j)] != 0) {
                    im.px[at(j)] = view.px[j]
                }
            }
        }
    }

    if redo && only.is_none() && support.is_none() {
        let band = g.dil(&g.map(|i| (missing[i] & EDGE != 0) as u8), 16);
        let near = g.within(cover, 16, |i| cover[i] == 0 && band[i] != 0);
        for (i, &j) in near.iter().enumerate() {
            if j != u32::MAX && missing[j as usize] & EDGE != 0 {
                im.px[i] = im.px[j as usize]
            }
        }
    }
    Ok(())
}
pub(crate) fn own(l: &mut choose::Layer, f: &mut Repair) -> Result<()> {
    let g = l.g;
    for k in 0..4 {
        if l.cols[k].is_empty() {
            continue;
        }
        let mut need = g.map(|i| {
            ((l.cover[i] & (1 << k) != 0) && l.mask[i] & (1 << k) == 0 && l.mask[i] != 0) as u8
        });
        if need.iter().filter(|&&v| v != 0).count() < 50 {
            continue;
        }
        let cover = g.map(|i| (l.cover[i] >> k) & 1);
        let known = g.map(|i| (l.mask[i] >> k) & 1);
        let isl = g.cc(&cover);
        let cnt = counts(&isl, &known);
        for (i, x) in need.iter_mut().enumerate() {
            let k = isl.at(i);
            if cnt[k] * 5 < isl.boxes[k].area * 3 {
                *x = 0
            }
        }

        if !need.contains(&1) {
            continue;
        }
        let mut im = pic(g, std::mem::take(&mut l.cols[k]));
        island(&mut im, &known, &cover, f, Some(&need), (&isl, &cnt), None)?;
        for (i, &v) in need.iter().enumerate() {
            if v != 0 {
                l.mask[i] |= 1 << k
            }
        }
        l.cols[k] = im.px;
    }
    Ok(())
}
pub(crate) fn fallback(
    im: &mut Rgb,
    known: &[u8],
    cover: &[u8],
    stock: &Rgb,
    isl: &Labels,
    cnt: &[usize],
) {
    let g = Grid::of(im);

    let dark = g.open(
        &g.map(|i| (cover[i] != 0 && known[i] == 0 && stock.px[i].iter().all(|&v| v < 31)) as u8),
        2,
    );
    for (i, x) in im.px.iter_mut().enumerate() {
        let k = isl.at(i);
        if dark[i] != 0 || cnt[k] * 100 < 35 * isl.boxes[k].area {
            *x = stock.px[i]
        }
    }
}
#[test]
fn odd_size_bleed() {
    let g = Grid { w: 9, h: 7 };
    let mut im = pic(g, vec![[0; 3]; 63]);
    let mut known = vec![0; 63];
    known[7] = 1;
    im.px[7] = [19, 73, 255];
    pull(&mut im, &known);
    assert!(im.px.iter().all(|&c| c == im.px[7]));
}

#[test]
fn pull_matches_python_on_odd_edges() {
    let g = Grid { w: 9, h: 7 };
    let mut image = pic(
        g,
        g.map(|i| {
            let x = (i % g.w) as u8;
            let y = (i / g.w) as u8;
            [x * 27, y * 37, x * 3 + y * 2]
        }),
    );
    pull(
        &mut image,
        &g.map(|i| ((i % g.w + 3 * (i / g.w)).is_multiple_of(5)) as u8),
    );
    assert_eq!(
        [1, 13, 32, 39, 62].map(|i| image.px[i]),
        [
            [43, 71, 9],
            [109, 91, 17],
            [127, 114, 20],
            [81, 148, 17],
            [172, 155, 27]
        ]
    );
}

#[test]
fn narrow_fill_stays_on_its_own_island() {
    struct Unused;
    impl Filler for Unused {
        fn inpaint(&self, _: &mut Rgb, _: &[u8], _: usize) -> Result<()> {
            panic!("tiny gaps do not use the model")
        }
    }
    let mut repair = Repair {
        model: &Unused,
        elapsed: Duration::ZERO,
    };
    let g = Grid { w: 8, h: 1 };
    let mut image = pic(g, vec![[43; 3]; 8]);
    image.px[0] = [200, 10, 0];
    image.px[7] = [0, 10, 200];
    let cover = [1, 1, 1, 0, 0, 1, 1, 1];
    let known = [1, 0, 0, 0, 0, 0, 0, 1];
    let lab = g.cc(&cover);
    let cnt = counts(&lab, &known);
    island(
        &mut image,
        &known,
        &cover,
        &mut repair,
        None,
        (&lab, &cnt),
        None,
    )
    .unwrap();
    assert_eq!(image.px[2], [43; 3]);
    island(
        &mut image,
        &known,
        &cover,
        &mut repair,
        None,
        (&lab, &cnt),
        Some(&cover),
    )
    .unwrap();
    assert_eq!(image.px[2], image.px[0]);
    assert_eq!(image.px[5], image.px[7]);
    assert_eq!(image.px[3], [43; 3]);
}

#[test]
fn only_large_interior_gaps_reach_the_filler() {
    struct Mark;
    impl Filler for Mark {
        fn inpaint(&self, img: &mut Rgb, mask: &[u8], _: usize) -> Result<()> {
            for (p, &m) in img.px.iter_mut().zip(mask) {
                if m != 0 {
                    *p = [255, 0, 0];
                }
            }
            Ok(())
        }
    }
    let g = Grid { w: 64, h: 64 };
    let cover = vec![1; g.len()];
    let known = g.map(|i| {
        let (x, y) = (i % 64, i / 64);
        (!((8..28).contains(&x) && (8..28).contains(&y) || x == 52 && y == 50)) as u8
    });
    let mut im = pic(g, vec![[4; 3]; g.len()]);
    let lab = g.cc(&cover);
    let cnt = counts(&lab, &known);
    let mut f = Repair {
        model: &Mark,
        elapsed: Duration::ZERO,
    };
    island(
        &mut im,
        &known,
        &cover,
        &mut f,
        None,
        (&lab, &cnt),
        Some(&cover),
    )
    .unwrap();
    assert_eq!(im.px[18 * 64 + 18], [255, 0, 0]);
    assert_ne!(im.px[50 * 64 + 52], [255, 0, 0]);
}
