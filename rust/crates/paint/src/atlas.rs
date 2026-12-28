use crate::{Color, Grid, grid::Labels};

pub(crate) const CLOSED: u8 = 4;
pub(crate) const VISIBLE: u8 = 8;

#[derive(Clone, Copy, Default)]
struct Border {
    paint: usize,
    outside: usize,
    contact: usize,
    island: usize,
}

/// A through gap has painted banks. A bay or unsupported appendage mostly
/// borders empty UV space. Compare the boundary and available support at the
/// scale of this island, without an absolute cut-off in texture pixels.
pub(crate) fn support(
    g: Grid,
    known: &[u8],
    cover: &[u8],
    flags: &[u8],
    islands: &Labels,
    counts: &[usize],
) -> Vec<u8> {
    // A panel behind a closed lid can hit the lid on the WT mesh.
    // All four visibility probes must be occluded to protect it.
    let mut missing =
        g.map(|i| cover[i] & (known[i] ^ 1) & ((flags[i] & (CLOSED | VISIBLE) != CLOSED) as u8));
    if !missing.contains(&1) {
        return known.to_vec();
    }
    let gaps = g.labels(&missing, false);
    let mut edges = vec![Border::default(); gaps.boxes.len()];
    for (i, &v) in missing.iter().enumerate() {
        if v == 0 {
            continue;
        }
        let edge = &mut edges[gaps.at(i)];
        edge.island = islands.at(i);
        edge.contact += usize::from(flags[i] & 2 != 0);
        let x = i % g.w;
        for j in [
            (x > 0).then(|| i - 1),
            (x + 1 < g.w).then_some(i + 1),
            i.checked_sub(g.w),
            (i + g.w < g.len()).then_some(i + g.w),
        ] {
            if let Some(j) = j.filter(|&j| known[j] != 0 || missing[j] != 0) {
                edge.paint += known[j] as usize;
            } else {
                edge.outside += 1;
            }
        }
    }
    let bridge: Vec<_> = edges
        .iter()
        .zip(&gaps.boxes)
        .map(|(e, b)| {
            let painted = counts[e.island];
            let backed = 2 * e.contact >= b.area;
            (painted != 0 && (backed || (e.paint >= e.outside && b.area <= painted))) as u8
        })
        .collect();
    for (i, v) in missing.iter_mut().enumerate() {
        *v = if *v == 0 {
            known[i]
        } else {
            bridge[gaps.at(i)]
        };
    }
    missing
}

/// The inactive RoughMet pixels already contain the stock texture.
/// Keep its red shading channel, even on the five-pixel edge.
pub fn feather(g: Grid, px: &mut [Color], known: &[u8]) {
    if known.contains(&2) {
        let labels = g.cc(known);
        let active = g.map(|i| known[i] & 1);
        blend(g, px, None, &active, Some(&labels));
    } else {
        blend(g, px, None, known, None)
    }
}
pub(crate) fn blend(
    g: Grid,
    px: &mut [Color],
    stock: Option<&[Color]>,
    known: &[u8],
    islands: Option<&Labels>,
) {
    let near = g.within(known, 5, |i| known[i] == 0);
    for (i, &j) in near.iter().enumerate() {
        if known[i] != 0 {
            continue;
        }
        let mut c = stock.map_or(px[i], |s| s[i]);
        if j != u32::MAX
            && islands.is_none_or(|lab| lab.at(i) == 0 || lab.at(i) == lab.at(j as usize))
        {
            let j = j as usize;
            let dx = (i % g.w).abs_diff(j % g.w);
            let dy = (i / g.w).abs_diff(j / g.w);
            let alpha = 1. - ((dx * dx + dy * dy) as f32).sqrt() / 6.;
            for (v, s) in c.iter_mut().zip(px[j]).skip(stock.is_none() as usize) {
                *v = (*v as f32 + alpha * (s as f32 - *v as f32)).round() as u8;
            }
        }
        px[i] = c;
    }
}

#[test]
fn measured_support_distinguishes_gaps_of_the_same_size() {
    let g = Grid { w: 9, h: 7 };
    let cover = g.map(|i| (i % 9 != 5) as u8);
    let known = g.map(|i| cover[i] & ((i % 9 != 2 && i % 9 != 8) as u8));
    let lab = g.cc(&cover);
    let counts = crate::holes::counts(&lab, &known);
    let mut flags = vec![0; g.len()];
    let gap = support(g, &known, &cover, &flags, &lab, &counts);
    assert_eq!([gap[2], gap[5], gap[8]], [1, 0, 0]);
    for i in (8..g.len()).step_by(9) {
        flags[i] = 2;
    }
    assert_eq!(support(g, &known, &cover, &flags, &lab, &counts)[8], 1);
}

#[test]
fn closed_bay_stays_stock_despite_painted_banks() {
    let g = Grid { w: 3, h: 1 };
    let cover = [1; 3];
    let lab = g.cc(&cover);
    let known = [1, 0, 1];
    let counts = crate::holes::counts(&lab, &known);
    let inside = |flag| support(g, &known, &cover, &[0, flag, 0], &lab, &counts)[1];
    assert_eq!(inside(CLOSED | 2), 0);
    assert_eq!(inside(CLOSED | VISIBLE | 2), 1);
}

#[test]
fn an_unpainted_island_cannot_take_its_neighbours_paint() {
    let g = Grid { w: 5, h: 1 };
    let islands = g.cc(&[1, 1, 0, 1, 1]);
    let mut px = [[240; 3]; 5];
    blend(
        g,
        &mut px,
        Some(&[[0; 3]; 5]),
        &[1, 1, 0, 0, 0],
        Some(&islands),
    );
    assert!(px[2][0] > 0);
    assert_eq!(px[3], [0; 3]);
    px[2..].fill([11; 3]);
    feather(g, &mut px, &[1, 1, 0, 2, 2]);
    assert_eq!(px[3], [11; 3]);
}

#[test]
fn five_pixel_edge_and_original_shading() {
    let g = Grid { w: 7, h: 1 };
    let stock = [[15, 0, 0]; 7];
    let mut px = stock;
    px[0] = [5, 255, 180];
    feather(g, &mut px, &[1, 0, 0, 0, 0, 0, 0]);
    assert_eq!(px[0], [5, 255, 180]);
    assert_eq!(px[3], [15, 128, 90]);
    assert_eq!(px[5][2], 30);
    assert_eq!(px[6], stock[6]);
}
