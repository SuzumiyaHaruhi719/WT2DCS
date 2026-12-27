use super::*;
use glam::DMat3;
use sheet::{Grid, RES, morph, neighbours};
fn fit(h: &[f32], w: usize) -> DVec3 {
    let pts: Vec<_> = h
        .iter()
        .enumerate()
        .filter(|x| x.1.is_finite())
        .step_by(7)
        .map(|(i, &z)| (DVec3::new(1., (i % w) as f64, (i / w) as f64), z as f64))
        .collect();
    let mut v = DVec3::ZERO;
    let mut limit = f64::INFINITY;
    for _ in 0..3 {
        let mut m = DMat3::ZERO;
        let mut b = DVec3::ZERO;
        for &(a, z) in &pts {
            if (v.dot(a) - z).abs() < limit {
                m += DMat3::from_cols(a, a * a.y, a * a.z);
                b += a * z
            }
        }
        if m.determinant().abs() < 1e-9 {
            break;
        }
        v = m.inverse() * b;
        let mut errors: Vec<_> = pts.iter().map(|(a, z)| (v.dot(*a) - z).abs()).collect();
        let k = (errors.len() - 1) * 3 / 5;
        limit = errors.select_nth_unstable_by(k, f64::total_cmp).1.max(0.02);
    }
    v
}
// All gaps are filled before erosion, so vector minimum has no NaN case.
fn minimum(dst: &mut [f32], a: &[f32], b: &[f32]) {
    let n = dst.len() / 4 * 4;
    for ((x, y), z) in dst[..n]
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(a.as_chunks::<4>().0)
        .zip(b.as_chunks::<4>().0)
    {
        *x = glam::Vec4::from(*x)
            .min(glam::Vec4::from(*y).min(glam::Vec4::from(*z)))
            .to_array();
    }
    for i in n..dst.len() {
        dst[i] = dst[i].min(a[i].min(b[i]))
    }
}
// Horizontal ranges of the 33-pixel ellipse are unions of two power-of-two windows.
fn erode(h: &[f32], w: usize) -> Vec<f32> {
    let mut table = vec![h.to_vec()];
    for i in 0..5 {
        let prev = &table[i];
        let mut v = prev.clone();
        let step = 1 << i;
        for (q, a) in v.chunks_exact_mut(w).zip(prev.chunks_exact(w)) {
            minimum(&mut q[..w - step], a, &a[step..]);
        }
        table.push(v)
    }
    let mut out = vec![f32::INFINITY; h.len()];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for dy in 0..=16 {
            let r = ((256 - dy * dy) as f64).sqrt().round() as usize;
            let k = (2 * r + 1).ilog2() as usize;
            for v in [
                y.wrapping_sub(dy),
                if dy == 0 { usize::MAX } else { y + dy },
            ] {
                if v >= h.len() / w {
                    continue;
                }
                let a = &table[k][v * w..(v + 1) * w];
                minimum(&mut row[r..w - r], a, &a[2 * r + 1 - (1 << k)..]);
                for x in (0..r).chain(w - r..w) {
                    for z in &h[v * w + x.saturating_sub(r)..=v * w + (x + r).min(w - 1)] {
                        row[x] = row[x].min(*z)
                    }
                }
            }
        }
    });
    out
}
struct Raised {
    op: Vec<f32>,
    lab: Vec<u32>,
    parts: Vec<Vec<usize>>,
}
fn raised(h: &[f32], mid: DVec3, rim: &[bool], w: usize) -> Raised {
    let a: Vec<_> = h
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            if x.is_finite() {
                x
            } else {
                (mid.x + mid.y * (i % w) as f64 + mid.z * (i / w) as f64) as f32
            }
        })
        .collect();
    let mut op = erode(&a, w);
    op.iter_mut().for_each(|x| *x = -*x);
    let mut op = erode(&op, w);
    op.iter_mut().for_each(|x| *x = -*x);
    let valid: Vec<_> = (0..h.len()).map(|i| h[i] - op[i] > 0.008).collect();
    let mut mask = morph(&morph(&valid, w, 1, false, false), w, 1, true, false);
    let mut lab = vec![0; h.len()];
    let mut parts = vec![vec![]];
    for i in 0..h.len() {
        if !mask[i] {
            continue;
        }
        let mut pixels = vec![i];
        mask[i] = false;
        let mut j = 0;
        let mut peak = 0f32;
        let mut wall = false;
        while j < pixels.len() {
            let x = pixels[j];
            j += 1;
            peak = peak.max(h[x] - op[x]);
            wall |= rim[x] && h[x].is_finite();
            for k in neighbours(x, w, h.len(), 1) {
                if mask[k] {
                    mask[k] = false;
                    pixels.push(k)
                }
            }
        }
        if !wall && pixels.len() > 60 && peak > 0.012 && peak < 0.12 {
            for &x in &pixels {
                lab[x] = parts.len() as u32
            }
            parts.push(pixels)
        }
    }
    Raised { op, lab, parts }
}
fn pair(g: &Grid, sign: f64, d: Raised, w: Raised, hd: &[f32], hw: &[f32]) -> Option<Side> {
    let width = g.width;
    let mut md = vec![false; g.len];
    let mut mw = md.clone();
    let mut seen = vec![0; g.len];
    for (id, part) in d.parts.iter().enumerate().skip(1) {
        let mut count = vec![0; w.parts.len()];
        for &j in part {
            for k in neighbours(j, width, g.len, 5) {
                if seen[k] != id {
                    seen[k] = id;
                    count[w.lab[k] as usize] += 1
                }
            }
        }
        let use_part: Vec<_> = count
            .iter()
            .enumerate()
            .map(|(k, &x)| k > 0 && x as f64 > 0.4 * part.len().min(w.parts[k].len()) as f64)
            .collect();
        let area: usize = w
            .parts
            .iter()
            .zip(&use_part)
            .filter_map(|(p, &t)| t.then_some(p.len()))
            .sum();
        let overlap = part
            .iter()
            .filter(|&&j| use_part[w.lab[j] as usize])
            .count();
        let ratio = area as f64 / part.len() as f64;
        if ratio <= 0.33
            || ratio >= 3.
            || (overlap as f64) < 0.45 * (area + part.len() - overlap) as f64
        {
            continue;
        }
        for &i in part {
            md[i] = true
        }
        for (p, yes) in w.parts.iter().zip(use_part) {
            if yes {
                for &i in p {
                    mw[i] = true
                }
            }
        }
    }
    if !md.contains(&true) {
        return None;
    }
    let mut core = morph(&mw, width, 1, false, false);
    if !core.contains(&true) {
        core = mw.clone()
    }
    let md = morph(&md, width, 1, true, false);
    let mw = morph(&mw, width, 2, true, false);
    let mut tx = vec![0; g.len];
    let mut ty = vec![-1; g.len];
    for on in [true, false] {
        let (dist, lab) = nearest(
            width,
            (0..g.len)
                .map(|i| {
                    if if on {
                        core[i]
                    } else {
                        !mw[i] && hw[i].is_finite()
                    } {
                        0.
                    } else {
                        f32::INFINITY
                    }
                })
                .collect(),
        );
        for i in 0..g.len {
            if md[i] == on && dist[i] < 16. {
                tx[i] = (lab[i] as usize % width) as i16;
                ty[i] = (lab[i] as usize / width) as i16
            }
        }
    }
    let fill = |h: &[f32]| {
        h.iter()
            .map(|&x| if x.is_finite() { x } else { -9. })
            .collect()
    };
    Some(Side {
        plane: g.plane,
        sign,
        width,
        md,
        mw,
        hd: fill(hd),
        hw: fill(hw),
        od: d.op,
        ow: w.op,
        tx,
        ty,
    })
}
pub(super) fn build(
    card: Option<&Card>,
    dt: &[[DVec3; 3]],
    d: &Cast,
    scene: &Cast,
    skin: bool,
) -> Result<Vec<Side>> {
    let mut out = vec![];
    let grids = sheet::sheets(d, dt, &mut sheet::Rng::seed(), 0.3)?;
    if grids.is_empty() {
        return Ok(out);
    }
    for g in grids {
        let w = g.width;
        let index = |i: usize| (i / w / 10) * g.hw + i % w / 10;
        let near: Vec<_> = (0..g.len).map(|i| g.away[index(i)] < 0.16).collect();
        if near.iter().filter(|&&x| x).count() < 32000 {
            continue;
        }
        let rim = morph(
            &near.iter().map(|x| !*x).collect::<Vec<_>>(),
            w,
            2,
            true,
            false,
        );
        let mut heights: [Vec<f32>; 4] = std::array::from_fn(|_| vec![f32::NAN; g.len]);
        if let (Some(c), Cast::Gpu(ds), Cast::Gpu(ws)) = (card, d, scene)
            && c.info.backend == gpu::wgpu::Backend::Vulkan
            && c.device
                .features()
                .contains(gpu::wgpu::Features::SHADER_F64)
            && g.lo.len() * 16 <= c.limits.max_storage_buffer_binding_size as usize
        {
            scan(c, &g, ds, ws, skin, &mut heights)?;
            if heights[0].iter().filter(|x| x.is_finite()).count() < 32000 {
                continue;
            }
        } else {
            for (a, sign) in [1., -1.].into_iter().enumerate() {
                let z = |i| {
                    if a == 0 {
                        g.hi[index(i)] + 0.12
                    } else {
                        -g.lo[index(i)] + 0.12
                    }
                };
                for start in (0..g.len).step_by(131072) {
                    let ids: Vec<_> = (start..(start + 131072).min(g.len))
                        .filter(|&i| near[i])
                        .collect();
                    let rays: Vec<_> = ids
                        .iter()
                        .map(|&i| {
                            let xy = g.plane.o
                                + (DVec2::new((i % w) as f64, (i / w) as f64) + 0.5) * RES;
                            ray(
                                g.plane.world(xy.extend(sign * z(i) as f64)).as_vec3(),
                                (-sign * g.plane.axes.z_axis).as_vec3(),
                                0.30,
                            )
                        })
                        .collect();
                    for (k, s) in [d, scene].into_iter().enumerate() {
                        for (&i, h) in
                            ids.iter()
                                .zip(s.cast(&rays, gpu::Query::First, k != 0 && skin)?)
                        {
                            if h.found() {
                                heights[2 * k + a][i] = z(i) - h.t
                            }
                        }
                    }
                }
                if a == 0 && heights[0].iter().filter(|x| x.is_finite()).count() < 32000 {
                    break;
                }
            }
        }
        if heights
            .iter()
            .any(|a| a.iter().filter(|x| x.is_finite()).count() < 400)
        {
            continue;
        }
        let mid = [0, 2].map(|k| (fit(&heights[k], w) - fit(&heights[k + 1], w)) * 0.5);
        for (a, sign) in [1., -1.].into_iter().enumerate() {
            let d = raised(&heights[a], sign * mid[0], &rim, w);
            if d.parts.len() < 2 {
                continue;
            }
            let wt = raised(&heights[2 + a], sign * mid[1], &rim, w);
            if let Some(side) = pair(&g, sign, d, wt, &heights[a], &heights[2 + a]) {
                out.push(side)
            }
        }
    }
    Ok(out)
}

fn scan(
    card: &Card,
    g: &Grid,
    d: &gpu::Scene,
    wt: &gpu::Scene,
    skin: bool,
    heights: &mut [Vec<f32>; 4],
) -> Result<()> {
    use gpu::wgpu::*;
    static SOURCE: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        format!(
            "enable wgpu_f64; {}\n{}",
            gpu::TRACE,
            include_str!("scan.wgsl")
        )
    });
    let mut axes = g.plane.c.to_array().to_vec();
    axes.extend(g.plane.axes.to_cols_array());
    axes.extend(g.plane.o.to_array());
    let basis = card.storage(&axes)?;
    let grid = card.storage(
        &(0..g.lo.len())
            .map(|i| [g.lo[i], g.hi[i], g.away[i], 0.])
            .collect::<Vec<_>>(),
    )?;
    let limit = (card.limits.max_storage_buffer_binding_size as usize / 16).min(131072);
    for start in (0..g.len).step_by(limit) {
        let n = (g.len - start).min(limit);
        let out = card.device.create_buffer(&BufferDescriptor {
            label: None,
            size: n as u64 * 16,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        for (k, s) in [d, wt].into_iter().enumerate() {
            let [nodes, tris] = s.geometry();
            let mut p = [0u32; 24];
            p[15] = g.width as u32;
            p[16] = (k == 1 && skin) as u32;
            p[18] = 1;
            p[20] = start as u32;
            p[21] = n as u32;
            p[22] = g.hw as u32;
            p[23] = k as u32;
            let params = card.storage(&p)?;
            card.dispatch(
                &SOURCE,
                "scan",
                &[nodes, tris, &grid, &params, &out, &basis],
                [n.div_ceil(64) as u32, 1, 1],
            )?;
        }
        for (j, z) in card.read::<[f32; 4]>(&out)?.into_iter().enumerate() {
            let i = start + j;
            if g.away[(i / g.width / 10) * g.hw + i % g.width / 10] < 0.16 {
                for k in 0..4 {
                    if z[k] > -1e20 {
                        heights[k][i] = z[k]
                    }
                }
            }
        }
    }
    Ok(())
}
