//! Gloss and metal. War Thunder keeps smoothness in the red and metal in the
//! blue channel of a material's `_n` texture. DCS wants shading, roughness and
//! metal in a RoughMet texture. Shading, rivets and panel lines stay those of
//! the DCS model, because they belong to its shape.
use super::*;
use rayon::prelude::*;
use soup::{Mesh, Rgb, Rgba};

/// Smoothness and metal of one War Thunder texture.
struct Pair {
    w: usize,
    h: usize,
    px: Vec<[u8; 2]>,
}
impl Pair {
    fn new(im: Rgba) -> Self {
        let (w, h) = (im.width as usize, im.height as usize);
        // The result has half the size of the paint. Averages keep it calm.
        let f = if w.min(h) >= 2048 { 2 } else { 1 };
        let (sw, sh) = (w / f, h / f);
        let mut px = vec![[0; 2]; sw * sh];
        px.par_chunks_mut(sw.max(1))
            .enumerate()
            .for_each(|(y, row)| {
                for (x, q) in row.iter_mut().enumerate() {
                    let mut sum = [0u32; 2];
                    for j in 0..f {
                        for p in &im.px[(y * f + j) * w + x * f..][..f] {
                            sum[0] += p[0] as u32;
                            sum[1] += p[2] as u32;
                        }
                    }
                    *q = sum.map(|s| (s / (f * f) as u32) as u8)
                }
            });
        Self { w: sw, h: sh, px }
    }
    fn at(&self, [u, v]: [f32; 2]) -> [u8; 2] {
        let x = ((u - u.floor()) * self.w as f32) as usize;
        let y = ((1. - (v - v.floor())) * self.h as f32) as usize;
        self.px[y.min(self.h - 1) * self.w + x.min(self.w - 1)]
    }
}

struct Sum {
    name: String,
    /// Size of the paint.
    full: [usize; 2],
    size: [usize; 2],
    factor: usize,
    /// Smoothness, metal and the number of samples.
    px: Vec<[u16; 3]>,
}
/// Smoothness, metal and 255 where the War Thunder model was hit.
pub struct Layer {
    pub name: String,
    full: [usize; 2],
    size: [usize; 2],
    packed: Vec<u8>,
    support: Option<Vec<u8>>,
}

#[derive(Default)]
pub struct Finish {
    images: Vec<Pair>,
    /// Image index by War Thunder material.
    of: Vec<Option<usize>>,
    now: Option<Sum>,
    closed: bool,
    layers: Vec<Layer>,
}
impl Finish {
    /// `read` gets the name of a `_n` texture. Materials the skin leaves alone
    /// have `false` in `painted`.
    pub fn new(mtl: &str, painted: &[bool], read: impl Fn(&str) -> Option<Rgba>) -> Self {
        let mut names = BTreeMap::new();
        let mut mat = "";
        for line in mtl.lines() {
            if let Some(n) = line.strip_prefix("newmtl ") {
                mat = n.trim()
            } else if let Some(t) = line.trim_start().strip_prefix("map_bump textures/") {
                names.entry(mat).or_insert(t.trim_end_matches(".dds"));
            }
        }
        let mut out = Self::default();
        let mut known = BTreeMap::new();
        for (m, on) in shape::materials(mtl).iter().zip(painted) {
            let id = names.get(m.as_str()).filter(|_| *on).and_then(|n| {
                *known.entry(n.to_string()).or_insert_with(|| {
                    out.images.push(Pair::new(read(n)?));
                    Some(out.images.len() - 1)
                })
            });
            out.of.push(id)
        }
        out
    }
    /// Collect the samples of one group. The painter asks for every map twice,
    /// everything after `close` is a repetition.
    pub fn add(&mut self, name: &str, size: [u32; 2], rows: &[project::Row], wt: &Mesh) {
        if self.closed || self.images.is_empty() {
            return;
        }
        if self.now.as_ref().is_none_or(|n| n.name != name) {
            self.pack();
            let [w, h] = size.map(|x| x as usize);
            let factor = if w.max(h) > 1024 { 2 } else { 1 };
            let size = [w.div_ceil(factor), h.div_ceil(factor)];
            self.now = Some(Sum {
                name: name.into(),
                full: [w, h],
                size,
                factor,
                px: vec![[0; 3]; size[0] * size[1]],
            })
        }
        let Some(sum) = &mut self.now else { return };
        let w = size[0] as usize;
        for r in rows {
            let Some(&mat) = wt.mat.get(r.wt as usize) else {
                continue;
            };
            let Some(im) = self.of.get(mat as usize).copied().flatten() else {
                continue;
            };
            let [a, b, c] = wt.uv[r.wt as usize];
            let [u, v] = r.w.map(|x| x as f32 / 65535.);
            let uv = a * (1. - u - v) + b * u + c * v;
            let [s, m] = self.images[im].at(uv.to_array());
            let (x, y) = (r.px as usize % w, r.px as usize / w);
            let q = &mut sum.px[y / sum.factor * sum.size[0] + x / sum.factor];
            q[0] += s as u16;
            q[1] += m as u16;
            q[2] += 1;
        }
    }
    fn pack(&mut self) {
        let Some(sum) = self.now.take() else { return };
        if sum.px.iter().all(|p| p[2] == 0) {
            return;
        }
        let px: Vec<[u8; 3]> = sum
            .px
            .into_par_iter()
            .map(|[s, m, n]| {
                let mean = |v: u16| (v + n / 2).checked_div(n).map(|v| v as u8);
                mean(s).zip(mean(m)).map_or([0; 3], |(s, m)| [s, m, 255])
            })
            .collect();
        if let Ok(mut packed) = zstd::bulk::compress(px.as_flattened(), 1) {
            // Zstd reserves its worst case for every sheet until the DDS pass.
            packed.shrink_to_fit();
            self.layers.push(Layer {
                name: sum.name,
                full: sum.full,
                size: sum.size,
                packed,
                support: None,
            })
        }
    }
    /// Keep the diffuse decision with its matching roughness/metal layer.
    pub fn support(&mut self, name: &str, mask: &[u8]) -> Result<()> {
        if let Some(l) = self.layers.iter_mut().find(|l| l.name == name) {
            if mask.len() != l.full[0] * l.full[1] {
                return Err("Invalid paint footprint".into());
            }
            let mut packed = zstd::bulk::compress(mask, 1)?;
            packed.shrink_to_fit();
            l.support = Some(packed);
        }
        Ok(())
    }
    pub fn close(&mut self) {
        self.pack();
        self.closed = true;
        self.images = Vec::new()
    }
    pub fn into_layers(mut self) -> Vec<Layer> {
        self.close();
        self.layers
    }
}

/// Continue the known values of `d` into the gaps, ring by ring. They fade out
/// on the way, so that places far from the paint keep the value of DCS.
fn spread(d: &mut [[f32; 3]], w: usize, h: usize) {
    const RINGS: usize = 64;
    let around = |i: usize| {
        let (x, y) = (i % w, i / w);
        (y.saturating_sub(1)..(y + 2).min(h))
            .flat_map(move |v| (x.saturating_sub(1)..(x + 2).min(w)).map(move |u| v * w + u))
    };
    let mut ring: Vec<usize> = (0..d.len())
        .into_par_iter()
        .filter(|&i| d[i][2] == 0. && around(i).any(|j| d[j][2] > 0.))
        .collect();
    for _ in 0..RINGS {
        let values: Vec<[f32; 2]> = ring
            .par_iter()
            .map(|&i| {
                let mut sum = [0f32; 3];
                for q in around(i).map(|j| d[j]).filter(|q| q[2] > 0.) {
                    sum[0] += q[0];
                    sum[1] += q[1];
                    sum[2] += 1.
                }
                [sum[0] / sum[2] * 0.95, sum[1] / sum[2] * 0.95]
            })
            .collect();
        for (&i, v) in ring.iter().zip(values) {
            d[i] = [v[0], v[1], 1.]
        }
        ring = ring
            .into_iter()
            .flat_map(around)
            .filter(|&i| d[i][2] == 0.)
            .collect();
        ring.sort_unstable();
        ring.dedup();
        if ring.is_empty() {
            break;
        }
    }
}

/// War Thunder's smoothness as DCS roughness.
fn roughness(smooth: u8) -> f32 {
    255. - smooth as f32
}

impl Layer {
    /// The finished RoughMet picture. `stock` is the one DCS uses with its own paint.
    pub fn picture(&self, stock: Option<Rgba>) -> Result<Rgb> {
        let [w, h] = self.size;
        let raw = zstd::bulk::decompress(&self.packed, w * h * 3)?;
        let px = raw.as_chunks::<3>().0;
        if px.len() != w * h {
            return Err("Incomplete surface layer".into());
        }
        // DCS's shading has fine lines. Keep them where its picture is as large
        // as the paint.
        let [fw, fh] = self.full;
        let fine = stock
            .as_ref()
            .is_some_and(|s| fw > w && s.width as usize >= fw && s.height as usize >= fh);
        let (stock, fine) = if fine {
            let s = stock.map(|s| resize(s, fw, fh)).transpose()?;
            let s = s.ok_or("Bad stock RoughMet")?;
            (Some(halve(&s, self.full, self.size)), Some(s))
        } else {
            (stock.map(|s| resize(s, w, h)).transpose()?, None)
        };
        let mask = self
            .support
            .as_ref()
            .filter(|_| stock.is_some())
            .map(|data| zstd::bulk::decompress(data, fw * fh))
            .transpose()?;
        if mask.as_ref().is_some_and(|m| m.len() != fw * fh) {
            return Err("Incomplete paint footprint".into());
        }
        let coarse = mask.as_deref().filter(|_| self.size != self.full).map(|m| {
            (0..w * h)
                .map(|i| {
                    let x = (i % w) * 2;
                    let y = (i / w) * 2;
                    let a = x + y * fw;
                    let b = (x + 1).min(fw - 1) + y * fw;
                    let dy = usize::from(y + 1 < fh) * fw;
                    let bits = m[a] | m[b] | m[a + dy] | m[b + dy];
                    if bits & 1 != 0 { 1 } else { bits }
                })
                .collect::<Vec<_>>()
        });
        let active = coarse.as_deref().or(mask.as_deref());
        let base = if let Some(s) = stock {
            s
        } else {
            // Without a DCS picture, the usual value of the whole texture.
            let mut mid = [vec![], vec![]];
            for p in px.iter().filter(|p| p[2] != 0) {
                mid[0].push(roughness(p[0]) as u8);
                mid[1].push(p[1])
            }
            let [r, m] = mid.map(|mut v| {
                let k = v.len() / 2;
                *v.select_nth_unstable(k).1
            });
            vec![[255, r, m]; w * h]
        };
        let mut d: Vec<[f32; 3]> = px
            .par_iter()
            .zip(&base)
            .enumerate()
            .map(|(i, (p, b))| {
                if active.is_some_and(|m| m[i] & 1 == 0) {
                    // A barrier stops the spread at this UV island's boundary.
                    [0., 0., -1.]
                } else if p[2] == 0 {
                    [0.; 3]
                } else {
                    [roughness(p[0]) - b[1] as f32, p[1] as f32 - b[2] as f32, 1.]
                }
            })
            .collect();
        spread(&mut d, w, h);
        let add = |b: u8, d: f32| (b as f32 + d).round().clamp(0., 255.) as u8;
        let mut half: Vec<[u8; 3]> = base
            .par_iter()
            .zip(&d)
            .map(|(b, d)| [b[0], add(b[1], d[0]), add(b[2], d[1])])
            .collect();
        let Some(mut fine) = fine else {
            if let Some(m) = active {
                paint::feather(paint::Grid { w, h }, &mut half, m);
            }
            return Ok(Rgb {
                width: w as u32,
                height: h as u32,
                px: half,
            });
        };
        drop((base, coarse));
        fine.par_chunks_mut(fw).enumerate().for_each(|(y, row)| {
            for (x, q) in row.iter_mut().enumerate() {
                if mask.as_ref().is_some_and(|m| m[y * fw + x] & 1 == 0) {
                    continue;
                }
                // The four coarse values around this pixel, with their shares.
                let near = |v: usize, n: usize| {
                    let c = v / 2;
                    let o = if v.is_multiple_of(2) {
                        c.saturating_sub(1)
                    } else {
                        (c + 1).min(n - 1)
                    };
                    [(c.min(n - 1), 0.75f32), (o, 0.25)]
                };
                // War Thunder's own value where it is known, DCS's with the
                // surrounding difference elsewhere.
                let mut out = [0f32; 2];
                for (v, a) in near(y, h) {
                    for (u, b) in near(x, w) {
                        let i = v * w + u;
                        for k in 0..2 {
                            out[k] += a
                                * b
                                * if px[i][2] != 0 && d[i][2] > 0. {
                                    half[i][k + 1] as f32
                                } else {
                                    q[k + 1] as f32 + d[i][k]
                                }
                        }
                    }
                }
                *q = [q[0], add(0, out[0]), add(0, out[1])]
            }
        });
        if let Some(m) = mask {
            paint::feather(paint::Grid { w: fw, h: fh }, &mut fine, &m);
        }
        Ok(Rgb {
            width: fw as u32,
            height: fh as u32,
            px: fine,
        })
    }
}
fn halve(s: &[[u8; 3]], [fw, fh]: [usize; 2], [w, h]: [usize; 2]) -> Vec<[u8; 3]> {
    let mut out = vec![[0; 3]; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, q) in row.iter_mut().enumerate() {
            let mut sum = [0u32; 4];
            for v in 2 * y..(2 * y + 2).min(fh) {
                for p in &s[v * fw + 2 * x..v * fw + (2 * x + 2).min(fw)] {
                    for k in 0..3 {
                        sum[k] += p[k] as u32
                    }
                    sum[3] += 1
                }
            }
            *q = [0, 1, 2].map(|k| ((sum[k] + sum[3] / 2) / sum[3]) as u8)
        }
    });
    out
}
fn resize(s: Rgba, w: usize, h: usize) -> Result<Vec<[u8; 3]>> {
    let rgb = wt_read::correct(s, 0, &[]);
    if (rgb.width as usize, rgb.height as usize) == (w, h) {
        return Ok(rgb.px);
    }
    let im = image::RgbImage::from_raw(
        rgb.width,
        rgb.height,
        bytemuck::allocation::cast_vec(rgb.px),
    )
    .ok_or("Bad stock RoughMet")?;
    let out = image::imageops::resize(
        &im,
        w as u32,
        h as u32,
        image::imageops::FilterType::Triangle,
    );
    Ok(bytemuck::allocation::cast_vec(out.into_raw()))
}

#[test]
fn finished_layers_release_compression_scratch() {
    let mut finish = Finish {
        now: Some(Sum {
            name: "sheet".into(),
            full: [128, 128],
            size: [64, 64],
            factor: 2,
            px: vec![[100, 50, 1]; 64 * 64],
        }),
        ..Default::default()
    };
    finish.close();
    let mask = [1; 128 * 128];
    finish.support("sheet", &mask).unwrap();
    let layer = &finish.layers[0];
    let support = layer.support.as_ref().unwrap();
    assert!(layer.packed.capacity() < 1024 && support.capacity() < 1024);
    assert_eq!(zstd::bulk::decompress(support, mask.len()).unwrap(), mask);
}
#[test]
fn gaps_continue_their_surroundings() {
    let mut px = vec![[0, 0, 0]; 64 * 64];
    for (i, p) in px.iter_mut().enumerate() {
        if i % 64 < 32 {
            *p = [205, 255, 255]
        }
    }
    let layer = Layer {
        name: "a".into(),
        full: [64, 64],
        size: [64, 64],
        packed: zstd::bulk::compress(px.as_flattened(), 1).unwrap(),
        support: Some(
            zstd::bulk::compress(
                &px.iter().map(|p| u8::from(p[2] != 0)).collect::<Vec<_>>(),
                1,
            )
            .unwrap(),
        ),
    };
    let stock = Rgba {
        width: 128,
        height: 128,
        px: vec![[90, 150, 0, 255]; 128 * 128],
    };
    let out = layer.picture(Some(stock)).unwrap().px;
    assert_eq!(out[10], [90, 50, 255]);
    assert_eq!(out[32], [90, 67, 213]);
    assert_eq!(out[63], [90, 150, 0]);
    let alone = layer.picture(None).unwrap().px;
    assert_eq!(alone[63], [255, 50, 255]);
}
#[test]
fn fine_shading_survives() {
    let layer = Layer {
        name: "a".into(),
        full: [64, 64],
        size: [32, 32],
        packed: zstd::bulk::compress([[205u8, 255, 255]; 32 * 32].as_flattened(), 1).unwrap(),
        support: None,
    };
    let mut stock = Rgba {
        width: 64,
        height: 64,
        px: vec![[200, 150, 0, 255]; 64 * 64],
    };
    stock.px[64 * 9 + 9] = [20, 10, 90, 255];
    let out = layer.picture(Some(stock)).unwrap();
    assert_eq!((out.width, out.height), (64, 64));
    assert_eq!(out.px[64 * 9 + 9], [20, 50, 255]);
    assert_eq!(out.px[64 * 9 + 10], [200, 50, 255]);
}

#[test]
fn full_size_finish_preserves_occluded_stock() {
    let layer = Layer {
        name: "a".into(),
        full: [16, 4],
        size: [8, 2],
        packed: zstd::bulk::compress([[205u8, 255, 255]; 16].as_flattened(), 1).unwrap(),
        support: Some(
            zstd::bulk::compress(
                &(0..64)
                    .map(|i| {
                        if i % 16 < 4 {
                            1
                        } else if i % 16 == 4 {
                            0
                        } else {
                            2
                        }
                    })
                    .collect::<Vec<_>>(),
                1,
            )
            .unwrap(),
        ),
    };
    let stock = Rgba {
        width: 16,
        height: 4,
        px: vec![[75, 150, 3, 255]; 64],
    };
    let out = layer.picture(Some(stock)).unwrap();
    assert_eq!(out.px[1], [75, 50, 255]);
    assert_eq!(out.px[5], [75, 150, 3]);
    assert_eq!(out.px[15], [75, 150, 3]);
}
