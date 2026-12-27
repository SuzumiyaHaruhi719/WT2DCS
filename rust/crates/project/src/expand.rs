use super::*;
use bytemuck::{Pod, Zeroable};
use gpu::wgpu::Buffer;

/// Low 31 bits index the covered table, high bit means original cover.
/// Index rows.len() is the empty row. Other indices constitute fill.
pub struct Atlas {
    pub image: Vec<u32>,
    pub mult: Option<Vec<u32>>,
}
pub const COVER: u32 = 1 << 31;
impl Map {
    pub fn rim(&self, hits: bool) -> Atlas {
        let [w, h] = self.size.map(|x| x as usize);
        let n = self.rows.len() as u32;
        let mut image = vec![n; w * h];
        if w == 0 || h == 0 {
            return Atlas {
                image,
                mult: hits.then(|| vec![0]),
            };
        }
        // Every chamfer step costs at least 1000 per row. A 16-row halo
        // preserves both sweeps, including their tie order, across bands.
        const BAND: usize = 192;
        let mut mult = hits.then(|| vec![1; self.rows.len() + 1]);
        let mut empty = w * h - self.rows.len();
        let fills: Vec<_> = image
            .par_chunks_mut(w * BAND)
            .enumerate()
            .map(|(band, out)| {
                let start = band * BAND;
                let end = start + out.len() / w;
                let lo = start.saturating_sub(16);
                let hi = (end + 16).min(h);
                let first = self.rows.partition_point(|r| (r.px as usize) < lo * w);
                let last = self.rows.partition_point(|r| (r.px as usize) < hi * w);
                if first == last {
                    return Vec::new();
                }
                let stride = w + 4;
                let mut dist = vec![32767u16; (hi - lo + 4) * stride];
                let mut src = vec![n; dist.len()];
                let tw = w.div_ceil(16);
                let mut active = vec![false; tw * (hi - lo).div_ceil(16)];
                for (k, r) in self.rows[first..last].iter().enumerate() {
                    let j = r.px as usize - lo * w;
                    let y = j / w;
                    let x = j % w;
                    active[y / 16 * tw + x / 16] = true;
                    let i = (y + 2) * stride + x + 2;
                    dist[i] = 0;
                    src[i] = (first + k) as u32 | COVER;
                }
                let mut visits = vec![vec![]; active.len() / tw];
                for (y, row) in visits.iter_mut().enumerate() {
                    for x in 0..tw {
                        if (y.saturating_sub(1)..=(y + 1).min(active.len() / tw - 1)).any(|v| {
                            (x.saturating_sub(1)..=(x + 1).min(tw - 1)).any(|u| active[v * tw + u])
                        }) {
                            row.push(x)
                        }
                    }
                }
                for back in [false, true] {
                    let offsets = [
                        2 * stride + 1,
                        2 * stride - 1,
                        stride + 2,
                        stride + 1,
                        stride,
                        stride - 1,
                        stride - 2,
                        1,
                    ]
                    .map(|v| if back { v } else { v.wrapping_neg() });
                    for ry in 0..hi - lo {
                        let y = if back { hi - lo - 1 - ry } else { ry };
                        let row = &visits[y / 16];
                        for j in 0..row.len() {
                            let x = row[if back { row.len() - 1 - j } else { j }] * 16;
                            let a = (y + 2) * stride + x + 2;
                            let len = 16.min(w - x);
                            if len == 16 && dist[a..a + 16] == [0; 16] {
                                continue;
                            }
                            for k in 0..len {
                                let i = a + if back { len - 1 - k } else { k };
                                if dist[i] == 0 {
                                    continue;
                                }
                                let mut best = dist[i].min(16001);
                                let mut from = i;
                                for (d, cost) in offsets
                                    .into_iter()
                                    .zip([2197, 2197, 2197, 1400, 1000, 1400, 2197, 1000])
                                {
                                    let k = i.wrapping_add(d);
                                    let cand = dist[k] + cost;
                                    if cand < best {
                                        best = cand;
                                        from = k
                                    }
                                }
                                if from != i {
                                    dist[i] = best;
                                    src[i] = src[from] & !COVER
                                }
                            }
                        }
                    }
                }
                let mut fill = vec![];
                for (y, row) in out.chunks_exact_mut(w).enumerate() {
                    let begin = (y + start - lo + 2) * stride + 2;
                    let line = &src[begin..begin + w];
                    row.copy_from_slice(line);
                    if hits {
                        fill.extend(line.iter().copied().filter(|&j| j < n))
                    }
                }
                fill
            })
            .collect();
        if let Some(m) = &mut mult {
            for fill in fills {
                empty -= fill.len();
                for i in fill {
                    m[i as usize] += 1
                }
            }
            m[n as usize] = empty as u32;
        }
        Atlas { image, mult }
    }
}
/// Five vec4 words. Flags 0, 1, 2 are hit, sure, inside respectively.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct Expanded {
    pub pos: Vec3,
    pub tri: u32,
    pub nrm: Vec3,
    pub px: u32,
    pub wtpos: Vec3,
    pub id: i32,
    pub wtuv: Vec2,
    pub dot: f32,
    pub lift: f32,
    pub far: f32,
    pub open: f32,
    pub flags: u32,
    pub mult: u32,
}
pub struct Buffers {
    pub image: Vec<Buffer>,
    pub table: Vec<Buffer>,
    pub rows: usize,
}
impl Projector<'_> {
    pub fn expand_row(&self, x: &Row, mult: u32, inside: &[bool]) -> Expanded {
        let unpack = |v: [u16; 2]| v.map(|x| x as f32 / 65535.);
        let i = x.tri as usize;
        let pos = pos(self.d.p[i], unpack(x.b));
        let nrm = self.surf.n[i];
        let hit = x.wt != u32::MAX;
        let j = if hit { x.wt as usize } else { 0 };
        let m = &self.wt.mesh;
        let [u, v] = unpack(x.w);
        let [a, b, c] = m.uv[j];
        let wtuv = (1. - (u + v)) * a + u * b + v * c;
        let wtpos = if x.sure { pos } else { mix(m.p[j], [u, v]) };
        let d = wtpos - pos;
        let dot = nrm.dot(if x.sure { nrm } else { self.wt.n[j] });
        let open = if x.sure {
            1.
        } else if x.open.to_f32() >= 0. {
            x.open.to_f32()
        } else {
            self.wt.open[j][usize::from(dot < 0.)]
        };
        let flags = hit as u32
            | ((x.sure as u32) << 1)
            | (((hit && inside.get(m.part[j] as usize) == Some(&true)) as u32) << 2);
        Expanded {
            pos,
            tri: x.tri,
            nrm,
            px: x.px,
            wtpos,
            id: if hit { m.mat[j] as i32 } else { -1 },
            wtuv,
            dot,
            lift: d.dot(nrm),
            far: d.length(),
            open,
            flags,
            mult,
        }
    }
    pub fn expand(
        &self,
        card: &Card,
        map: &Map,
        atlas: &Atlas,
        inside: Option<&str>,
    ) -> Result<Buffers> {
        let mut table = vec![];
        let image = self.expand_batches(card, map, atlas, inside, |_, b| {
            table.push(b);
            Ok(())
        })?;
        Ok(Buffers {
            image,
            table,
            rows: map.rows.len(),
        })
    }
    /// Consume one contiguous row range at a time. The final batch includes the empty row.
    pub fn expand_batches(
        &self,
        card: &Card,
        map: &Map,
        atlas: &Atlas,
        inside: Option<&str>,
        mut consume: impl FnMut(usize, Buffer) -> Result<()>,
    ) -> Result<Vec<Buffer>> {
        let pattern = inside.map(regex::Regex::new).transpose()?;
        let inside: Vec<_> = self
            .wt
            .mesh
            .parts
            .iter()
            .map(|p| pattern.as_ref().is_some_and(|r| r.is_match(p)))
            .collect();

        let device = if let Some(geo) = self
            .geometry
            .as_ref()
            .filter(|_| self.card.is_some_and(|c| std::ptr::eq(c, card)))
        {
            let flags: Vec<_> = std::iter::once(atlas.mult.is_some() as u32)
                .chain(inside.iter().copied().map(u32::from))
                .collect();
            Some((geo, card.storage(&flags)?))
        } else {
            None
        };
        let mut image = vec![];
        let cap = (card.limits.max_storage_buffer_binding_size as usize).min(32 << 20);
        if cap < size_of::<Expanded>() {
            return Err(gpu::Error::Limit.into());
        }
        for c in atlas.image.chunks(cap / 4) {
            image.push(card.storage(c)?);
            card.queue.submit([]);
            if card.info.device_type != gpu::wgpu::DeviceType::DiscreteGpu {
                card.wait()?
            }
        }
        let count = cap / size_of::<Expanded>();
        for start in (0..=map.rows.len()).step_by(count) {
            let end = (start + count).min(map.rows.len() + 1);
            if let Some((geo, flags)) = &device {
                const SOURCE: &str = concat!(
                    include_str!("geometry.wgsl"),
                    "\n",
                    include_str!("expand.wgsl")
                );
                let pack = |[a, b]: [u16; 2]| a as u32 | ((b as u32) << 16);
                let data: Vec<_> = (start..end)
                    .map(|i| {
                        let mult = atlas.mult.as_ref().map_or(0, |m| m[i]);
                        if let Some(x) = map.rows.get(i) {
                            [
                                x.px,
                                x.tri,
                                pack(x.b),
                                x.wt,
                                pack(x.w),
                                x.open.to_bits() as u32 | ((x.sure as u32) << 16),
                                mult,
                            ]
                        } else {
                            [0, u32::MAX, 0, 0, 0, 0, mult]
                        }
                    })
                    .collect();
                let input = card.storage(&data)?;
                let output = chain::storage(card, data.len() * size_of::<Expanded>());
                card.dispatch(
                    SOURCE,
                    "expand",
                    &[&geo.dcs, &geo.wt, &input, flags, &output],
                    [data.len().div_ceil(64) as u32, 1, 1],
                )?;
                consume(start, output)?;
                if card.info.device_type != gpu::wgpu::DeviceType::DiscreteGpu {
                    card.wait()?
                }
                continue;
            }
            let data: Vec<_> = (start..end)
                .into_par_iter()
                .map(|i| {
                    let mult = atlas.mult.as_ref().map_or(0, |m| m[i]);
                    if let Some(r) = map.rows.get(i) {
                        let mut row = self.expand_row(r, mult, &inside);
                        if atlas.mult.is_none() {
                            row.wtpos = Vec3::ZERO
                        }
                        row
                    } else {
                        Expanded {
                            tri: u32::MAX,
                            id: -1,
                            mult,
                            ..Default::default()
                        }
                    }
                })
                .collect();
            let buffer = card.storage(&data)?;
            card.queue.submit([]);
            consume(start, buffer)?;
            card.wait()?
        }
        card.wait()?;
        Ok(image)
    }
}
#[test]
fn bleed_repeats_nearest() {
    let m = Map {
        size: [35, 1],
        rows: vec![Row {
            px: 0,
            tri: 1,
            b: [0; 2],
            wt: 0,
            w: [0; 2],
            sure: false,
            open: half::f16::NEG_ONE,
        }],
    };
    let a = m.rim(true);
    assert_eq!(a.image[0], COVER);
    assert_eq!(a.image[16], 0);
    assert_eq!(a.image[17], 1);
    assert_eq!(a.mult.unwrap(), [17, 18])
}

#[test]
fn bleed_across_bands() {
    let row = |px| Row {
        px,
        tri: 0,
        b: [0; 2],
        wt: 0,
        w: [0; 2],
        sure: false,
        open: half::f16::NEG_ONE,
    };
    let m = Map {
        size: [35, 385],
        rows: vec![row(191 * 35 + 16), row(193 * 35 + 16)],
    };
    let a = m.rim(true);
    assert_eq!(a.image[192 * 35 + 16], 0);
    assert_eq!(a.image[209 * 35 + 16], 1);
    assert_eq!(a.image[210 * 35 + 16], 2);
    assert_eq!(a.mult.unwrap().iter().sum::<u32>(), 35 * 385);
}
