use super::*;
use gpu::wgpu::{self, Buffer, BufferDescriptor, BufferUsages};
use std::sync::LazyLock;

pub(super) struct Geometry {
    pub dcs: Buffer,
    pub wt: Buffer,
    relief: Buffer,
}
pub(super) fn storage(card: &Card, size: usize) -> Buffer {
    card.device.create_buffer(&BufferDescriptor {
        label: None,
        size: size as u64,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}
// Stream geometry instead of allocating a second model for staging.
pub(super) fn upload<const N: usize>(
    card: &Card,
    len: usize,
    f: impl Fn(usize) -> [f32; N],
) -> Result<Buffer> {
    let buf = storage(card, len * N * 4);
    for first in (0..len).step_by(65536) {
        let data: Vec<_> = (first..len.min(first + 65536)).map(&f).collect();
        card.queue.write_buffer(
            &buf,
            (first * N * 4) as u64,
            bytemuck::cast_slice(data.as_flattened()),
        );
        card.queue.submit([]);
        card.wait()?;
    }
    Ok(buf)
}
impl Geometry {
    pub fn new(
        card: &Card,
        d: &Mesh,
        s: &Surfaces,
        w: &Placed,
        moving: &[bool],
    ) -> Result<Option<Self>> {
        let cap = (card.limits.max_storage_buffer_binding_size as usize).min(128 << 20);
        if d.len() * 48 > cap || w.mesh.len() * 96 > cap || card.info.backend == wgpu::Backend::Dx12
        {
            return Ok(None);
        }
        let dcs = upload(card, d.len(), |i| {
            let [a, b, c] = d.p[i];
            let n = s.n[i];
            [a.x, a.y, a.z, n.x, b.x, b.y, b.z, n.y, c.x, c.y, c.z, n.z]
        })?;
        let wt = upload(card, w.mesh.len(), |i| {
            let [a, b, c] = w.mesh.p[i];
            let n = w.n[i];
            let [u, v, t] = w.mesh.uv[i];
            let flags = w.store[i] as u32 | ((w.mixed(i) as u32) << 1) | ((moving[i] as u32) << 2);
            [
                a.x,
                a.y,
                a.z,
                f32::from_bits(w.mesh.mat[i] as u32),
                b.x,
                b.y,
                b.z,
                f32::from_bits(w.mesh.part[i]),
                c.x,
                c.y,
                c.z,
                f32::from_bits(flags),
                n.x,
                n.y,
                n.z,
                0.,
                u.x,
                u.y,
                v.x,
                v.y,
                t.x,
                t.y,
                w.open[i][0],
                w.open[i][1],
            ]
        })?;
        // Only a small fraction of the relief grid redirects paint. Allocate
        // cells in 16x16 tiles, plus a four-byte address per tile.
        let mut data = Vec::new();
        data.resize((5 * w.relief.len()).max(1), [0.; 4]);
        for (j, z) in w.relief.iter().enumerate() {
            let k = j * 5;
            let p = z.plane;
            let axis = p.axes.z_axis * z.sign;
            data[k] = p.c.as_vec3().extend(0.).to_array();
            data[k + 1] = p.axes.x_axis.as_vec3().extend(p.o.x as f32).to_array();
            data[k + 2] = p.axes.y_axis.as_vec3().extend(p.o.y as f32).to_array();
            data[k + 3] = axis.as_vec3().extend(0.).to_array();
            let first = data.len();
            let height = z.md.len() / z.width;
            let tw = z.width.div_ceil(16);
            data[k + 4] = [z.width as f32, height as f32, first as f32, tw as f32];
            data.resize(first + (tw * height.div_ceil(16)).div_ceil(4), [0.; 4]);
            for i in 0..z.md.len() {
                let mut flags = z.md[i] as u32 | ((z.mw[i] as u32) << 1);
                if flags == 0 {
                    continue;
                }
                let x = i % z.width;
                let y = i / z.width;
                let tile = (y / 16) * tw + x / 16;
                let mut base = data[first + tile / 4][tile % 4] as usize;
                if base == 0 {
                    base = data.len();
                    if (base + 256) * 16 > cap {
                        return Ok(None);
                    }
                    data[first + tile / 4][tile % 4] = base as f32;
                    data.resize(base + 256, [0.; 4]);
                }
                if z.ty[i] >= 0 {
                    let x = z.tx[i] as usize;
                    let y = z.ty[i] as usize;
                    let xy = p.o + (glam::DVec2::new(x as f64, y as f64) + 0.5) * 0.005;
                    flags |= (data.len() as u32) << 2;
                    data.push(
                        p.world(xy.extend(z.sign * (z.hw[y * z.width + x] as f64 + 0.02)))
                            .as_vec3()
                            .extend(0.)
                            .to_array(),
                    );
                }
                data[base + (y % 16) * 16 + x % 16] =
                    [z.od[i], z.hd[i], z.ow[i], f32::from_bits(flags)];
            }
        }
        if data.len() * 16 > cap {
            return Ok(None);
        }
        Ok(Some(Self {
            dcs,
            wt,
            relief: card.storage(&data)?,
        }))
    }
}
static CHAIN: LazyLock<String> = LazyLock::new(|| {
    format!(
        "{}\n{}\n{}",
        gpu::TRACE,
        include_str!("geometry.wgsl"),
        include_str!("rules.wgsl")
    )
});
static POSE: LazyLock<String> = LazyLock::new(|| {
    format!(
        "{}\n{}\n{}",
        gpu::TRACE,
        include_str!("geometry.wgsl"),
        include_str!("hinges.wgsl")
    )
});

impl Projector<'_> {
    pub(super) fn chain(
        &self,
        c: &Card,
        geo: &Geometry,
        s: &[Sample],
        faces: &[Buffer; 2],
    ) -> Result<Vec<Row>> {
        if s.is_empty() {
            return Ok(vec![]);
        }
        let (Cast::Gpu(w), Cast::Gpu(d)) = (&self.scene, &self.dcs) else {
            return Err(gpu::Error::NoCard.into());
        };
        let [nodes, tris] = w.geometry();
        let [dn, dt] = d.geometry();
        let start = std::time::Instant::now();
        // Stream large inputs even on discrete GPUs to bound staging memory.
        let discrete = c.info.device_type == wgpu::DeviceType::DiscreteGpu && s.len() < CHUNK;
        let input = if discrete {
            c.storage(s)?
        } else {
            storage(c, s.len().min(CHUNK) * size_of::<Sample>())
        };
        let result = storage(c, (s.len() + s.len().min(CHUNK)) * 16);
        let counts = storage(c, 8 * (1 + s.len().div_ceil(CHUNK)));
        let args = |offset: usize, n: usize| {
            let mut p = [0u32; 24];
            // TRACE takes its mode directly. Use the unused kind word for
            // the first sample in the current upload, keeping hit indices global.
            p[19] = if discrete { 0 } else { offset as u32 };
            p[15] = s.len() as u32;
            p[16] = self.wt.skin_only() as u32;
            p[18] = 1;
            p[20] = offset as u32;
            p[21] = n as u32;
            p[22] = (2 + 2 * (offset / CHUNK)) as u32;
            p[23] = self.wt.relief.len() as u32;
            c.storage(&p)
        };
        for (j, chunk) in s.chunks(CHUNK).enumerate() {
            if !discrete {
                c.queue.write_buffer(&input, 0, bytemuck::cast_slice(chunk))
            }
            let params = args(j * CHUNK, chunk.len())?;
            let groups = [chunk.len().div_ceil(64) as u32, 1, 1];
            let bind = [
                nodes, tris, &input, &params, &result, &geo.dcs, &geo.wt, &counts,
            ];
            c.dispatch(&CHAIN, "first", &bind, groups)?;
            c.dispatch(
                &CHAIN,
                "thickness",
                &[dn, dt, &input, &params, &result, &geo.dcs, &geo.wt, &counts],
                groups,
            )?;
            c.dispatch(&CHAIN, "thin", &bind, groups)?;
            if !discrete {
                c.wait()?
            }
        }
        c.wait()?;
        self.primary_ns
            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.primary_rays
            .fetch_add(2 * s.len() as u64, Ordering::Relaxed);
        let batch = if discrete { 131072 } else { 32768 };
        for (j, chunk) in s.chunks(batch).enumerate() {
            if !discrete {
                c.queue.write_buffer(&input, 0, bytemuck::cast_slice(chunk))
            }
            let params = args(j * batch, chunk.len())?;
            let groups = [chunk.len().div_ceil(64) as u32, 1, 1];
            c.dispatch(
                &CHAIN,
                "backs",
                &[
                    nodes, tris, &input, &params, &result, &geo.dcs, &geo.wt, &counts,
                ],
                groups,
            )?;
            for (pose, face) in self.poses.iter().zip(faces) {
                let Cast::Gpu(scene) = pose else {
                    return Err(gpu::Error::NoCard.into());
                };
                let [pn, pt] = scene.geometry();
                c.dispatch(
                    &POSE,
                    "above",
                    &[pn, pt, face, &params, &result, &input, &geo.dcs, &geo.wt],
                    groups,
                )?;
            }
            c.dispatch(
                &CHAIN,
                "finish",
                &[
                    nodes,
                    tris,
                    &input,
                    &params,
                    &result,
                    &geo.dcs,
                    &geo.wt,
                    &geo.relief,
                ],
                groups,
            )?;
            // Bound pending command buffers and staging copies on shared memory.
            if !discrete && j % 4 == 3 {
                c.wait()?
            }
        }
        drop(input);
        let mut rows = Vec::with_capacity(s.len());
        let readback = |size| {
            c.device.create_buffer(&BufferDescriptor {
                label: None,
                size,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let size = (s.len().min(CHUNK) * 16) as u64;
        let slots = [readback(size), readback(size)];
        let (tx, rx) = std::sync::mpsc::channel();
        let submit = |j: usize, chunk: &[Sample]| {
            let b = &slots[j % 2];
            let size = (chunk.len() * 16) as u64;
            let mut encoder = c.device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(&result, (j * CHUNK * 16) as u64, b, 0, size);
            let tx = tx.clone();
            encoder.map_buffer_on_submit(b, wgpu::MapMode::Read, ..size, move |r| {
                let _ = tx.send(r);
            });
            c.queue.submit([encoder.finish()]);
        };
        submit(0, &s[..s.len().min(CHUNK)]);
        for (j, chunk) in s.chunks(CHUNK).enumerate() {
            c.wait()?;
            rx.recv()
                .map_err(|e| gpu::Error::Device(e.to_string()))?
                .map_err(|e| gpu::Error::Device(e.to_string()))?;
            let next = (j + 1) * CHUNK;
            if next < s.len() {
                submit(j + 1, &s[next..s.len().min(next + CHUNK)])
            }
            let b = &slots[j % 2];
            let bytes = b
                .get_mapped_range(..(chunk.len() * 16) as u64)
                .map_err(|e| gpu::Error::Device(e.to_string()))?;
            let packed: &[[u32; 4]] = bytemuck::cast_slice(&bytes);
            rows.extend(chunk.iter().zip(packed).map(|(x, &[wt, b, w, flags])| Row {
                px: x.px,
                tri: x.face,
                b: [b as u16, (b >> 16) as u16],
                wt,
                w: [w as u16, (w >> 16) as u16],
                sure: flags >> 16 != 0,
                open: half::f16::from_bits(flags as u16),
            }));
            drop(bytes);
            b.unmap();
        }
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a Vulkan or DX12 adapter"]
    fn projection_and_expansion() {
        let p = [Vec3::X, Vec3::Y, Vec3::ZERO];
        let mesh = Mesh {
            p: vec![p],
            uv: vec![[Vec2::X, Vec2::Y, Vec2::ZERO]],
            mat: vec![0],
            part: vec![0],
            parts: vec!["wing".into()],
            mats: vec!["skin".into()],
            ..Default::default()
        };
        let wt = Placed {
            mesh: mesh.clone(),
            n: vec![Vec3::Z],
            poses: std::array::from_fn(|_| shape::Pose {
                p: vec![p],
                n: vec![Vec3::Z],
            }),
            open: vec![[1., 1., 0., 0.]],
            store: vec![false],
            skin: vec![0],
            sheets: vec![],
            relief: vec![],
        };
        let surf = Surfaces {
            area: vec![0.5],
            n: vec![Vec3::Z],
            fin: vec![false],
            group: vec![0],
            sal: vec![3.],
        };
        let t = Texture::new(&mesh, &surf, &mesh.mats, [17, 19], false, false).unwrap();
        let adapters = Card::adapters(false);
        assert!(!adapters.is_empty());
        for a in adapters {
            let card = Card::open(&a, Some(128 << 20)).unwrap();
            eprintln!("{} {:?}", card.info.name, card.info.backend);
            // At least one leaf slot lies outside the original face count.
            let mut slivers = Vec::new();
            for j in 0..64 {
                let a = Vec3::X * (j as f32 * 3.);
                slivers.push([a, a + Vec3::new(1., 0.06, 0.), a + Vec3::new(1., 0.061, 0.)])
            }
            let poses = std::array::from_fn(|_| shape::Pose {
                p: slivers.clone(),
                n: vec![Vec3::Z; 64],
            });
            let scenes = std::array::from_fn(|_| Cast::new(Some(&card), &slivers, &[]).unwrap());
            let index = generated::poses(&card, &scenes, &poses).unwrap();
            let slots = card.read::<[u32; 4]>(&index[0]).unwrap();
            assert!(slots.iter().any(|v| v[3] >= 64));
            let dcs = Cast::new(Some(&card), &mesh.p, &[]).unwrap();
            let projector = Projector::new(Some(&card), &mesh, &surf, &wt, dcs).unwrap();
            let m = projector.bake(&t, None).unwrap();
            assert!(m.rows.len() > 64);
            let atlas = m.rim(true);
            let buffers = projector.expand(&card, &m, &atlas, Some("wing")).unwrap();
            let rows = card.read::<Expanded>(&buffers.table[0]).unwrap();
            assert_eq!(rows.len(), m.rows.len() + 1);
            assert_eq!(rows[m.rows.len()].tri, u32::MAX);
            for (i, (x, row)) in m.rows.iter().zip(rows).enumerate() {
                assert_eq!(x.wt, 0);
                assert_eq!(x.open.to_f32(), 1.);
                let reference = projector.expand_row(x, atlas.mult.as_ref().unwrap()[i], &[true]);
                assert_eq!(
                    (row.tri, row.px, row.id, row.mult, row.flags),
                    (0, x.px, 0, reference.mult, 5)
                );
                assert!(row.wtpos.distance(reference.wtpos) < 1e-6);
                assert!(row.pos.distance(reference.pos) < 1e-6);
                assert!(row.wtuv.distance(reference.wtuv) < 1e-6);
                assert!(row.pos.distance(row.wtpos) < 0.00005);
                assert_eq!(row.open, 1.);
            }
        }
    }
}
