use super::*;
use crate::views::{Input, Run};
use bytemuck::{Pod, Zeroable};
use gpu::{
    Camera, Card,
    wgpu::{Buffer, BufferDescriptor, BufferUsages},
};
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Triangle {
    uv: [glam::Vec2; 3],
    id: u32,
    decal: u32,
    normal: Vec3,
    pad: u32,
}
pub struct Compact<'a> {
    pub card: &'a Card,
    wt: Buffer,
    dcs: Buffer,
    uv1: Buffer,
    pics: Buffer,
    rgb: Buffer,
    a: Buffer,
    b: Buffer,
    runs: Buffer,
    pub budget: u64,
}
pub fn storage(card: &Card, n: u64) -> Buffer {
    card.device.create_buffer(&BufferDescriptor {
        label: None,
        size: n,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}
impl<'a> Compact<'a> {
    pub fn new(card: &'a Card, m: &Input, cap: usize) -> Result<Option<Self>> {
        let texels = m.paints.iter().map(|p| p.pixels.len()).sum::<usize>()
            + m.pics
                .iter()
                .filter_map(|p| p.alpha)
                .map(<[u8]>::len)
                .sum::<usize>();
        let faces = m.wt.mesh.len() + m.dcs.mesh.len();
        let layers = m.dcs.layer.map_or(0, |_| m.dcs.mesh.len() * 24);
        let bytes = (faces * 48 + layers + texels * 4 + cap * 45) as u64;
        if texels == 0
            || card.limits.max_storage_buffers_per_shader_stage < 10
            || card.limits.max_storage_buffer_binding_size
                < (faces * 48).max(texels * 4).max(cap * 16) as u64
            || bytes > 400 << 20
        {
            return Ok(None);
        }
        let budget = (1450u64 << 20)
            .saturating_sub(card.memory().map_or(400 << 20, |(_, used)| used) + bytes)
            // GPU allocations can count against Windows process commit as well.
            .min(
                (500u64 << 20).saturating_sub(
                    m.pics
                        .iter()
                        .map(|p| p.pixels.len() as u64 * 3)
                        .sum::<u64>(),
                ),
            );
        let mut pics = Vec::new();
        let rgb = storage(card, texels as u64 * 4);
        let mut offset = 0;
        let mut upload = |data: &[u32]| -> Result<()> {
            card.queue
                .write_buffer(&rgb, offset as u64 * 4, bytemuck::cast_slice(data));
            offset += data.len();
            card.queue.submit([]);
            Ok(card.wait()?)
        };
        for (p, l) in m.pics.iter().zip(m.layout) {
            pics.push([p.width as u32, p.height as u32, l.base, 0]);
            if let Some(a) = p.alpha {
                for block in a.chunks(1 << 20) {
                    upload(&block.iter().map(|&x| x as u32).collect::<Vec<_>>())?;
                }
            }
        }
        let mut start = m
            .pics
            .iter()
            .filter_map(|p| p.alpha)
            .map(<[u8]>::len)
            .sum::<usize>();
        for p in m.paints {
            pics.push([p.width as u32, p.height as u32, start as u32, 0]);
            start += p.pixels.len();
            for block in p.pixels.chunks(1 << 20) {
                upload(
                    &block
                        .iter()
                        .map(|&[r, g, b]| u32::from_le_bytes([r, g, b, 0]))
                        .collect::<Vec<_>>(),
                )?;
            }
        }
        let mesh = |s: &Surface, off: u32| -> Result<Buffer> {
            let out = storage(card, s.mesh.len() as u64 * 48);
            for begin in (0..s.mesh.len()).step_by(65536) {
                let data: Vec<_> = (begin..s.mesh.len().min(begin + 65536))
                    .map(|f| Triangle {
                        uv: s.coords(f, false),
                        id: s.tex[f].saturating_add(off),
                        normal: s.normals[f],
                        pad: 0,
                        decal: if s.on[f] {
                            s.layer.map_or(NONE, |i| i as u32)
                        } else {
                            NONE
                        },
                    })
                    .collect();
                card.queue
                    .write_buffer(&out, begin as u64 * 48, bytemuck::cast_slice(&data));
                card.queue.submit([]);
                card.wait()?;
            }
            Ok(out)
        };
        Ok(Some(Self {
            card,
            wt: mesh(m.wt, m.pics.len() as u32)?,
            dcs: mesh(m.dcs, 0)?,
            uv1: if layers > 0 && !m.dcs.mesh.uv1.is_empty() {
                card.storage(&m.dcs.mesh.uv1)?
            } else {
                card.storage(&[0u64])?
            },
            rgb,
            pics: card.storage(&pics)?,
            budget,
            a: storage(card, (cap * 16) as u64),
            b: storage(card, (cap * 16) as u64),
            runs: storage(card, (cap.div_ceil(32) * size_of::<Run>()) as u64),
        }))
    }
    pub fn focus(&self, b: &Buffer, c: Camera, labels: &Buffer) -> Result<Option<Buffer>> {
        let card = self.card;
        let cols = c.width.div_ceil(32) + 2;
        let size = card.storage(&[c.width, cols])?;
        let count = card.storage(&[0u32])?;
        let flags = storage(card, (cols * (c.height.div_ceil(32) + 2)) as u64 * 4);
        let groups = [
            (b.size() / size_of::<Run>() as u64).div_ceil(4) as u32,
            1,
            1,
        ];
        card.dispatch(
            include_str!("mark.wgsl"),
            "mark",
            &[b, &size, &flags, &self.pics, labels],
            groups,
        )?;
        card.dispatch(
            include_str!("collect.wgsl"),
            "collect",
            &[b, &size, &flags, &count, &self.runs],
            groups,
        )?;
        self.prefix(&count)
    }
    pub fn scan(&self, m: &Input, c: Camera) -> Result<Option<Buffer>> {
        let card = self.card;
        let mut enc = card.device.create_command_encoder(&Default::default());
        for (s, dst) in [(m.wt, &self.a), (m.dcs, &self.b)] {
            s.gpu_camera(c, |batch| {
                enc.copy_buffer_to_buffer(
                    &batch.buffer,
                    0,
                    dst,
                    (batch.offset * 16) as u64,
                    (batch.count * 16) as u64,
                );
                Ok(())
            })?;
        }
        card.queue.submit([enc.finish()]);
        let n = c.width * c.height;
        let size = card.storage(&[n])?;
        let count = card.storage(&[0u32])?;
        card.dispatch(
            include_str!("compact.wgsl"),
            "compact",
            &[
                &self.a, &self.b, &self.wt, &self.dcs, &self.uv1, &self.pics, &self.rgb, &count,
                &self.runs, &size,
            ],
            [n.div_ceil(128), 1, 1],
        )?;
        self.prefix(&count)
    }
    fn prefix(&self, count: &Buffer) -> Result<Option<Buffer>> {
        let card = self.card;
        let len = card.read::<u32>(count)?[0] as u64 * size_of::<Run>() as u64;
        if len == 0 {
            return Ok(None);
        }
        let buf = storage(card, len);
        let mut enc = card.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.runs, 0, &buf, 0, len);
        card.queue.submit([enc.finish()]);
        Ok(Some(buf))
    }
}
