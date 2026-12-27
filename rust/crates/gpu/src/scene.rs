use crate::{Bvh, Camera, Card, Error, Filter, Hit, Query, Ray, Result};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::{
    sync::atomic::{AtomicUsize, Ordering},
    time::Duration,
};
use wgpu::{Buffer, BufferDescriptor, BufferUsages, DeviceType};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    ray: Ray,
    right: Vec3,
    step: f32,
    up: Vec3,
    width: u32,
    exclude: u32,
    cull: u32,
    k: u32,
    kind: u32,
    offset: u32,
    count: u32,
    pad: [u32; 2],
}

pub struct Scene<'a> {
    card: &'a Card,
    nodes: Buffer,
    triangles: Buffer,
    sizes: [AtomicUsize; 5],
}

/// Each ray owns k consecutive Hit records, padded with Hit::MISS.
/// Keep the buffer for another pass or read it in the callback.
pub struct Batch {
    pub buffer: Buffer,
    pub offset: usize,
    pub count: usize,
    pub elapsed: Duration,
}

fn adjust(count: usize, elapsed: Duration, cap: usize) -> usize {
    // Aim for 25 ms including submission. Limit growth on cold or changing workloads.
    let target = count as f64 * 0.025 / elapsed.as_secs_f64();
    (target as usize).clamp(1, (count * 2).min(cap))
}

impl<'a> Scene<'a> {
    pub fn new(card: &'a Card, bvh: &Bvh) -> Result<Self> {
        // Flush each upload before the next model can retain another staging copy.
        let upload = |data: &[u8]| -> Result<Buffer> {
            if data.len() as u64 > card.limits.max_storage_buffer_binding_size {
                return Err(Error::Limit);
            }
            let dst = card.device.create_buffer(&BufferDescriptor {
                label: None,
                size: data.len() as u64,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            const BLOCK: usize = 8 << 20;
            for (i, chunk) in data.chunks(BLOCK).enumerate() {
                card.queue.write_buffer(&dst, (i * BLOCK) as u64, chunk);
                card.queue.submit([]);
                card.wait()?;
            }
            Ok(dst)
        };
        Ok(Self {
            card,
            nodes: upload(bytemuck::cast_slice(&bvh.nodes))?,
            triangles: upload(bytemuck::cast_slice(&bvh.triangles))?,
            sizes: std::array::from_fn(|_| AtomicUsize::new(8192)),
        })
    }
    /// Bind the same wide BVH to a compute pass generating its own rays.
    pub fn geometry(&self) -> [&Buffer; 2] {
        [&self.nodes, &self.triangles]
    }
    pub fn cast(&self, rays: &[Ray], query: Query, filter: Filter) -> Result<Vec<Hit>> {
        let mut out = Vec::with_capacity(rays.len() * query.count()?);
        self.batches(rays, query, filter, |batch| {
            out.extend(self.card.read::<Hit>(&batch.buffer)?);
            Ok(())
        })?;
        Ok(out)
    }
    pub fn camera(&self, camera: Camera, filter: Filter) -> Result<Vec<Hit>> {
        let mut out = Vec::new();
        self.camera_batches(camera, filter, |batch| {
            out.extend(self.card.read::<Hit>(&batch.buffer)?);
            Ok(())
        })?;
        Ok(out)
    }
    pub fn batches(
        &self,
        rays: &[Ray],
        query: Query,
        filter: Filter,
        consume: impl FnMut(Batch) -> Result<()>,
    ) -> Result<()> {
        self.run(rays, query, None, filter, consume)
    }
    pub fn camera_batches(
        &self,
        camera: Camera,
        filter: Filter,
        consume: impl FnMut(Batch) -> Result<()>,
    ) -> Result<()> {
        self.run(&[], Query::First, Some(camera), filter, consume)
    }
    fn run(
        &self,
        rays: &[Ray],
        query: Query,
        camera: Option<Camera>,
        filter: Filter,
        mut consume: impl FnMut(Batch) -> Result<()>,
    ) -> Result<()> {
        let k = query.count()?;
        let mut params = Params {
            exclude: filter.exclude,
            cull: filter.cull as u32,
            k: k as u32,
            kind: match query {
                Query::First => 0,
                Query::K(_) => 1,
                Query::Any => 2,
                Query::Nearest => 3,
            },
            ..Params::zeroed()
        };
        let total = if let Some(c) = camera {
            params.ray = c.ray;
            params.right = c.right;
            params.step = c.step;
            params.up = c.up;
            params.width = c.width;
            params.kind = 4;
            c.width
                .checked_mul(c.height)
                .ok_or(Error::Input("reduce camera resolution"))? as usize
        } else {
            rays.len()
        };
        let card = self.card;
        let cap = (card.limits.max_storage_buffer_binding_size as usize / (k * 16).max(32))
            .min(card.limits.max_compute_workgroups_per_dimension as usize * 64)
            .min(if card.info.device_type == DeviceType::DiscreteGpu {
                1 << 20
            } else {
                1 << 17
            });
        if cap == 0 {
            return Err(Error::Limit);
        }
        let size = &self.sizes[params.kind as usize];
        let mut offset = 0;
        while offset < total {
            let goal = size.load(Ordering::Relaxed).min(cap);
            let count = goal.min(total - offset);
            params.offset = if camera.is_some() { offset as u32 } else { 0 };
            params.count = count as u32;
            let constants = card.storage(&[params])?;
            let input = if camera.is_none() {
                Some(card.storage(&rays[offset..offset + count])?)
            } else {
                None
            };
            let buffer = card.device.create_buffer(&BufferDescriptor {
                label: None,
                size: (count * k * 16) as u64,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let start = card.dispatch(
                if filter.exact && card.device.features().contains(wgpu::Features::SHADER_F64) {
                    concat!(
                        "enable wgpu_f64; alias Real = f64; const compensate=false; const adaptive=false; ",
                        include_str!("cast.wgsl")
                    )
                } else if !filter.exact && camera.is_some() {crate::TRACE} else if !filter.exact {
                    concat!(
                        "alias Real = f32; const compensate=false; const adaptive=true; ",
                        include_str!("cast.wgsl")
                    )
                } else {
                    concat!(
                        "alias Real = f32; const compensate=true; const adaptive=false; ",
                        include_str!("cast.wgsl")
                    )
                },
                match query {
                    Query::First => "first_hit",
                    Query::Any => "visible",
                    Query::Nearest => "closest",
                    Query::K(_) => "multi_hit",
                },
                &[
                    &self.nodes,
                    &self.triangles,
                    input.as_ref().unwrap_or(&constants),
                    &constants,
                    &buffer,
                ],
                [count.div_ceil(64) as u32, 1, 1],
            )?;
            card.wait()?;
            let elapsed = start.elapsed();
            if count == goal || elapsed > Duration::from_millis(25) {
                size.store(adjust(count, elapsed, cap), Ordering::Relaxed)
            }
            consume(Batch {
                buffer,
                offset,
                count,
                elapsed,
            })?;
            offset += count;
        }
        Ok(())
    }
}

#[test]
fn dispatch_budget() {
    assert_eq!(adjust(8192, Duration::from_millis(100), 131072), 2048);
    assert_eq!(adjust(8192, Duration::from_millis(1), 131072), 16384);
    assert_eq!(adjust(131072, Duration::from_millis(2), 131072), 131072);
}
