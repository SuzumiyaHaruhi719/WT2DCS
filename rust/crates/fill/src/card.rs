use super::{Backend, Card, Error, Layer, Map, Result};
use std::sync::{Arc, Mutex};
use wgpu::{util::DeviceExt, *};

#[derive(Default)]
struct Batch {
    encoder: Option<CommandEncoder>,
    passes: usize,
    previous: Option<SubmissionIndex>,
}

pub(super) struct Gpu {
    d: Device,
    q: Queue,
    conv: ComputePipeline,
    edge: ComputePipeline,
    constants: Mutex<std::collections::HashMap<Vec<u8>, Buffer>>,
    pool: Mutex<Vec<Arc<Buffer>>>,
    batch: Mutex<Batch>,
    fft: ComputePipeline,
    dummy: Buffer,
    limit: u64,
}
impl Gpu {
    pub fn new(c: &dyn Card) -> Result<Self> {
        let d = c.device().clone();
        let limits = d.limits();
        let limit = limits.max_storage_buffer_binding_size;
        if limit < 32 << 20
            || limits.max_buffer_size < 128 << 20
            || limits.max_storage_buffers_per_shader_stage < 6
        {
            return Err(Error::Device("Request at least 32 MiB storage bindings, six storage buffers and 128 MiB buffers.".into()));
        }
        let pipe = |src: &'static str, entry| -> Result<ComputePipeline> {
            let scope = d.push_error_scope(ErrorFilter::Validation);
            let module = d.create_shader_module(ShaderModuleDescriptor {
                label: None,
                source: ShaderSource::Wgsl(src.into()),
            });
            let pipe = d.create_compute_pipeline(&ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
            if let Some(e) = pollster::block_on(scope.pop()) {
                return Err(Error::Device(e.to_string()));
            }
            Ok(pipe)
        };
        let conv = pipe(include_str!("conv.wgsl"), "conv")?;
        let edge = pipe(include_str!("conv.wgsl"), "edge")?;
        let fft = pipe(include_str!("fft.wgsl"), "fft")?;
        let dummy = d.create_buffer(&BufferDescriptor {
            label: None,
            size: 16,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        Ok(Self {
            d,
            q: c.queue().clone(),
            conv,
            edge,
            constants: Default::default(),
            pool: Default::default(),
            batch: Default::default(),
            fft,
            dummy,
            limit,
        })
    }
    fn strip(
        &self,
        l: &Layer<Arc<Buffer>>,
        x: &Map<Arc<Buffer>>,
        y: &Map<Arc<Buffer>>,
        rows: std::ops::Range<usize>,
        base: [usize; 2],
        (add, skip): (Option<&Buffer>, Option<&Buffer>),
    ) -> Result<()> {
        // All 1/8 resolution features fit a single 32 MiB binding. Split
        // the larger layers on whole rows (pairs of rows when upscaling).
        let step = match l.stride {
            2 => 7168 / y.w,
            -2 => (16384 / y.w) & !1,
            _ => 16384 / y.w,
        };
        let bottom = rows.end;
        for top in rows.step_by(step) {
            let start = top * y.w;
            let end = (top + step).min(bottom) * y.w;
            let row = match l.stride {
                2 => (2 * top).saturating_sub(1),
                -2 => top / 2,
                _ => top.saturating_sub(l.size / 2),
            };
            let src = row * x.w * x.c / 64 * 64;
            let dst = start * y.c / 64 * 64;
            self.dispatch(
                if l.size == 7 { &self.edge } else { &self.conv },
                &[
                    x.w as u32,
                    x.h as u32,
                    y.w as u32,
                    end as u32,
                    x.c as u32,
                    y.c as u32,
                    l.cin as u32,
                    l.cout as u32,
                    l.size as u32,
                    l.stride as u32,
                    l.relu as u32,
                    start as u32,
                    src as u32,
                    dst as u32,
                ],
                &[
                    (&x.data, src - base[0]),
                    (&l.data, 0),
                    (add.unwrap_or(&self.dummy), 0),
                    (skip.unwrap_or(&self.dummy), 0),
                    (&y.data, dst - base[1]),
                ],
                // Adjacent groups reuse the same input channels in cache.
                l.cout.div_ceil(64) as u32,
                match (l.size, l.stride) {
                    (7, _) => (end - start) / 8,
                    (_, -2) => (end - start).div_ceil(256) * 4,
                    _ => (end - start).div_ceil(64),
                } as u32,
            )?;
        }
        Ok(())
    }
    fn wait(&self) -> Result<()> {
        self.d
            .poll(PollType::wait_indefinitely())
            .map_err(|e| Error::Device(e.to_string()))?;
        Ok(())
    }
    fn storage(&self, data: &[u8]) -> Buffer {
        self.d.create_buffer_init(&util::BufferInitDescriptor {
            label: None,
            contents: data,
            usage: BufferUsages::STORAGE,
        })
    }
    fn constant(&self, data: &[u8]) -> Buffer {
        let mut cache = self.constants.lock().expect("layer constants");
        if let Some(buffer) = cache.get(data) {
            return buffer.clone();
        }
        if cache.len() >= 256 {
            cache.clear();
        }
        let buffer = self.storage(data);
        cache.insert(data.to_vec(), buffer.clone());
        buffer
    }
    fn dispatch(
        &self,
        pipe: &ComputePipeline,
        params: &[u32],
        buffers: &[(&Buffer, usize)],
        x: u32,
        y: u32,
    ) -> Result<()> {
        let p = self.constant(bytemuck::cast_slice(params));
        let entries: Vec<_> = std::iter::once((&p, 0))
            .chain(buffers.iter().copied())
            .enumerate()
            .map(|(i, (buffer, base))| {
                let offset = (base * 4) as u64;
                BindGroupEntry {
                    binding: i as u32,
                    resource: BindingResource::Buffer(BufferBinding {
                        buffer,
                        offset,
                        size: BufferSize::new((buffer.size() - offset).min(self.limit)),
                    }),
                }
            })
            .collect();
        let group = self.d.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut batch = self.batch.lock().expect("command batch");
        let encoder = batch
            .encoder
            .get_or_insert_with(|| self.d.create_command_encoder(&Default::default()));
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
        batch.passes += 1;
        if batch.passes.is_multiple_of(16) {
            self.submit(&mut batch)?;
        }
        Ok(())
    }
    fn submit(&self, batch: &mut Batch) -> Result<()> {
        if let Some(encoder) = batch.encoder.take() {
            let done = self
                .q
                .submit([encoder.finish()])
                .ok_or_else(|| Error::Device("Queue submission failed".into()))?;
            // Bound driver allocations without draining the queue. Keep
            // the next four submissions running while retiring the last four.
            if batch.passes >= 64 {
                batch.passes = 0;
                if let Some(old) = batch.previous.replace(done) {
                    self.d
                        .poll(PollType::Wait {
                            submission_index: Some(old),
                            timeout: None,
                        })
                        .map_err(|e| Error::Device(e.to_string()))?;
                }
            }
        }
        Ok(())
    }
}
impl Backend for Gpu {
    type Buffer = Arc<Buffer>;
    fn upload(&self, data: &[f32]) -> Result<Arc<Buffer>> {
        Ok(Arc::new(self.storage(bytemuck::cast_slice(data))))
    }
    fn weights(&self, data: &[f32]) -> Result<Arc<Buffer>> {
        let buffer = self.upload(data)?;
        // Retire staging copies during weight loading, before the first tile.
        if data.len() >= 262144 {
            self.q.submit([]);
            self.wait()?;
        }
        Ok(buffer)
    }
    fn empty(&self, n: usize) -> Result<Arc<Buffer>> {
        let mut pool = self.pool.lock().expect("feature buffers");
        let size = n as u64 * 4;
        if let Some(buffer) = pool
            .iter()
            .filter(|b| b.size() >= size && Arc::strong_count(b) == 1)
            .min_by_key(|b| b.size())
        {
            return Ok(buffer.clone());
        }
        // A lone pool reference means the last use has already been
        // encoded. Queue order permits reuse without a CPU wait.
        if pool.iter().map(|b| b.size()).sum::<u64>() + size > 240 << 20 {
            pool.retain(|b| Arc::strong_count(b) > 1);
        }
        let buffer = Arc::new(self.d.create_buffer(&BufferDescriptor {
            label: None,
            size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }));
        pool.push(buffer.clone());
        Ok(buffer)
    }
    fn read(&self, map: Map<Arc<Buffer>>) -> Result<Vec<f32>> {
        let size = (map.w * map.h * map.c * 4) as u64;
        let b = map.data;
        {
            let mut batch = self.batch.lock().expect("command batch");
            self.submit(&mut batch)?;
            *batch = Batch::default();
        }
        let dst = self.d.create_buffer(&BufferDescriptor {
            label: None,
            size,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.d.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&b, 0, &dst, 0, size);
        self.q.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        dst.map_async(MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        self.wait()?;
        rx.recv()
            .map_err(|e| Error::Device(e.to_string()))?
            .map_err(|e| Error::Device(e.to_string()))?;
        let data = bytemuck::cast_slice(
            &dst.get_mapped_range(..)
                .map_err(|e| Error::Device(e.to_string()))?,
        )
        .to_vec();
        Ok(data)
    }
    fn conv(
        &self,
        l: &Layer<Arc<Buffer>>,
        x: &Map<Arc<Buffer>>,
        y: &mut Map<Arc<Buffer>>,
        add: Option<&Arc<Buffer>>,
        skip: Option<&Arc<Buffer>>,
    ) -> Result<()> {
        self.strip(
            l,
            x,
            y,
            0..y.h,
            [0, 0],
            (add.map(AsRef::as_ref), skip.map(AsRef::as_ref)),
        )
    }
    fn triple(
        &self,
        layers: &[Layer<Arc<Buffer>>],
        x: Map<Arc<Buffer>>,
    ) -> Result<Map<Arc<Buffer>>> {
        // The outer three layers go full -> half -> quarter resolution
        // or the reverse. Stream 64 full-resolution rows at a time to
        // avoid materialising the 256 and 128 MiB intermediate maps.
        let (a, b, c) = (&layers[0], &layers[1], &layers[2]);
        let up = a.stride < 0;
        let (w, h) = if up { (4 * x.w, 4 * x.h) } else { (x.w, x.h) };
        let (ow, oh, rows) = if up { (w, h, 64) } else { (w / 4, h / 4, 16) };
        let out = self.output(ow, oh, c.cout)?;
        let strip = |scale: usize, n: usize, channels: usize| -> Result<_> {
            Ok(Map {
                w: w / scale,
                h: h / scale,
                c: channels,
                data: self.empty(w / scale * n * channels)?,
            })
        };
        let first = if up {
            strip(2, 38, a.cout)?
        } else {
            strip(1, 67, a.cout)?
        };
        let second = if up {
            strip(1, 72, b.cout)?
        } else {
            strip(2, 33, b.cout)?
        };
        for top in (0..oh).step_by(rows) {
            let bottom = (top + rows).min(oh);
            // Expand backwards by the filter radii. Round transpose
            // ranges out to even rows so every parity is dispatched.
            let (r1, r2) = if up {
                (
                    (top / 2).saturating_sub(2)..(bottom / 2 + 4).min(first.h),
                    top.saturating_sub(4)..(bottom + 4).min(second.h),
                )
            } else {
                (
                    (top * 4).saturating_sub(3)..bottom * 4,
                    (top * 2).saturating_sub(1)..bottom * 2,
                )
            };
            let i = r1.start * first.w * first.c;
            let j = r2.start * second.w * second.c;
            self.strip(a, &x, &first, r1, [0, i], (None, None))?;
            self.strip(b, &first, &second, r2, [i, j], (None, None))?;
            self.strip(c, &second, &out, top..bottom, [j, 0], (None, None))?;
        }
        Ok(out)
    }
    fn fft(
        &self,
        x: &Map<Arc<Buffer>>,
        w: usize,
        inverse: Option<&Arc<Buffer>>,
    ) -> Result<Map<Arc<Buffer>>> {
        let inv = inverse.is_some();
        let fw = w / 2 + 1;
        let h = x.h;
        let mut src = x.data.clone();
        for vertical in [inv, !inv] {
            let n = if vertical { h } else { w };
            let bits = n.trailing_zeros();
            let roots: Vec<_> = (0..n)
                .map(|i| {
                    let a =
                        std::f64::consts::TAU * i as f64 / n as f64 * if inv { 1. } else { -1. };
                    [a.cos() as f32, a.sin() as f32]
                })
                .collect();
            let table = self.constant(bytemuck::cast_slice(&roots));
            let dst = self.empty(h * if inv && !vertical { w * 192 } else { fw * 384 })?;

            self.dispatch(
                &self.fft,
                &[
                    w as u32,
                    h as u32,
                    vertical as u32,
                    inv as u32,
                    (n >> bits) as u32,
                    bits,
                ],
                &[
                    (&src, 0),
                    (&table, 0),
                    (inverse.map(AsRef::as_ref).unwrap_or(&self.dummy), 0),
                    (&dst, 0),
                ],
                192,
                if vertical { fw } else { h } as u32,
            )?;
            src = dst;
        }
        Ok(Map {
            data: src,
            w: if inv { w } else { fw },
            h,
            c: if inv { 192 } else { 384 },
        })
    }
}
