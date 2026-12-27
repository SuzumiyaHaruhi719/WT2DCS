use crate::{Error, Result};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, mpsc},
};
use wgpu::{util::DeviceExt, *};

pub struct Card {
    pub device: Device,
    pub queue: Queue,
    pub info: AdapterInfo,
    pub limits: Limits,
    error: Arc<Mutex<Option<String>>>,
    cache: Mutex<HashMap<(&'static str, &'static str), ComputePipeline>>,
}

#[cfg(windows)]
fn memory(info: &AdapterInfo) -> Option<(u64, u64)> {
    use windows::{Win32::Graphics::Dxgi::*, core::Interface};
    // DXGI reports this process's local segment budget and usage (also for Vulkan).
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        for i in 0.. {
            let adapter = factory.EnumAdapters1(i).ok()?;
            let desc = adapter.GetDesc1().ok()?;
            if (desc.VendorId, desc.DeviceId) != (info.vendor, info.device) {
                continue;
            }
            let mut m = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            adapter
                .cast::<IDXGIAdapter3>()
                .ok()?
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut m)
                .ok()?;
            return Some((m.Budget, m.CurrentUsage));
        }
    }
    None
}
#[cfg(not(windows))]
fn memory(_: &AdapterInfo) -> Option<(u64, u64)> {
    None
}

impl Card {
    pub fn adapters(software: bool) -> Vec<Adapter> {
        let backends = Backends::VULKAN | Backends::DX12;
        let instance = Instance::new(InstanceDescriptor {
            backends,
            ..InstanceDescriptor::new_without_display_handle()
        });
        let mut adapters = pollster::block_on(instance.enumerate_adapters(backends));
        adapters.retain(|a| {
            software
                || matches!(
                    a.get_info().device_type,
                    DeviceType::DiscreteGpu | DeviceType::IntegratedGpu | DeviceType::VirtualGpu
                )
        });
        adapters.sort_by_cached_key(|a| {
            let i = a.get_info();
            let rank = match i.device_type {
                DeviceType::DiscreteGpu => 3,
                DeviceType::IntegratedGpu => 2,
                DeviceType::VirtualGpu => 1,
                _ => 0,
            };
            std::cmp::Reverse((
                rank,
                memory(&i).map(|m| m.0),
                a.limits().max_buffer_size,
                i.backend == Backend::Vulkan,
            ))
        });
        adapters
    }

    pub fn best() -> Result<Self> {
        let mut error = Error::NoCard;
        for adapter in Self::adapters(false) {
            match Self::open(&adapter, None) {
                Ok(card) => return Ok(card),
                Err(e) => error = e,
            }
        }
        Err(error)
    }

    pub fn open(adapter: &Adapter, binding_cap: Option<u64>) -> Result<Self> {
        let mut limits = adapter.limits();
        if let Some(cap) = binding_cap {
            limits.max_storage_buffer_binding_size = limits.max_storage_buffer_binding_size.min(cap)
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            required_limits: limits.clone(),
            required_features: adapter.features() & Features::SHADER_F64,
            memory_hints: MemoryHints::Manual {
                suballocated_device_memory_block_size: 8 << 20..8 << 20,
            },
            ..Default::default()
        }))
        .map_err(|e| Error::Device(e.to_string()))?;
        let error = Arc::new(Mutex::new(None));
        let lost = error.clone();
        device.set_device_lost_callback(move |reason, msg| {
            *lost.lock().unwrap() = Some(format!("{reason:?} {msg}"))
        });
        let uncaught = error.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            *uncaught.lock().unwrap() = Some(e.to_string())
        }));
        Ok(Self {
            device,
            queue,
            info: adapter.get_info(),
            limits,
            error,
            cache: Mutex::default(),
        })
    }
    /// (Budget, usage) in bytes, if exposed by the OS.
    pub fn memory(&self) -> Option<(u64, u64)> {
        memory(&self.info)
    }
    pub fn free_memory(&self) -> Option<u64> {
        self.memory().map(|(b, u)| b.saturating_sub(u))
    }

    /// Stop further submissions if this process has reached its configured graphics budget.
    pub fn check_budget(&self, usage: u64, limit: u64) {
        if usage >= limit {
            self.error
                .lock()
                .unwrap()
                .get_or_insert_with(|| "Graphics memory budget exhausted".into());
        }
    }
    pub fn check(&self) -> Result<()> {
        match self.error.lock().unwrap().as_ref() {
            Some(e) => Err(Error::Device(e.clone())),
            None => Ok(()),
        }
    }
    pub fn wait(&self) -> Result<()> {
        self.device
            .poll(PollType::wait_indefinitely())
            .map_err(|e| Error::Device(e.to_string()))?;
        self.check()
    }
    pub fn storage<T: bytemuck::Pod>(&self, data: &[T]) -> Result<Buffer> {
        let bytes = bytemuck::cast_slice(data);
        if bytes.is_empty() || bytes.len() as u64 > self.limits.max_storage_buffer_binding_size {
            return Err(Error::Limit);
        }
        let b = self.device.create_buffer_init(&util::BufferInitDescriptor {
            label: None,
            contents: bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        });
        self.check()?;
        Ok(b)
    }
    /// A cached WGSL compute pass. Buffers bind consecutively at group zero.
    /// Returns the submission start time, excluding pipeline compilation.
    pub fn dispatch(
        &self,
        source: &'static str,
        entry: &'static str,
        buffers: &[&Buffer],
        groups: [u32; 3],
    ) -> Result<std::time::Instant> {
        self.check()?;
        let mut cache = self.cache.lock().unwrap();
        let pipe = match cache.entry((source, entry)) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(slot) => {
                let module = self.device.create_shader_module(ShaderModuleDescriptor {
                    label: Some(entry),
                    source: ShaderSource::Wgsl(source.into()),
                });
                if let Some(msg) = pollster::block_on(module.get_compilation_info())
                    .messages
                    .into_iter()
                    .find(|m| m.message_type == CompilationMessageType::Error)
                {
                    return Err(Error::Device(msg.message));
                }
                slot.insert(
                    self.device
                        .create_compute_pipeline(&ComputePipelineDescriptor {
                            label: Some(entry),
                            layout: None,
                            module: &module,
                            entry_point: Some(entry),
                            compilation_options: Default::default(),
                            cache: None,
                        }),
                )
            }
        };
        self.check()?;
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bind = self.device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
        }
        let start = std::time::Instant::now();
        self.queue.submit([encoder.finish()]);
        self.check()?;
        Ok(start)
    }
    pub fn read<T: bytemuck::Pod>(&self, b: &Buffer) -> Result<Vec<T>> {
        let size = b.size();
        let dst = self.device.create_buffer(&BufferDescriptor {
            label: None,
            size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(b, 0, &dst, 0, size);
        self.queue.submit([encoder.finish()]);
        let (tx, rx) = mpsc::channel();
        dst.map_async(MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        self.wait()?;
        rx.recv()
            .map_err(|e| Error::Device(e.to_string()))?
            .map_err(|e| Error::Device(e.to_string()))?;
        let bytes = dst
            .get_mapped_range(..)
            .map_err(|e| Error::Device(e.to_string()))?;
        bytemuck::try_cast_slice(&bytes)
            .map(|v: &[T]| v.to_vec())
            .map_err(|_| Error::Input("check buffer length and element type"))
    }
}
