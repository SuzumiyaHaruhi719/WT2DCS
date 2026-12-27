//! Run recorded crops or one full tile with the same model on CPU or wgpu.
use fill::Lama;
use std::{env, fs, path::Path, time::Instant};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = env::var("WT2DCS_REF")?;
    let root = Path::new(&dir);
    let backend = env::args().nth(1).unwrap_or_else(|| "cpu".into());
    let device = if backend == "cpu" {
        None
    } else {
        let backends = if env::var_os("DX12").is_some() {
            wgpu::Backends::DX12
        } else {
            wgpu::Backends::VULKAN
        };
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let a = pollster::block_on(instance.enumerate_adapters(backends))
            .into_iter()
            .find(|a| a.get_info().name.contains(&backend))
            .ok_or("no matching adapter")?;
        println!("{} {:?}", a.get_info().name, backends);
        Some(pollster::block_on(a.request_device(
            &wgpu::DeviceDescriptor {
                required_limits: wgpu::Limits {
                    max_storage_buffer_binding_size: 32 << 20,
                    max_buffer_size: 128 << 20,
                    ..a.limits()
                },
                memory_hints: wgpu::MemoryHints::MemoryUsage,
                ..Default::default()
            },
        ))?)
    };
    let card = device.as_ref().map(|(d, q)| (d, q));
    let net = Lama::load(
        &root.join("big-lama.pt"),
        card.as_ref().map(|c| c as &dyn fill::Card),
    )?;
    let start = Instant::now();
    net.warm()?;
    println!("Warm {:?}", start.elapsed());
    if env::args().nth(2).as_deref() == Some("tile") {
        let mut image = soup::Rgb {
            width: 1024,
            height: 1024,
            px: (0..1024 * 1024)
                .map(|i| [i as u8, (i / 512) as u8, 100])
                .collect(),
        };
        let mut mask = vec![0; 1024 * 1024];
        for j in 96..928 {
            mask[j * 1024 + j] = 1;
        }
        let start = Instant::now();
        net.inpaint(&mut image, &mask, 96)?;
        println!("1024 {:?} {:?}", start.elapsed(), image.px[512 * 1025]);
        return Ok(());
    }
    for entry in fs::read_dir(root)? {
        let path = entry?.path();
        if path.extension().is_none_or(|x| x != "ref") {
            continue;
        }
        let mut file = fs::File::open(path.with_extension("raw"))?;
        use std::io::Read;
        let mut bytes = [0u8; 12];
        file.read_exact(&mut bytes)?;
        let mut ints = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| u32::from_le_bytes(*v));
        let width = ints.next().ok_or("width")?;
        let height = ints.next().ok_or("height")?;
        let pad = ints.next().ok_or("pad")?;
        let area = width as usize * height as usize;
        if area == 0
            || Some(file.metadata()?.len())
                != (area as u64).checked_mul(4).and_then(|n| n.checked_add(12))
        {
            return Err("invalid crop dimensions".into());
        }
        let mut image = soup::Rgb {
            width,
            height,
            px: vec![[0; 3]; area],
        };
        file.read_exact(image.px.as_flattened_mut())?;
        let mut mask = vec![0; area];
        file.read_exact(&mut mask)?;
        let start = Instant::now();
        net.inpaint(&mut image, &mask, pad as usize)?;
        let elapsed = start.elapsed();
        let mut input = fs::File::open(path.with_extension("raw"))?;
        input.read_exact(&mut bytes)?;
        let mut buf = vec![[0u8; 3]; width as usize];
        for (line, masked) in image
            .px
            .chunks_exact(width as usize)
            .zip(mask.chunks_exact(width as usize))
        {
            input.read_exact(buf.as_flattened_mut())?;
            for ((actual, origin), &m) in line.iter().zip(&buf).zip(masked) {
                if m == 0 {
                    assert_eq!(actual, origin);
                }
            }
        }
        fs::write(path.with_extension(&backend), image.px.as_flattened())?;
        println!("{:?} {:?}", path.file_name(), elapsed);
    }
    Ok(())
}
