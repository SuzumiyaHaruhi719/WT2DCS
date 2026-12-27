use super::*;

fn check<B: Backend>(e: B) -> Result<()> {
    let root = std::env::var_os("WT2DCS_REF").expect("set WT2DCS_REF");
    for (w, h) in [(16, 16), (17, 19), (36, 53), (128, 128), (127, 126)] {
        let path = Path::new(&root).join(format!("fft{w}x{h}"));
        let bytes = std::fs::read(path).expect("NumPy fixture");
        let (raw, reference) = bytemuck::cast_slice::<_, f32>(&bytes).split_at(w * h);
        let input = raw.iter().flat_map(|&x| [x; 192]).collect::<Vec<_>>();
        let x = Map {
            w,
            h,
            c: 192,
            data: e.upload(&input)?,
        };
        let freq = e.fft(&x, w, None)?;
        let zeros = e.upload(&vec![0.; input.len()])?;
        let back = e.fft(&freq, w, Some(&zeros))?;
        let mut max = 0f32;
        let values = e.read(freq)?;
        for (a, b) in values
            .as_chunks::<384>()
            .0
            .iter()
            .zip(reference.as_chunks::<2>().0)
        {
            for c in a.as_chunks::<2>().0 {
                for i in 0..2 {
                    assert!(c[i].is_finite());
                    max = max.max((c[i] - b[i]).abs());
                }
            }
        }
        let mut inverse = 0f32;
        for (a, b) in e.read(back)?.iter().zip(input) {
            assert!(a.is_finite());
            inverse = inverse.max((a - b).abs());
        }
        println!("{w}x{h} forward {max}, inverse {inverse}");
        assert!(max < 0.0001 && inverse < 0.00001);
    }
    Ok(())
}

#[test]
#[ignore = "requires NumPy rfft2 fixtures under WT2DCS_REF"]
fn numpy() -> Result<()> {
    check(cpu::Cpu)
}

#[test]
#[ignore = "requires NumPy fixtures under WT2DCS_REF and a graphics adapter"]
fn numpy_card() -> Result<()> {
    let backends = wgpu::Backends::VULKAN;
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = std::env::var("ADAPTER").unwrap_or_default();
    let a = pollster::block_on(instance.enumerate_adapters(backends))
        .into_iter()
        .find(|a| a.get_info().name.contains(&adapter))
        .expect("matching adapter");
    let (d, q) = pollster::block_on(a.request_device(&wgpu::DeviceDescriptor {
        required_limits: a.limits(),
        memory_hints: wgpu::MemoryHints::MemoryUsage,
        ..Default::default()
    }))
    .expect("device");
    check(card::Gpu::new(&(&d, &q))?)
}

#[test]
fn transpose_scatter_matches_split_products() -> Result<()> {
    // A 2x2 input touches all four phases and the clipped bottom/right taps.
    let x = Map {
        w: 2,
        h: 2,
        c: 1,
        data: vec![1., 2., 3., 4.],
    };
    let layer = Layer {
        cin: 1,
        cout: 1,
        size: 3,
        stride: -2,
        relu: false,
        data: vec![1., 2., 3., 4., 5., 6., 7., 8., 9., 1., 0.],
    };
    let y = cpu::Cpu.apply(&layer, &x)?;
    assert_eq!(
        y.data,
        [
            5., 14., 10., 12., 14., 36., 24., 30., 15., 34., 20., 24., 24., 55., 32., 36.
        ]
    );
    Ok(())
}
