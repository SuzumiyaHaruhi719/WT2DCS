use super::*;

fn sheets() -> Bvh {
    let a = Vec3::ZERO;
    let b = Vec3::X;
    let c = Vec3::Y;
    let d = b + c;
    Bvh::new(
        &[
            [a, b, c],
            [c, b, a],
            [d, c, b],
            [d, b, c],
            [Vec3::new(0.375, 0.3125, 0.); 3],
        ],
        None,
        Some(&[1, 2, 4, 8, 16]),
    )
    .unwrap()
}

fn ray(x: f32, y: f32) -> Ray {
    Ray {
        origin: Vec3::new(x, y, 1.),
        direction: -Vec3::Z,
        near: 1.,
        far: 1.,
    }
}

fn cases(mut cast: impl FnMut(&[Ray], Query, Filter) -> Vec<Hit>) {
    let q = Query::First;
    let f = Filter::default();
    let r = ray(0.25, 0.25);
    let all = cast(
        &[r, ray(0.5, 0.5), ray(0., 0.), ray(1., 1.), ray(2., 2.)],
        Query::K(8),
        f,
    );
    for (i, faces) in [&[0, 1][..], &[0, 1, 2, 3], &[0, 1], &[2, 3], &[]]
        .iter()
        .enumerate()
    {
        let found: Vec<_> = all[i * 8..(i + 1) * 8]
            .iter()
            .filter(|h| h.found())
            .map(|h| h.face)
            .collect();
        assert_eq!(found, *faces)
    }
    assert_eq!(all[0].w, [0.5, 0.25]);
    assert_eq!(all[1].w, [0.25, 0.25]);
    let oblique = Ray {
        origin: Vec3::new(0.123, 0.217, 0.06),
        direction: Vec3::new(0.712, 0.031, -0.33),
        near: 0.,
        far: 1.,
    };
    let pair = cast(&[oblique], Query::K(2), f);
    assert_eq!([pair[0].face, pair[1].face], [0, 1]);
    assert_eq!(pair[0].t, pair[1].t);
    let on_sheet = Ray {
        origin: Vec3::new(0.113, 0.174, 0.),
        direction: Vec3::new(0.913, -0.201, 0.00017),
        near: 0.,
        far: 0.,
    };
    let zero = cast(&[on_sheet], Query::First, f);
    assert_eq!((zero[0].face, zero[0].t), (0, 0.));
    let front = Filter {
        cull: Cull::Front,
        exclude: 0,
        exact: false,
    };
    let back = Filter {
        cull: Cull::Back,
        exclude: 0,
        exact: false,
    };
    assert_eq!(cast(&[r], q, front)[0].face, 1);
    assert_eq!(cast(&[r], q, back)[0].face, 0);
    assert!(!cast(&[r], Query::Any, Filter { exclude: 1, ..back })[0].found());
    assert!(cast(&[r], Query::Any, Filter { exclude: 1, ..f })[0].found());
    assert_eq!(cast(&[r], Query::Nearest, front)[0].face, 1);
    assert!(!cast(&[Ray { far: 0.99, ..r }], Query::Nearest, f)[0].found());
    assert!(
        !cast(
            &[Ray {
                near: 1.01,
                far: 2.,
                ..r
            }],
            q,
            f
        )[0]
        .found()
    );
    assert_eq!(
        cast(
            &[Ray {
                far: 2.,
                ..ray(-1., 0.)
            }],
            Query::Nearest,
            f
        )[0]
        .w,
        [1., 0.]
    );
}

#[test]
fn cpu_sheets() {
    let b = sheets();
    cases(|r, q, f| cpu::exact(&b, r, q, f).unwrap());
    cases(|r, q, f| cpu::cast(&b, r, q, f).unwrap());
    assert!(cpu::cast(&b, &[], Query::K(9), Filter::default()).is_err());
    assert!(Bvh::new(&[], None, None).is_err());
}

#[test]
fn long_faces_and_quantized_boxes() {
    let p: Vec<_> = (0..4096)
        .map(|i| {
            let a = Vec3::new(0., (i % 16) as f32 * 0.01, (i / 16) as f32);
            [a, a + Vec3::new(10., 1., 0.), a + Vec3::Y * 0.005]
        })
        .collect();
    let b = Bvh::new(&p, None, None).unwrap();
    assert!(b.triangles.len() > p.len());
    assert!(b.bytes() < p.len() * 120);
    let rays: Vec<_> = (0..64)
        .map(|i| Ray {
            origin: Vec3::new(5., 0.501 + 0.01 * (i % 16) as f32, 300.),
            near: 0.,
            far: 400.,
            direction: -Vec3::Z,
        })
        .collect();
    for q in [Query::First, Query::K(8), Query::Nearest] {
        let f = Filter::default();
        let exact = cpu::exact(&b, &rays, q, f).unwrap();
        assert!(exact[0].found());
        assert_eq!(exact, cpu::cast(&b, &rays, q, f).unwrap());
        if matches!(q, Query::K(_)) {
            assert!(exact[..8].windows(2).all(|x| x[0].face != x[1].face))
        }
    }
}

#[test]
#[ignore = "requires a Vulkan or DX12 adapter"]
fn adapter_conformance() {
    let adapters = Card::adapters(true);
    assert!(!adapters.is_empty());
    for adapter in adapters {
        let card = Card::open(&adapter, Some(128 << 20)).unwrap();
        let b = sheets();
        let scene = Scene::new(&card, &b).unwrap();
        for exact in [false, true] {
            cases(|r, q, f| scene.cast(r, q, Filter { exact, ..f }).unwrap());
        }
        let image = scene
            .camera(
                Camera {
                    ray: ray(0., 0.),
                    right: Vec3::X,
                    up: Vec3::Y,
                    step: 0.5,
                    width: 5,
                    height: 4,
                },
                Filter::default(),
            )
            .unwrap();
        for (i, h) in image.iter().enumerate() {
            assert_eq!(h.found(), i % 5 <= 2 && i / 5 <= 2);
        }
    }
}

#[test]
fn parallel_and_grazing_rays_keep_flat_hits() {
    let faces: Vec<_> = (0..64)
        .map(|i| {
            let p = Vec3::new((i % 8) as f32, (i / 8) as f32, (i % 3) as f32);
            [p, p + Vec3::X, p + Vec3::Y]
        })
        .collect();
    let b = Bvh::new(&faces, None, None).unwrap();
    let mut rays = Vec::new();
    for &[p, a, b] in &faces {
        for target in [p, a, b, (a + b) * 0.5, (a + b + p) / 3.] {
            for d in [
                -Vec3::Z,
                Vec3::new(-0., f32::from_bits(1), -1.),
                Vec3::new(1., 0.125, -0.01),
                Vec3::new(-0.2, 0.3, 1.),
            ] {
                rays.push(Ray {
                    origin: target - d,
                    direction: d,
                    near: 0.,
                    far: 1.,
                });
            }
        }
    }
    let compact = cpu::TwoSided::new(&faces, None).unwrap();
    for q in [Query::First, Query::K(4), Query::Any, Query::Nearest] {
        assert_eq!(
            compact.cast(&rays, q, 0).unwrap(),
            cpu::exact(&b, &rays, q, Filter::default()).unwrap()
        );
        let f = Filter::default();
        assert_eq!(
            cpu::cast(&b, &rays, q, f).unwrap(),
            cpu::exact(&b, &rays, q, f).unwrap()
        );
    }
}
