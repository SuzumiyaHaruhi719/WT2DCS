use super::*;

fn unpack(w: [u16; 2]) -> [f32; 2] {
    w.map(|x| x as f32 / 65535.)
}

// On a rounded spine a normal ray drags the pattern sideways as the
// tessellation changes. Ease into a vertical ray where both skins agree.
fn target(p: Vec3, n: Vec3, q: Vec3, m: Vec3) -> Option<Vec3> {
    if p.z <= p.y.abs() || n.y * p.y <= 0. || n.x.abs() >= 0.25 || q.distance_squared(p) > 0.0049 {
        return None;
    }
    let ramp = |x: f32, lo: f32, hi: f32| {
        let t = ((x - lo) / (hi - lo)).clamp(0., 1.);
        t * t * (3. - 2. * t)
    };
    let a = ramp((p - q).truncate().length(), 0.003, 0.012)
        * ramp(n.z.min(m.z), 0.22, 0.35)
        * ramp(n.dot(m), 0.93, 0.96);
    (a > 0.).then(|| q.lerp(p, a))
}

fn continuous(w: &Mesh, normals: &[Vec3], i: usize, j: usize, delta: Vec3) -> bool {
    w.part[i] == w.part[j]
        && w.mat[i] == w.mat[j]
        && normals[i].dot(normals[j]) > 0.94
        // A chord on a curved panel is perpendicular to the average normal.
        && ((normals[i] + normals[j])*0.5).dot(delta).abs() < 0.006
}

impl Projector<'_> {
    pub fn refine(&self, map: &mut Map) -> Result<()> {
        refine(
            map,
            self.d,
            self.surf,
            &self.wt.mesh,
            &self.wt.n,
            &self.scene,
        )
    }
}

fn refine(
    map: &mut Map,
    d: &Mesh,
    surf: &Surfaces,
    w: &Mesh,
    normals: &[Vec3],
    scene: &Cast,
) -> Result<()> {
    let source = |r: &Row| mix(w.p[r.wt as usize], unpack(r.w));
    let point = |r: &Row| pos(d.p[r.tri as usize], unpack(r.b));
    let mut targets = vec![];
    let mut reject = vec![];
    let width = map.size[0];
    for (i, r) in map.rows.iter().enumerate() {
        if r.wt == u32::MAX || r.sure {
            continue;
        }
        let n = surf.n[r.tri as usize];
        let p = point(r);
        let q = source(r);
        if q.distance_squared(p) > 0.2 * 0.2 {
            // Only drop an outlier if three adjacent texels on this surface
            // have a local hit. Leave redirected controls and real edges alone.
            let near = [
                r.px.checked_sub(width),
                r.px.checked_add(width),
                r.px.checked_sub(1).filter(|x| x / width == r.px / width),
                r.px.checked_add(1).filter(|x| x / width == r.px / width),
            ];
            let votes = near
                .into_iter()
                .flatten()
                .filter_map(|x| map.rows.binary_search_by_key(&x, |s| s.px).ok())
                .map(|j| &map.rows[j])
                .filter(|s| {
                    s.wt != u32::MAX
                        && surf.n[s.tri as usize].dot(n) > 0.95
                        && point(s).distance_squared(p) < 0.03 * 0.03
                        && source(s).distance_squared(p) < 0.06 * 0.06
                        && source(s).distance_squared(q) > 0.2 * 0.2
                })
                .count();
            if votes >= 3 {
                reject.push(i)
            }
        } else if n.z > 0.22
            && let Some(v) = target(p, n, q, normals[r.wt as usize])
        {
            targets.push((i as u32, v));
        }
    }
    for i in reject {
        map.rows[i].wt = u32::MAX;
        map.rows[i].w = [0; 2];
    }
    for batch in targets.chunks(CHUNK) {
        let rays: Vec<_> = batch
            .iter()
            .map(|&(_, v)| ray(v + Vec3::Z * 0.12, -Vec3::Z, 0.24))
            .collect();
        for (&(i, _), h) in batch.iter().zip(scene.cast(&rays, Query::First, false)?) {
            if !h.found() {
                continue;
            }
            let r = &mut map.rows[i as usize];
            let j = h.face as usize;
            let delta = mix(w.p[j], uv(h)) - source(r);
            if continuous(w, normals, r.wt as usize, j, delta) {
                r.wt = h.face;
                r.w = fixed(uv(h));
            }
        }
    }
    Ok(())
}

#[test]
fn only_smooth_matching_slopes_move() {
    let p = Vec3::new(2., 0.3, 1.);
    let n = Vec3::new(0., 0.8, 0.6);
    let q = p + n * 0.03;
    assert_eq!(target(p, n, q, n), Some(p));
    assert_eq!(target(p, n, q, Vec3::Z), None);
    assert_eq!(target(p, n, p + n * 0.002, n), None);
    let w = Mesh {
        part: vec![0, 0, 1],
        mat: vec![0; 3],
        ..Default::default()
    };
    assert!(continuous(&w, &[n; 3], 0, 1, Vec3::X * 0.02));
    let curved = [Vec3::new(0., 0.15, 0.989), Vec3::new(0., -0.15, 0.989)];
    assert!(continuous(&w, &curved, 0, 1, Vec3::Y * 0.05));
    assert!(!continuous(&w, &[n, Vec3::Z], 0, 1, Vec3::ZERO));
    assert!(!continuous(&w, &[n; 3], 0, 2, Vec3::ZERO));
    assert!(!continuous(&w, &[n; 3], 0, 1, n * 0.01));
}

#[test]
fn isolated_remote_hit_needs_three_local_neighbours() {
    let face = [Vec3::ZERO; 3];
    let w = Mesh {
        p: vec![face, [Vec3::X; 3]],
        ..Default::default()
    };
    let d = Mesh {
        p: vec![face],
        ..Default::default()
    };
    let surf = Surfaces {
        area: vec![1.],
        n: vec![Vec3::Z],
        sal: vec![1.],
        group: vec![0],
        fin: vec![false],
    };
    let scene = Cast::new(None, &w.p, &[]).unwrap();
    let mut map = Map {
        size: [3, 3],
        rows: (0..9)
            .map(|px| Row {
                px,
                tri: 0,
                b: [0; 2],
                wt: u32::from(px == 4 || px == 0),
                w: [0; 2],
                sure: false,
                open: half::f16::NEG_ONE,
            })
            .collect(),
    };
    refine(&mut map, &d, &surf, &w, &[Vec3::Z; 2], &scene).unwrap();
    assert_eq!(map.rows[4].wt, u32::MAX);
    assert_eq!(map.rows[0].wt, 1);
}

#[test]
fn a_sloped_panel_keeps_its_plan_view_position() {
    let n = Vec3::new(0., 0.8, 0.6);
    let w = Mesh {
        p: vec![[
            Vec3::new(0., 0.2, 1.),
            Vec3::new(1., 0.2, 1.),
            Vec3::new(0., 0.8, 0.2),
        ]],
        part: vec![0],
        mat: vec![0],
        ..Default::default()
    };
    let q = mix(w.p[0], [0.25, 0.25]);
    let p = q - n * 0.03;
    let d = Mesh {
        p: vec![[p; 3]],
        ..Default::default()
    };
    let surf = Surfaces {
        area: vec![1.],
        n: vec![n],
        sal: vec![3.],
        group: vec![0],
        fin: vec![false],
    };
    let scene = Cast::new(None, &w.p, &[]).unwrap();
    let r = Row {
        px: 0,
        tri: 0,
        b: [65535, 0],
        wt: 0,
        w: fixed([0.25, 0.25]),
        sure: false,
        open: half::f16::NEG_ONE,
    };
    let mut map = Map {
        size: [2, 1],
        rows: vec![
            r,
            Row {
                px: 1,
                sure: true,
                ..r
            },
        ],
    };
    refine(&mut map, &d, &surf, &w, &[n], &scene).unwrap();
    let out = mix(w.p[0], unpack(map.rows[0].w));
    assert!(out.truncate().distance(p.truncate()) < 0.0001);
    assert_eq!(map.rows[1].w, r.w);
}
