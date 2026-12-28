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

// Below this share of free directions the painter treats a hit as covered.
const SEEN: f32 = 0.45;

fn continuous(w: &Mesh, normals: &[Vec3], i: usize, j: usize, delta: Vec3) -> bool {
    w.part[i] == w.part[j]
        && w.mat[i] == w.mat[j]
        && normals[i].dot(normals[j]) > 0.94
        // A chord on a curved panel is perpendicular to the average normal.
        && ((normals[i] + normals[j])*0.5).dot(delta).abs() < 0.006
}

impl Projector<'_> {
    pub fn refine(&self, map: &mut Map, tex: &Texture<'_>) -> Result<()> {
        refine(
            map,
            self.d,
            self.surf,
            (&self.wt.mesh, &self.wt.n),
            (&self.scene, self.wt.skin_only()),
            |px| tex.local(px),
            |r| {
                let own = r.open.to_f32();
                let mean = self.wt.open[r.wt as usize][0];
                r.sure || (if own < 0. { mean } else { own }) >= SEEN
            },
        )
    }
}

/// Which of the closed texels belong to a gap that closes for nine tenths.
/// `open` lists the rows of all gaps and `closed` a part of them, both in order.
fn whole_gaps(map: &Map, open: &[u32], closed: &[(u32, Hit, f32)]) -> Vec<bool> {
    if closed.is_empty() {
        return vec![];
    }
    fn root(link: &mut [u32], mut i: usize) -> usize {
        while link[i] as usize != i {
            link[i] = link[link[i] as usize];
            i = link[i] as usize;
        }
        i
    }
    let width = map.size[0];
    let px = |k: usize| map.rows[open[k] as usize].px;
    let mut link: Vec<_> = (0..open.len() as u32).collect();
    let mut above = 0;
    for k in 0..open.len() {
        let x = px(k);
        let left = (k > 0 && !x.is_multiple_of(width) && px(k - 1) + 1 == x).then(|| k - 1);
        while px(above) + width < x {
            above += 1;
        }
        for j in left
            .into_iter()
            .chain((px(above) + width == x).then_some(above))
        {
            let (a, b) = (root(&mut link, k), root(&mut link, j));
            link[a.max(b)] = a.min(b) as u32;
        }
    }
    let mut count = vec![[0u32; 2]; open.len()];
    let mut next = 0;
    let place: Vec<_> = closed
        .iter()
        .map(|&(i, ..)| {
            while open[next] != i {
                next += 1;
            }
            let k = root(&mut link, next);
            count[k][1] += 1;
            k
        })
        .collect();
    for k in 0..open.len() {
        count[root(&mut link, k)][0] += 1;
    }
    place
        .into_iter()
        .map(|k| 10 * count[k][1] >= 9 * count[k][0])
        .collect()
}

fn refine(
    map: &mut Map,
    d: &Mesh,
    surf: &Surfaces,
    (w, normals): (&Mesh, &[Vec3]),
    (scene, skin): (&Cast, bool),
    local: impl Fn(u32) -> bool,
    seen: impl Fn(&Row) -> bool,
) -> Result<()> {
    let source = |r: &Row| mix(w.p[r.wt as usize], unpack(r.w));
    let point = |r: &Row| pos(d.p[r.tri as usize], unpack(r.b));
    let mut targets = vec![];
    let mut reject = vec![];
    let mut gaps = vec![];
    let mut open_rows = vec![];
    let width = map.size[0];
    for (i, r) in map.rows.iter().enumerate() {
        if r.sure {
            continue;
        }
        let n = surf.n[r.tri as usize];
        let p = point(r);
        let q = if r.wt == u32::MAX { p } else { source(r) };
        // A normal ray may skim an edge or stop on a back face. Only
        // search next to a real, aligned hit on this side of the panel.
        let dot = if r.wt == u32::MAX {
            -1.
        } else {
            n.dot(normals[r.wt as usize])
        };
        let distance = q.distance_squared(p);
        if dot < 0. || distance <= 0.2 * 0.2 && (dot < 0.45 || distance > 0.09 * 0.09) {
            open_rows.push(i as u32);
            let anchor = |s: &&Row| {
                s.wt != u32::MAX
                    && !s.sure
                    && n.dot(surf.n[s.tri as usize]) > 0.95
                    && n.dot(normals[s.wt as usize]) > 0.8
                    && point(s).distance_squared(p) < 0.03 * 0.03
                    && source(s).distance_squared(p) < 0.06 * 0.06
                    && seen(s)
            };
            let sides = [i.checked_sub(1), Some(i + 1)].map(|j| {
                j.and_then(|k| map.rows.get(k))
                    .filter(|s| s.px.abs_diff(r.px) == 1 && s.px / width == r.px / width)
            });
            let ends = [r.px.checked_sub(width), r.px.checked_add(width)];
            let at = |x: Option<u32>| {
                map.rows
                    .binary_search_by_key(&x?, |s| s.px)
                    .ok()
                    .map(|j| &map.rows[j])
            };
            let witness = sides
                .into_iter()
                .flatten()
                .find(anchor)
                .or_else(|| ends.into_iter().filter_map(at).find(anchor));
            if let Some(s) = witness {
                // On shared or stretched UVs require support on all four sides.
                let agrees = |other: &Row| {
                    let i = r.tri as usize;
                    let j = other.tri as usize;
                    anchor(&other)
                        && (i == j
                            || (n.dot(surf.n[j]) > 0.995
                                && d.part.len() == d.len()
                                && d.mat.len() == d.len()
                                && continuous(d, &surf.n, i, j, point(other) - p)))
                        && continuous(
                            w,
                            normals,
                            s.wt as usize,
                            other.wt as usize,
                            source(other) - source(s),
                        )
                };
                // An empty ray needs either a close donor or a pair straddling
                // the gap. Never use one hit to seed an entire empty island.
                let paired = || {
                    sides.into_iter().all(|v| v.is_some_and(agrees))
                        || ends.into_iter().map(at).all(|v| v.is_some_and(agrees))
                };
                let safe = if local(r.px) {
                    r.wt != u32::MAX || source(s).distance_squared(p) <= 0.012 * 0.012 || paired()
                } else {
                    dot >= 0.45
                        && sides
                            .into_iter()
                            .chain(ends.into_iter().map(at))
                            .all(|v| v.is_some_and(agrees))
                };
                if safe {
                    gaps.push((i as u32, s.wt, s.w));
                }
            }
        }
        if r.wt == u32::MAX {
            continue;
        }
        if distance > 0.2 * 0.2 {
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
    let mut closed = vec![];
    for batch in gaps.chunks(CHUNK) {
        let rays: Vec<_> = batch
            .iter()
            .map(|&(i, _, _)| {
                let r = &map.rows[i as usize];
                ray(point(r), surf.n[r.tri as usize], 0.035)
            })
            .collect();
        let mut found = vec![];
        let mut spots = vec![];
        for (&(i, old, weights), h) in batch.iter().zip(scene.cast(&rays, Query::Nearest, true)?) {
            if !h.found() {
                continue;
            }
            let r = &map.rows[i as usize];
            let j = h.face as usize;
            let q = mix(w.p[j], uv(h));
            let delta = q - mix(w.p[old as usize], unpack(weights));
            if surf.n[r.tri as usize].dot(normals[j]) > 0.8
                && continuous(w, normals, old as usize, j, delta)
            {
                found.push((i, h));
                spots.push((q.as_dvec3(), normals[j].as_dvec3()));
            }
        }
        // One face can lie partly under a neighbouring panel. Its mean exposure
        // would mark an open point as hidden and drop the paint around it too.
        // Donors are seen as well, or a single point could start a blank part.
        let open = shape::open_at(scene, &spots, 0.25, skin)?;
        for ((i, h), open) in found.into_iter().zip(open) {
            if open >= SEEN {
                closed.push((i, h, open));
            }
        }
    }
    // Only the rim of a wide gap has neighbours. Paint there would steer the
    // fill of everything behind it, so a gap closes as a whole or not at all.
    let keep = whole_gaps(map, &open_rows, &closed);
    for ((i, h, open), keep) in closed.into_iter().zip(keep) {
        if keep {
            let r = &mut map.rows[i as usize];
            r.wt = h.face;
            r.w = fixed(uv(h));
            r.open = half::f16::from_f32(open);
        }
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
    refine(
        &mut map,
        &d,
        &surf,
        (&w, &[Vec3::Z; 2]),
        (&scene, false),
        |_| false,
        |_| true,
    )
    .unwrap();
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
    refine(
        &mut map,
        &d,
        &surf,
        (&w, &[n]),
        (&scene, false),
        |_| false,
        |_| true,
    )
    .unwrap();
    let out = mix(w.p[0], unpack(map.rows[0].w));
    assert!(out.truncate().distance(p.truncate()) < 0.0001);
    assert_eq!(map.rows[1].w, r.w);
}

#[test]
fn gap_needs_an_aligned_neighbour_on_the_same_panel() {
    let face = [Vec3::ZERO, Vec3::X, Vec3::Y];
    let w = Mesh {
        p: vec![face, face.map(|v| v + Vec3::X * 2.)],
        part: vec![0, 1],
        mat: vec![0; 2],
        ..Default::default()
    };
    let d = Mesh {
        p: vec![
            [Vec3::new(0.2, 0.1, 0.01); 3],
            [Vec3::new(0.2, 0.1, 0.08); 3],
        ],
        ..Default::default()
    };
    let surf = Surfaces {
        area: vec![1.; 2],
        n: vec![Vec3::Z; 2],
        sal: vec![1.; 2],
        group: vec![0; 2],
        fin: vec![false; 2],
    };
    let scene = Cast::new(None, &w.p, &[]).unwrap();
    let miss = Row {
        px: 0,
        tri: 0,
        b: [0; 2],
        wt: u32::MAX,
        w: [0; 2],
        sure: false,
        open: half::f16::NEG_ONE,
    };
    let donor = Row {
        px: 1,
        wt: 0,
        w: fixed([0.2, 0.1]),
        ..miss
    };
    let mut map = Map {
        size: [3, 2],
        rows: vec![
            miss,
            donor,
            Row {
                px: 2,
                sure: true,
                ..miss
            },
            Row {
                px: 4,
                tri: 1,
                ..miss
            },
            Row { px: 5, ..miss },
        ],
    };
    refine(
        &mut map,
        &d,
        &surf,
        (&w, &[Vec3::Z; 2]),
        (&scene, false),
        |_| true,
        |_| true,
    )
    .unwrap();
    assert_eq!(map.rows[0].wt, 0);
    assert_eq!(map.rows[0].w, donor.w);
    assert!(map.rows[2..].iter().all(|r| r.wt == u32::MAX));
    // A larger empty span needs a pair. A donor at one end cannot spread.
    let distant = Mesh {
        p: vec![[Vec3::new(0.2, 0.1, 0.02); 3]],
        ..Default::default()
    };
    let rows = vec![miss, donor, Row { px: 2, ..miss }, Row { px: 3, ..donor }];
    let mut gaps = Map { size: [4, 1], rows };
    refine(
        &mut gaps,
        &distant,
        &surf,
        (&w, &[Vec3::Z; 2]),
        (&scene, false),
        |_| true,
        |_| true,
    )
    .unwrap();
    assert_eq!(gaps.rows[0].wt, u32::MAX);
    assert_eq!(gaps.rows[2].wt, 0);
    // Coplanar triangles on different objects must not anchor each other.
    let mut w = w;
    w.p[1] = face.map(|v| v - Vec3::Z * 0.001);
    let scene = Cast::new(None, &w.p, &[]).unwrap();
    let mut map = Map {
        size: [2, 1],
        rows: vec![miss, Row { wt: 1, ..donor }],
    };
    refine(
        &mut map,
        &d,
        &surf,
        (&w, &[Vec3::Z; 2]),
        (&scene, false),
        |_| true,
        |_| true,
    )
    .unwrap();
    assert_eq!(map.rows[0].wt, u32::MAX);
}

#[test]
fn a_shared_offset_front_hit_needs_four_agreeing_neighbours() {
    let face = [Vec3::new(0.2, 0.1, 0.01); 3];
    let d = Mesh {
        p: vec![face, face, face, face, face.map(|v| v + 0.01 * Vec3::Z)],
        mat: vec![0, 0, 1, 0, 0],
        part: vec![0, 0, 0, 1, 0],
        ..Default::default()
    };
    let base = [Vec3::ZERO, Vec3::X, Vec3::Y];
    let w = Mesh {
        p: vec![base, base.map(|p| p - Vec3::Z * 0.1)],
        mat: vec![0; 2],
        part: vec![0; 2],
        ..Default::default()
    };
    let surf = Surfaces {
        area: vec![1.; 5],
        n: vec![Vec3::Z; 5],
        sal: vec![1.; 5],
        group: vec![0; 5],
        fin: vec![false; 5],
    };
    let scene = Cast::new(None, &w.p, &[]).unwrap();
    // A smooth seam is safe. A missing donor, another material or part,
    // and a parallel sheet ten millimetres away must keep the old hit.
    for (count, side, expect) in [
        (5, 0, 0),
        (4, 0, 1),
        (5, 1, 0),
        (5, 2, 1),
        (5, 3, 1),
        (5, 4, 1),
    ] {
        let rows = [1, 3, 4, 5, 7]
            .into_iter()
            .take(count)
            .map(|px| Row {
                px,
                tri: if px == 7 { side } else { 0 },
                b: [0; 2],
                wt: u32::from(px == 4),
                w: fixed([0.2, 0.1]),
                sure: false,
                open: half::f16::NEG_ONE,
            })
            .collect();
        let mut map = Map { size: [3, 3], rows };
        refine(
            &mut map,
            &d,
            &surf,
            (&w, &[Vec3::Z; 2]),
            (&scene, false),
            |_| false,
            |_| true,
        )
        .unwrap();
        assert_eq!(map.rows[2].wt, expect);
        if count == 4 {
            refine(
                &mut map,
                &d,
                &surf,
                (&w, &[Vec3::Z; 2]),
                (&scene, false),
                |_| true,
                |_| true,
            )
            .unwrap();
            assert_eq!(map.rows[2].wt, 0);
        }
    }
}

#[test]
fn a_recovered_point_carries_its_own_exposure() {
    let face = [Vec3::ZERO, Vec3::X, Vec3::Y];
    let d = Mesh {
        p: vec![[Vec3::new(0.2, 0.1, 0.01); 3]],
        ..Default::default()
    };
    let surf = Surfaces {
        area: vec![1.],
        n: vec![Vec3::Z],
        sal: vec![1.],
        group: vec![0],
        fin: vec![false],
    };
    let miss = Row {
        px: 0,
        tri: 0,
        b: [0; 2],
        wt: u32::MAX,
        w: [0; 2],
        sure: false,
        open: half::f16::NEG_ONE,
    };
    let donor = Row {
        px: 1,
        wt: 0,
        w: fixed([0.2, 0.1]),
        ..miss
    };
    let cover = face.map(|v| v * 9. + Vec3::new(-3., -3., 0.06));
    // Away from the point the same face may be covered. Above it, it may not.
    let aside = cover.map(|v| v + 9. * Vec3::X);
    for (lid, wt, open) in [(aside, 0, 1.), (cover, u32::MAX, -1.)] {
        let w = Mesh {
            p: vec![face, lid],
            part: vec![0, 1],
            mat: vec![0; 2],
            ..Default::default()
        };
        let scene = Cast::new(None, &w.p, &[]).unwrap();
        let mut map = Map {
            size: [2, 1],
            rows: vec![miss, donor],
        };
        let n = [Vec3::Z; 2];
        refine(
            &mut map,
            &d,
            &surf,
            (&w, &n),
            (&scene, false),
            |_| true,
            |_| true,
        )
        .unwrap();
        assert_eq!((map.rows[0].wt, map.rows[0].open.to_f32()), (wt, open));
        // A covered neighbour cannot start paint on a blank part.
        map.rows = vec![miss, donor];
        refine(
            &mut map,
            &d,
            &surf,
            (&w, &n),
            (&scene, false),
            |_| true,
            |_| false,
        )
        .unwrap();
        assert_eq!(map.rows[0].wt, u32::MAX);
    }
}

#[test]
fn a_gap_closes_as_a_whole_or_not_at_all() {
    // Three gaps on a sheet six texels wide: a line of two, a block of six
    // that only gets its rim, and one texel that touches a border on the left.
    let row = |px| Row {
        px,
        tri: 0,
        b: [0; 2],
        wt: u32::MAX,
        w: [0; 2],
        sure: false,
        open: half::f16::NEG_ONE,
    };
    let map = Map {
        size: [6, 4],
        rows: [0, 5, 6, 8, 9, 10, 14, 15, 16].map(row).to_vec(),
    };
    let open: Vec<_> = (0..9).collect();
    let hit = |i| (i, Hit::MISS, 1.);
    let all = whole_gaps(&map, &open, &[0, 1, 2, 3, 4, 5].map(hit));
    assert_eq!(all, [true, true, true, false, false, false]);
    // The line only counts when both of its texels close.
    assert_eq!(whole_gaps(&map, &open, &[hit(0)]), [false]);
    assert!(whole_gaps(&map, &open, &[]).is_empty());
}
