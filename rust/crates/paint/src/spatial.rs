use super::*;

#[derive(Clone, Copy)]
struct Point {
    p: Vec3,
    id: u32,
}
#[derive(Clone, Copy, Default)]
struct Box3 {
    lo: Vec3,
    hi: Vec3,
}
impl Box3 {
    fn distance(self, p: Vec3) -> f32 {
        (self.lo - p)
            .max(p - self.hi)
            .max(Vec3::ZERO)
            .length_squared()
    }
}
pub(crate) struct Tree {
    points: Vec<Point>,
    nodes: Vec<Box3>,
}
const LEAF: usize = 16;
impl Tree {
    pub fn new(points: &[Vec3], ids: impl IntoIterator<Item = usize>) -> Self {
        let mut points: Vec<_> = ids
            .into_iter()
            .map(|i| Point {
                p: points[i],
                id: i as u32,
            })
            .collect();
        // Tight bounds prune searches off the surface and inside narrow gaps.
        fn build(a: &mut [Point], nodes: &mut [Box3]) {
            let mut lo = a[0].p;
            let mut hi = lo;
            for v in a.iter().step_by((a.len() / 32).max(1)) {
                lo = lo.min(v.p);
                hi = hi.max(v.p);
            }
            if a.len() <= LEAF {
                nodes[0] = Box3 { lo, hi };
                return;
            }
            let axis = (hi - lo).max_position();
            let mid = a.len() / 2;
            a.select_nth_unstable_by(mid, |x, y| x.p[axis].total_cmp(&y.p[axis]));
            let (l, r) = a.split_at_mut(mid);
            let (node, sub) = nodes.split_at_mut(1);
            let (left, right) = sub.split_at_mut(sub.len() / 2);
            if mid > 8192 {
                rayon::join(|| build(l, left), || build(r, right));
            } else {
                build(l, left);
                build(r, right);
            }
            node[0] = Box3 {
                lo: left[0].lo.min(right[0].lo),
                hi: left[0].hi.max(right[0].hi),
            };
        }
        let mut nodes =
            vec![Box3::default(); points.len().div_ceil(LEAF).next_power_of_two() * 2 - 1];
        if !points.is_empty() {
            build(&mut points, &mut nodes);
        }
        Self { points, nodes }
    }
    pub fn visit_overlapping_leaves(&self, lo: Vec3, hi: Vec3, f: &mut impl FnMut(usize)) {
        fn visit(points: &[Point], nodes: &[Box3], lo: Vec3, hi: Vec3, f: &mut impl FnMut(usize)) {
            if nodes[0].hi.cmplt(lo).any() || nodes[0].lo.cmpgt(hi).any() {
                return;
            }
            if points.len() <= LEAF {
                for p in points {
                    f(p.id as usize);
                }
                return;
            }
            let (left, right) = nodes[1..].split_at(nodes.len() / 2);
            let (l, r) = points.split_at(points.len() / 2);
            visit(l, left, lo, hi, f);
            visit(r, right, lo, hi, f);
        }
        visit(&self.points, &self.nodes, lo, hi, f);
    }
    pub fn near<const K: usize>(&self, q: Vec3, r: f32) -> Near<K> {
        self.search::<K, false>(q, r)
    }
    // Medians and percentiles need the same points, but only the closest must be first.
    pub fn near_set<const K: usize>(&self, q: Vec3, r: f32) -> Near<K> {
        self.search::<K, true>(q, r)
    }
    fn search<const K: usize, const SET: bool>(&self, q: Vec3, r: f32) -> Near<K> {
        let mut hit = Near {
            a: [u64::MAX; K],
            n: 0,
            limit: r * r,
        };
        fn visit<const K: usize, const SET: bool>(
            a: &[Point],
            nodes: &[Box3],
            q: Vec3,
            hit: &mut Near<K>,
        ) {
            if a.len() <= LEAF {
                for p in a {
                    hit.add::<SET>(q.distance_squared(p.p), p.id);
                }
                return;
            }
            let (l, r) = a.split_at(a.len() / 2);
            let (left, right) = nodes[1..].split_at(nodes.len() / 2);
            let x = left[0].distance(q);
            let y = right[0].distance(q);
            let (first, second) = if x <= y {
                ((l, left, x), (r, right, y))
            } else {
                ((r, right, y), (l, left, x))
            };
            if first.2 <= hit.limit {
                visit::<K, SET>(first.0, first.1, q, hit);
            }
            if second.2 <= hit.limit {
                visit::<K, SET>(second.0, second.1, q, hit);
            }
        }
        visit::<K, SET>(&self.points, &self.nodes, q, &mut hit);
        if SET && hit.n > 0 {
            let mut best = 0;
            for i in 1..hit.n {
                if hit.a[i] < hit.a[best] {
                    best = i
                }
            }
            hit.a.swap(best, 0);
        }
        hit
    }
}
pub(crate) struct Near<const K: usize> {
    a: [u64; K],
    n: usize,
    limit: f32,
}
impl<const K: usize> Near<K> {
    fn add<const SET: bool>(&mut self, d: f32, id: u32) {
        if d > self.limit {
            return;
        }
        let mut j = self.n.min(K - 1);
        // Nonnegative squared distances sort by their bits. Break ties by source id.
        let key = (u64::from(d.to_bits()) << 32) | u64::from(id);
        if SET {
            if self.n < K {
                let mut i = self.n;
                self.n += 1;
                while i > 0 && self.a[(i - 1) / 2] < key {
                    self.a[i] = self.a[(i - 1) / 2];
                    i = (i - 1) / 2;
                }
                self.a[i] = key;
            } else {
                if key >= self.a[0] {
                    return;
                }
                let mut hole = 0;
                while hole * 2 + 1 < K {
                    let left = hole * 2 + 1;
                    let child = left + usize::from(left + 1 < K && self.a[left] < self.a[left + 1]);
                    if self.a[child] <= key {
                        break;
                    }
                    self.a[hole] = self.a[child];
                    hole = child;
                }
                self.a[hole] = key;
            }
            if self.n == K {
                self.limit = f32::from_bits((self.a[0] >> 32) as u32)
            }
            return;
        }
        if self.n == K && key >= self.a[j] {
            return;
        }
        if K >= 16 {
            let at = self.a[..j].partition_point(|&p| p < key);
            self.a.copy_within(at..j, at + 1);
            j = at;
        } else {
            while j > 0 && key < self.a[j - 1] {
                self.a[j] = self.a[j - 1];
                j -= 1
            }
        }
        self.a[j] = key;
        self.n = (self.n + 1).min(K);
        if self.n == K {
            self.limit = f32::from_bits((self.a[K - 1] >> 32) as u32)
        }
    }
    pub fn len(&self) -> usize {
        self.n
    }
    pub fn indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.a[..self.n].iter().map(|&q| q as u32 as usize)
    }
    pub fn first(&self) -> Option<(f32, usize)> {
        (self.n > 0).then(|| {
            (
                f32::from_bits((self.a[0] >> 32) as u32).sqrt(),
                self.a[0] as u32 as usize,
            )
        })
    }
}
pub(crate) fn spread<const INVERSE: bool>(
    pos: &[Vec3],
    ids: &[usize],
    cell: f32,
) -> (Vec<usize>, Vec<usize>) {
    let lo = ids
        .iter()
        .fold(Vec3::splat(f32::INFINITY), |v, &i| v.min(pos[i]));
    // Keep only the index in each slot. The voxel key is recoverable from its first point.
    // Offsets from the minimum are nonnegative.
    let voxel = |i: usize| ((pos[i] - lo) / cell).as_ivec3();
    let mut slots = vec![u32::MAX; (ids.len() * 2).next_power_of_two()];
    let mut unique = Vec::with_capacity(if cell >= 0.02 {
        ids.len() / 16
    } else {
        ids.len()
    });
    let mut inv = Vec::with_capacity(if INVERSE { ids.len() } else { 0 });
    for &i in ids {
        let p = voxel(i);
        let hash = (p.x as u32).wrapping_mul(73856093)
            ^ (p.y as u32).wrapping_mul(19349663)
            ^ (p.z as u32).wrapping_mul(83492791);
        let mut j = hash as usize & (slots.len() - 1);
        let index = loop {
            let k = slots[j];
            if k == u32::MAX {
                slots[j] = unique.len() as u32;
                unique.push(i);
                break unique.len() - 1;
            }
            if voxel(unique[k as usize]) == p {
                break k as usize;
            }
            j = (j + 1) & (slots.len() - 1);
        };
        if INVERSE {
            inv.push(index);
        }
    }
    (unique, inv)
}
pub(crate) fn nearby(
    pos: &[Vec3],
    ids: &[usize],
    q: &[Vec3],
    want: &[usize],
    r: f32,
) -> Vec<usize> {
    if want.is_empty() || ids.is_empty() {
        return Vec::new();
    }
    let origin = want
        .iter()
        .fold(Vec3::splat(f32::INFINITY), |lo, &i| lo.min(q[i]))
        - 2. * r;
    let cell = |p: Vec3| ((p - origin) / r).floor().as_ivec3();
    let high = want
        .iter()
        .fold(Vec3::splat(f32::NEG_INFINITY), |hi, &i| hi.max(q[i]));
    let dims = cell(high).as_i64vec3() + 2;
    if want
        .iter()
        .all(|&i| cell(q[i]).cmpge(glam::IVec3::ONE).all())
        && dims.cmpgt(glam::I64Vec3::ZERO).all()
        && dims.as_vec3().element_product() < 16e6
    {
        let size = dims.as_ivec3();
        let at = |p: glam::IVec3| ((p.z * size.y + p.y) * size.x + p.x) as usize;
        let mut mask = vec![0u8; size.element_product() as usize];
        for &i in want {
            let p = cell(q[i]);
            if mask[at(p)] == 2 {
                continue;
            }
            for z in -1..=1 {
                for y in -1..=1 {
                    let j = at(p + glam::IVec3::new(-1, y, z));
                    for v in &mut mask[j..j + 3] {
                        *v = (*v).max(1);
                    }
                }
            }
            mask[at(p)] = 2;
        }
        return ids
            .par_iter()
            .copied()
            .filter(|&i| {
                let p = cell(pos[i]);
                p.cmpge(glam::IVec3::ZERO).all() && p.cmplt(size).all() && mask[at(p)] != 0
            })
            .collect();
    }
    let mut bins = std::collections::HashSet::new();
    for &i in want {
        bins.insert(cell(q[i]));
    }
    let mut near = std::collections::HashSet::new();
    for p in bins {
        for i in 0..27 {
            near.insert(p + glam::IVec3::new(i / 9 - 1, i / 3 % 3 - 1, i % 3 - 1));
        }
    }
    ids.par_iter()
        .copied()
        .filter(|&i| near.contains(&cell(pos[i])))
        .collect()
}
pub(crate) fn thin(m: &Rows, ids: &mut Vec<usize>) -> Vec<(usize, usize)> {
    if ids.len() <= 500000 {
        return Vec::new();
    }
    let mut rest = Vec::new();
    let w = m.g.w;
    let mut done = vec![false; m.len() + 1];
    ids.retain(|&i| {
        let p = m.at(i);
        let j = (p / w / 2 * 2) * w + p % w / 2 * 2;
        if j == p {
            done[i] = true;
            true
        } else {
            rest.push((i, m.row[j] as usize));
            false
        }
    });
    rest.retain(|&(_, j)| done[j]);
    rest
}
pub(crate) const STEPS: [f32; 8] = [0.01, 0.02, 0.03, 0.045, 0.065, 0.09, 0.12, 0.15];
pub(crate) fn tangent(v: Vec3, n: Vec3) -> Vec3 {
    let u = v - n * v.dot(n);
    u / (u.length() + 1e-9)
}
pub(crate) fn sigma(v: &[Vec3]) -> Vec3 {
    if v.len() < 2 {
        return Vec3::ZERO;
    }
    let mean = v.iter().copied().sum::<Vec3>() / v.len() as f32;
    let mut a = glam::Mat3::ZERO;
    for x in v {
        let p = *x - mean;
        a += glam::Mat3::from_cols(p * p.x, p * p.y, p * p.z)
    }
    a *= 1. / (v.len() - 1) as f32;
    let q = (a.x_axis.x + a.y_axis.y + a.z_axis.z) / 3.;
    let d = a - glam::Mat3::IDENTITY * q;
    let r = ((d.x_axis.length_squared() + d.y_axis.length_squared() + d.z_axis.length_squared())
        / 6.)
        .sqrt();
    if r == 0. {
        return Vec3::splat(q.sqrt());
    }
    let theta = ((d * (1. / r)).determinant() * 0.5).clamp(-1., 1.).acos() / 3.;
    let hi = q + 2. * r * theta.cos();
    let lo = q + 2. * r * (theta + std::f32::consts::TAU / 3.).cos();
    Vec3::new(lo, 3. * q - hi - lo, hi)
        .max(Vec3::ZERO)
        .map(f32::sqrt)
}
#[test]
fn near_matches_scan() {
    let p: Vec<_> = (0..5000)
        .map(|i| Vec3::new((i * 7 % 251) as f32, (i % 97) as f32, (i % 43) as f32))
        .collect();
    let t = Tree::new(&p, 0..p.len());
    for i in [0, 32, 398, 2609] {
        for r in [0., 10., 24., 1000.] {
            let ordered = t.near::<96>(p[i], r);
            let mut set = t.near_set::<96>(p[i], r);
            assert_eq!(set.first(), ordered.first());
            set.a[..set.n].sort_unstable();
            assert_eq!(set.a[..set.n], ordered.a[..ordered.n]);
        }
        let mut a: Vec<_> = (0..p.len()).collect();
        a.sort_by_key(|&j| p[i].distance_squared(p[j]) as u32);
        assert_eq!(
            t.near::<96>(p[i], 1000.).indices().collect::<Vec<_>>(),
            a[..96]
        );
        assert_eq!(
            t.near::<12>(p[i], 1000.).indices().collect::<Vec<_>>(),
            a[..12]
        );
    }
}

#[test]
fn voxel_representatives_and_neighbour_filter() {
    let p = [
        Vec3::ZERO,
        Vec3::X,
        Vec3::X * 0.1,
        Vec3::X * 2.,
        Vec3::X * (-1.2),
    ];
    let (ids, inv) = spread::<true>(&p, &[0, 1, 2, 3], 1.);
    assert_eq!(ids, [0, 1, 3]);
    assert_eq!(inv, [0, 1, 0, 2]);
    assert_eq!(nearby(&p, &[4, 3, 2, 1, 0], &p, &[0], 1.), [2, 1, 0]);
}
