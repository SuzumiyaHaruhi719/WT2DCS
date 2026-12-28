use crate::{Error, Result};
use bytemuck::{Pod, Zeroable};
use glam::{Vec3, Vec4};
use rayon::prelude::*;

// The high nibble stores the leaf length. A zero length addresses a relative node.
pub(crate) const INDEX: u32 = 0x0fff_ffff;
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Triangle {
    pub a: Vec3,
    pub face: u32,
    pub b: Vec3,
    pub group: u32,
    pub c: Vec3,
    pub collapsed: u32,
    pub normal: Vec3,
    pub order: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct Node {
    pub base: Vec3,
    x0: u32,
    pub step: Vec3,
    x1: u32,
    y0: u32,
    y1: u32,
    z0: u32,
    z1: u32,
    pub links: [u32; 4],
}

impl Node {
    pub fn bounds(&self, i: usize) -> (Vec3, Vec3) {
        let decode = |v: [u32; 3]| {
            self.base + self.step * Vec3::from_array(v.map(|x: u32| ((x >> (8 * i)) & 255) as f32))
        };
        (
            decode([self.x0, self.y0, self.z0]),
            decode([self.x1, self.y1, self.z1]),
        )
    }
    // One lane per child. Only reject certain misses here. The triangle
    // test still decides exact boundaries and coincident hits in f64.
    #[inline]
    pub fn ray_mask(&self, o: Vec3, inv: Vec3, near: f32, far: f32) -> u32 {
        let mut parallel_miss = 0;
        let mut enter = Vec4::splat(near);
        let mut exit = Vec4::splat(far);
        for (i, lo, hi) in [
            (0, self.x0, self.x1),
            (1, self.y0, self.y1),
            (2, self.z0, self.z1),
        ] {
            let decode = |bytes: u32| {
                let offsets = Vec4::from_array(bytes.to_le_bytes().map(f32::from));
                self.base[i] + self.step[i] * offsets
            };
            let a = decode(lo) - o[i];
            let b = decode(hi) - o[i];
            if inv[i].is_finite() {
                let x = a * inv[i];
                let y = b * inv[i];
                enter = enter.max(x.min(y));
                exit = exit.min(x.max(y));
            } else if inv[i].is_infinite() {
                parallel_miss |= (a.cmpgt(Vec4::ZERO) | b.cmplt(Vec4::ZERO)).bitmask();
            }
        }
        // Allow for subtraction, reciprocal and multiplication on both slabs.
        let slack = exit.abs().max(Vec4::ONE) * (8. * f32::EPSILON);
        enter.cmple(exit + slack).bitmask() & !parallel_miss
    }
    fn pack(&mut self, i: usize, b: Bounds) {
        let eps = b.lo.abs().max(b.hi.abs()).max(Vec3::ONE) * (4. * f32::EPSILON);
        let lo = (b.lo - eps - self.base) / self.step;
        let hi = (b.hi + eps - self.base) / self.step;
        let low = |v: f32| (v.max(0.) as u32).min(255) << (8 * i);
        let high = |v: f32| (v.ceil() as u32).min(255) << (8 * i);
        self.x0 |= low(lo.x);
        self.y0 |= low(lo.y);
        self.z0 |= low(lo.z);
        self.x1 |= high(hi.x);
        self.y1 |= high(hi.y);
        self.z1 |= high(hi.z);
    }
}

#[derive(Clone, Copy)]
struct Bounds {
    lo: Vec3,
    hi: Vec3,
}
impl Bounds {
    const EMPTY: Self = Self {
        lo: Vec3::INFINITY,
        hi: Vec3::NEG_INFINITY,
    };
    fn point(p: Vec3) -> Self {
        Self { lo: p, hi: p }
    }
    fn merge(self, b: Self) -> Self {
        Self {
            lo: self.lo.min(b.lo),
            hi: self.hi.max(b.hi),
        }
    }
    fn area(self) -> f32 {
        let d = self.hi - self.lo;
        d.x * d.y + d.z * (d.x + d.y)
    }
}

#[derive(Clone, Copy)]
struct Item {
    b: Bounds,
    face: u32,
}

// Clip just the boxes. Both leaves still intersect the original, unsliced face.
fn spatial(p: [Vec3; 3], b: Bounds) -> Option<[Bounds; 2]> {
    let d = b.hi - b.lo;
    let axis = d.max_position();
    if d[axis] < 0.5 || d[axis] * d[axis] < 3. * b.area() {
        return None;
    }
    let mid = (b.lo[axis] + b.hi[axis]) * 0.5;
    let mut half = [Bounds::EMPTY; 2];
    for i in 0..3 {
        let a = p[i];
        let c = p[(i + 1) % 3];
        let h = usize::from(a[axis] > mid);
        half[h] = half[h].merge(Bounds::point(a));
        if (c[axis] > mid) != (a[axis] > mid) {
            let q = Bounds::point(a.lerp(c, (mid - a[axis]) / (c[axis] - a[axis])));
            for t in &mut half {
                *t = t.merge(q)
            }
        }
    }
    (half[0].area() + half[1].area() < 0.8 * b.area()).then_some(half)
}

fn bounds(items: &[Item]) -> Bounds {
    items.iter().fold(Bounds::EMPTY, |b, i| b.merge(i.b))
}

// Eight-bin SAH along the longest axis. Enforce a balanced split when the
// remaining levels would otherwise overrun the fixed shader traversal stack.
fn split(items: &mut [Item], b: Bounds, levels: u32) -> usize {
    let n = items.len();
    let size = b.hi - b.lo;
    let axis = size.max_position();
    let offset = b.lo[axis] * 2.;
    let scale = 4. / size[axis];
    let bin = |i: &Item| (((i.b.lo[axis] + i.b.hi[axis] - offset) * scale) as usize).min(7);
    let mut boxes = [Bounds::EMPTY; 8];
    let mut counts = [0usize; 8];
    for i in items.iter() {
        let j = bin(i);
        counts[j] += 1;
        boxes[j] = boxes[j].merge(i.b);
    }
    let mut suffix = [Bounds::EMPTY; 8];
    suffix[7] = boxes[7];
    for j in (1..7).rev() {
        suffix[j] = boxes[j].merge(suffix[j + 1]);
    }
    let mut left = Bounds::EMPTY;
    let mut count = 0;
    let mut best = f32::INFINITY;
    let mut cut = 0;
    for j in 0..7 {
        left = left.merge(boxes[j]);
        count += counts[j];
        if count == 0 || count == n || count.max(n - count) > (6usize << (levels - 1)) {
            continue;
        }
        let cost = left.area() * count as f32 + suffix[j + 1].area() * (n - count) as f32;
        if cost < best {
            best = cost;
            cut = j + 1
        }
    }
    if cut == 0 {
        return n / 2;
    }
    let (mut l, mut r) = (0, n);
    while l < r {
        if bin(&items[l]) < cut {
            l += 1
        } else {
            r -= 1;
            items.swap(l, r)
        }
    }
    l
}

fn build(items: &mut [Item], first: u32, b: Bounds, depth: u32, nodes: &mut Vec<Node>) {
    let root = nodes.len();
    let pad = b.lo.abs().max(b.hi.abs()).max(Vec3::ONE) * (8. * f32::EPSILON);
    let base = b.lo - pad;
    let step = (b.hi + pad - base) / 255.;
    nodes.push(Node {
        base,
        step,
        ..Node::zeroed()
    });
    // Two splits per level, at most 1 + 21 * 3 pending links.
    let levels = 42 - depth * 2;
    let n = items.len();
    let mid = if n > 6 { split(items, b, levels) } else { n };
    let (left, right) = items.split_at_mut(mid);
    let mut parts = Vec::with_capacity(4);
    let mut pos = first;
    for half in [left, right] {
        if half.is_empty() {
            continue;
        }
        let size = if half.len() > 6 {
            split(half, bounds(half), levels - 1)
        } else {
            half.len()
        };
        let (a, c) = half.split_at_mut(size);
        for sub in [a, c] {
            if sub.is_empty() {
                continue;
            }
            let bb = bounds(sub);
            nodes[root].pack(parts.len(), bb);
            let start = pos;
            pos += sub.len() as u32;
            parts.push((sub, start, bb));
        }
    }
    if n >= 16384 {
        let trees: Vec<_> = parts
            .into_par_iter()
            .map(|(sub, start, bb)| {
                let mut children = Vec::with_capacity(sub.len() / 6);
                build(sub, start, bb, depth + 1, &mut children);
                children
            })
            .collect();
        for (i, t) in trees.into_iter().enumerate() {
            nodes[root].links[i] = (nodes.len() - root) as u32;
            nodes.extend(t);
        }
    } else {
        for (i, (sub, start, bb)) in parts.into_iter().enumerate() {
            if sub.len() <= 6 {
                nodes[root].links[i] = (sub.len() as u32) << 28 | start;
            } else {
                nodes[root].links[i] = (nodes.len() - root) as u32;
                build(sub, start, bb, depth + 1, nodes)
            }
        }
    }
}

pub struct Bvh<T = Triangle> {
    pub(crate) nodes: Vec<Node>,
    pub(crate) triangles: Vec<T>,
}

impl Bvh {
    pub fn new(p: &[[Vec3; 3]], normals: Option<&[Vec3]>, groups: Option<&[u32]>) -> Result<Self> {
        Self::build(p, normals, groups, |t| t)
    }
}
impl<T: Send> Bvh<T> {
    pub(crate) fn build(
        p: &[[Vec3; 3]],
        normals: Option<&[Vec3]>,
        groups: Option<&[u32]>,
        pack: impl Fn(Triangle) -> T + Sync,
    ) -> Result<Self> {
        if p.is_empty()
            || p.len() > INDEX as usize / 2
            || normals.is_some_and(|x| x.len() != p.len())
            || groups.is_some_and(|x| x.len() != p.len())
        {
            return Err(Error::Input(
                "provide a nonempty mesh and one normal/group per face",
            ));
        }
        let mut items: Vec<_> = p
            .par_iter()
            .enumerate()
            .map(|(i, &[a, b, c])| Item {
                b: Bounds {
                    lo: a.min(b).min(c),
                    hi: a.max(b).max(c),
                },
                face: i as u32,
            })
            .collect();
        if p.par_iter().flatten().any(|v| !v.is_finite())
            || normals.is_some_and(|v| v.iter().any(|n| !n.is_finite()))
        {
            return Err(Error::Input("remove non-finite coordinates and normals"));
        }
        for i in 0..p.len() {
            if items.len() >= p.len() + p.len() / 8 {
                break;
            }
            if let Some([a, b]) = spatial(p[i], items[i].b) {
                items[i].b = a;
                items.push(Item { b, face: i as u32 });
            }
        }
        let mut nodes = Vec::with_capacity(items.len() / 6);
        let root = bounds(&items);
        build(&mut items, 0, root, 0, &mut nodes);
        // Retire the build bounds before expanding the traversal triangles.
        let ids: Vec<_> = items.into_iter().map(|item| item.face).collect();
        let triangles = ids
            .par_iter()
            .map(|&face| {
                let i = face as usize;
                let [a, b, c] = p[i];
                // Coincident sheets get bit-identical sums even with reversed winding.
                let mut vertices = [(a, 0), (b, 1), (c, 2)];
                vertices.sort_unstable_by(|(x, _), (y, _)| {
                    x.x.total_cmp(&y.x)
                        .then(x.y.total_cmp(&y.y))
                        .then(x.z.total_cmp(&y.z))
                });
                let mut order = 0u32;
                for (index, &(_, original)) in vertices.iter().enumerate() {
                    order |= (index as u32) << (original * 2);
                }
                pack(Triangle {
                    a: vertices[0].0,
                    b: vertices[1].0,
                    c: vertices[2].0,
                    face,
                    normal: normals.map_or_else(|| (b - a).cross(c - a), |ns| ns[i]),
                    group: groups.map_or(0, |g| g[i]),
                    collapsed: u32::from(a == b || b == c || c == a),
                    order,
                })
            })
            .collect();
        Ok(Self { nodes, triangles })
    }
    pub fn bytes(&self) -> usize {
        self.nodes.len() * size_of::<Node>() + self.triangles.len() * size_of::<T>()
    }
}
