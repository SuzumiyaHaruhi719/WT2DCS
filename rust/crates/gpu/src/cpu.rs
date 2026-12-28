//! The flat reference and the accelerated fallback share f64 predicates.
//! The reference visits every face without testing node or primitive boxes.
use crate::{
    Bvh, Cull, Filter, Hit, Query, Ray, Result,
    bvh::{INDEX, Triangle},
};
use glam::{DVec3, Vec3};
use rayon::prelude::*;

#[derive(Clone, Copy)]
struct Candidate {
    face: u32,
    w: [f64; 2],
    t: f64,
}
const EMPTY: Candidate = Candidate {
    face: u32::MAX,
    w: [0.; 2],
    t: f64::INFINITY,
};

// Every triangle tested by a ray uses the same dominant axis and shear.
#[derive(Clone, Copy)]
struct Shear {
    axis: [usize; 3],
    slope: [f64; 2],
    depth: f64,
}
impl Shear {
    fn new(d: DVec3) -> Self {
        let z = d.abs().max_position();
        let x = (z + 1) % 3;
        let y = (x + 1) % 3;
        Self {
            axis: [x, y, z],
            slope: [d[x] / d[z], d[y] / d[z]],
            depth: d[z],
        }
    }
    fn intersect(&self, o: DVec3, p: [DVec3; 3]) -> Option<([f64; 2], f64)> {
        if self.depth == 0. {
            return None;
        }
        let [x, y, z] = self.axis;
        let [a, b, c] = p.map(|v| {
            let v = v - o;
            DVec3::new(
                v[x] - v[z] * self.slope[0],
                v[y] - v[z] * self.slope[1],
                v[z],
            )
        });
        let edge = |a: DVec3, b: DVec3| a.x * b.y - a.y * b.x;
        let (u, v, w) = (edge(b, c), edge(c, a), edge(a, b));
        let sum = u + v + w;
        if (u.min(v).min(w) < 0. && u.max(v).max(w) > 0.) || sum == 0. {
            return None;
        }
        let t = u * (a.z / self.depth) + v * (b.z / self.depth) + w * (c.z / self.depth);
        Some(([u / sum, v / sum], t / sum))
    }
}
fn closest(o: DVec3, p: [DVec3; 3]) -> ([f64; 2], f64) {
    let [a, b, c] = p;
    let n = (b - a).cross(c - a);
    if let Some((w, t)) = Shear::new(n).intersect(o, p) {
        return (w, t.abs() * n.length());
    }
    let mut best = ([0.; 2], f64::INFINITY);
    for i in 0..3 {
        let e = p[(i + 1) % 3] - p[i];
        let len = e.length_squared();
        let t = if len == 0. {
            0.
        } else {
            ((o - p[i]).dot(e) / len).clamp(0., 1.)
        };
        let d = (p[i] + e * t - o).length_squared();
        if d < best.1 {
            best = ([[1. - t, t], [0., 1. - t], [t, 0.]][i], d)
        }
    }
    (best.0, best.1.sqrt())
}

struct Search {
    o: DVec3,
    d: DVec3,
    inv: Vec3,
    shear: Shear,
    near: f64,
    far: f64,
    filter: Filter,
    query: Query,
    k: usize,
    hits: [Candidate; 8],
}

impl Search {
    fn face<const NEAREST: bool>(&mut self, tri: &Triangle) -> bool {
        if tri.collapsed != 0 && !NEAREST {
            return false;
        }
        let dot = tri.normal.as_dvec3().dot(self.d);
        if tri.group & self.filter.exclude != 0
            || match self.filter.cull {
                Cull::Back => dot >= 0.,
                Cull::Front => dot <= 0.,
                Cull::None => false,
            }
        {
            return false;
        }
        let p = [tri.a, tri.b, tri.c].map(|v| v.as_dvec3());
        let (w, t) = if NEAREST {
            closest(self.o, p)
        } else if let Some(v) = self.shear.intersect(self.o, p) {
            v
        } else {
            return false;
        };
        let t = if !NEAREST && (p[0].cmpeq(self.o) & p[1].cmpeq(self.o) & p[2].cmpeq(self.o)).any()
        {
            0.
        } else {
            t
        };
        if !(self.near..=self.far).contains(&t) {
            return false;
        }
        let weights = [w[0], w[1], 1. - w[0] - w[1]];
        let mut new = Candidate {
            face: tri.face,
            w: [
                weights[(tri.order & 3) as usize],
                weights[((tri.order >> 2) & 3) as usize],
            ],
            t,
        };
        for old in &mut self.hits[..self.k] {
            if old.face == new.face {
                break;
            }
            if (new.t, new.face) < (old.t, old.face) {
                std::mem::swap(old, &mut new)
            }
        }
        self.far = self.far.min(self.hits[self.k - 1].t);
        matches!(self.query, Query::Any)
    }

    // Keep the choice of the distance predicate outside the recursive walk.
    fn walk<T: Copy + Into<Triangle>, const NEAREST: bool>(&mut self, bvh: &Bvh<T>, flat: bool) {
        if flat {
            bvh.triangles
                .iter()
                .any(|&t| self.face::<NEAREST>(&t.into()));
        } else {
            self.visit::<T, NEAREST>(bvh, 0);
        }
    }
    fn visit<T: Copy + Into<Triangle>, const NEAREST: bool>(
        &mut self,
        bvh: &Bvh<T>,
        id: usize,
    ) -> bool {
        let node = &bvh.nodes[id];
        let nearest = NEAREST;
        let mut mask = if nearest {
            15
        } else {
            node.ray_mask(
                self.o.as_vec3(),
                self.inv,
                self.near as f32,
                self.far as f32,
            )
        };
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let link = node.links[i];
            if link == 0 {
                continue;
            }
            if nearest {
                let (lo, hi) = node.bounds(i);
                if self
                    .o
                    .distance_squared(self.o.clamp(lo.as_dvec3(), hi.as_dvec3()))
                    > self.far * self.far
                {
                    continue;
                }
            }
            let n = (link >> 28) as usize;
            let start = (link & INDEX) as usize;
            if n == 0 {
                if self.visit::<T, NEAREST>(bvh, id + start) {
                    return true;
                }
            } else if bvh.triangles[start..start + n]
                .iter()
                .any(|&t| self.face::<NEAREST>(&t.into()))
            {
                return true;
            }
        }
        false
    }
}

fn run<T: Copy + Into<Triangle> + Sync>(
    bvh: &Bvh<T>,
    rays: &[Ray],
    query: Query,
    filter: Filter,
    flat: bool,
) -> Result<Vec<Hit>> {
    let k = query.count()?;
    let mut result = vec![Hit::MISS; rays.len() * k];
    result.par_chunks_mut(k).zip(rays).for_each(|(dst, ray)| {
        let mut search = Search {
            o: ray.origin.as_dvec3(),
            d: ray.direction.as_dvec3(),
            shear: Shear::new(ray.direction.as_dvec3()),
            // A nonzero subnormal can overflow its reciprocal. Leave that axis unpruned.
            inv: ray.direction.map(|v| {
                if v != 0. && !v.recip().is_finite() {
                    f32::NAN
                } else {
                    v.recip()
                }
            }),
            near: if matches!(query, Query::Nearest) {
                0.
            } else {
                ray.near as f64
            },
            far: ray.far as f64,
            filter,
            query,
            k,
            hits: [EMPTY; 8],
        };
        if matches!(query, Query::Nearest) {
            search.walk::<T, true>(bvh, flat)
        } else {
            search.walk::<T, false>(bvh, flat)
        }
        for (out, h) in dst.iter_mut().zip(search.hits) {
            *out = Hit {
                face: h.face,
                w: h.w.map(|v| v as f32),
                t: h.t as f32,
            }
        }
    });
    Ok(result)
}

pub fn exact(bvh: &Bvh, rays: &[Ray], query: Query, filter: Filter) -> Result<Vec<Hit>> {
    run(bvh, rays, query, filter, true)
}
pub fn cast(bvh: &Bvh, rays: &[Ray], query: Query, filter: Filter) -> Result<Vec<Hit>> {
    run(bvh, rays, query, filter, false)
}

// Projection accepts both windings, so its CPU tree needs neither the
// normal nor the shader padding. Store the collapse flag above the permutation.
#[derive(Clone, Copy)]
struct Compact {
    p: [Vec3; 3],
    face: u32,
    group: u32,
    bits: u32,
}
impl From<Compact> for Triangle {
    fn from(t: Compact) -> Self {
        let [a, b, c] = t.p;
        Triangle {
            a,
            b,
            c,
            face: t.face,
            group: t.group,
            collapsed: t.bits >> 6,
            order: t.bits & 63,
            normal: Vec3::ZERO,
        }
    }
}
pub struct TwoSided(Bvh<Compact>);
impl TwoSided {
    pub fn new(p: &[[Vec3; 3]], groups: Option<&[u32]>) -> Result<Self> {
        Bvh::build(p, None, groups, |t| Compact {
            p: [t.a, t.b, t.c],
            face: t.face,
            group: t.group,
            bits: t.order | t.collapsed << 6,
        })
        .map(Self)
    }
    pub fn cast(&self, rays: &[Ray], query: Query, exclude: u32) -> Result<Vec<Hit>> {
        run(
            &self.0,
            rays,
            query,
            Filter {
                exclude,
                ..Default::default()
            },
            false,
        )
    }
}

#[test]
fn ray_shear_keeps_depth_and_vertex_order_on_all_axes() {
    let corners = [DVec3::X, DVec3::Y, DVec3::Z];
    let p = DVec3::new(0.25, 0.5, 0.25);
    for d in [DVec3::X, -DVec3::Y, DVec3::new(0.25, 0.5, -2.)] {
        assert_eq!(
            Shear::new(d).intersect(p - d * 2., corners),
            Some(([0.25, 0.5], 2.))
        );
    }
    assert_eq!(Shear::new(DVec3::ZERO).intersect(p, corners), None);
}
