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

fn intersect(o: DVec3, d: DVec3, p: [DVec3; 3]) -> Option<([f64; 2], f64)> {
    let z = d.abs().max_position();
    if d[z] == 0. {
        return None;
    }
    let x = (z + 1) % 3;
    let y = (x + 1) % 3;
    let [a, b, c] = p.map(|v| {
        let v = v - o;
        DVec3::new(
            v[x] - v[z] * (d[x] / d[z]),
            v[y] - v[z] * (d[y] / d[z]),
            v[z] / d[z],
        )
    });
    let edge = |a: DVec3, b: DVec3| a.x * b.y - a.y * b.x;
    let (u, v, w) = (edge(b, c), edge(c, a), edge(a, b));
    if (u.min(v).min(w) < 0. && u.max(v).max(w) > 0.) || u + v + w == 0. {
        return None;
    }
    let sum = u + v + w;
    Some(([u / sum, v / sum], (u * a.z + v * b.z + w * c.z) / sum))
}

fn closest(o: DVec3, p: [DVec3; 3]) -> ([f64; 2], f64) {
    let [a, b, c] = p;
    let n = (b - a).cross(c - a);
    if let Some((w, t)) = intersect(o, n, p) {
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
    near: f64,
    far: f64,
    filter: Filter,
    query: Query,
    k: usize,
    hits: [Candidate; 8],
}

impl Search {
    fn face(&mut self, tri: &Triangle) -> bool {
        if tri.collapsed != 0 && !matches!(self.query, Query::Nearest) {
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
        let (w, t) = if matches!(self.query, Query::Nearest) {
            closest(self.o, p)
        } else if let Some(v) = intersect(self.o, self.d, p) {
            v
        } else {
            return false;
        };
        let t = if !matches!(self.query, Query::Nearest)
            && (p[0].cmpeq(self.o) & p[1].cmpeq(self.o) & p[2].cmpeq(self.o)).any()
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

    fn box_hit(&self, lo: Vec3, hi: Vec3) -> bool {
        let (lo, hi) = (lo.as_dvec3(), hi.as_dvec3());
        if matches!(self.query, Query::Nearest) {
            return self.o.distance_squared(self.o.clamp(lo, hi)) <= self.far * self.far;
        }
        let (mut a, mut b) = (self.near, self.far);
        for i in 0..3 {
            if self.d[i] == 0. {
                if self.o[i] < lo[i] || self.o[i] > hi[i] {
                    return false;
                }
            } else {
                let x = (lo[i] - self.o[i]) / self.d[i];
                let y = (hi[i] - self.o[i]) / self.d[i];
                a = a.max(x.min(y));
                b = b.min(x.max(y));
                if a > b {
                    return false;
                }
            }
        }
        true
    }
    fn visit(&mut self, bvh: &Bvh, id: usize) -> bool {
        let node = &bvh.nodes[id];
        for (i, &link) in node.links.iter().enumerate() {
            if link == 0 {
                continue;
            }
            let (lo, hi) = node.bounds(i);
            if !self.box_hit(lo, hi) {
                continue;
            }
            let n = (link >> 28) as usize;
            let start = (link & INDEX) as usize;
            if n == 0 {
                if self.visit(bvh, id + start) {
                    return true;
                }
            } else if bvh.triangles[start..start + n].iter().any(|t| self.face(t)) {
                return true;
            }
        }
        false
    }
}

fn run(bvh: &Bvh, rays: &[Ray], query: Query, filter: Filter, flat: bool) -> Result<Vec<Hit>> {
    let k = query.count()?;
    let mut result = vec![Hit::MISS; rays.len() * k];
    result.par_chunks_mut(k).zip(rays).for_each(|(dst, ray)| {
        let mut search = Search {
            o: ray.origin.as_dvec3(),
            d: ray.direction.as_dvec3(),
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
        if flat {
            bvh.triangles.iter().any(|t| search.face(t));
        } else {
            search.visit(bvh, 0);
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
