use super::*;
use glam::{DVec3, Vec2};
use gpu::{Bvh, Camera, Cull, Filter, Hit, Query, Ray, Scene};
use regex::Regex;
use std::sync::LazyLock;

static HIDE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new("(?i)skeleton|wisp|vapor|damage|glass|bano|light|lamp|afterburn|_af_ring|flame|forsaz|parachute").expect("hide regex")
});
static STORE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)pylon|_pod|^pod|launcher|^lau|_lau_|rail|adapter|rack|^prop\d+_|gpu_|litening|sniper|^an_a|_tank|fuel_tank|rocket|missile|bomb|bazooka|gun_?pod|sta(tion)?_?\d|cannon_r\d|210mm|m61_gun|_container|opo212|(^|_)(apu|aku|bdz|mbd3?|dz|etc|jdc\d*a?)(_|\d|$)|(^|_)er_\d").expect("store regex")
});
static NO_PAINT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new("(^|_)(gear|wheel|hook|strut|nozzle|jet)").expect("no paint regex")
});

#[derive(Clone, Copy)]
pub struct Layout {
    pub w: usize,
    pub h: usize,
    pub base: u32,
}
impl Layout {
    pub fn cells(self) -> usize {
        (self.w / 2) * (self.h / 2)
    }
    pub fn texel(self, cell: usize, k: usize) -> usize {
        let w = self.w / 2;
        (cell / w * 2 + k / 2) * self.w + cell % w * 2 + k % 2
    }
}
pub fn layouts(pics: &[Texture]) -> Result<Vec<Layout>> {
    let mut base = 0;
    pics.iter()
        .map(|p| {
            let l = Layout {
                w: p.width,
                h: p.height,
                base,
            };
            if l.w < 2
                || l.h < 2
                || l.w.checked_mul(l.h) != Some(p.pixels.len())
                || p.alpha.is_some_and(|a| a.len() != p.pixels.len())
                || p.stock.is_some_and(|s| !s.valid())
            {
                return Err(Error::Input("invalid texture or opacity dimensions"));
            }
            base = (base as usize + l.cells())
                .try_into()
                .map_err(|_| Error::Input("too many cells"))?;
            if base > u32::MAX / 4 {
                return Err(Error::Input("reduce texture resolution"));
            }
            Ok(l)
        })
        .collect()
}
impl Image<'_> {
    pub fn valid(self) -> bool {
        self.width.checked_mul(self.height) == Some(self.pixels.len()) && !self.pixels.is_empty()
    }
    fn sample(self, uv: Vec2) -> Pixel {
        let x = uv.x.rem_euclid(1.) * self.width as f32 - 0.5;
        let y = (1. - uv.y.rem_euclid(1.)) * self.height as f32 - 0.5;
        let mut c = Vec3::ZERO;
        for dy in 0..2 {
            for dx in 0..2 {
                let w = if dx == 0 {
                    1. - x + x.floor()
                } else {
                    x - x.floor()
                } * if dy == 0 {
                    1. - y + y.floor()
                } else {
                    y - y.floor()
                };
                let a = (x.floor() as isize + dx).rem_euclid(self.width as isize) as usize;
                let b = (y.floor() as isize + dy).rem_euclid(self.height as isize) as usize;
                c += Vec3::from_array(self.pixels[b * self.width + a].map(f32::from)) * w;
            }
        }
        c.to_array().map(|x| (x + 0.5) as u8)
    }
}
enum Caster<'a> {
    Gpu(Scene<'a>),
    Cpu(Bvh),
}
pub struct Surface<'a> {
    caster: Caster<'a>,
    pub mesh: &'a Mesh,
    pub normals: Vec<Vec3>,
    pub tex: Vec<u32>,
    pub on: Vec<bool>,
    pub layer: Option<usize>,
    pub bounds: [Vec3; 2],
    pub hidden: Vec<u32>,
    filter: Filter,
}
impl<'a> Surface<'a> {
    pub fn new(
        m: &Model<'a>,
        n: usize,
        layer: Option<usize>,
        wt: bool,
        card: Option<&'a Card>,
    ) -> Result<Self> {
        let mesh = m.mesh;
        let len = mesh.len();
        if len == 0
            || len > 0xffffff
            || mesh.mat.len() != len
            || mesh.uv.len() != len
            || (!mesh.hidden.is_empty() && mesh.hidden.len() != len)
            || (!mesh.part.is_empty() && mesh.part.len() != len)
            || (!mesh.uv1.is_empty() && mesh.uv1.len() != len)
            || m.materials.len() != mesh.mats.len()
            || m.materials
                .iter()
                .any(|a| a.texture.is_some_and(|i| i >= n))
        {
            return Err(Error::Input("inconsistent mesh or material indices"));
        }
        let hide: Vec<_> = mesh
            .mats
            .iter()
            .zip(m.materials)
            .map(|(s, t)| {
                if wt {
                    HIDE.is_match(s)
                } else {
                    t.texture.is_none() && (HIDE.is_match(s) || t.blank)
                }
            })
            .collect();
        let skip: Vec<_> = mesh
            .parts
            .iter()
            .map(|s| STORE.is_match(s) || NO_PAINT.is_match(s))
            .collect();
        let mut tex = Vec::with_capacity(len);
        let mut on = Vec::with_capacity(len);
        let mut normals = Vec::with_capacity(len);
        let mut groups = Vec::with_capacity(len);
        let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for i in 0..len {
            let id = mesh.mat[i] as usize;
            let t = m
                .materials
                .get(id)
                .ok_or(Error::Input("missing face material"))?;
            let hidden = hide[id] || (!wt && mesh.hidden.get(i) == Some(&true));
            let store = wt
                && !mesh.part.is_empty()
                && *skip
                    .get(mesh.part[i] as usize)
                    .ok_or(Error::Input("missing part"))?;
            groups.push(hidden as u32);
            if !hidden {
                for v in mesh.p[i] {
                    lo = lo.min(v);
                    hi = hi.max(v)
                }
            }
            tex.push(if store {
                NONE
            } else {
                t.texture.map_or(NONE, |j| j as u32)
            });
            on.push(
                layer.is_some()
                    && t.decal
                    && mesh.uv1.get(i).is_some_and(|u| {
                        u.iter().all(|v| {
                            v.min_element() > -0.01 && v.max_element() < 1.01 && v.is_finite()
                        })
                    }),
            );
            normals.push(mesh.normal(i));
        }
        if !lo.is_finite() || (hi - lo).max_element() > 500. {
            return Err(Error::Input("check visible aircraft dimensions in metres"));
        }
        let bvh = Bvh::new(&mesh.p, Some(&normals), Some(&groups))?;
        let caster = if let Some(c) = card {
            Caster::Gpu(Scene::new(c, &bvh)?)
        } else {
            Caster::Cpu(bvh)
        };
        Ok(Self {
            caster,
            mesh,
            normals,
            tex,
            on,
            layer,
            bounds: [lo, hi],
            hidden: groups,
            filter: Filter {
                exact: false,
                exclude: 1,
                cull: if m.double_sided {
                    Cull::None
                } else {
                    Cull::Back
                },
            },
        })
    }
    pub fn cast(&self, rays: &[Ray]) -> Result<Vec<Hit>> {
        Ok(match &self.caster {
            Caster::Gpu(s) => s.cast(rays, Query::First, self.filter)?,
            Caster::Cpu(b) => gpu::cpu::cast(b, rays, Query::First, self.filter)?,
        })
    }
    pub fn gpu_camera(
        &self,
        c: Camera,
        consume: impl FnMut(gpu::Batch) -> gpu::Result<()>,
    ) -> gpu::Result<()> {
        let Caster::Gpu(scene) = &self.caster else {
            return Err(gpu::Error::NoCard);
        };
        scene.camera_batches(c, self.filter, consume)
    }
    pub fn camera(&self, c: Camera) -> Result<Vec<Hit>> {
        if let Caster::Gpu(s) = &self.caster {
            return Ok(s.camera(c, self.filter)?);
        }
        let rays: Vec<_> = (0..c.width * c.height)
            .map(|i| Ray {
                origin: c.ray.origin
                    + c.step * (c.right * (i % c.width) as f32 + c.up * (i / c.width) as f32),
                ..c.ray
            })
            .collect();
        self.cast(&rays)
    }
    pub fn coords(&self, f: usize, layer: bool) -> [Vec2; 3] {
        let a = if layer && !self.mesh.uv1.is_empty() {
            self.mesh.uv1[f]
        } else {
            self.mesh.uv[f]
        };
        a.map(|v| if v.is_finite() { v } else { Vec2::ZERO })
    }
    #[inline]
    fn uv(&self, h: Hit, layer: bool) -> Vec2 {
        let f = h.face as usize;
        let [a, b, c] = if layer {
            self.mesh.uv1[f]
        } else {
            self.mesh.uv[f]
        };
        let [u, v] = h.w;
        a * u + b * v + c * (1. - u - v)
    }
    pub fn paint(&self, pics: &[Image], h: Hit, bilinear: bool) -> Option<Pixel> {
        if !h.found() {
            return None;
        }
        let p = *pics.get(self.tex[h.face as usize] as usize)?;
        let uv = self.uv(h, false);
        if bilinear {
            return Some(p.sample(uv));
        }
        let [x, y] = xy(uv, p.width, p.height, false);
        Some(p.pixels[y * p.width + x])
    }
    pub fn locate(&self, pics: &[Texture], h: Hit) -> Option<(usize, usize, usize)> {
        if !h.found() {
            return None;
        }
        let f = h.face as usize;
        if self.on[f]
            && let Some(i) = self.layer
        {
            let p = &pics[i];
            let [x, y] = xy(self.uv(h, true), p.width, p.height, true);
            if p.alpha.is_some_and(|a| a[y * p.width + x] > 127) {
                return Some((i, x, y));
            }
        }
        let i = self.tex[f] as usize;
        let p = pics.get(i)?;
        let [x, y] = xy(self.uv(h, false), p.width, p.height, false);
        Some((i, x, y))
    }
}
fn xy(uv: Vec2, w: usize, h: usize, layer: bool) -> [usize; 2] {
    let p = if layer {
        uv.clamp(Vec2::ZERO, Vec2::ONE)
    } else {
        uv - uv.floor()
    };
    [
        ((p.x * w as f32) as usize).min(w - 1),
        (((1. - p.y) * h as f32) as usize).min(h - 1),
    ]
}
pub fn dirs() -> [DVec3; 18] {
    let mut out = [DVec3::ZERO; 18];
    let mut i = 0;
    for k in 1..=2 {
        for x in -1..=1 {
            for y in -1..=1 {
                for z in -1..=1 {
                    let d = DVec3::new(x as f64, y as f64, z as f64);
                    if d.length_squared() == k as f64 {
                        out[i] = d.normalize();
                        i += 1
                    }
                }
            }
        }
    }
    out
}
pub fn axes(d: DVec3) -> (DVec3, DVec3) {
    let r = d
        .cross(if d.z.abs() < 0.9 { DVec3::Z } else { DVec3::X })
        .normalize();
    (r, r.cross(d))
}
pub fn camera(d: DVec3, origin: DVec3, step: f64, w: u32, h: u32) -> Camera {
    let (r, u) = axes(d);
    Camera {
        ray: Ray {
            origin: (origin + (r + u) * (step * 0.5)).as_vec3(),
            direction: d.as_vec3(),
            near: 0.,
            far: 1000.,
        },
        right: r.as_vec3(),
        up: u.as_vec3(),
        width: w,
        height: h,
        step: step as f32,
    }
}
