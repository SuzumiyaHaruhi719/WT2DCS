//! Compose diffuse and decal textures from compact projection maps.
//! Material and triangle indices always use their respective mesh's order.
use glam::{Vec2, Vec3};
use rayon::prelude::*;
use serde::Deserialize;
use soup::{Mesh, Rgb, Rgba};
use std::time::{Duration, Instant};
mod geometry;
mod grid;
pub use geometry::{Atlas, exposure, hinge_cloud};
pub use grid::Grid;
mod atlas;
mod clean;
pub use atlas::feather;
mod prep;
mod spatial;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Gpu(#[from] gpu::Error),
    #[error("Regenerate the projection or check the skin: {0}")]
    Input(String),
    #[error(transparent)]
    Fill(#[from] fill::Error),
    #[error("Check the aircraft or livery pattern: {0}")]
    Pattern(#[from] regex::Error),
    #[error("Check the picture and cache paths: {0}")]
    Io(#[from] std::io::Error),
    #[error("Check the livery settings: {0}")]
    Settings(#[from] serde_json::Error),
}
pub type Result<T> = std::result::Result<T, Error>;
pub trait Filler {
    fn inpaint(&self, img: &mut Rgb, mask: &[u8], pad: usize) -> Result<()>;
}
impl Filler for fill::Lama {
    fn inpaint(&self, img: &mut Rgb, mask: &[u8], pad: usize) -> Result<()> {
        Ok(self.inpaint(img, mask, pad)?)
    }
}
struct Repair<'a> {
    model: &'a dyn Filler,
    elapsed: Duration,
}
impl Repair<'_> {
    fn run(&mut self, img: &mut Rgb, m: &[u8], pad: usize) -> Result<()> {
        if !m.contains(&1) {
            return Ok(());
        }
        let t = Instant::now();
        self.model.inpaint(img, m, pad)?;
        self.elapsed += t.elapsed();
        Ok(())
    }
}
type Color = [u8; 3];
fn rgb(c: Color) -> Vec3 {
    Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32) / 255.
}
fn byte(v: Vec3) -> Color {
    (v * 255. + Vec3::splat(0.5)).to_array().map(|x| x as u8)
}
fn lum(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.3, 0.59, 0.11))
}
fn grey(c: Color) -> f32 {
    lum(rgb(c))
}
fn quant(v: &mut [f32], q: f32) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    let x = (v.len() - 1) as f32 * q;
    let i = x as usize;
    let (_, mid, hi) = v.select_nth_unstable_by(i, f32::total_cmp);
    if x.fract() == 0. {
        *mid
    } else {
        *mid + (hi.iter().copied().fold(f32::INFINITY, f32::min) - *mid) * x.fract()
    }
}
fn median(v: &mut [f32]) -> f32 {
    quant(v, 0.5)
}
fn med(v: &[Vec3]) -> Vec3 {
    Vec3::from_array(std::array::from_fn(|k| {
        median(&mut v.iter().map(|p| p[k]).collect::<Vec<_>>())
    }))
}
fn pic(g: Grid, px: Vec<Color>) -> Rgb {
    Rgb {
        width: g.w as u32,
        height: g.h as u32,
        px,
    }
}
impl Grid {
    fn of(im: &Rgb) -> Self {
        Self {
            w: im.width as usize,
            h: im.height as usize,
        }
    }
    fn pixel(self, uv: Vec2) -> usize {
        ((uv.x * self.w as f32) as usize).min(self.w - 1)
            + self.w * (((1. - uv.y) * self.h as f32) as usize).min(self.h - 1)
    }
    fn repeat(self, uv: Vec2) -> usize {
        self.pixel(uv - uv.floor())
    }
}
fn look(im: &Rgb, uv: Vec2) -> Vec3 {
    sample::<false>(im, uv)
}
// OpenCV remap quantizes interpolation coefficients. Keep full precision for gp.look.
fn sample<const REMAP: bool>(im: &Rgb, uv: Vec2) -> Vec3 {
    let (w, h) = (im.width as i32, im.height as i32);
    let u = uv - uv.floor();
    let coord = |p: f32| {
        if REMAP {
            (p * 32.).round_ties_even() / 32.
        } else {
            p
        }
    };
    let x = coord(u.x * w as f32 - 0.5);
    let y = coord((1. - u.y) * h as f32 - 0.5);
    let (i, j) = (x.floor() as i32, y.floor() as i32);
    let at = |x: i32, y: i32| rgb(im.px[(y.rem_euclid(h) * w + x.rem_euclid(w)) as usize]);
    let row = |j| at(i, j).lerp(at(i + 1, j), x - i as f32);
    row(j).lerp(row(j + 1), y - j as f32)
}
#[test]
fn sample_list_wraps_on_the_remap_grid() {
    let im = pic(Grid { w: 2, h: 1 }, vec![[0; 3], [255; 3]]);
    let p = Vec2::new(-0.7421875, 0.5);
    assert_eq!(sample::<true>(&im, p), Vec3::ZERO);
    assert_eq!(look(&im, p), Vec3::splat(1. / 64.));
    assert_eq!(sample::<true>(&im, Vec2::ZERO), Vec3::splat(0.5));
}
#[derive(Deserialize, Debug)]
pub struct Texture {
    pub name: String,
    pub materials: Vec<String>,
}
impl Texture {
    fn painted(&self, d: &Mesh, painted: &[bool]) -> Option<Texture> {
        let materials: Vec<_> = self
            .materials
            .iter()
            .filter(|m| d.mats.iter().zip(painted).any(|(n, v)| *v && n == *m))
            .cloned()
            .collect();
        (!materials.is_empty()).then(|| Texture {
            name: self.name.clone(),
            materials,
        })
    }
}
#[test]
fn unpainted_materials_do_not_override_stock() {
    let t = Texture {
        name: "a".into(),
        materials: vec!["skin".into(), "bay".into()],
    };
    let d = Mesh {
        mats: vec!["bay".into(), "skin".into()],
        ..Default::default()
    };
    assert!(t.painted(&d, &[false, false]).is_none());
    assert_eq!(t.painted(&d, &[false, true]).unwrap().materials, ["skin"]);
}
#[derive(Deserialize, Debug)]
pub struct Detail {
    #[serde(flatten)]
    pub texture: Texture,
    pub opaque: bool,
    pub alpha: bool,
}
#[derive(Deserialize, Default, Debug)]
#[serde(default)]
pub struct Plan {
    pub details: Vec<Detail>,
    pub textures: Vec<Texture>,
    pub decal: Option<Texture>,
    pub stores: Vec<usize>,
    pub samples: usize,
    pub stock_nozzles: bool,
    pub stock_objects: Option<String>,
    pub stock_tip: Option<(String, f32)>,
    pub plain_objects: Option<String>,
    pub plain_light: Option<f32>,
    pub racks: Option<String>,
    pub edge_lines: serde_json::Value,
    pub nozzle_aft: Option<f32>,
    pub nozzle_tex: Option<String>,
    pub tint: Option<Vec<(String, Part, Color)>>,
    pub flat: Option<Vec<Flat>>,
    pub touch: Vec<Touch>,
    pub retint: Vec<(Color, Color, f32)>,
}
#[derive(Deserialize, Debug)]
#[serde(untagged)]
pub enum Part {
    Pattern(String),
    Box([f32; 4]),
}
#[derive(Deserialize, Debug)]
pub struct Touch(
    pub String,
    pub [f32; 4],
    pub Color,
    #[serde(default)] pub Option<serde_json::Value>,
);
#[derive(Deserialize, Debug)]
pub struct Flat(
    pub String,
    pub Part,
    pub String,
    #[serde(default)] pub Option<String>,
    #[serde(default)] pub Option<String>,
);
/// Precomputed per-aircraft geometry and flags. WT uses the placed triangles, with UVs in WT order.
pub struct Scene<'a> {
    pub dcs: &'a Mesh,
    pub wt: &'a Mesh,
    pub normal: &'a [Vec3],
    pub open: Vec<[f32; 2]>,
    pub inside: Vec<bool>,
    pub group: Vec<u8>,
    pub salience: Vec<f32>,
    pub control: Vec<bool>,
    pub hd: Vec<Vec3>,
    pub distance: Vec<f32>,
    pub buried: Vec<bool>,
    pub below: Mesh,
}
/// Compact group map. b weights DCS corners 0,1 and w weights WT corners 1,2.
#[derive(Default)]
pub struct Map {
    pub size: Grid,
    pub px: Vec<u32>,
    pub tri: Vec<u32>,
    pub b: Vec<[u16; 2]>,
    pub wt: Vec<i32>,
    pub w: Vec<[u16; 2]>,
    pub openness: Vec<(u32, f32)>,
    pub sure: Vec<u32>,
    pub rim: Vec<[u32; 2]>,
}
impl Map {
    fn check_surface(&self, grid: Grid, faces: usize) -> Result<()> {
        if self.size.w != grid.w
            || self.size.h != grid.h
            || self.tri.len() != self.px.len()
            || self.b.len() != self.px.len()
            || self.px.iter().any(|&i| i as usize >= grid.len())
            || self.tri.iter().any(|&i| i as usize >= faces)
        {
            return Err(Error::Input("map no longer matches the surface".into()));
        }
        Ok(())
    }
}
#[test]
fn repeated_map_reads_check_the_surface() {
    let g = Grid { w: 4, h: 3 };
    let mut map = Map {
        size: g,
        px: vec![11],
        tri: vec![1],
        b: vec![[1, 1]],
        ..Map::default()
    };
    assert!(map.check_surface(g, 2).is_ok());
    assert!(map.check_surface(g, 1).is_err());
    map.px[0] = 12;
    assert!(map.check_surface(g, 2).is_err());
}
pub struct Skin {
    pub image: Rgb,
    cover: Vec<u8>,
    islands: Vec<(u32, u32)>,
    noses: Vec<u8>,
    attached: Vec<u16>,
    plain: Vec<bool>,
    small: Option<Rgb>,
    replaced: Vec<(u32, Color)>,
}
pub type Skins = Vec<Option<Skin>>;
const UV: Grid = Grid { w: 2048, h: 2048 };
fn skin(s: &Skins, id: i16) -> Option<&Skin> {
    s.get(id as usize)?.as_ref()
}
fn color(s: &Skins, id: i16, uv: Vec2) -> Vec3 {
    skin(s, id).map_or(Vec3::ZERO, |t| look(&t.image, uv))
}
pub enum Picture {
    Diffuse(Rgb),
    Decal(Rgba),
}
pub trait Source {
    fn map(&self, t: &Texture, group: Option<usize>) -> Result<Option<Map>>;
    fn surface(&self, t: &Texture, group: Option<usize>) -> Result<Option<Map>> {
        self.map(t, group)
    }
    fn stock(&self, t: &Texture, g: Grid) -> Result<Option<Rgb>>;
    fn enclosed(&self, _tri: usize) -> bool {
        false
    }
    fn release_projection(&self) -> Result<()> {
        Ok(())
    }
    fn save(&mut self, t: &Texture, image: Picture) -> Result<()>;
    fn support(&mut self, _t: &Texture, _mask: &[u8]) -> Result<()> {
        Ok(())
    }
    fn stage(&self, _t: &Texture, _stage: &str, _bytes: &[u8]) -> Result<()> {
        Ok(())
    }
    fn clean(&self, _id: usize, _image: &Rgb, _mask: &[u8]) -> Result<()> {
        Ok(())
    }
    fn group(
        &self,
        _t: &Texture,
        _group: usize,
        _px: &[u32],
        _col: &[Color],
        _known: &[u8],
    ) -> Result<()> {
        Ok(())
    }
}
#[derive(Default, Debug)]
pub struct Times {
    pub prepare: Duration,
    pub clean: Duration,
    pub groups: Duration,
    pub choose: Duration,
    pub holes: Duration,
    pub parts: Duration,
    pub detail: Duration,
    pub filler: Duration,
    pub objective: f64,
    pub targets: usize,
}
#[derive(Clone, Copy, Default)]
struct Hit {
    uv: Vec2,
    id: i16,
}
// Composition only needs the threshold decisions, preparation needs the floats.
#[derive(Clone, Copy)]
struct Contact(u8);
impl Contact {
    const SLOT: u8 = 4;
    const RECESSED: u8 = 8;
    const DETAIL: u8 = 16;
    fn new(dot: f32, far: f32, lift: f32) -> Self {
        let mut bits = 0;
        if dot.abs() > 0.7 {
            bits = (far < 0.035) as u8 | (((far < 0.10) as u8) << 1);
        }
        if far <= 0.02 {
            bits |= Self::SLOT
        }
        if lift < -0.004 {
            bits |= Self::RECESSED
        }
        if dot.abs() > 0.8 && far < 0.03 {
            bits |= Self::DETAIL
        }
        Self(bits)
    }
    fn flags(self) -> u8 {
        self.0 & 3
    }
    fn has(self, bit: u8) -> bool {
        self.0 & bit != 0
    }
}
#[test]
fn contact_thresholds() {
    assert_eq!(Contact::new(0.7, 0.02, -0.004).0, Contact::SLOT);
    assert_eq!(Contact::new(-0.8, 0.025, -0.005).0, 3 | Contact::RECESSED);
    assert_eq!(Contact::new(-0.9, 0.029, 0.).0, 3 | Contact::DETAIL);
    assert_eq!(Contact::new(1., 0.03, 0.).0, 3);
    assert_eq!(Contact::new(1., 0.035, 0.).0, 2);
    assert_eq!(Contact::new(1., 0.1, 0.).0, 0);
}
struct Rows {
    contact: Vec<Contact>,
    g: Grid,
    px: Vec<u32>,
    row: Vec<u32>,
    tri: Vec<u32>,
    pos: Vec<Vec3>,
    n: Vec<Vec3>,
    wt: Vec<Vec3>,
    raw: Vec<Hit>,
    far: Vec<f32>,
    dot: Vec<f32>,
    lift: Vec<f32>,
    open: Vec<f32>,
    sure: Vec<bool>,
    inside: Vec<bool>,
    mult: Vec<u16>,
}
impl Rows {
    fn expand(mut m: Map, s: &Scene, prepare: bool) -> Result<Self> {
        let size = m.px.len();
        let g = m.size;
        if g.is_empty()
            || g.w > 16384
            || g.h > 16384
            || [m.tri.len(), m.b.len(), m.w.len(), m.wt.len()]
                .iter()
                .any(|&x| x != size)
            || m.tri.iter().any(|&i| i as usize >= s.dcs.len())
            || m.wt.iter().any(|&i| i >= s.wt.len() as i32)
        {
            return Err(Error::Input(
                "incompatible map dimensions or triangle indices".into(),
            ));
        }
        let mut row = vec![size as u32; g.len()];
        let mut mult = if prepare {
            vec![1u16; size]
        } else {
            Vec::new()
        };
        for (i, &p) in m.px.iter().enumerate() {
            if p as usize >= g.len() || row[p as usize] != size as u32 {
                return Err(Error::Input("invalid or duplicate pixel".into()));
            }
            row[p as usize] = i as u32
        }
        if m.rim.is_empty() && size != 0 {
            let mask = g.map(|i| (row[i] as usize != size) as u8);
            let (distance, near) = g.near(&mask);
            for i in 0..g.len() {
                if mask[i] == 0 && distance[i] <= 16. {
                    row[i] = row[near[i] as usize];
                    let j = row[i] as usize;
                    if prepare {
                        mult[j] = mult[j].saturating_add(1)
                    }
                }
            }
        }
        for [p, k] in m.rim {
            if p as usize >= g.len() || k as usize >= size || row[p as usize] != size as u32 {
                return Err(Error::Input("bad bleed margin".into()));
            }
            row[p as usize] = k;
            if prepare {
                mult[k as usize] = mult[k as usize].saturating_add(1)
            }
        }
        let mut sure = vec![false; size];
        for i in m.sure {
            *sure
                .get_mut(i as usize)
                .ok_or_else(|| Error::Input("sure index".into()))? = true
        }
        let mut open = if prepare { vec![-1.; size] } else { Vec::new() };
        for (i, v) in m.openness {
            if i as usize >= size {
                return Err(Error::Input("openness index".into()));
            }
            if prepare {
                open[i as usize] = v;
            }
        }
        let mut pos = Vec::with_capacity(size);
        let n: Vec<_> = (0..s.dcs.len())
            .into_par_iter()
            .map(|j| s.dcs.normal(j))
            .collect();
        let mut wt = Vec::with_capacity(if prepare { size } else { 0 });
        let mut raw = Vec::with_capacity(size);
        let mut dot = Vec::with_capacity(wt.capacity());
        let mut lift = Vec::with_capacity(wt.capacity());
        let mut far = Vec::with_capacity(wt.capacity());
        let mut contact = Vec::with_capacity(if prepare { 0 } else { size });
        let mut inside = Vec::with_capacity(contact.capacity());
        for i in 0..size {
            let t = m.tri[i] as usize;
            let j = m.wt[i].max(0) as usize;
            let [a, b, c] = s.dcs.p[t];
            let [u, v] = m.b[i].map(|x| x as f32 / 65535.);
            let p = a * u + b * v + c * (1. - (u + v));
            let nr = n[t];
            let [a, b, c] = s.wt.p[j];
            let [u, v] = m.w[i].map(|x| x as f32 / 65535.);
            let z = 1. - (u + v);
            let q = if sure[i] { p } else { a * z + b * u + c * v };
            let d = q - p;
            let [a, b, c] = s.wt.uv[j];
            let id = if m.wt[i] < 0 { -1 } else { s.wt.mat[j] as i16 };
            let dp = nr.dot(if sure[i] { nr } else { s.normal[j] });
            if prepare && sure[i] {
                open[i] = 1.
            } else if prepare && open[i] < 0. {
                open[i] = s.open[j][usize::from(dp < 0.)]
            }
            pos.push(p);
            if prepare {
                wt.push(q)
            }
            raw.push(Hit {
                uv: a * z + b * u + c * v,
                id,
            });
            if prepare {
                dot.push(dp);
                lift.push(nr.dot(d));
                far.push(d.length());
            } else {
                contact.push(Contact::new(dp, d.length(), nr.dot(d)));
                inside.push(id >= 0 && s.inside.get(j) == Some(&true))
            }
        }
        Ok(Self {
            g,
            contact,
            px: std::mem::take(&mut m.px),
            row,
            tri: m.tri,
            pos,
            n,
            wt,
            raw,
            far,
            dot,
            lift,
            open,
            sure,
            inside,
            mult,
        })
    }
    fn len(&self) -> usize {
        self.px.len()
    }
    fn at(&self, i: usize) -> usize {
        self.px[i] as usize
    }
    fn covered(&self, p: usize) -> bool {
        let i = self.row[p] as usize;
        i < self.len() && self.at(i) == p
    }
    fn mask(&self, f: impl Fn(usize) -> bool) -> Vec<u8> {
        let mut a = vec![0; self.g.len()];
        for (i, &p) in self.px.iter().enumerate() {
            a[p as usize] = f(i) as u8
        }
        a
    }
    fn normal(&self, i: usize) -> Vec3 {
        self.n[self.tri[i] as usize]
    }
    fn hit(&self, i: usize) -> bool {
        self.raw[i].id >= 0
    }
}

impl Skin {
    // Details use the original paint. Swap just the repaired pixels back afterwards.
    fn swap_clean(&mut self) {
        if let Some(small) = &mut self.small {
            std::mem::swap(&mut self.image, small)
        } else {
            for (i, c) in &mut self.replaced {
                std::mem::swap(&mut self.image.px[*i as usize], c)
            }
        }
    }
    fn island(&self, uv: Vec2) -> u32 {
        let i = UV.repeat(uv) as u32;
        self.islands[self.islands.partition_point(|&(start, _)| start <= i) - 1].1
    }
    fn attached_at(&self, uv: Vec2) -> u16 {
        self.attached.get(UV.repeat(uv)).copied().unwrap_or(0)
    }
    /// Build per-skin masks from the pair's cached WT island labels at 2048.
    pub fn new(
        image: Rgb,
        base: &[u8],
        cover: Vec<u8>,
        hinge: &[u16],
        attached: &[u16],
    ) -> Result<Self> {
        let g = Grid::of(&image);
        if g.is_empty()
            || g.w > 16384
            || g.h > 16384
            || g.len() != image.px.len()
            || [base.len(), hinge.len(), attached.len()]
                .iter()
                .any(|&n| n != UV.len())
            || cover.iter().any(|&x| x > 2)
        {
            return Err(Error::Input("check WT image and island dimensions".into()));
        }
        let filter = |labels: &[u16], share: f32| {
            let mut l = vec![false; labels.iter().copied().max().unwrap_or(0) as usize + 1];
            if !labels.iter().any(|&x| x != 0) {
                return l;
            }
            let mask = UV.ero(&UV.map(|i| (labels[i] != 0) as u8), 1);
            let mut bins = std::collections::HashMap::new();
            for (i, &z) in labels.iter().enumerate() {
                if mask[i] == 0 {
                    continue;
                }
                let (x, y) = (i % 2048, i / 2048);
                let mut c = Vec3::ZERO;
                let mut count = 0;
                for v in y * g.h / 2048..((y + 1) * g.h).div_ceil(2048) {
                    for u in x * g.w / 2048..((x + 1) * g.w).div_ceil(2048) {
                        c += rgb(image.px[v * g.w + u]);
                        count += 1
                    }
                }
                bins.entry(z)
                    .or_insert_with(Vec::new)
                    .push(c / count as f32)
            }
            bins.retain(|_, v| {
                let m = med(v);
                v.iter()
                    .filter(|&&p| (p - m).abs().max_element() < 0.08)
                    .count() as f32
                    >= v.len() as f32 * share
            });
            for z in bins.keys() {
                l[*z as usize] = true;
            }
            l
        };
        let h = filter(hinge, 0.7);
        // Many secondary materials have no hinge or attachment at all.
        let noses = if h.contains(&true) {
            UV.dil(&UV.map(|i| h[hinge[i] as usize] as u8), 1)
        } else {
            Vec::new()
        };
        let plain = filter(attached, 0.9);
        // Island labels are queried only at bridge endpoints. Keep the starts of runs.
        let labels = UV.cc(base).ids;
        let islands = labels
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| (i == 0 || labels[i - 1] != v).then_some((i as u32, v)))
            .collect();
        drop(labels);
        let (image, small) = if g.w < 2048 {
            let q = 2048usize.div_ceil(g.w);
            if g.h * q > 16384 {
                return Err(Error::Input("WT aspect ratio".into()));
            }
            (clean::upscale(&image), Some(image))
        } else {
            (image, None)
        };
        if cover.len() != image.px.len() {
            return Err(Error::Input("missing full-size WT part cover".into()));
        }
        Ok(Self {
            image,
            cover: zstd::stream::encode_all(&cover[..], 1)?,
            islands,
            small,
            replaced: Vec::new(),
            noses,
            attached: if plain.len() > 1 {
                attached.to_vec()
            } else {
                Vec::new()
            },
            plain,
        })
    }
}
impl Scene<'_> {
    pub fn validate(&self) -> Result<()> {
        let d = self.dcs;
        let n = d.len();
        let wt = self.wt;
        let w = wt.len();
        if n == 0
            || w == 0
            || self.hd.len() != self.distance.len()
            || self.group.iter().any(|&g| g >= 4)
            || [
                self.salience.len(),
                self.control.len(),
                self.group.len(),
                d.hidden.len(),
            ]
            .iter()
            .any(|&a| a != n)
            || (!d.uv1.is_empty() && d.uv1.len() != n)
            || (!self.inside.is_empty() && self.inside.len() != w)
            || self.normal.len() != w
            || self.open.len() != w
            || self.below.hidden.len() != self.below.len()
            || self.buried.len() != self.below.len()
        {
            return Err(Error::Input("incomplete surface tables".into()));
        }
        for m in [d, wt, &self.below] {
            if m.uv.len() != m.len()
                || m.mat.len() != m.len()
                || m.part.len() != m.len()
                || m.part.iter().any(|&k| k as usize >= m.parts.len())
                || m.mat.iter().any(|&k| {
                    k as usize >= m.mats.len() && !(std::ptr::eq(m, &self.below) && k == u16::MAX)
                })
            {
                return Err(Error::Input("incomplete mesh or bad material index".into()));
            }
        }
        Ok(())
    }
}
pub struct Prepared {
    maps: Vec<[Option<prep::Saved>; 4]>,
    pub times: Times,
}
pub fn prepare(
    s: &Scene,
    plan: &Plan,
    tex: &mut Skins,
    io: &dyn Source,
    filler: &dyn Filler,
) -> Result<Prepared> {
    s.validate()?;
    if tex.len() != s.wt.mats.len()
        || tex
            .iter()
            .flatten()
            .any(|t| t.image.px.len() != Grid::of(&t.image).len() || t.islands.is_empty())
    {
        return Err(Error::Input(
            "supply a fresh set of WT skins matching the WT materials".into(),
        ));
    }

    let t0 = Instant::now();
    let mut maps = Vec::new();
    let mut footprints: Vec<_> = tex.iter().map(|_| clean::Footprint::default()).collect();
    for t in plan.textures.iter().chain(&plan.decal) {
        let mut groups = std::array::from_fn(|_| None);
        for (k, group) in groups.iter_mut().enumerate() {
            if let Some(raw) = io.map(t, Some(k))? {
                let mut rows = Rows::expand(raw, s, true)?;
                let p = prep::prepare(&mut rows, s, tex);
                drop(rows);
                for (i, h) in p.hits.iter().enumerate() {
                    if p.flags[i] & prep::HOLE != 0
                        && let Some(t) = skin(tex, h.id)
                    {
                        footprints[h.id as usize]
                            .holes
                            .push(Grid::of(&t.image).repeat(h.uv) as u32)
                    }
                }
                for &(i, a, b) in &p.ends {
                    let h = p.hits[i as usize];
                    if let Some(t) = skin(tex, h.id) {
                        let g = Grid::of(&t.image);
                        footprints[h.id as usize]
                            .ends
                            .push([h.uv, a, b].map(|uv| g.repeat(uv) as u32))
                    }
                }
                *group = Some(p.store()?)
            }
        }
        maps.push(groups)
    }
    let mut times = Times {
        prepare: t0.elapsed(),
        ..Default::default()
    };
    let mut repair = Repair {
        model: filler,
        elapsed: Duration::ZERO,
    };
    let start = Instant::now();
    for t in tex.iter_mut().flatten() {
        t.islands = Vec::new();
        t.attached = Vec::new();
        t.plain = Vec::new();
        t.noses = Vec::new()
    }
    for (id, (t, fp)) in tex.iter_mut().zip(footprints).enumerate() {
        if let Some(t) = t {
            clean::clean(id, t, fp, &mut repair, io)?;
            t.cover = Vec::new()
        }
    }
    times.filler = repair.elapsed;
    times.clean = start.elapsed() - repair.elapsed;
    Ok(Prepared { maps, times })
}

mod bridge;
mod choose;
mod group;
mod holes;

use choose::Layer;
use std::io::{Read, Write};
impl Layer {
    fn allocate_masks(&mut self, decal: bool) {
        self.mask = vec![0; self.g.len()];
        if !decal {
            self.cover = vec![0; self.g.len()];
            self.flags = vec![0; self.g.len()];
        }
    }
    fn store(mut self) -> Result<Vec<u8>> {
        let mut file = zstd::Encoder::new(Vec::new(), 1)?;
        file.write_all(&self.mask)?;
        file.write_all(&self.cover)?;
        file.write_all(&self.flags)?;
        drop((self.mask, self.cover, self.flags));
        for col in self.cols {
            file.write_all(&[(!col.is_empty()) as u8])?;
            file.write_all(bytemuck::cast_slice(&col))?
        }
        if let Some(l) = self.labels.take() {
            file.write_all(bytemuck::cast_slice(&l.ids))?
        }
        let mut bytes = file.finish()?;
        bytes.shrink_to_fit();
        Ok(bytes)
    }
    fn restore(bytes: &[u8], g: Grid) -> Result<Self> {
        let mut file = zstd::Decoder::new(bytes)?;
        let mut read = |n| -> Result<Vec<u8>> {
            let mut a = vec![0; n];
            file.read_exact(&mut a)?;
            Ok(a)
        };
        let mut layer = Self {
            g,
            mask: read(g.len())?,
            cover: read(g.len())?,
            flags: read(g.len())?,
            ..Default::default()
        };
        for col in &mut layer.cols {
            let mut present = [0];
            file.read_exact(&mut present)?;
            if present[0] != 0 {
                col.resize(g.len(), [0; 3]);
                file.read_exact(bytemuck::cast_slice_mut(col))?
            }
        }
        let mut ids = vec![0u32; g.len()];
        file.read_exact(bytemuck::cast_slice_mut(&mut ids))?;
        layer.labels = Some(grid::Labels {
            ids,
            boxes: Vec::new(),
        });
        Ok(layer)
    }
}
impl group::Context<'_> {
    fn layer(
        &self,
        t: &Texture,
        maps: [Option<prep::Saved>; 4],
        decal: bool,
        io: &dyn Source,
        f: &mut Repair,
    ) -> Result<(Layer, Option<Rgb>)> {
        let mut layer = Layer {
            painted: vec![false; self.s.dcs.mats.len()],
            ..Default::default()
        };
        let mut stock = None;
        // Paint the largest group before retaining any other full-size colour layers.
        let mut groups = Vec::new();
        for (k, p) in maps.into_iter().enumerate() {
            if let Some(saved) = p {
                groups.push((k, saved.len, saved));
            }
        }
        groups.sort_by_key(|&(_, size, _)| std::cmp::Reverse(size));
        for (k, _, p) in groups {
            let raw = io
                .map(t, Some(k))?
                .ok_or_else(|| Error::Input(t.name.clone()))?;
            let mut m = Rows::expand(raw, self.s, false)?;
            m.sure = Vec::new();
            let p = p.restore(&m.raw)?;
            let g = m.g;
            if layer.g.is_empty() {
                layer.g = g;
                if !decal {
                    stock = io.stock(t, g)?
                }
            }
            if g.w != layer.g.w
                || g.h != layer.g.h
                || p.hits.len() != m.len()
                || stock.as_ref().is_some_and(|a| a.px.len() != g.len())
            {
                return Err(Error::Input(t.name.clone()));
            }
            // The largest group runs first. Release its projection scratch
            // before allocating output masks and the full colour image.
            let pixels = if m.len() == 0 {
                None
            } else {
                Some(self.group(&m, p, stock.as_ref(), decal, f)?)
            };
            drop((m.row, m.pos, m.n, m.inside));
            if layer.mask.is_empty() {
                layer.allocate_masks(decal);
            }
            let Some((col, known)) = pixels else { continue };
            io.group(t, k, &m.px, &col, &known)?;
            let mut img = vec![[0; 3]; g.len()];
            for (i, &x) in m.px.iter().enumerate() {
                let j = x as usize;
                if decal {
                    layer.mask[j] |= known[i] << k;
                    img[j] = col[i];
                    continue;
                }
                layer.cover[j] |= 1 << k;
                if stock.is_some() && io.enclosed(m.tri[i] as usize) {
                    layer.flags[j] |= atlas::CLOSED;
                    continue;
                }
                layer.flags[j] |= atlas::VISIBLE;
                layer.mask[j] |= known[i] << k;
                img[j] = col[i];
                let hit = skin(self.tex, m.raw[i].id).is_some();
                if known[i] != 0 && (hit || stock.as_ref().is_none_or(|s| col[i] != s.px[j])) {
                    layer.painted[self.s.dcs.mat[m.tri[i] as usize] as usize] = true;
                }
                if hit {
                    layer.flags[j] |= m.contact[i].flags()
                }
            }
            layer.cols[k] = img;
        }
        if layer.g.is_empty() {
            return Err(Error::Input(t.name.clone()));
        }
        if !decal {
            holes::own(&mut layer, f)?;
        }
        layer.components(decal);
        Ok((layer, stock))
    }
    fn put(
        &self,
        t: &Texture,
        (layer, stock): (Layer, Option<Rgb>),
        rank: &[[u8; 4]],
        io: &mut dyn Source,
        f: &mut Repair,
        times: &mut Times,
    ) -> Result<()> {
        let start = Instant::now();
        let elapsed = f.elapsed;
        let Some(texture) = t.painted(self.s.dcs, &layer.painted) else {
            return Ok(());
        };
        let (mut out, known) = layer.chosen(rank);
        io.stage(t, "rank", bytemuck::cast_slice(rank))?;
        io.stage(t, "chosen", bytemuck::cast_slice(&out.px))?;
        io.stage(t, "known", &known)?;
        let mut cover = layer.cover;
        let flags = layer.flags;
        drop((layer.mask, layer.cols, layer.labels));
        for v in &mut cover {
            *v = (*v != 0) as u8
        }
        let labels = layer.g.cc(&cover);
        let counts = holes::counts(&labels, &known);
        let support = atlas::support(layer.g, &known, &cover, &flags, &labels, &counts);
        // Bit one marks covered, stock-only pixels so the RoughMet feather
        // also respects UV islands, including at a different output size.
        let mask = layer
            .g
            .map(|i| if support[i] != 0 { 1 } else { cover[i] << 1 });
        io.support(t, &mask)?;
        drop(mask);
        // Without stock, retain the former atlas fill, including its padding.
        if stock.is_none() {
            holes::pull(&mut out, &known);
        }
        io.stage(t, "pull", bytemuck::cast_slice(&out.px))?;
        holes::island(
            &mut out,
            &known,
            &cover,
            f,
            None,
            (&labels, &counts),
            stock.as_ref().map(|_| support.as_slice()),
        )?;
        if let Some(st) = &stock {
            holes::fallback(&mut out, &known, &cover, st, &labels, &counts)
        }
        io.stage(t, "island", bytemuck::cast_slice(&out.px))?;
        times.holes += start.elapsed() - (f.elapsed - elapsed);
        let start = Instant::now();
        let mut surface = parts::Surface {
            t,
            out: &mut out,
            stock: stock.as_ref(),
            known: &known,
            cover: &cover,
            flags: &flags,
        };
        self.finish(&mut surface, io, &labels, &counts)?;
        drop((cover, known, flags, counts));
        if let Some(st) = stock {
            atlas::blend(layer.g, &mut out.px, Some(&st.px), &support, Some(&labels));
        }
        drop((labels, support));
        times.parts += start.elapsed();
        io.save(&texture, Picture::Diffuse(out))
    }
}
impl Prepared {
    pub fn compose(
        self,
        s: &Scene,
        plan: &Plan,
        tex: &mut Skins,
        io: &mut dyn Source,
        model: &dyn Filler,
    ) -> Result<Times> {
        let mut times = self.times;
        let mut f = Repair {
            model,
            elapsed: times.filler,
        };
        let start = Instant::now();
        // Delay joint votes until the layers have been compressed.
        let mut diffuse = if plan.decal.is_none() {
            choose::sample(s, plan)?.diffuse
        } else {
            Vec::new()
        };
        let ctx = group::Context {
            s,
            plan,
            tex,
            hd: spatial::Tree::new(&s.hd, 0..s.hd.len()),
        };
        times.choose += start.elapsed();
        let mut pending = Vec::new();
        let mut maps = self.maps.into_iter();
        let mut valid = Vec::new();
        for (i, t) in plan.textures.iter().enumerate() {
            let start = Instant::now();
            let elapsed = f.elapsed;
            let (layer, stock) = ctx.layer(
                t,
                maps.next().ok_or_else(|| Error::Input(t.name.clone()))?,
                false,
                io,
                &mut f,
            )?;
            times.groups += start.elapsed() - (f.elapsed - elapsed);
            let start = Instant::now();
            if plan.decal.is_some() {
                let off = valid.len();
                valid.extend_from_slice(&layer.bits[1..]);
                let mut layer = layer;
                let painted = std::mem::take(&mut layer.painted);
                pending.push((layer.g, off..valid.len(), layer.store()?, painted));
                times.choose += start.elapsed();
            } else {
                let rank = layer.rank_diffuse(std::mem::take(&mut diffuse[i]), &mut times);
                times.choose += start.elapsed();
                ctx.put(t, (layer, stock), &rank, io, &mut f, &mut times)?;
            }
        }
        if let Some(t) = &plan.decal {
            let start = Instant::now();
            let elapsed = f.elapsed;
            let (decal, _) = ctx.layer(
                t,
                maps.next().ok_or_else(|| Error::Input(t.name.clone()))?,
                true,
                io,
                &mut f,
            )?;
            times.groups += start.elapsed() - (f.elapsed - elapsed);
            let start = Instant::now();
            io.release_projection()?;
            let mut votes = choose::sample(s, plan)?.joint;
            for (i, (g, range, bytes, _)) in pending.iter().enumerate() {
                Layer::restore(bytes, *g)?.collect(&mut votes, Some(i), range.start as u32);
            }
            decal.collect(&mut votes, None, 0);
            let (rank, blocks) = choose::solve(&mut votes, &valid, Some(decal.g), &mut times);
            drop(votes);
            io.stage(t, "blocks", &blocks)?;
            let image = decal.decal(&blocks);
            times.choose += start.elapsed();
            io.save(t, Picture::Decal(image))?;
            for (t, (g, range, bytes, painted)) in plan.textures.iter().zip(pending) {
                let start = Instant::now();
                let mut layer = Layer::restore(&bytes, g)?;
                layer.painted = painted;
                drop(bytes);
                let stock = io.stock(t, g)?;
                times.choose += start.elapsed();
                ctx.put(t, (layer, stock), &rank[range], io, &mut f, &mut times)?
            }
        }
        times.objective /= times.targets.max(1) as f64;
        let start = Instant::now();
        if !plan.details.is_empty() {
            for t in tex.iter_mut().flatten() {
                t.swap_clean();
            }
        }
        let details = group::Context {
            s,
            plan,
            tex,
            hd: spatial::Tree::new(&[], []),
        };
        for d in &plan.details {
            details.detail(d, io)?
        }
        if !plan.details.is_empty() {
            for t in tex.iter_mut().flatten() {
                t.swap_clean();
            }
        }
        times.detail = start.elapsed();
        times.filler = f.elapsed;
        Ok(times)
    }
}
mod parts;

#[test]
fn decal_ranking_and_output_need_no_diffuse_masks() {
    let g = Grid { w: 2, h: 2 };
    let mut l = Layer {
        g,
        ..Default::default()
    };
    l.allocate_masks(true);
    assert!(l.flags.is_empty() && l.cover.is_empty());
    l.mask.fill(2);
    l.cols[1] = vec![[20, 40, 60]; 4];
    l.components(true);
    assert_eq!(l.decal(&[1]).px, vec![[20, 40, 60, 255]; 4]);
    let mut d = Layer {
        g,
        ..Default::default()
    };
    d.allocate_masks(false);
    assert_eq!(d.mask, [0; 4]);
    assert_eq!(d.flags, [0; 4]);
    assert_eq!(d.cover, [0; 4]);
}
