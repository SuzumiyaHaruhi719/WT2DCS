use super::*;
use crate::{
    finish::{Finish, Layer},
    output::Sheet,
    progress::Progress,
};
use dcs_read::{Inventory, Target, Targets};
use gpu::Card;
use paint::{Grid, Map, Picture, Plan, Scene, Skins, Texture};
use regex::Regex;
use soup::{Mesh, Rgb};
use std::cell::{Cell, RefCell};
use std::io::{Read, Seek};

pub fn scene<'a>(
    d: &'a Mesh,
    w: &'a shape::Placed,
    s: &shape::Surfaces,
    mut control: Vec<bool>,
    below: Mesh,
    buried: Vec<bool>,
    frame: &Value,
) -> Result<Scene<'a>> {
    let (hd, distance) = paint::hinge_cloud(d, &control)?;
    let movable = Regex::new("(?i)slat|flap|aileron|stab|elev|rudder|canard")?;
    let mut objects = d
        .parts
        .iter()
        .map(|n| movable.is_match(n))
        .collect::<Vec<_>>();
    for (&p, &on) in d.part.iter().zip(&control) {
        objects[p as usize] |= on
    }
    for (&p, on) in d.part.iter().zip(&mut control) {
        *on = objects[p as usize]
    }
    let inside = frame["inside"].as_str().map(Regex::new).transpose()?;
    let groups = w
        .mesh
        .parts
        .iter()
        .map(|p| inside.as_ref().is_some_and(|r| r.is_match(p)))
        .collect::<Vec<_>>();
    let mut salience = paint::exposure(d)?;
    for (v, s) in salience.iter_mut().zip(&s.sal) {
        *v *= s
    }
    Ok(Scene {
        dcs: d,
        wt: &w.mesh,
        normal: &w.n,
        open: w.open.iter().map(|x| [x[0], x[1]]).collect(),
        inside: w.mesh.part.iter().map(|&p| groups[p as usize]).collect(),
        group: s.group.clone(),
        salience,
        control,
        hd,
        distance,
        below,
        buried,
    })
}

pub fn plan(
    frame: &Value,
    opts: &Value,
    tg: &Targets,
    inv: &Inventory,
    wt: &Mesh,
    skins: &Skins,
) -> Result<Plan> {
    let mut plan: Plan = serde_json::from_value(frame.clone())?;
    let extra: Plan = serde_json::from_value(opts.clone())?;
    plan.touch = extra.touch;
    plan.retint = extra.retint;
    if let Some(v) = extra.tint {
        plan.tint.get_or_insert_default().extend(v)
    }
    if let Some(v) = extra.flat {
        plan.flat.get_or_insert_default().extend(v)
    }
    plan.samples = 3_000_000;
    let store = shape::store_pattern()?;
    plan.stores = wt
        .mats
        .iter()
        .enumerate()
        .filter_map(|(i, m)| (skins[i].is_none() && store.is_match(m)).then_some(i))
        .collect();
    for t in &tg.textures {
        let texture = Texture {
            name: t.out.clone(),
            materials: t.materials.clone(),
        };
        if t.skin {
            plan.textures.push(texture)
        } else if let Some(src) = &t.stock {
            plan.details.push(paint::Detail {
                texture,
                opaque: t
                    .materials
                    .iter()
                    .all(|m| inv.get(m).is_none_or(|v| v.blending == 0)),
                alpha: src.has_alpha()?,
            })
        }
    }
    Ok(plan)
}
pub fn stock(t: &Target, g: Grid) -> Result<Option<Rgb>> {
    let Some(src) = &t.stock else { return Ok(None) };
    let im = wt_read::correct(src.read()?, 0, &[]);
    if im.width as usize == g.w && im.height as usize == g.h {
        return Ok(Some(im));
    }
    let old = image::RgbImage::from_raw(im.width, im.height, bytemuck::allocation::cast_vec(im.px))
        .ok_or("Bad stock image")?;
    let resized = image::imageops::resize(
        &old,
        g.w as u32,
        g.h as u32,
        image::imageops::FilterType::Triangle,
    );
    Ok(Some(Rgb {
        width: g.w as u32,
        height: g.h as u32,
        px: bytemuck::allocation::cast_vec(resized.into_raw()),
    }))
}
// Keep model weights and tile scratch only while a texture uses the filler.
// The next projection needs room for the full set of surface samples.
struct Filler<'a> {
    card: Option<&'a Card>,
    model: &'a Path,
    net: RefCell<Option<fill::Lama>>,
}
impl paint::Filler for Filler<'_> {
    fn inpaint(&self, img: &mut Rgb, mask: &[u8], pad: usize) -> paint::Result<()> {
        let mut net = self.net.borrow_mut();
        let lama = if let Some(lama) = net.as_ref() {
            lama
        } else {
            let pair = self.card.map(|c| (&c.device, &c.queue));
            net.insert(fill::Lama::load(
                self.model,
                pair.as_ref().map(|c| c as &dyn fill::Card),
            )?)
        };
        Ok(lama.inpaint(img, mask, pad)?)
    }
}
// The second pass needs the same rows and bleed margin, but not openness.
// Spool each group separately so composing it immediately frees its disk space.
struct Projection {
    file: fs::File,
    size: Grid,
    rows: usize,
    sure: usize,
    rim: usize,
}
impl Projection {
    fn save(m: &Map) -> io::Result<Self> {
        let mut file = tempfile::tempfile()?;
        for bytes in [
            bytemuck::cast_slice::<_, u8>(&m.px),
            bytemuck::cast_slice(&m.tri),
            bytemuck::cast_slice(&m.b),
            bytemuck::cast_slice(&m.wt),
            bytemuck::cast_slice(&m.w),
            bytemuck::cast_slice(&m.sure),
            bytemuck::cast_slice(&m.rim),
        ] {
            file.write_all(bytes)?;
        }
        Ok(Self {
            file,
            size: m.size,
            rows: m.px.len(),
            sure: m.sure.len(),
            rim: m.rim.len(),
        })
    }
    fn read(mut self) -> io::Result<Map> {
        fn read<T: bytemuck::Pod>(file: &mut fs::File, len: usize) -> io::Result<Vec<T>> {
            let mut v = vec![T::zeroed(); len];
            file.read_exact(bytemuck::cast_slice_mut(&mut v))?;
            Ok(v)
        }
        let file = &mut self.file;
        file.rewind()?;
        Ok(Map {
            size: self.size,
            px: read(file, self.rows)?,
            tri: read(file, self.rows)?,
            b: read(file, self.rows)?,
            wt: read(file, self.rows)?,
            w: read(file, self.rows)?,
            sure: read(file, self.sure)?,
            rim: read(file, self.rim)?,
            openness: Vec::new(),
        })
    }
}

struct Input<'a> {
    filler: &'a Filler<'a>,
    targets: &'a Targets,
    proj: RefCell<Option<project::Projector<'a>>>,
    d: &'a Mesh,
    surf: &'a shape::Surfaces,
    salience: &'a [f32],
    wt: &'a shape::Placed,
    cache: RefCell<Option<(String, project::Texture<'a>)>>,
    projected: RefCell<BTreeMap<(String, usize), Projection>>,
    sheets: Vec<(Sheet, Vec<u8>)>,
    finish: RefCell<Finish>,
    progress: &'a mut Progress,
    count: Cell<usize>,
    groups: usize,
    pictures: usize,
}
fn invalid(e: impl ToString) -> paint::Error {
    paint::Error::Input(e.to_string())
}
fn project_error(e: project::Error) -> paint::Error {
    if let project::Error::Gpu(g) = e {
        paint::Error::Gpu(g)
    } else {
        invalid(e)
    }
}
impl Input<'_> {
    fn read_map(
        &self,
        t: &Texture,
        group: Option<usize>,
        surface: bool,
    ) -> paint::Result<Option<Map>> {
        let p = self;
        let mut cache = self.cache.borrow_mut();
        if cache.as_ref().is_none_or(|(name, _)| *name != t.name) {
            let decal = t.name == "decal";
            let size = if decal {
                [4096, 4096]
            } else {
                let a = self
                    .targets
                    .textures
                    .iter()
                    .find(|x| x.out == t.name)
                    .ok_or_else(|| invalid(&t.name))?;
                [a.w, a.h]
            };
            let tex = if !decal && !surface && group.is_some() {
                project::Texture::skin(p.d, p.surf, &t.materials, size, p.salience)
            } else {
                project::Texture::new(p.d, p.surf, &t.materials, size, decal, group.is_some())
            }
            .map_err(project_error)?;
            *cache = Some((t.name.clone(), tex))
        }
        let (_, tex) = cache.as_ref().ok_or_else(|| invalid(&t.name))?;
        let group = group.map(|g| g as u8);
        if !tex
            .ids
            .iter()
            .any(|&i| group.is_none_or(|g| p.surf.group[i] == g))
        {
            return Ok(None);
        }
        if let Some(c) = self.filler.card {
            self.filler.net.take();
            // The detail pass only rasterizes the DCS surface.
            if surface && self.proj.take().is_some() {
                c.wait()?;
            }
        }
        let [w, h] = tex.size;
        let mut m = Map {
            size: Grid {
                w: w as usize,
                h: h as usize,
            },
            ..Default::default()
        };
        if surface {
            let samples = tex.samples(p.d, p.surf, group);
            m.px.reserve_exact(samples.len());
            m.tri.reserve_exact(samples.len());
            m.b.reserve_exact(samples.len());
            for q in samples {
                m.px.push(q.px);
                m.tri.push(q.face);
                m.b.push(q.b.map(|x| (x.clamp(0., 1.) * 65535.).round_ties_even() as u16))
            }
        } else {
            let mut proj = self.proj.borrow_mut();
            let card = self.filler.card;
            let projector = if let Some(q) = proj.as_ref() {
                q
            } else {
                let dcs = shape::Cast::new(card, &p.d.p, &p.d.hidden)?;
                proj.insert(
                    project::Projector::new(card, p.d, p.surf, p.wt, dcs).map_err(project_error)?,
                )
            };
            let mut map = projector.bake(tex, group).map_err(project_error)?;
            if t.name != "decal" {
                if group.is_some() {
                    projector.refine(&mut map, tex).map_err(project_error)?;
                }
                self.finish
                    .borrow_mut()
                    .add(&t.name, tex.size, &map.rows, &p.wt.mesh)
            }
            let n = map.rows.len();
            // Expanded paint rows of large groups share the commit budget with
            // device geometry. Release the latter before expanding the former.
            if let Some(c) = card
                && n >= 6_400_000
            {
                proj.take();
                c.wait()?;
            }
            let atlas = map.rim(false);
            m.rim = atlas
                .image
                .iter()
                .enumerate()
                .filter_map(|(i, &j)| (j < n as u32).then_some([i as u32, j]))
                .collect();
            drop(atlas);
            m.px.reserve_exact(n);
            m.tri.reserve_exact(n);
            m.b.reserve_exact(n);
            m.wt.reserve_exact(n);
            m.w.reserve_exact(n);
            for (i, x) in map.rows.into_iter().enumerate() {
                m.px.push(x.px);
                m.tri.push(x.tri);
                m.b.push(x.b);
                m.wt.push(x.wt as i32);
                m.w.push(x.w);
                if x.sure {
                    m.sure.push(i as u32)
                }
                let v = x.open.to_f32();
                if v >= 0. {
                    m.openness.push((i as u32, v))
                }
            }
        }
        Ok(Some(m))
    }
}
impl paint::Source for Input<'_> {
    fn enclosed(&self, i: usize) -> bool {
        self.salience[i] <= 0.1 * self.surf.sal[i]
    }
    fn map(&self, t: &Texture, group: Option<usize>) -> paint::Result<Option<Map>> {
        let Some(k) = group else {
            return self.read_map(t, group, false);
        };
        let key = (t.name.clone(), k);
        if self.count.get() < self.groups {
            self.progress.update(self.count.get(), self.groups);
            self.count.set(self.count.get() + 1);
            let map = self.read_map(t, group, false)?;
            // The filler cleans the source images before prepare returns.
            if self.count.get() == self.groups {
                self.release_projection()?;
            }
            // Missing or full temporary storage falls back to projecting again.
            if let Some(m) = &map
                && let Ok(saved) = Projection::save(m)
            {
                self.projected.borrow_mut().insert(key, saved);
            }
            return Ok(map);
        }
        if let Some(saved) = self.projected.borrow_mut().remove(&key) {
            if self.filler.card.is_some() {
                self.filler.net.take();
            }
            if let Ok(map) = saved.read() {
                return Ok(Some(map));
            }
        }
        self.read_map(t, group, false)
    }
    fn surface(&self, t: &Texture, group: Option<usize>) -> paint::Result<Option<Map>> {
        self.read_map(t, group, true)
    }
    fn release_projection(&self) -> paint::Result<()> {
        self.filler.net.take();
        self.proj.take();
        self.cache.take();
        if let Some(c) = self.filler.card {
            c.wait()?;
        }
        Ok(())
    }
    fn stock(&self, t: &Texture, g: Grid) -> paint::Result<Option<Rgb>> {
        match self.targets.textures.iter().find(|x| x.out == t.name) {
            Some(a) => stock(a, g).map_err(invalid),
            None => Ok(None),
        }
    }
    fn support(&mut self, t: &Texture, mask: &[u8]) -> paint::Result<()> {
        self.finish
            .get_mut()
            .support(&t.name, mask)
            .map_err(invalid)
    }
    fn save(&mut self, t: &Texture, image: Picture) -> paint::Result<()> {
        let (rgb, alpha) = match image {
            Picture::Diffuse(p) => (p, None),
            Picture::Decal(p) => {
                let alpha = p.px.iter().map(|v| v[3]).collect();
                (wt_read::correct(p, 0, &[]), Some(alpha))
            }
        };
        // Keep completed pictures losslessly packed until projection is gone.
        let mut packed = zstd::bulk::compress(rgb.px.as_flattened(), 1)?;
        packed.shrink_to_fit();
        self.sheets.push((
            Sheet {
                name: t.name.clone(),
                materials: t.materials.clone(),
                rgb: Rgb {
                    width: rgb.width,
                    height: rgb.height,
                    px: Vec::new(),
                },
                alpha,
            },
            packed,
        ));
        self.progress.update(self.sheets.len(), self.pictures);
        Ok(())
    }
}

pub struct Paint<'a> {
    pub card: Option<&'a Card>,
    pub targets: &'a Targets,
    pub proj: project::Projector<'a>,
    pub model: &'a Path,
}
impl Paint<'_> {
    pub fn run(
        self,
        scene: &Scene,
        mut plan: Plan,
        skins: &mut Skins,
        finish: Finish,
        progress: &mut Progress,
    ) -> Result<(Vec<Sheet>, Vec<Layer>)> {
        let p = &self.proj;
        if !self.targets.decal.is_empty()
            && !project::Texture::new(p.d, p.surf, &self.targets.decal, [4096, 4096], true, true)?
                .ids
                .is_empty()
        {
            plan.decal = Some(Texture {
                name: "decal".into(),
                materials: self.targets.decal.clone(),
            });
        }
        let n = plan.textures.len() + usize::from(plan.decal.is_some());
        let lama = Filler {
            card: self.card,
            model: self.model,
            net: RefCell::new(None),
        };
        let mut io = Input {
            filler: &lama,
            targets: self.targets,
            d: p.d,
            surf: p.surf,
            salience: &scene.salience,
            wt: p.wt,
            proj: RefCell::new(Some(self.proj)),
            cache: RefCell::new(None),
            projected: RefCell::default(),
            finish: RefCell::new(finish),
            progress,
            sheets: Vec::new(),
            count: Cell::new(0),
            groups: n * 4,
            pictures: n + plan.details.len(),
        };
        io.progress.next("project");
        let prepared = paint::prepare(scene, &plan, skins, &io, &lama)?;
        lama.net.take();
        io.finish.get_mut().close();
        io.progress.next("paint");
        let times = prepared.compose(scene, &plan, skins, &mut io, &lama)?;
        eprintln!("{times:?}");
        drop((io.proj, io.cache));
        lama.net.take();
        io.sheets.sort_by_key(|(s, _)| {
            plan.textures
                .iter()
                .chain(&plan.decal)
                .chain(plan.details.iter().map(|d| &d.texture))
                .position(|t| t.name == s.name)
        });
        let mut layers = io.finish.into_inner().into_layers();
        layers.retain(|l| io.sheets.iter().any(|(s, _)| s.name == l.name));
        let sheets: Result<Vec<Sheet>> = io
            .sheets
            .into_iter()
            .map(|(mut s, bytes)| {
                let n = (s.rgb.width * s.rgb.height) as usize;
                let pixels = zstd::bulk::decompress(&bytes, n * 3)?;
                if pixels.len() != n * 3 {
                    return Err("Incomplete image".into());
                }
                s.rgb.px = bytemuck::allocation::cast_vec(pixels);
                Ok(s)
            })
            .collect();
        Ok((sheets?, layers))
    }
}

#[test]
fn projected_group_round_trip() -> io::Result<()> {
    let map = Map {
        size: Grid { w: 4, h: 2 },
        px: vec![0, 3],
        tri: vec![7, 11],
        b: vec![[8, 13], [3, 4]],
        wt: vec![-1, 23],
        w: vec![[0, 0], [65534, 1]],
        sure: vec![1],
        rim: vec![[1, 0], [2, 1], [4, 0]],
        openness: vec![(0, 0.5)],
    };
    let restored = Projection::save(&map)?.read()?;
    assert_eq!(restored.size.len(), 8);
    assert_eq!(restored.px, map.px);
    assert_eq!(restored.tri, map.tri);
    assert_eq!(restored.b, map.b);
    assert_eq!(restored.wt, map.wt);
    assert_eq!(restored.w, map.w);
    assert_eq!(restored.sure, map.sure);
    assert_eq!(restored.rim, map.rim);
    assert!(restored.openness.is_empty());
    Ok(())
}
