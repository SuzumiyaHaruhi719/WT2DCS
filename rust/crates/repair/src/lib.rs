//! Repair a finished DCS skin before compression. A cell is a 2x2 square of texels.
mod compact;
mod guard;
pub mod judge;
mod mask;
mod model;
mod patch;
mod views;

use glam::Vec3;
use gpu::Card;
use judge::Forest;
use model::*;
use soup::Mesh;

pub type Pixel = [u8; 3];
fn delta(a: Pixel, b: Pixel) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
}
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Rays(#[from] gpu::Error),
    #[error("Restore the judge.npz bundled with the converter: {0}")]
    Forest(#[from] std::io::Error),
    #[error("Check the model and texture assignments: {0}")]
    Input(&'static str),
    #[error("Could not read a DCS stock texture: {0}")]
    Stock(String),
}
type Result<T> = std::result::Result<T, Error>;
#[derive(Clone, Copy)]
pub struct Image<'a> {
    pub width: usize,
    pub height: usize,
    pub pixels: &'a [Pixel],
}
impl<'a> From<&'a soup::Rgb> for Image<'a> {
    fn from(p: &'a soup::Rgb) -> Self {
        Self {
            width: p.width as usize,
            height: p.height as usize,
            pixels: &p.px,
        }
    }
}
pub struct Texture<'a> {
    pub width: usize,
    pub height: usize,
    pub pixels: &'a mut [Pixel],
    pub stock: Option<Image<'a>>,
    /// Set only for the decal sheet. The opacity is never modified.
    pub alpha: Option<&'a [u8]>,
}
#[derive(Clone, Copy, Default)]
pub struct Material {
    pub texture: Option<usize>,
    pub blank: bool,
    pub decal: bool,
}
pub struct Model<'a> {
    pub mesh: &'a Mesh,
    /// One entry per material. Hidden materials and store groups are handled here.
    pub materials: &'a [Material],
    pub double_sided: bool,
}
#[derive(Debug)]
pub struct Repair {
    pub round: u8,
    pub texture: usize,
    pub place: Vec3,
    pub view: Vec3,
    pub before: f32,
    pub after: f32,
    pub chance: f32,
    pub texels: usize,
}
const NONE: u32 = u32::MAX;
/// Observed before applying a round. The three panels and pixel indices are
/// borrowed only for this callback, so production callers can discard them.
pub struct Decision<'a> {
    pub repair: &'a Repair,
    pub accepted: bool,
    pub near: bool,
    pub features: &'a [f32; 35],
    pub scores: [views::Scores; 2],
    pub panels: &'a [Vec<Pixel>; 3],
    pub changes: &'a [patch::Change],
}
pub const DEFAULT_ROUNDS: [usize; 2] = [3, 2];

pub fn improve(
    card: Option<&Card>,
    wt: Model,
    paints: &[Image],
    dcs: Model,
    pics: &mut [Texture],
    observe: impl FnMut(Decision),
) -> Result<Vec<Repair>> {
    improve_with_stock(card, wt, paints, dcs, pics, |_| Ok(None), observe)
}

/// Decode one stock sheet when building its guard or judging a candidate.
/// The original textures can otherwise occupy as much space as the completed set.
pub fn improve_with_stock(
    card: Option<&Card>,
    wt: Model,
    paints: &[Image],
    dcs: Model,
    pics: &mut [Texture],
    load: impl FnMut(usize) -> Result<Option<soup::Rgb>>,
    observe: impl FnMut(Decision),
) -> Result<Vec<Repair>> {
    improve_with_progress(
        card,
        wt,
        paints,
        dcs,
        pics,
        DEFAULT_ROUNDS,
        load,
        observe,
        |_| {},
    )
}

#[allow(clippy::too_many_arguments)]
pub fn improve_rounds(
    card: Option<&Card>,
    wt: Model,
    paints: &[Image],
    dcs: Model,
    pics: &mut [Texture],
    rounds: usize,
    close: usize,
    load: impl FnMut(usize) -> Result<Option<soup::Rgb>>,
    observe: impl FnMut(Decision),
) -> Result<Vec<Repair>> {
    improve_with_progress(
        card,
        wt,
        paints,
        dcs,
        pics,
        [rounds, close],
        load,
        observe,
        |_| {},
    )
}

/// Report the completed fraction of the search, including rounds skipped on convergence.
#[allow(clippy::too_many_arguments)]
pub fn improve_with_progress(
    card: Option<&Card>,
    wt: Model,
    paints: &[Image],
    dcs: Model,
    pics: &mut [Texture],
    [rounds, close]: [usize; 2],
    mut load: impl FnMut(usize) -> Result<Option<soup::Rgb>>,
    mut observe: impl FnMut(Decision),
    mut progress: impl FnMut(f64),
) -> Result<Vec<Repair>> {
    if pics.is_empty() {
        return Ok(Vec::new());
    }
    if paints.iter().any(|a| !a.valid())
        || pics.len() > 255
        || pics.iter().filter(|p| p.alpha.is_some()).count() > 1
    {
        return Err(Error::Input(
            "use valid RGB images and at most one decal sheet",
        ));
    }
    let mut load = |i: usize| {
        let image = load(i)?;
        if image.as_ref().is_some_and(|p| !Image::from(p).valid()) {
            return Err(Error::Input("invalid stock texture dimensions"));
        }
        Ok(image)
    };
    let forests = [Forest::load()?, Forest::load_near()?];
    let layout = layouts(pics)?;
    let n = layout.iter().map(|l| l.cells()).sum();
    let wt = Surface::new(&wt, paints.len(), None, true, card)?;
    progress(0.01);
    let dcs = Surface::new(
        &dcs,
        pics.len(),
        pics.iter().position(|p| p.alpha.is_some()),
        false,
        card,
    )?;
    let mut sheets = [None, None];
    let mut done = Vec::new();
    let mut guards: Vec<_> = pics
        .iter()
        .zip(&layout)
        .enumerate()
        .map(|(i, (p, &l))| {
            progress(0.02 + 0.08 * i as f64 / pics.len() as f64);
            let rgb = load(i)?;
            Ok(guard::guard(
                p,
                l,
                p.stock.or_else(|| rgb.as_ref().map(Image::from)),
            ))
        })
        .collect::<Result<_>>()?;
    progress(0.1);
    let total = rounds as f64 + close as f64;
    let mut round = 0u8;
    for (near, most) in [(false, rounds), (true, close)] {
        if most == 0 {
            continue;
        }
        let mut views = views::Views::new(dcs.bounds, near);
        let mut previous = None;
        for step_idx in 0..most {
            let index = if near { rounds as f64 } else { 0. } + step_idx as f64;
            let mut report = |part: f64| progress(0.1 + 0.9 * ((index + part) / total));
            let current_round = round;
            round = round.saturating_add(1);
            macro_rules! input {
                () => {
                    views::Input {
                        wt: &wt,
                        dcs: &dcs,
                        paints,
                        pics,
                        layout: &layout,
                        guards: &guards,
                    }
                };
            }
            if step_idx == 0
                && let Some(c) = card
            {
                views.upload(c, &input!())?
            }
            let votes = views.vote(&input!(), n, previous.take(), |x| report(x * 0.5))?;
            let mut labels = views::Labels::new(n);
            let patches = patch::repaint(&input!(), &votes, &mut labels, &mut sheets, |x| {
                report(0.5 + x * 0.1)
            })?;
            if patches.len() == 1 {
                break;
            }
            let before = views.score(&input!(), &labels, patches.len(), |x| {
                report(0.6 + x * 0.12)
            })?;
            for p in &patches {
                p.apply(pics, true)
            }
            let result = views.score(&input!(), &labels, patches.len(), |x| {
                report(0.72 + x * 0.12)
            });
            for p in &patches {
                p.apply(pics, false)
            }
            let after = result?;
            let mut candidates: Vec<_> = (1..patches.len())
                .filter_map(|i| {
                    if patches[i].changes.is_empty() {
                        return None;
                    }
                    let (k, sure) = patch::fine(&before[i], &after[i], near)?;
                    Some((i, before[i][k], after[i][k], sure))
                })
                .collect();
            candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut take = Vec::new();
            let count = candidates.len();
            for (j, (i, b, a, sure)) in candidates.into_iter().enumerate() {
                report(0.84 + 0.1 * j as f64 / count as f64);
                let patch = &patches[i];
                let texture = patch.texture;
                let p = &pics[texture];
                let rgb = load(texture)?;
                let own = p
                    .stock
                    .or_else(|| rgb.as_ref().map(Image::from))
                    .map_or([0.; 4], |s| {
                        judge::own(
                            patch
                                .changes
                                .iter()
                                .map(|c| (c.was, guard::stock(p, s, c.at))),
                        )
                    });
                drop(rgb);
                let (side, place, size) = patch.location(&dcs, &votes);
                let d = dirs()[side];
                let (r, u) = axes(d);
                let span = (size as f64 * 3.).clamp(0.35, 2.);
                let cam = camera(
                    d,
                    place.as_dvec3() - d * 30. - (r + u) * (span / 2.),
                    span / 200.,
                    200,
                    200,
                );
                let mut panels = [const { Vec::new() }; 3];
                let none = |h: gpu::Hit| if h.found() { [90, 51, 113] } else { [128; 3] };
                let flipped = |i: usize| (199 - i / 200) * 200 + i % 200;
                let wt_hits = wt.camera(cam)?;
                let hits = dcs.camera(cam)?;
                for i in 0..40000 {
                    let h = wt_hits[flipped(i)];
                    panels[0].push(wt.paint(paints, h, false).unwrap_or_else(|| none(h)));
                }
                for j in [1, 2] {
                    if j == 2 {
                        patch.apply(pics, true)
                    }
                    for i in 0..40000 {
                        let h = hits[flipped(i)];
                        panels[j].push(dcs.locate(pics, h).map_or_else(
                            || none(h),
                            |(k, x, y)| pics[k].pixels[y * pics[k].width + x],
                        ));
                    }
                }
                patch.apply(pics, false);
                let f = judge::features(
                    panels.each_ref().map(Vec::as_slice),
                    &judge::Proposal {
                        before: b,
                        after: a,
                        size,
                        sure,
                        own,
                    },
                );
                let chance = forests[usize::from(near)].chance(&f);
                let accepted = judge::accept(&f, chance, near);
                let repair = Repair {
                    round: current_round,
                    texture,
                    place,
                    view: d.as_vec3(),
                    before: b,
                    after: a,
                    chance,
                    texels: patch.changes.len(),
                };
                observe(Decision {
                    repair: &repair,
                    accepted,
                    near,
                    features: &f,
                    scores: [before[i], after[i]],
                    panels: &panels,
                    changes: &patch.changes,
                });
                if accepted {
                    done.push(repair);
                    take.push(i)
                }
            }
            if take.is_empty() {
                break;
            }
            let mut changed = vec![false; pics.len()];
            let mut cells = vec![0u32; n.div_ceil(32)];
            for i in take {
                patches[i].apply(pics, true);
                changed[patches[i].texture] = true;
                for c in &patches[i].changes {
                    cells[c.cell / 32] |= 1 << (c.cell % 32)
                }
            }
            if step_idx + 1 < most || (!near && close > 0) {
                for (i, &yes) in changed.iter().enumerate() {
                    if !yes {
                        continue;
                    }
                    report(0.94 + 0.06 * i as f64 / pics.len() as f64);
                    let rgb = load(i)?;
                    let Some(stock) = pics[i].stock.or_else(|| rgb.as_ref().map(Image::from))
                    else {
                        continue;
                    };
                    let l = layout[i];
                    let next = guard::guard(&pics[i], l, Some(stock));
                    for j in 0..l.cells() {
                        if next.at(j) != guards[i].at(j) {
                            let k = j + l.base as usize;
                            cells[k / 32] |= 1 << (k % 32);
                        }
                    }
                    guards[i] = next
                }
                if step_idx + 1 < most && card.is_some() {
                    previous = Some((votes, cells))
                }
            }
        }
        drop(views);
        if let Some(c) = card {
            c.wait()?;
        }
    }
    progress(1.);
    Ok(done)
}
#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec2;
    #[test]
    fn wrong_patch_and_stock_vent() -> Result<()> {
        let uv = vec![
            [Vec2::ZERO, Vec2::X, Vec2::ONE],
            [Vec2::ZERO, Vec2::ONE, Vec2::Y],
        ];
        let mesh = Mesh {
            p: uv.iter().map(|a| a.map(|p| p.extend(0.))).collect(),
            uv,
            mat: vec![0; 2],
            mats: vec!["panel".into()],
            ..Default::default()
        };
        let materials = [Material {
            texture: Some(0),
            ..Default::default()
        }];
        let panel = || Model {
            mesh: &mesh,
            materials: &materials,
            double_sided: true,
        };
        let paint = vec![[95, 135, 165]; 128 * 128];
        let mut stock = vec![[190; 3]; 128 * 128];
        let mut wrong = paint.clone();
        for y in 48..80 {
            for x in 24..48 {
                wrong[y * 128 + x] = [245, 225, 45];
                let i = y * 128 + x + 56;
                if y % 4 == 0 {
                    stock[i] = [20; 3]
                }
                wrong[i] = stock[i];
            }
        }
        let image = |pixels| Image {
            width: 128,
            height: 128,
            pixels,
        };
        let mut steps = vec![];
        let repairs = improve_with_progress(
            None,
            panel(),
            &[image(&paint)],
            panel(),
            &mut [Texture {
                width: 128,
                height: 128,
                pixels: &mut wrong,
                stock: Some(image(&stock)),
                alpha: None,
            }],
            DEFAULT_ROUNDS,
            |_| Ok(None),
            |_| {},
            |x| steps.push(x),
        )?;
        assert!(steps.len() > 18);
        assert!(steps.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(steps.last(), Some(&1.));
        assert!(!repairs.is_empty());
        for y in 48..80 {
            for x in 24..48 {
                let i = y * 128 + x;
                assert_eq!(wrong[i], paint[i]);
                assert_eq!(wrong[i + 56], stock[i + 56]);
            }
        }
        Ok(())
    }
}
