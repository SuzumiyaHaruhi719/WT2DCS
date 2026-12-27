use super::*;
use gpu::Camera;
use mask::Mask;
use rayon::prelude::*;
use std::io::{Read, Seek, Write};

#[derive(Default, Clone, Copy)]
pub struct Vote {
    pub yes: f32,
    pub no: f32,
    pub run: f32,
    best: u32,
}
impl Vote {
    pub fn face(self) -> Option<usize> {
        (self.best != 0).then_some((self.best & 0xffffff) as usize)
    }
    pub fn look(self) -> usize {
        (self.best >> 24 & 31) as usize
    }
}
// Most of the atlas never receives a vote. Store the sums in fixed-size pages
// to avoid doubling the allocation when the next visible region is reached.
pub struct Votes {
    index: Vec<u32>,
    pages: Vec<Vec<Vote>>,
    len: usize,
}
impl Votes {
    fn new(n: usize) -> Self {
        Self {
            index: vec![0; n],
            pages: vec![vec![Vote::default(); 1 << 16]],
            len: 1,
        }
    }
    fn add(&mut self, i: usize) -> &mut Vote {
        if self.index[i] == 0 {
            if self.len & 65535 == 0 {
                self.pages.push(vec![Vote::default(); 1 << 16]);
            }
            self.index[i] = self.len as u32;
            self.len += 1;
        }
        let k = self.index[i] as usize;
        &mut self.pages[k >> 16][k & 65535]
    }
    pub fn get(&self, i: usize) -> Vote {
        let k = self.index[i] as usize;
        self.pages[k >> 16][k & 65535]
    }
}
pub struct Labels {
    bits: Vec<u32>,
    pages: Vec<Option<Box<[u32; 1024]>>>,
}
impl Labels {
    pub fn new(n: usize) -> Self {
        Self {
            bits: vec![0; n.div_ceil(32)],
            pages: vec![None; n.div_ceil(1024)],
        }
    }
    pub fn insert(&mut self, i: usize, label: u32) {
        self.bits[i / 32] |= 1 << (i % 32);
        self.pages[i / 1024].get_or_insert_with(|| Box::new([0; 1024]))[i % 1024] = label
    }
    fn get(&self, i: usize) -> u32 {
        self.pages[i / 1024].as_ref().map_or(0, |a| a[i % 1024])
    }
}
pub type Scores = [f32; 12];

// A record exists only where WT has paint. Keep rows in short runs so that
// the same geometry can be judged again without casting all eighteen views.
#[derive(Default, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Sample {
    wt: Pixel,
    sheet: u8,
    face: u32,
    pixel: u32,
}
impl Sample {
    fn id(self) -> usize {
        self.sheet as usize - 1
    }
    fn cell(self, l: &[Layout]) -> usize {
        let a = l[self.id()];
        let k = self.pixel as usize;
        let (w, h) = (a.w / 2, a.h / 2);
        a.base as usize + (k / a.w / 2).min(h - 1) * w + (k % a.w / 2).min(w - 1)
    }
}
struct Tile {
    cam: Camera,
    look: usize,
    first: usize,
    end: usize,
    cache: Option<Runs>,
    gpu: Option<gpu::wgpu::Buffer>,
    spill: Option<Spill>,
}
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct Run {
    start: u32,
    data: [Sample; 32],
}
struct Runs(Vec<Run>);

// Colours and guards change between rounds, intersections do not. Keep only
// covered runs and recast if the system temporary directory is unavailable.
struct Spill {
    file: std::fs::File,
    count: usize,
    blocks: Vec<u64>,
}
// Group 128 consecutive cells. A shared block still needs the exact test,
// but a disjoint tile can skip both the disk read and the graphics upload.
fn blocks(cells: usize, indices: impl Iterator<Item = usize>) -> Vec<u64> {
    let mut out = vec![0; cells.div_ceil(128 * 64)];
    for cell in indices {
        let k = cell / 128;
        out[k / 64] |= 1 << (k % 64);
    }
    out
}
impl Spill {
    fn save(runs: &Runs, layout: &[Layout]) -> std::io::Result<Self> {
        let mut file = tempfile::tempfile()?;
        file.write_all(bytemuck::cast_slice(&runs.0))?;
        Ok(Self {
            file,
            count: runs.0.len(),
            blocks: blocks(
                layout.iter().map(|l| l.cells()).sum(),
                runs.samples().map(|(_, s)| s.cell(layout)),
            ),
        })
    }
    fn load(&mut self) -> std::io::Result<Runs> {
        self.file.rewind()?;
        let mut runs = vec![<Run as bytemuck::Zeroable>::zeroed(); self.count];
        self.file.read_exact(bytemuck::cast_slice_mut(&mut runs))?;
        Ok(Runs(runs))
    }
}

pub struct Views<'a> {
    compact: Option<compact::Compact<'a>>,
    tiles: Vec<Tile>,
    pub dirs: [Vec3; 18],
    bytes: usize,
    near: bool,
}
impl<'a> Views<'a> {
    pub fn new([lo, hi]: [Vec3; 2], near: bool) -> Self {
        let step = if near { 0.004 } else { 0.005 };
        let halo = if near { 25 } else { 22 };
        let mut tiles = Vec::new();
        for (look, d) in dirs().into_iter().enumerate() {
            let (r, u) = axes(d);
            let a = lo.as_dvec3();
            let b = hi.as_dvec3();
            let proj =
                |v: glam::DVec3| v.max(glam::DVec3::ZERO).dot(a) + v.min(glam::DVec3::ZERO).dot(b);
            let origin = r * proj(r) + u * proj(u) + d * (proj(d) - 1.);
            let dim = |v: glam::DVec3| ((-proj(-v) - proj(v)) / step) as u32 + 1;
            let (w, h) = (dim(r), dim(u));
            // Include the full support of gap closing, erosion and patch opening,
            // and one extra row for the judgement across a tile boundary.
            let rows = (1_048_576 / w).max(64);
            for y in (0..h).step_by(rows as usize) {
                let y0 = y.saturating_sub(halo);
                let y1 = (y + rows).min(h);
                let cam = camera(
                    d,
                    origin + u * (step * y0 as f64),
                    step,
                    w,
                    (y1 + halo).min(h) - y0,
                );
                tiles.push(Tile {
                    cam,
                    look,
                    first: ((y - y0) * w) as usize,
                    end: ((y1 - y0) * w) as usize,
                    cache: None,
                    gpu: None,
                    spill: None,
                });
            }
        }
        Self {
            tiles,
            dirs: dirs().map(|d| d.as_vec3()),
            bytes: 0,
            compact: None,
            near,
        }
    }
}
pub struct Input<'a> {
    pub wt: &'a Surface<'a>,
    pub dcs: &'a Surface<'a>,
    pub paints: &'a [Image<'a>],
    pub pics: &'a [Texture<'a>],
    pub layout: &'a [Layout],
    pub guards: &'a [Mask],
}
impl Tile {
    fn scan(&self, m: &Input) -> Result<Runs> {
        let a = m.wt.camera(self.cam)?;
        let b = m.dcs.camera(self.cam)?;
        let data: Vec<_> = a
            .par_iter()
            .zip(&b)
            .map(|(&x, &y)| {
                let Some(wt) = m.wt.paint(m.paints, x, false) else {
                    return Sample::default();
                };
                if (x.t - y.t).abs() < 0.035
                    && y.found()
                    && m.wt.normals[x.face as usize]
                        .dot(m.dcs.normals[y.face as usize])
                        .abs()
                        > 0.5
                    && let Some((i, u, v)) = m.dcs.locate(m.pics, y)
                {
                    return Sample {
                        wt,
                        sheet: (i + 1) as u8,
                        face: y.face,
                        pixel: (v * m.layout[i].w + u) as u32,
                    };
                }
                Sample {
                    wt,
                    face: NONE,
                    ..Sample::default()
                }
            })
            .collect();
        let mut out = Vec::new();
        for (j, a) in data.chunks(32).enumerate() {
            if a.iter().any(|s| s.sheet != 0 || s.face == NONE) {
                let mut run = Run {
                    start: j as u32 * 32,
                    data: [Sample::default(); 32],
                };
                run.data[..a.len()].copy_from_slice(a);
                out.push(run)
            }
        }
        Ok(Runs(out))
    }
}
impl Runs {
    fn samples(&self) -> impl Iterator<Item = (usize, Sample)> + '_ {
        self.0.iter().flat_map(|r| {
            r.data
                .iter()
                .enumerate()
                .filter(|(_, a)| a.sheet != 0)
                .map(move |(j, &a)| (r.start as usize + j, a))
        })
    }
}
struct View {
    data: Vec<Sample>,
    ok: Mask,
    faint: Mask,
    bad: Mask,
}
fn high(p: Pixel) -> u8 {
    p[0].max(p[1]).max(p[2])
}
fn far(data: &[Sample], i: usize, w: usize, p: Pixel, rs: isize, faint_lim: u8) -> u8 {
    let y = i / w;
    let x = i % w;
    let mut best = 255;
    for dy in -rs..=rs {
        let j = y.saturating_add_signed(dy).min(data.len() / w - 1) * w;
        let r = ((rs * rs + 1 - dy * dy) as usize).isqrt();
        for b in &data[j + x.saturating_sub(r)..=j + (x + r).min(w - 1)] {
            if b.sheet != 0 || b.face == NONE {
                best = best.min(delta(p, b.wt));
                if best < faint_lim {
                    return best;
                }
            }
        }
    }
    best
}
impl View {
    fn make(t: &Tile, r: &Runs, m: &Input, near: bool) -> Self {
        let (rs, faint_lim, bad_lim, gap_r, margin_r) = if near {
            (4, 46, 77, 8, 1)
        } else {
            (3, 25, 41, 6, 2)
        };
        let (w, h) = (t.cam.width as usize, t.cam.height as usize);
        let mut data = vec![Sample::default(); (w * h).next_multiple_of(32)];
        for run in &r.0 {
            let i = run.start as usize;
            data[i..i + 32].copy_from_slice(&run.data)
        }
        data.truncate(w * h);
        let mut ok = Mask::empty(w, h);
        let mut gap = Mask::empty(w, h);
        let mut faint = Mask::empty(w, h);
        let mut bad = Mask::empty(w, h);
        let mut strong = Mask::empty(w, h);
        for (i, a) in r.samples() {
            let id = a.id();
            let now = m.pics[id].pixels[a.pixel as usize];
            if high(a.wt) < 51 && high(now) >= 77 {
                gap.set(i)
            }
            if m.guards[id].at(a.cell(m.layout) - m.layout[id].base as usize) {
                continue;
            }
            ok.set(i);
            let diff = delta(a.wt, now);
            if diff >= faint_lim {
                if diff >= bad_lim {
                    strong.set(i)
                }
                let best = far(&data, i, w, now, rs, faint_lim);
                if best >= faint_lim {
                    faint.set(i)
                }
                if best >= bad_lim {
                    bad.set(i)
                }
            }
        }
        if gap.bits.iter().any(|&x| x != 0) {
            let wide = gap.clone().grow(1).shrink(gap_r).grow(gap_r + 2);
            for j in 0..ok.bits.len() {
                ok.bits[j] &= !gap.bits[j] | wide.bits[j];
                faint.bits[j] &= ok.bits[j];
            }
        }
        let ok = ok.shrink(margin_r);
        for j in 0..ok.bits.len() {
            bad.bits[j] &= ok.bits[j]
        }
        let mut bad = bad.shrink(2).grow(2);
        for j in 0..ok.bits.len() {
            bad.bits[j] &= ok.bits[j] & strong.bits[j]
        }
        Self {
            data,
            ok,
            bad,
            faint,
        }
    }
}
fn worth(d: Vec3) -> f32 {
    if d.z > 0.5 { 0.4 } else { 1. }
}
impl<'a> Views<'a> {
    pub fn upload(&mut self, card: &'a Card, m: &Input) -> Result<()> {
        let cap = self
            .tiles
            .iter()
            .map(|t| (t.cam.width * t.cam.height) as usize)
            .max()
            .unwrap_or_default();
        self.compact = compact::Compact::new(card, m, cap)?;
        Ok(())
    }
    fn visit(
        &mut self,
        m: &Input,
        focus: Option<&gpu::wgpu::Buffer>,
        active: &[u32],
        mut progress: impl FnMut(f64),
        mut f: impl FnMut(&Tile, &Runs),
    ) -> Result<()> {
        let count = self.tiles.len();
        let selected = blocks(
            active.len() * 32,
            active
                .iter()
                .enumerate()
                .filter_map(|(i, &bits)| (bits != 0).then_some(i * 32)),
        );
        for (i, t) in self.tiles.iter_mut().enumerate() {
            progress(i as f64 / count as f64);
            if let Some(r) = &t.cache {
                if !r.0.is_empty() {
                    f(t, r)
                }
                continue;
            }
            if let Some(s) = &t.spill
                && !selected.is_empty()
                && !s.blocks.iter().zip(&selected).any(|(a, b)| a & b != 0)
            {
                continue;
            }
            let saved = t.spill.as_mut().and_then(|s| s.load().ok());
            if focus.is_none()
                && let Some(r) = &saved
            {
                f(t, r);
                continue;
            }
            if let Some(c) = &mut self.compact {
                let temp;
                let b = if let Some(ref b) = t.gpu {
                    b
                } else if let Some(r) = saved {
                    temp = c.card.storage(&r.0)?;
                    &temp
                } else {
                    let Some(buffer) = c.scan(m, t.cam)? else {
                        t.cache = Some(Runs(vec![]));
                        continue;
                    };
                    if buffer.size() <= c.budget {
                        c.budget -= buffer.size();
                        t.gpu.insert(buffer)
                    } else {
                        temp = buffer;
                        &temp
                    }
                };
                let small;
                let b = if let Some(mask) = focus {
                    let Some(v) = c.focus(b, t.cam, mask)? else {
                        continue;
                    };
                    small = v;
                    &small
                } else {
                    b
                };
                let mut data = c.card.read::<Run>(b)?;
                data.sort_unstable_by_key(|a| a.start);
                let data = Runs(data);
                if t.gpu.is_none() && focus.is_none() {
                    t.spill = Spill::save(&data, m.layout).ok();
                }
                f(t, &data);
            } else {
                let r = t.scan(m)?;
                if !r.0.is_empty() {
                    f(t, &r)
                }
                let size = r.0.capacity() * size_of::<Run>();
                if self.bytes + size
                    <= (320usize << 20)
                        .saturating_sub(m.pics.iter().map(|p| p.pixels.len() * 3).sum())
                {
                    t.cache = Some(r);
                    self.bytes += size;
                } else {
                    t.spill = Spill::save(&r, m.layout).ok();
                }
            }
        }
        Ok(())
    }
    fn filter(&self, active: &[u32]) -> Result<Option<gpu::wgpu::Buffer>> {
        match &self.compact {
            Some(c) if active.len() as u64 * 4 <= c.card.limits.max_storage_buffer_binding_size => {
                Ok(Some(c.card.storage(active)?))
            }
            _ => Ok(None),
        }
    }
    pub fn vote(
        &mut self,
        m: &Input,
        n: usize,
        previous: Option<(Votes, Vec<u32>)>,
        mut progress: impl FnMut(f64),
    ) -> Result<Votes> {
        let mut dirty = Vec::<u32>::new();
        let mut votes = if let Some((mut v, changed)) = previous
            && let Some(filter) = self.filter(&changed)?
        {
            // A guard or colour change affects votes in the neighbouring camera
            // pixels. Recount the corresponding cells in *all* views.
            dirty = vec![0; changed.len()];
            self.visit(
                m,
                Some(&filter),
                &changed,
                |x| progress(x * 0.3),
                |_, r| {
                    for (_, s) in r.samples() {
                        let k = s.cell(m.layout);
                        dirty[k / 32] |= 1 << (k % 32);
                    }
                },
            )?;
            for (i, &bits) in dirty.iter().enumerate() {
                let mut x = bits;
                while x != 0 {
                    let k = v.index[i * 32 + x.trailing_zeros() as usize] as usize;
                    v.pages[k >> 16][k & 65535] = Vote::default();
                    x &= x - 1;
                }
            }
            v
        } else {
            Votes::new(n)
        };
        let focus = if dirty.is_empty() {
            None
        } else {
            self.filter(&dirty)?
        };
        let dirs = self.dirs;
        let near = self.near;
        let offset = if dirty.is_empty() { 0. } else { 0.3 };
        self.visit(
            m,
            focus.as_ref(),
            &dirty,
            |x| progress(offset + (1. - offset) * x),
            |t, r| {
                let v = View::make(t, r, m, near);
                let d = dirs[t.look];
                for (i, a) in r.samples() {
                    if !(t.first..t.end).contains(&i) {
                        continue;
                    }
                    let cos = m.dcs.normals[a.face as usize].dot(d).abs();
                    if cos <= 0.5 {
                        continue;
                    }
                    let w = cos * cos * worth(d);
                    let faint = v.faint.at(i);
                    let bad = v.bad.at(i);
                    if !faint && !v.ok.at(i) {
                        continue;
                    }
                    let cell = a.cell(m.layout);
                    if !dirty.is_empty() && dirty[cell / 32] >> (cell % 32) & 1 == 0 {
                        continue;
                    }
                    let s = votes.add(cell);
                    if faint {
                        s.run += w
                    }
                    let rank = if bad {
                        s.yes += w;
                        3
                    } else if faint {
                        2
                    } else {
                        s.no += w;
                        1
                    };
                    let prev = s.best >> 29;
                    if rank > prev
                        || rank == prev && {
                            let u = dirs[s.look()];
                            let c = m.dcs.normals[(s.best & 0xffffff) as usize].dot(u);
                            w > c * c * worth(u)
                        }
                    {
                        s.best = a.face | ((t.look as u32) << 24) | (rank << 29)
                    }
                }
            },
        )?;
        Ok(votes)
    }
    pub fn score(
        &mut self,
        m: &Input,
        labels: &Labels,
        count: usize,
        progress: impl FnMut(f64),
    ) -> Result<Vec<Scores>> {
        let mut out = vec![[0.; 12]; count];
        let mut one = vec![[0.; 6]; count];
        let mut look = 0;
        let dirs = self.dirs;
        let mut flush = |k: usize, one: &mut Vec<[f32; 6]>| {
            for (a, b) in out.iter_mut().zip(one.iter_mut()) {
                for j in 0..6 {
                    a[j] += b[j];
                    a[6 + j] += b[j] * worth(dirs[k]);
                    b[j] = 0.
                }
            }
        };
        let filter = self.filter(&labels.bits)?;
        let near = self.near;
        self.visit(m, filter.as_ref(), &labels.bits, progress, |t, r| {
            if t.look != look {
                flush(look, &mut one);
                look = t.look
            }
            let label = |s: Sample| labels.get(s.cell(m.layout)) as usize;
            if !r.samples().any(|(_, s)| label(s) > 0) {
                return;
            }
            let v = View::make(t, r, m, near);
            let width = t.cam.width as usize;
            let pixel = |s: Sample| m.pics[s.id()].pixels[s.pixel as usize];
            for (i, a) in r.samples() {
                if !(t.first..t.end).contains(&i) || !v.ok.at(i) {
                    continue;
                }
                let w = m.dcs.normals[a.face as usize].dot(dirs[look]).abs();
                if w <= 0.5 {
                    continue;
                }
                let k = label(a);
                if k != 0 {
                    if v.bad.at(i) {
                        one[k][0] += w
                    }
                    one[k][3] += difference(a.wt, pixel(a)) * w;
                }
                for dist in [1, width] {
                    if i < dist || dist == 1 && i % width == 0 || !v.ok.at(i - dist) {
                        continue;
                    }
                    let b = v.data[i - dist];
                    let j = label(b);
                    if j == 0 && k == 0 {
                        continue;
                    }
                    let u = if j == k { 1 } else { 4 };
                    one[k.max(j)][u] += difference(pixel(a), pixel(b)) * w;
                    one[k.max(j)][u + 1] += difference(a.wt, b.wt) * w;
                }
            }
        })?;
        flush(look, &mut one);
        let step = if self.near { 0.004 } else { 0.005 };
        for a in &mut out {
            for x in a {
                *x = *x * step * step
            }
        }
        Ok(out)
    }
}
fn difference(a: Pixel, b: Pixel) -> f32 {
    a.into_iter()
        .zip(b)
        .map(|(x, y)| {
            let f = |v| half::f16::from_f32(v as f32 / 255.);
            (f(x) - f(y)).to_f32().abs()
        })
        .fold(0., f32::max)
}

#[test]
fn covered_runs_can_be_revisited() -> std::io::Result<()> {
    let mut run = Run {
        start: 64,
        data: [Sample::default(); 32],
    };
    run.data[13].pixel = 111;
    run.data[13].sheet = 1;
    let mut spill = Spill::save(
        &Runs(vec![run]),
        &[Layout {
            w: 128,
            h: 128,
            base: 0,
        }],
    )?;
    assert_eq!(spill.blocks, vec![1]);
    assert_eq!(blocks(8193, [127, 128, 8192].into_iter()), vec![3, 1]);
    for _ in 0..2 {
        let r = spill.load()?;
        assert_eq!(r.0[0].start, 64);
        assert_eq!(r.0[0].data[13].pixel, 111);
    }
    Ok(())
}
