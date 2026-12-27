//! Big-LaMa inference from the same immutable download as the Python converter.
mod card;
mod cpu;
mod model;
mod tiles;

use model::{Layer, Net};
pub use model::{URL, repair_model};
use soup::Rgb;
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Cannot open big-lama.pt. Download {URL} to the models folder. {0}")]
    Open(#[source] std::io::Error),
    #[error("Damaged big-lama.pt. Replace it with a fresh copy from {URL}.")]
    Damaged,
    #[error("Download failed. Check your connection or save {URL} as models/big-lama.pt.")]
    Download,
    #[error("Supply a nonempty RGB picture, one mask byte per pixel and padding below 512.")]
    Invalid,
    #[error("Graphics device failed. Retry on the CPU. {0}")]
    Device(String),
}
pub type Result<T> = std::result::Result<T, Error>;

/// Borrow the program's existing device and queue. No adapter selection here.
pub trait Card {
    fn device(&self) -> &wgpu::Device;
    fn queue(&self) -> &wgpu::Queue;
}
impl Card for (&wgpu::Device, &wgpu::Queue) {
    fn device(&self) -> &wgpu::Device {
        self.0
    }
    fn queue(&self) -> &wgpu::Queue {
        self.1
    }
}

pub struct Lama(Engine);
enum Engine {
    Cpu(Net<cpu::Cpu>),
    Card(Box<Net<card::Gpu>>),
}
impl Lama {
    pub fn load(path: &Path, card: Option<&dyn Card>) -> Result<Self> {
        Ok(Self(match card {
            Some(c) => Engine::Card(Box::new(Net::load(card::Gpu::new(c)?, path)?)),
            None => Engine::Cpu(Net::load(cpu::Cpu, path)?),
        }))
    }
    pub fn warm(&self) -> Result<()> {
        let mut input = vec![0.; 128 * 128 * 4];
        for i in 0..128 {
            input[i * 129 * 4 + 3] = 1.;
        }
        self.run(128, 128, &input).map(drop)
    }
    fn run(&self, w: usize, h: usize, input: &[f32]) -> Result<Vec<f32>> {
        match &self.0 {
            Engine::Cpu(n) => n.run(w, h, input),
            Engine::Card(n) => n.run(w, h, input),
        }
    }
    /// Repair in place. Use 96 for ordinary fills, 48 times scale for hinge gaps.
    pub fn inpaint(&self, image: &mut Rgb, mask: &[u8], pad: usize) -> Result<()> {
        tiles::paint(image, mask, pad, |w, h, input| self.run(w, h, input))
    }
}

struct Map<T> {
    w: usize,
    h: usize,
    c: usize,
    data: T,
}
trait Backend: Sized {
    type Buffer;
    fn upload(&self, data: &[f32]) -> Result<Self::Buffer>;
    fn weights(&self, data: &[f32]) -> Result<Self::Buffer> {
        self.upload(data)
    }
    fn empty(&self, n: usize) -> Result<Self::Buffer>;
    fn read(&self, map: Map<Self::Buffer>) -> Result<Vec<f32>>;
    fn conv(
        &self,
        layer: &Layer<Self::Buffer>,
        x: &Map<Self::Buffer>,
        y: &mut Map<Self::Buffer>,
        add: Option<&Self::Buffer>,
        skip: Option<&Self::Buffer>,
    ) -> Result<()>;
    fn fft(
        &self,
        x: &Map<Self::Buffer>,
        width: usize,
        inverse: Option<&Self::Buffer>,
    ) -> Result<Map<Self::Buffer>>;
    fn output(&self, w: usize, h: usize, c: usize) -> Result<Map<Self::Buffer>> {
        Ok(Map {
            w,
            h,
            c,
            data: self.empty(w * h * c)?,
        })
    }
    fn triple(
        &self,
        layers: &[Layer<Self::Buffer>],
        x: Map<Self::Buffer>,
    ) -> Result<Map<Self::Buffer>> {
        let mut x = x;
        for layer in layers {
            x = self.apply(layer, &x)?;
        }
        Ok(x)
    }
    fn apply(&self, l: &Layer<Self::Buffer>, x: &Map<Self::Buffer>) -> Result<Map<Self::Buffer>> {
        let side = |n| match l.stride {
            2 => n / 2,
            -2 => n * 2,
            _ => n,
        };
        let mut y = self.output(side(x.w), side(x.h), l.cout)?;
        self.conv(l, x, &mut y, None, None)?;
        Ok(y)
    }
}
impl<B: Backend> Net<B> {
    fn run(&self, w: usize, h: usize, input: &[f32]) -> Result<Vec<f32>> {
        let e = &self.engine;
        let input = Map {
            w,
            h,
            c: 4,
            data: e.upload(input)?,
        };
        let x = e.triple(&self.layers[..3], input)?;
        let mut features = e.output(w / 8, h / 8, 512)?;
        for l in &self.layers[3..5] {
            e.conv(l, &x, &mut features, None, None)?;
        }
        drop(x);
        for pair in self.layers[5..221].as_chunks::<12>().0 {
            let mid = self.ffc(&pair[..6], &features, None)?;
            features = self.ffc(&pair[6..], &mid, Some(&features.data))?;
        }
        features = e.apply(&self.layers[221], &features)?;
        let output = e.triple(&self.layers[222..], features)?;
        let mut result = e.read(output)?;
        for x in &mut result {
            *x = 1. / (1. + (-*x).exp());
        }
        Ok(result)
    }
    fn ffc(
        &self,
        l: &[Layer<B::Buffer>],
        x: &Map<B::Buffer>,
        skip: Option<&B::Buffer>,
    ) -> Result<Map<B::Buffer>> {
        let e = &self.engine;
        let base = e.apply(&l[0], x)?;
        let freq = e.fft(&base, x.w, None)?;
        let transformed = e.apply(&l[1], &freq)?;
        drop(freq);
        let spatial = e.fft(&transformed, x.w, Some(&base.data))?;
        drop((base, transformed));
        let global = e.apply(&l[2], &spatial)?;
        drop(spatial);
        let mut y = e.output(x.w, x.h, 512)?;
        e.conv(&l[3], x, &mut y, Some(&global.data), skip)?;
        drop(global);
        let local = e.apply(&l[4], x)?;
        e.conv(&l[5], x, &mut y, Some(&local.data), skip)?;
        Ok(y)
    }
}

#[cfg(test)]
mod tests;
