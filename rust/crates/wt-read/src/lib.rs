//! Readers for local game resources. Open files must remain unchanged while mapped.
mod model;
mod skin;
mod texture;
pub use model::*;
pub use skin::*;
pub use texture::*;

use memmap2::Mmap;
use std::{fs::File, io::Read, path::Path};
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Invalid or truncated game data. Verify your installation or choose another skin.")]
    Invalid,
    #[error("{0}")]
    Message(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Zip(#[from] zip::result::ZipError),
    #[error(transparent)]
    Image(#[from] image::ImageError),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}
use Error::Invalid;
pub type Result<T> = std::result::Result<T, Error>;
fn check(b: bool) -> Result<()> {
    if b { Ok(()) } else { Err(Invalid) }
}
fn map(path: &Path) -> Result<Mmap> {
    let f = File::open(path).map_err(|e| Error::Message(format!("{}: {e}", path.display())))?;
    // SAFETY: game resources are mapped read-only while the installation is idle.
    Ok(unsafe { Mmap::map(&f) }?)
}
#[derive(Clone, Copy)]
struct B<'a>(&'a [u8]);
impl<'a> B<'a> {
    fn sub(self, i: usize, n: usize) -> Result<Self> {
        Ok(Self(
            self.0
                .get(i..i.checked_add(n).ok_or(Invalid)?)
                .ok_or(Invalid)?,
        ))
    }
    fn u(self, i: usize) -> Result<usize> {
        Ok(u32::from_le_bytes(self.sub(i, 4)?.0.try_into().map_err(|_| Invalid)?) as usize)
    }
    fn h(self, i: usize) -> Result<usize> {
        Ok(u16::from_le_bytes(self.sub(i, 2)?.0.try_into().map_err(|_| Invalid)?) as usize)
    }
    fn ptr(self, i: usize) -> Result<usize> {
        check(self.u(i + 4)? == 0)?;
        self.u(i)
    }
    fn f(self, i: usize) -> Result<f64> {
        let x = f32::from_bits(self.u(i)? as u32);
        check(x.is_finite())?;
        Ok(x as f64)
    }
    fn str(self, i: usize) -> Result<&'a str> {
        let s = self.0.get(i..).ok_or(Invalid)?;
        let len = s.iter().take(65536).position(|&b| b == 0).ok_or(Invalid)?;
        std::str::from_utf8(&s[..len]).map_err(|_| Invalid)
    }
    fn take(&mut self, n: usize) -> Result<Self> {
        let s = self.sub(0, n)?;
        self.0 = &self.0[n..];
        Ok(s)
    }
    fn next(&mut self) -> Result<usize> {
        self.take(4)?.u(0)
    }
    fn var(&mut self) -> Result<usize> {
        let mut n = 0;
        for s in (0..32).step_by(7) {
            let b = self.take(1)?.0[0] as usize;
            n |= (b & 127) << s;
            if b < 128 {
                return Ok(n);
            }
        }
        Err(Invalid)
    }
    fn block(&mut self) -> Result<Vec<u8>> {
        let n = self.next()?;
        let mut data = self.take(n & 0x3fffffff)?;
        match n >> 30 {
            0 if data.0.len() <= MAX => Ok(data.0.into()),
            1 => zstd_bytes(data.0, MAX),
            2 => {
                let size = data.next()?;
                oodle(data.0, size)
            }
            _ => Err(Invalid),
        }
    }
}
const MAX: usize = 512 << 20;
fn limited(r: impl Read, max: usize) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    r.take(max as u64 + 1).read_to_end(&mut v)?;
    check(v.len() <= max)?;
    Ok(v)
}
fn zstd_bytes(b: &[u8], max: usize) -> Result<Vec<u8>> {
    let mut d = zstd::Decoder::with_buffer(b)?.single_frame();
    d.window_log_max(28)?;
    limited(d, max)
}
fn oodle(data: &[u8], size: usize) -> Result<Vec<u8>> {
    check(size > 0 && size <= MAX && data.len() >= 2)?;
    let mut out = vec![0; size];
    let n = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        oozextract::Extractor::new().read_from_slice(data, &mut out)
    }))
    .map_err(|_| Invalid)?
    .map_err(|_| Invalid)?;
    check(n == size)?;
    Ok(out)
}
