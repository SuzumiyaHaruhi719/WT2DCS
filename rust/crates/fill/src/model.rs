use super::{Backend, Error, Result};
use memmap2::Mmap;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::Cursor,
    path::{Path, PathBuf},
};
use zip::ZipArchive;

pub const URL: &str = "https://huggingface.co/okaris/simple-lama/resolve/main/big-lama.pt";
const SHA: [u8; 32] = [
    0x7b, 0xa7, 0xaa, 0x7a, 0xc3, 0x7a, 0x4d, 0x41, 0xfd, 0xbb, 0xeb, 0xa3, 0xa2, 0xaf, 0x7e, 0xad,
    0x18, 0x5, 0x85, 0x52, 0x99, 0x7e, 0x3a, 0x3c, 0xd1, 0xa3, 0xb2, 0x21, 0xc, 0x9e, 0x6b, 0x4c,
];

pub(crate) struct Layer<T> {
    pub data: T,
    pub cin: usize,
    pub cout: usize,
    pub size: usize,
    pub stride: i32,
    pub relu: bool,
}
pub(crate) struct Net<B: Backend> {
    pub engine: B,
    pub layers: Vec<Layer<B::Buffer>>,
}

impl<B: Backend> Net<B> {
    pub fn load(engine: B, path: &Path) -> Result<Self> {
        let bytes = verified(path)?;
        let mut zip = ZipArchive::new(Cursor::new(&bytes[..])).map_err(|_| Error::Damaged)?;
        // For this exact digest every tensor has a unique contiguous storage, in
        // module order. Read only the ZIP storage table. Never deserialize data.pkl.
        let mut tensors = Vec::new();
        for i in 0..989 {
            let entry = zip
                .by_name(&format!("big-lama/data/{i}"))
                .map_err(|_| Error::Damaged)?;
            let start = entry.data_start().ok_or(Error::Damaged)? as usize;
            let data = bytes
                .get(start..start + entry.size() as usize)
                .ok_or(Error::Damaged)?;
            tensors.push(bytemuck::try_cast_slice::<u8, f32>(data).map_err(|_| Error::Damaged)?);
        }
        let mut layers = Vec::new();
        let mut add = |id: usize,
                       cin: usize,
                       cout: usize,
                       size: usize,
                       stride: i32,
                       bn: Option<usize>|
         -> Result<()> {
            let co = cout.next_multiple_of(4);
            let k = size * size * cin;
            let mut data = vec![0.; (k + 2) * co];
            if tensors[id].len() != k * cout {
                return Err(Error::Damaged);
            }
            // Convert PyTorch [out,in,y,x] (transpose convolution [in,out,y,x])
            // to [y,x,in,out], followed by batch normalization scale and offset.
            for o in 0..cout {
                for i in 0..cin {
                    let src = if stride < 0 {
                        i * cout + o
                    } else {
                        o * cin + i
                    };
                    for j in 0..size * size {
                        data[(j * cin + i) * co + o] = tensors[id][src * size * size + j];
                    }
                }
                let bias = if stride < 0 || id == 987 {
                    tensors[id + 1][o]
                } else {
                    0.
                };
                let (mul, offset) = if let Some(n) = bn {
                    let mul = tensors[n][o] / (tensors[n + 3][o] + 1e-5).sqrt();
                    (mul, (bias - tensors[n + 2][o]) * mul + tensors[n + 1][o])
                } else {
                    (1., bias)
                };
                data[k * co + o] = mul;
                data[(k + 1) * co + o] = offset;
            }
            layers.push(Layer {
                data: engine.weights(&data)?,
                cin,
                cout: co,
                size,
                stride,
                relu: bn.is_some(),
            });
            Ok(())
        };
        add(0, 4, 64, 7, 1, Some(1))?;
        add(6, 64, 128, 3, 2, Some(7))?;
        add(12, 128, 256, 3, 2, Some(13))?;
        add(18, 256, 128, 3, 2, Some(20))?;
        add(19, 256, 384, 3, 2, Some(25))?;
        for i in (30..966).step_by(26) {
            add(i + 3, 384, 192, 1, 1, Some(i + 4))?;
            add(i + 9, 384, 384, 1, 1, Some(i + 10))?;
            add(i + 15, 192, 384, 1, 1, None)?;
            add(i + 1, 128, 384, 3, 1, Some(i + 21))?;
            add(i + 2, 384, 128, 3, 1, None)?;
            add(i, 128, 128, 3, 1, Some(i + 16))?;
        }
        add(966, 512, 256, 3, -2, Some(968))?;
        add(973, 256, 128, 3, -2, Some(975))?;
        add(980, 128, 64, 3, -2, Some(982))?;
        add(987, 64, 3, 7, 1, None)?;
        Ok(Self { engine, layers })
    }
}

fn verified(path: &Path) -> Result<Mmap> {
    let file = File::open(path).map_err(Error::Open)?;
    if file.metadata().map_err(Error::Open)?.len() != 205803670 {
        return Err(Error::Damaged);
    }
    // The published file is immutable. The downloader must replace by rename.
    let bytes = unsafe { Mmap::map(&file) }.map_err(Error::Open)?;
    if Sha256::digest(&bytes)[..] != SHA {
        return Err(Error::Damaged);
    }
    Ok(bytes)
}

fn shipped(program: &Path) -> Option<PathBuf> {
    let path = program.parent()?.join("models/big-lama.pt");
    verified(&path).ok()?;
    Some(path)
}

/// Use the weights shipped beside the program. A build without them fetches the
/// published file once, after calling `download`, and keeps incomplete downloads
/// out of the model path. The platform curl supplies TLS without another bundled
/// runtime.
pub fn repair_model(work: &Path, download: impl FnOnce()) -> Result<PathBuf> {
    if let Some(path) = std::env::current_exe().ok().and_then(|exe| shipped(&exe)) {
        return Ok(path);
    }
    let dir = work.join("models");
    std::fs::create_dir_all(&dir).map_err(Error::Open)?;
    let path = dir.join("big-lama.pt");
    if path.try_exists().map_err(Error::Open)? {
        verified(&path)?;
        return Ok(path);
    }
    download();
    let tmp = path.with_extension(format!("{}.part", std::process::id()));
    let file = File::create_new(&tmp).map_err(Error::Open)?;
    let result = (|| {
        let mut curl = std::process::Command::new("curl");
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            curl.creation_flags(0x08000000);
        }
        let status = curl
            .args([
                "-q",
                "-fsSL",
                "--proto",
                "=https",
                "--connect-timeout",
                "30",
                "--speed-time",
                "30",
                "--speed-limit",
                "1",
                "--max-filesize",
                "205803670",
                URL,
            ])
            .stdout(file)
            .status()
            .map_err(Error::Open)?;
        if !status.success() {
            return Err(Error::Download);
        }
        verified(&tmp)?;
        std::fs::rename(&tmp, &path).map_err(Error::Open)?;
        Ok(path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_damaged_shipped_model_is_ignored() {
        let dir = std::env::temp_dir().join(format!("wt2dcs-shipped-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("models")).unwrap();
        let exe = dir.join("wt2dcs.exe");
        assert!(shipped(&exe).is_none());
        std::fs::write(dir.join("models/big-lama.pt"), b"cut off").unwrap();
        assert!(shipped(&exe).is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
