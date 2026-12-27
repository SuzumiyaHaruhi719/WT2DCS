use super::*;
use serde::{Deserialize, Serialize};
use soup::Rgba;
use std::{collections::HashMap, io::Write, path::PathBuf};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Format {
    Bc1,
    Bc2,
    Bc3,
    Bc4,
    Bc5,
    Bc7,
    Lum,
    Bgra,
    Bgrx,
    Pixels,
}
use Format::*;
impl Format {
    fn parse(s: &[u8]) -> Result<Self> {
        Ok(match s {
            b"DXT1" => Bc1,
            b"DXT3" => Bc2,
            b"DXT5" => Bc3,
            b"BC4U" | b"ATI1" => Bc4,
            b"BC5U" | b"ATI2" => Bc5,
            b"BC7 " => Bc7,
            [50, 0, 0, 0] => Lum,
            [21, 0, 0, 0] => Bgra,
            [22, 0, 0, 0] => Bgrx,
            _ => return Err(Invalid),
        })
    }
    fn size(self) -> usize {
        match self {
            Bc1 | Bc4 => 8,
            Lum => 1,
            Bgra | Bgrx | Pixels => 4,
            _ => 16,
        }
    }
}
fn alpha(b: &[u8], out: &mut [[u8; 4]; 16], ch: usize) {
    let (a, z) = (b[0] as u16, b[1] as u16);
    let max = if a > z { 7 } else { 5 };
    let mut table = [a, z, 0, 0, 0, 0, 0, 255];
    for j in 1..max {
        table[j as usize + 1] = ((max - j) * a + j * z) / max
    }
    let mut bits = 0u64;
    for &x in b[2..8].iter().rev() {
        bits = bits * 256 + x as u64
    }
    for px in out {
        px[ch] = table[(bits & 7) as usize] as u8;
        bits >>= 3;
    }
}
fn block(fmt: Format, b: &[u8], out: &mut [[u8; 4]; 16]) {
    if fmt == Bc7 {
        bcdec_rs::bc7(b, out.as_flattened_mut(), 16);
        return;
    }
    if matches!(fmt, Bc4 | Bc5) {
        alpha(b, out, 0);
        if fmt == Bc5 {
            alpha(&b[8..], out, 1)
        } else {
            for p in out {
                p[1] = p[0];
                p[2] = p[0]
            }
        }
        return;
    }
    let c = &b[b.len() - 8..];
    let mut t = [[0u8; 4]; 4];
    let mut endpoints = [0; 2];
    for i in 0..2 {
        let x = u16::from_le_bytes([c[2 * i], c[2 * i + 1]]);
        endpoints[i] = x;
        let (r, g, v) = ((x >> 11) as u8, ((x >> 5) & 63) as u8, (x & 31) as u8);
        t[i] = [r << 3 | r >> 2, g << 2 | g >> 4, v << 3 | v >> 2, 255];
    }
    for j in 0..4 {
        let (a, z) = (t[0][j] as u16, t[1][j] as u16);
        if fmt == Bc1 && endpoints[0] <= endpoints[1] {
            t[2][j] = ((a + z) / 2) as u8
        } else {
            t[2][j] = ((2 * a + z) / 3) as u8;
            t[3][j] = ((a + 2 * z) / 3) as u8
        }
    }
    for (i, p) in out.iter_mut().enumerate() {
        *p = t[((c[4 + i / 4] >> (2 * (i % 4))) & 3) as usize];
        if fmt == Bc2 {
            p[3] = ((b[i / 2] >> (4 * (i % 2))) & 15) * 17
        }
    }
    if fmt == Bc3 {
        alpha(b, out, 3)
    }
}
fn decode(fmt: Format, w: usize, h: usize, data: B) -> Result<Rgba> {
    check(w > 0 && h > 0 && w * h <= 16384 * 16384)?;
    let size = fmt.size();
    let nx = w.div_ceil(4);
    let data = data.sub(0, size * if size < 8 { w * h } else { nx * h.div_ceil(4) })?;
    let mut px = vec![[0, 0, 0, 255]; w * h];
    if size < 8 {
        for (p, v) in px.iter_mut().zip(data.0.chunks_exact(size)) {
            *p = match fmt {
                Lum => [v[0], v[0], v[0], 255],
                Pixels => [v[0], v[1], v[2], v[3]],
                _ => [v[2], v[1], v[0], if fmt == Bgrx { 255 } else { v[3] }],
            }
        }
    } else {
        for (i, b) in data.0.chunks_exact(size).enumerate() {
            let mut colors = [[0, 0, 0, 255]; 16];
            block(fmt, b, &mut colors);
            let x = i % nx * 4;
            let y = i / nx * 4;
            let n = (w - x).min(4);
            for j in 0..(h - y).min(4) {
                let a = (y + j) * w + x;
                px[a..a + n].copy_from_slice(&colors[j * 4..j * 4 + n])
            }
        }
    }
    Ok(soup::Picture {
        width: w as u32,
        height: h as u32,
        px,
    })
}
pub(crate) fn dds(bytes: &[u8]) -> Result<(Rgba, bool)> {
    let b = B(bytes);
    check(b.u(4)? == 124 && b.u(76)? == 32)?;
    let (w, h) = (b.u(16)?, b.u(12)?);
    let mut pos = 128;
    let fmt = if b.u(80)? & 4 != 0 {
        let tag = b.sub(84, 4)?.0;
        if tag == b"DX10" {
            pos = 148;
            match b.u(128)? {
                70..=72 => Bc1,
                73..=75 => Bc2,
                76..=78 => Bc3,
                79 | 80 => Bc4,
                82 | 83 => Bc5,
                97..=99 => Bc7,
                27..=29 => Pixels,
                87 | 90 | 91 => Bgra,
                88 => Bgrx,
                _ => return Err(Invalid),
            }
        } else {
            Format::parse(tag)?
        }
    } else {
        match (b.u(88)?, b.u(92)?, b.u(104)?) {
            (32, 255, _) => Pixels,
            (32, 0xff0000, 0) => Bgrx,
            (32, 0xff0000, _) => Bgra,
            (8, _, _) => Lum,
            _ => return Err(Invalid),
        }
    };
    Ok((
        decode(fmt, w, h, B(bytes.get(pos..).ok_or(Invalid)?))?,
        matches!(fmt, Bc1 | Bc2 | Bc3 | Bc7 | Bgra | Pixels),
    ))
}
fn decompress(kind: usize, mut data: &[u8], n: usize) -> Result<Vec<u8>> {
    let v = match kind {
        0 => data.into(),
        1 => zstd_bytes(data, n)?,
        2 => {
            use lzma_rs::decompress::{Options, UnpackedSize};
            let mut out = Vec::new();
            lzma_rs::lzma_decompress_with_options(
                &mut data,
                &mut out,
                &Options {
                    memlimit: Some(256 << 20),
                    unpacked_size: UnpackedSize::UseProvided(Some(n as u64)),
                    allow_incomplete: false,
                },
            )
            .map_err(|_| Invalid)?;
            out
        }
        3 => oodle(data, n)?,
        4 => limited(flate2::read::ZlibDecoder::new(data), n)?,
        _ => return Err(Invalid),
    };
    check(v.len() == n)?;
    Ok(v)
}
fn patch(mut data: B, fmt: Format, base: &Top, count: usize) -> Result<Vec<u8>> {
    let empty = data.take(16)?.u(12)?;
    check(empty <= count && matches!(fmt, Bc1 | Bc3) && matches!(base.fmt, Bc1 | Bc3))?;
    let n = count - empty;
    let mask = if empty > 0 && n > 0 {
        data.take(4 * count.div_ceil(32))?.0
    } else {
        &[]
    };
    let s = fmt.size();
    check(data.0.len() == s * n && base.data.len() == count * base.fmt.size() && s * count <= MAX)?;
    let mut a = data.take((s - 8) * n)?;
    let mut out = Vec::with_capacity(count * s);
    for (i, q) in base.data.chunks_exact(base.fmt.size()).enumerate() {
        let changed = if mask.is_empty() {
            i < n
        } else {
            mask[i / 8] & (1 << (i % 8)) != 0
        };
        if s == 16 {
            if changed {
                let delta = a.take(8)?;
                for (j, &v) in delta.0.iter().enumerate() {
                    out.push(if q.len() == 8 {
                        v
                    } else if j < 2 {
                        q[j].wrapping_add(v)
                    } else {
                        q[j] ^ v
                    })
                }
            } else {
                out.extend_from_slice(if q.len() == 8 {
                    &[255, 255, 0, 0, 0, 0, 0, 0]
                } else {
                    &q[..8]
                })
            }
        }
        let rgb = B(&q[q.len() - 8..]);
        if changed {
            let delta = data.take(8)?;
            for j in [0, 2] {
                let (x, y) = (rgb.h(j)?, delta.h(j)?);
                let mut v = 0;
                for m in [31, 2016, 63488] {
                    v |= ((x & m) + (y & m)) & m
                }
                out.extend((v as u16).to_le_bytes())
            }
            out.extend(((rgb.u(4)? ^ delta.u(4)?) as u32).to_le_bytes())
        } else {
            out.extend(rgb.0)
        }
    }
    check(data.0.is_empty())?;
    Ok(out)
}
struct Header<'a> {
    names: B<'a>,
    heads: B<'a>,
    records: B<'a>,
    b: B<'a>,
    stride: usize,
}
impl<'a> Header<'a> {
    fn parse(mut f: B<'a>) -> Result<Self> {
        let h = f.take(16)?;
        let n = h.u(8)?;
        let size = h.u(12)?;
        check(h.0.starts_with(b"DxP2") && matches!(h.u(4)?, 2 | 3) && size <= 64 << 20)?;
        let b = f.take(size)?;
        let stride = if h.u(4)? == 2 { 24 } else { 12 };
        let table = |o, s| {
            check(b.u(o + 4)? == n)?;
            b.sub(b.u(o)?, s * n)
        };
        Ok(Self {
            b,
            stride,
            names: table(0, 8)?,
            heads: table(16, 32)?,
            records: table(32, stride)?,
        })
    }
    fn name(&self, i: usize) -> Result<String> {
        let s = self.b.str(self.names.u(8 * i)?)?;
        check(s.len() < 1024)?;
        Ok(s.to_lowercase())
    }
}
type Row = (usize, usize, usize);
type PackStamp = (PathBuf, u64, u128);
#[derive(Serialize, Deserialize, Default)]
pub struct Textures {
    packs: Vec<PackStamp>,
    entries: HashMap<String, Vec<Row>>,
    bases: HashMap<String, String>,
}
struct Top {
    data: Vec<u8>,
    fmt: Format,
    w: usize,
    h: usize,
    flags: usize,
}
impl Textures {
    pub fn open(game: &Path, cache: Option<&Path>) -> Result<Self> {
        let mut packs = vec![];
        for root in ["content.hq", "content"] {
            let mut paths = vec![];
            for e in walkdir::WalkDir::new(game.join(root))
                .into_iter()
                .filter_map(std::result::Result::ok)
            {
                if e.file_type().is_file()
                    && e.file_name()
                        .to_string_lossy()
                        .to_lowercase()
                        .ends_with(".dxp.bin")
                {
                    let m = std::fs::metadata(e.path())?;
                    paths.push((
                        e.into_path(),
                        m.len(),
                        m.modified()?
                            .duration_since(std::time::UNIX_EPOCH)
                            .map_err(|_| Invalid)?
                            .as_nanos(),
                    ))
                }
            }
            paths.sort();
            packs.extend(paths);
        }
        check(!packs.is_empty())?;
        let file = cache.map(|p| p.join("wt-read-v1.json"));
        if let Some(p) = &file
            && let Ok(f) = File::open(p)
            && f.metadata()?.len() < 128 << 20
            && let Ok(saved) = serde_json::from_reader::<_, Self>(std::io::BufReader::new(f))
            && saved.packs == packs
        {
            return Ok(saved);
        }
        let mut t = Self {
            packs,
            ..Default::default()
        };
        let re =
            regex::Regex::new(r"^\?(?:na\d+)?(?:u[0-9a-f]{2})?s(.+)$").expect("constant pattern");
        let mut clean = true;
        for (pid, (p, _, _)) in t.packs.iter().enumerate() {
            let f = map(p)?;
            let Ok(head) = Header::parse(B(&f)) else {
                clean = false;
                continue;
            };
            for i in 0..head.names.0.len() / 8 {
                let full = head.name(i)?;
                let (raw, meta) = full.split_once('*').unwrap_or((&full, ""));
                let (name, tier) = raw.split_once('$').unwrap_or((raw, ""));
                if tier.is_empty()
                    && let Some(c) = re.captures(meta)
                {
                    t.bases.insert(name.into(), c[1].into());
                }
                let a = head.heads.h(32 * i + 12)? * head.heads.h(32 * i + 14)?;
                if a > 0 {
                    t.entries.entry(name.into()).or_default().push((a, pid, i));
                }
            }
        }
        for v in t.entries.values_mut() {
            v.sort_by_key(|x| std::cmp::Reverse(x.0));
        }
        if clean && let (Some(dir), Some(path)) = (cache, file) {
            std::fs::create_dir_all(dir)?;
            let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
            let mut w = std::io::BufWriter::new(&mut tmp);
            serde_json::to_writer(&mut w, &t)?;
            w.flush()?;
            drop(w);
            tmp.persist(path).map_err(|e| e.error)?;
        }
        Ok(t)
    }
    fn top(
        &self,
        name: &str,
        (area, pid, i): Row,
        chain: &mut Vec<String>,
        budget: usize,
    ) -> Result<Top> {
        check(chain.len() < 16 && i < 2000000)?;
        let f = map(&self.packs.get(pid).ok_or(Invalid)?.0)?;
        let head = Header::parse(B(&f))?;
        check(head.name(i)?.split(['*', '$']).next() == Some(name))?;
        let b = head.heads.sub(i * 32, 32)?;
        let fmt = Format::parse(b.sub(4, 4)?.0)?;
        let (flags, w, h, n, size, packed) = (
            b.u(8)?,
            b.h(12)?,
            b.h(14)?,
            b.0[16] as usize,
            b.u(24)?,
            b.u(28)?,
        );
        let r = head
            .records
            .sub(i * head.stride + if head.stride == 24 { 12 } else { 4 }, 8)?;
        let (off, len) = (r.u(0)?, r.u(4)?);
        check(
            b.0.starts_with(b"DDSx")
                && flags & 0x301800 == 0
                && (1..=32).contains(&n)
                && w * h == area
                && (1..=16384 * 16384).contains(&area)
                && (1..=budget).contains(&size)
                && len <= MAX
                && len == if packed == 0 { size } else { packed }
                && off >= 16 + head.b.0.len(),
        )?;
        let s = fmt.size();
        let shift = b.0[23] & 15;
        check(if s < 8 {
            shift == 0 && b.h(20)? == s * 8 && flags & 0x20000 == 0
        } else {
            1 << shift == s
        })?;
        let mip = |m: usize| {
            let k = if s < 8 { m } else { m + 2 };
            (w >> k).max(1) * (h >> k).max(1) * s
        };
        let top = mip(0);
        let mut data = decompress(flags >> 29, B(&f).sub(off, len)?.0, size)?;
        if flags & 0x20000 != 0 {
            let parent = self.bases.get(name).ok_or(Invalid)?;
            check(parent != name && !chain.contains(parent))?;
            chain.push(name.into());
            let mut found = false;
            for &row in self.entries.get(parent).ok_or(Invalid)? {
                if row.0 != area {
                    continue;
                }
                let base = self.top(parent, row, chain, budget - size)?;
                if base.flags & 0x10000 != 0 && base.w == w && base.h == h {
                    data = patch(B(&data), fmt, &base, top / s)?;
                    found = true;
                    break;
                }
            }
            chain.pop();
            check(found)?;
        } else {
            if flags & 0x6000 != 0 {
                check(size == top + if flags & 0x4000 != 0 { 12 } else { 4 })?
            } else {
                check(size == (0..n).map(mip).sum::<usize>())?;
                if flags & 0x40000 != 0 {
                    data.copy_within(size - top.., 0)
                }
            }
            data.truncate(top)
        }
        Ok(Top {
            data,
            fmt,
            w,
            h,
            flags,
        })
    }
    /// Highest resolution candidate before decoding. A failed decode can fall back to a lower level.
    pub fn find(&self, name: &str) -> Option<(&Path, usize)> {
        let key = name.trim_end_matches('*').to_lowercase();
        let &(_, pid, entry) = self.entries.get(&key)?.first()?;
        Some((self.packs.get(pid)?.0.as_path(), entry))
    }
    pub fn read(&self, name: &str) -> Result<soup::Rgba> {
        let key = name.trim_end_matches('*').to_lowercase();
        if let Some(rows) = self.entries.get(&key) {
            for &r in rows {
                if let Ok(t) = self.top(&key, r, &mut vec![], MAX)
                    && let Ok(p) = decode(t.fmt, t.w, t.h, B(&t.data))
                {
                    return Ok(p);
                }
            }
        }
        Err(Error::Message(format!(
            "Install the War Thunder texture pack for {name} or repair the game files."
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn texture_lookup() {
        let mut t = Textures::default();
        t.packs.push(("test.dxp.bin".into(), 0, 0));
        t.entries.insert("unit".into(), vec![(16, 0, 3), (4, 0, 1)]);
        assert_eq!(t.find("UNIT*"), Some((Path::new("test.dxp.bin"), 3)));
        assert!(t.find("another").is_none());
    }
    #[test]
    fn packing() {
        let raw = b"one small DDSx block";
        let mut lzma = vec![];
        lzma_rs::lzma_compress(&mut raw.as_slice(), &mut lzma).unwrap();
        lzma.drain(5..13);
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
        z.write_all(raw).unwrap();
        let mut ooz = vec![0x4c, 0x06];
        ooz.extend(raw);
        for (i, b) in [
            raw.to_vec(),
            zstd::encode_all(raw.as_slice(), 1).unwrap(),
            lzma,
            ooz,
            z.finish().unwrap(),
        ]
        .iter()
        .enumerate()
        {
            assert_eq!(decompress(i, b, raw.len()).unwrap(), raw, "packing {i}");
            assert!(decompress(i, &b[..2], raw.len()).is_err());
        }
    }
    #[test]
    fn paired_blocks() {
        let src = Top {
            data: vec![255; 16],
            fmt: Bc1,
            w: 8,
            h: 4,
            flags: 0x10000,
        };
        let mut bytes = vec![0; 28];
        bytes[12] = 1;
        bytes[16] = 2;
        bytes[20] = 1;
        bytes[24] = 7;
        let out = patch(B(&bytes), Bc1, &src, 2).unwrap();
        assert_eq!(
            out,
            [
                255, 255, 255, 255, 255, 255, 255, 255, 224, 255, 255, 255, 248, 255, 255, 255
            ]
        );
        bytes[16] = 3;
        assert!(patch(B(&bytes), Bc1, &src, 2).is_err());
    }
    #[test]
    fn broken_headers() {
        let mut seed = 53u32;
        for n in 0..200 {
            let mut b = vec![0; n];
            for v in &mut b {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = (seed >> 24) as u8
            }
            assert!(Header::parse(B(&b)).is_err());
            assert!(dds(&b).is_err());
            if n >= 2 {
                assert!(oodle(&b, 4096).is_err())
            }
        }
    }
    #[test]
    fn bc5_channels() {
        let mut bytes = [0; 16];
        bytes[0] = 64;
        bytes[8] = 128;
        let p = decode(Bc5, 3, 2, B(&bytes)).unwrap();
        assert_eq!(p.px, [[64, 128, 0, 255]; 6]);
    }
}
