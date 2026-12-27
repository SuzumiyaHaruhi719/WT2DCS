//! DDS_HEADER + DX10 extension and a complete BC7_UNORM mip chain.
use ctt_bc7enc_rdo as bc7;
use rayon::prelude::*;
use soup::Picture;
use std::io::Write;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Supply a nonempty RGB or RGBA picture with matching dimensions that fits in a DDS.")]
    Invalid,
    #[error("Cannot write the texture. Check free space and file permissions. {0}")]
    Write(#[from] std::io::Error),
}

fn header(w: u32, h: u32) -> Result<[u8; 148], Error> {
    let size = w
        .div_ceil(4)
        .checked_mul(h.div_ceil(4))
        .and_then(|v| v.checked_mul(16))
        .ok_or(Error::Invalid)?;
    let mut bytes = [0; 148];
    for (i, v) in [
        (0, u32::from_le_bytes(*b"DDS ")),
        (1, 124),
        (2, 0xa1007),
        (3, h),
        (4, w),
        (5, size),
        (7, w.max(h).ilog2() + 1),
        (19, 32),
        (20, 4),
        (21, u32::from_le_bytes(*b"DX10")),
        (27, 0x401008),
        (32, 98),
        (33, 3),
        (35, 1),
    ] {
        bytes[i * 4..][..4].copy_from_slice(&v.to_le_bytes());
    }
    Ok(bytes)
}

// Pillow uses a 22-bit fixed point kernel, rounding after each pass.
struct Kernel {
    start: usize,
    weights: Vec<i32>,
}
fn kernels(src: usize, dst: usize) -> Vec<Kernel> {
    let scale = src as f64 / dst as f64;
    (0..dst)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let start = (center - 3. * scale + 0.5) as usize;
            let end = src.min((center + 3. * scale + 0.5) as usize);
            let sinc = |x: f64| if x == 0. { 1. } else { x.sin() / x };
            let raw = |j: usize| {
                let x = std::f64::consts::PI * (j as f64 + 0.5 - center) / scale;
                sinc(x) * sinc(x / 3.)
            };
            let total = (start..end).map(raw).sum::<f64>();
            Kernel {
                start,
                weights: (start..end)
                    .map(|j| (raw(j) * (1 << 22) as f64 / total).round() as i32)
                    .collect(),
            }
        })
        .collect()
}
fn round_pixel(sum: [i32; 4]) -> [u8; 4] {
    sum.map(|v| ((v + (1 << 21)) >> 22).clamp(0, 255) as u8)
}

fn scale<const N: usize>(pic: &Picture<N>, w: usize, h: usize) -> Vec<[u8; 4]> {
    let sw = pic.width as usize;
    let xk = kernels(sw, w);
    let yk = kernels(pic.height as usize, h);
    let mut result = vec![[0; 4]; w * h];
    // Keep only the intermediate rows needed by this strip, including the filter halo.
    result
        .par_chunks_mut(w * 32)
        .enumerate()
        .for_each(|(i, strip)| {
            let ys = &yk[i * 32..][..strip.len() / w];
            let first = ys[0].start;
            let last = &ys[ys.len() - 1];
            let rows = last.start + last.weights.len() - first;
            let mut tmp = Vec::with_capacity(rows * w);
            for y in first..first + rows {
                for k in &xk {
                    let mut sum = [0; 4];
                    for (p, &f) in pic.px[y * sw + k.start..].iter().zip(&k.weights) {
                        if N == 4 {
                            let a = p[3] as i32;
                            for c in 0..3 {
                                sum[c] += (p[c] as i32 * a + 127) / 255 * f;
                            }
                            sum[3] += a * f;
                        } else {
                            for c in 0..3 {
                                sum[c] += p[c] as i32 * f;
                            }
                        }
                    }
                    tmp.push(round_pixel(sum));
                }
            }
            let mut sums = vec![[0; 4]; w];
            for (row, k) in strip.chunks_mut(w).zip(ys) {
                sums.fill([0; 4]);
                for (line, &f) in tmp[(k.start - first) * w..].chunks_exact(w).zip(&k.weights) {
                    for (s, p) in sums.iter_mut().zip(line) {
                        for c in 0..4 {
                            s[c] += p[c] as i32 * f;
                        }
                    }
                }
                for (p, &s) in row.iter_mut().zip(&sums) {
                    *p = round_pixel(s);
                    if N == 3 {
                        p[3] = 255;
                    } else if p[3] != 0 {
                        let a = p[3] as u32;
                        for v in &mut p[..3] {
                            *v = (*v as u32 * 255 / a).min(255) as u8;
                        }
                    }
                }
            }
        });
    result
}

fn blocks<const N: usize>(
    pixels: &[[u8; N]],
    w: usize,
    h: usize,
    out: &mut impl Write,
) -> Result<(), Error> {
    let pw = w.next_multiple_of(4);
    let mut settings = bc7::params_init_veryfast(false);
    settings.m_opaque_settings.m_use_mode[6] = false;
    let alpha = &mut settings.m_alpha_settings;
    alpha.m_use_mode6 = false;
    alpha.m_use_mode7 = false;
    alpha.m_use_mode4 = false;
    alpha.m_use_mode5 = true;
    alpha.m_use_mode5_rotation = false;
    settings.m_mode5_rotation_mask = 1;
    let mut buf = vec![0u64; pw / 2 * h.div_ceil(4).min(32)];
    for y in (0..h).step_by(128) {
        let n = (h - y).next_multiple_of(4).min(128);
        let buf = &mut buf[..pw * n / 8];
        buf.par_chunks_mut(pw / 2).enumerate().for_each_init(
            || vec![0u32; pw * 4],
            |rgba, (j, dst)| {
                for (k, block) in rgba.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                    for (i, p) in block.iter_mut().enumerate() {
                        let x = 4 * k + i % 4;
                        let r = y + 4 * j + i / 4;
                        *p = if x < w && r < h {
                            let mut q = [255; 4];
                            q[..N].copy_from_slice(&pixels[r * w + x]);
                            u32::from_le_bytes(q)
                        } else {
                            0
                        };
                    }
                }
                bc7::compress_blocks(dst, rgba, &settings);
                for (p, b) in rgba
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .zip(dst.as_chunks_mut::<2>().0)
                {
                    if b[0] & 63 == 32 && p.iter().any(|v| v >> 24 == 0) {
                        fix_zero(b, p);
                    }
                }
            },
        );
        out.write_all(bytemuck::cast_slice(buf))?;
    }
    Ok(())
}

// Mode 5 has independent 8-bit alpha endpoints and 2-bit indices.
// Preserve transparent pixels even when their neighbours are translucent.
fn fix_zero(b: &mut [u64], px: &[u32]) {
    let mut bits = u128::from(b[0]) | (u128::from(b[1]) << 64);
    let second = (bits >> 50) & 255 > (bits >> 58) & 255;
    bits &= !(255u128 << (if second { 58 } else { 50 }));
    for (i, p) in px.iter().enumerate() {
        if p >> 24 != 0 {
            continue;
        }
        if i == 0 {
            // The anchor index has only one bit. If endpoint 1 was lower,
            // swap endpoints and complement the other indices first.
            if second {
                let high = (bits >> 50) & 255;
                bits = (bits & !(255u128 << 50)) | (high << 58);
                bits ^= u128::MAX << 98;
            }
            bits &= !(1u128 << 97);
        } else {
            let mask = 3u128 << (96 + i * 2);
            if second && px[0] >> 24 != 0 {
                bits |= mask;
            } else {
                bits &= !mask;
            }
        }
    }
    b[0] = bits as u64;
    b[1] = (bits >> 64) as u64;
}

/// Write a complete DDS to a file or another sequential sink.
pub fn write<const N: usize>(pic: &Picture<N>, mut out: impl Write) -> Result<(), Error> {
    let (mut w, mut h) = (pic.width as usize, pic.height as usize);
    if !matches!(N, 3 | 4) || w == 0 || h == 0 || w.checked_mul(h) != Some(pic.px.len()) {
        return Err(Error::Invalid);
    }
    out.write_all(&header(pic.width, pic.height)?)?;
    blocks(&pic.px, w, h, &mut out)?;
    let clear = N == 4 && pic.px.iter().all(|p| *p == [0; N]);
    while (w, h) != (1, 1) {
        w = (w / 2).max(1);
        h = (h / 2).max(1);
        let mip = if clear {
            vec![[0; 4]; w * h]
        } else {
            scale(pic, w, h)
        };
        blocks(&mip, w, h, &mut out)?;
    }
    out.flush()?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn odd_dimensions() {
        let mut d = Vec::new();
        write(
            &Picture {
                width: 9,
                height: 5,
                px: vec![[127; 3]; 45],
            },
            &mut d,
        )
        .unwrap();
        assert_eq!(&d[84..88], b"DX10");
        assert_eq!(d[28], 4);
        assert_eq!(d.len(), 148 + 16 * (6 + 1 + 1 + 1));
        assert!(write(&Picture::<4>::default(), Vec::new()).is_err());
    }
    #[test]
    fn scale_premultiplied() {
        let pic = Picture {
            width: 2,
            height: 1,
            px: vec![[255, 0, 0, 0], [0, 0, 255, 255]],
        };
        assert_eq!(scale(&pic, 1, 1), [[0, 0, 255, 128]]);
    }
}
