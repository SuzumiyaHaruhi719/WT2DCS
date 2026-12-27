//! Protect matching stock paint and wide, strongly correlated grille patterns.
use super::*;
use mask::{Mask, reflect};

fn linear(x: usize, n: usize, dst: usize) -> (usize, usize, u32) {
    let p = ((x as f64 + 0.5) * n as f64 / dst as f64 - 0.5) as f32;
    let i = p.floor() as isize;
    let clamp = |i: isize| i.clamp(0, n as isize - 1) as usize;
    (
        clamp(i),
        clamp(i + 1),
        ((p - p.floor()) * 2048.).round_ties_even() as u32,
    )
}
pub fn stock(p: &Texture, s: Image, k: usize) -> Pixel {
    if s.width == p.width && s.height == p.height {
        return s.pixels[k];
    }
    resize(
        s,
        linear(k % p.width, s.width, p.width),
        linear(k / p.width, s.height, p.height),
    )
}
fn resize(s: Image, (x, x1, a): (usize, usize, u32), (y, y1, b): (usize, usize, u32)) -> Pixel {
    std::array::from_fn(|c| {
        let row = |y: usize| {
            (s.pixels[y * s.width + x][c] as u32 * (2048 - a)
                + s.pixels[y * s.width + x1][c] as u32 * a)
                >> 4
        };
        ((((row(y) * (2048 - b)) >> 16) + ((row(y1) * b) >> 16) + 2) >> 2) as u8
    })
}
fn gray([r, g, b]: Pixel) -> u32 {
    (9798 * r as u32 + 19235 * g as u32 + 3735 * b as u32 + 16384) >> 15
}
fn moments([a, b]: [u8; 2]) -> [i32; 5] {
    let (a, b) = (a as i32, b as i32);
    [a, b, a * a, b * b, a * b]
}
fn alike(s: [i32; 5]) -> bool {
    let [a, b, aa, bb, ab] = s.map(|v| v as f32 / 169.);
    let (va, vb) = (aa - a * a, bb - b * b);
    va > 120. && vb > 120. && (ab - a * b) / (va * vb).sqrt() > 0.8
}
pub fn guard(p: &Texture, l: Layout, stock: Option<Image>) -> Mask {
    let (w, h) = (l.w / 2, l.h / 2);
    let Some(s) = stock else {
        return Mask::empty(w, h);
    };
    let mut levels = Vec::with_capacity(w * h);
    let mut same = Mask::empty(w, h);
    let scaled = (p.width, p.height) != (s.width, s.height);
    let columns: Vec<_> = (0..p.width).map(|x| linear(x, s.width, p.width)).collect();
    for y in 0..h {
        let rows = [
            linear(2 * y, s.height, p.height),
            linear(2 * y + 1, s.height, p.height),
        ];
        for x in 0..w {
            let mut sum = [2; 2];
            let mut count = 0;
            for (dy, row) in rows.iter().enumerate() {
                for dx in 0..2 {
                    let j = 2 * x + dx;
                    let k = (2 * y + dy) * p.width + j;
                    let a = p.pixels[k];
                    let b = if scaled {
                        resize(s, columns[j], *row)
                    } else {
                        s.pixels[k]
                    };
                    sum[0] += gray(a);
                    sum[1] += gray(b);
                    count += (delta(a, b) < 6) as u8;
                }
            }
            levels.push(sum.map(|x| (x >> 2) as u8));
            if count >= 3 {
                same.set(y * w + x)
            }
        }
    }
    // Sliding 13 by 13 sums keep the five moment images out of memory.
    let mut cols = vec![[0; 5]; w];
    let mut like = Mask::empty(w, h);
    for y in 0..h {
        for dy in if y == 0 { -6..=6 } else { 6..=6 } {
            let start = reflect(y as isize + dy, h) * w;
            let old = reflect(y as isize - 7, h) * w;
            for (x, col) in cols.iter_mut().enumerate() {
                let add = moments(levels[start + x]);
                let sub = if y > 0 {
                    moments(levels[old + x])
                } else {
                    [0; 5]
                };
                for j in 0..5 {
                    col[j] += add[j] - sub[j]
                }
            }
        }
        let mut sum = [0; 5];
        for i in -6..=6 {
            for (v, d) in sum.iter_mut().zip(cols[reflect(i, w)]) {
                *v += d
            }
        }
        for x in 0..w {
            if alike(sum) {
                like.set(y * w + x)
            }
            let left = cols[reflect(x as isize - 6, w)];
            let right = cols[reflect(x as isize + 7, w)];
            for j in 0..5 {
                sum[j] += right[j] - left[j]
            }
        }
    }
    // Consecutive square dilations (or erosions) add their radii.
    like.shrink(6).grow(12).or(&same.shrink(1).grow(4))
}
