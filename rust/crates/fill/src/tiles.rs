use super::{Error, Result, Rgb};

fn boxes(mask: &[u8], w: usize, h: usize, pad: usize) -> Vec<[usize; 4]> {
    let mut seen = vec![false; mask.len()];
    let mut boxes = Vec::new();
    let mut todo = Vec::new();
    for (seed, &m) in mask.iter().enumerate() {
        if m == 0 || seen[seed] {
            continue;
        }
        seen[seed] = true;
        todo.push(seed);
        let mut b = [w, h, 0, 0];
        while let Some(i) = todo.pop() {
            let (x, y) = (i % w, i / w);
            b = [b[0].min(x), b[1].min(y), b[2].max(x + 1), b[3].max(y + 1)];
            for v in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for u in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let j = v * w + u;
                    if mask[j] != 0 && !seen[j] {
                        todo.push(j);
                        seen[j] = true;
                    }
                }
            }
        }
        b = [
            b[0].saturating_sub(pad),
            b[1].saturating_sub(pad),
            (b[2] + pad).min(w),
            (b[3] + pad).min(h),
        ];
        // One ordered pass over earlier boxes, just like paint.inpaint.
        boxes.retain(|o: &[usize; 4]| {
            let overlap = b[0] < o[2] && o[0] < b[2] && b[1] < o[3] && o[1] < b[3];
            if overlap {
                b = [
                    b[0].min(o[0]),
                    b[1].min(o[1]),
                    b[2].max(o[2]),
                    b[3].max(o[3]),
                ];
            }
            !overlap
        });
        boxes.push(b);
    }
    boxes
}

fn reflect(x: usize, n: usize) -> usize {
    if x < n {
        return x;
    }
    if n == 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let x = x % period;
    x.min(period - x)
}

pub(super) fn paint(
    image: &mut Rgb,
    mask: &[u8],
    pad: usize,
    mut run: impl FnMut(usize, usize, &[f32]) -> Result<Vec<f32>>,
) -> Result<()> {
    let (w, h) = (image.width as usize, image.height as usize);
    if w == 0
        || h == 0
        || w.checked_mul(h) != Some(mask.len())
        || image.px.len() != mask.len()
        || pad >= 512
    {
        return Err(Error::Invalid);
    }
    let step = 1024 - 2 * pad;
    for [x0, y0, x1, y1] in boxes(mask, w, h, pad) {
        for ty in (y0..y1).step_by(step) {
            let y = ty.min(y1.saturating_sub(128));
            for tx in (x0..x1).step_by(step) {
                let x = tx.min(x1.saturating_sub(128));
                let (a, b) = ((x1 - x).min(1024), (y1 - y).min(1024));
                if !(y..y + b).any(|r| mask[r * w + x..][..a].iter().any(|&m| m != 0)) {
                    continue;
                }
                let (pw, ph) = (
                    a.max(128).next_multiple_of(8),
                    b.max(128).next_multiple_of(8),
                );
                let mut input = vec![0.; pw * ph * 4];
                for (i, p) in input.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let (u, v) = (i % pw, i / pw);
                    let j = (y + reflect(v, b)) * w + x + reflect(u, a);
                    if u < a && v < b && mask[j] != 0 {
                        p[3] = 1.;
                    } else {
                        for (d, c) in p.iter_mut().zip(image.px[j]) {
                            *d = c as f32 / 255.;
                        }
                    }
                }
                let out = run(pw, ph, &input)?;
                for v in 0..b {
                    for u in 0..a {
                        let i = (y + v) * w + x + u;
                        if mask[i] != 0 {
                            let p = &out[(v * pw + u) * 4..];
                            image.px[i] = std::array::from_fn(|c| (p[c] * 255. + 0.5) as u8);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn edge_tiny_empty_and_larger_than_tile() {
        for w in [1, 47, 1300] {
            let mut image = Rgb {
                width: w,
                height: 2,
                px: vec![[12; 3]; 2 * w as usize],
            };
            let mut mask = vec![0; image.px.len()];
            paint(&mut image, &mask, 96, |_, _, _| panic!()).unwrap();
            mask[..w as usize].fill(1);
            let mut sizes = Vec::new();
            paint(&mut image, &mask, 96, |a, b, p| {
                sizes.push((a, b));
                assert_eq!(p[3], 1.);
                assert_eq!(p[a * 4], 12. / 255.);
                assert_eq!(p[2 * a * 4 + 3], 0.);
                Ok(vec![1.; p.len()])
            })
            .unwrap();
            assert!(image.px[..w as usize].iter().all(|p| *p == [255; 3]));
            assert!(image.px[w as usize..].iter().all(|p| *p == [12; 3]));
            if w == 1300 {
                assert_eq!(sizes, [(1024, 128), (472, 128)]);
            } else {
                assert_eq!(sizes, [(128, 128)]);
            }
        }
    }
    #[test]
    fn damaged_and_missing() {
        for path in ["Cargo.toml", "missing-model.pt"] {
            let Err(e) = super::super::Lama::load(path.as_ref(), None) else {
                panic!()
            };
            assert!(e.to_string().contains(super::super::URL));
        }
    }
}
