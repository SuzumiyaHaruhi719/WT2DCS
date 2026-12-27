use super::{Backend, Layer, Map, Result};
use rayon::prelude::*;
use rustfft::{FftPlanner, num_complex::Complex32 as C};
pub(super) struct Cpu;

impl Backend for Cpu {
    type Buffer = Vec<f32>;
    fn upload(&self, d: &[f32]) -> Result<Vec<f32>> {
        Ok(d.to_vec())
    }
    fn empty(&self, n: usize) -> Result<Vec<f32>> {
        Ok(vec![0.; n])
    }
    fn read(&self, map: Map<Vec<f32>>) -> Result<Vec<f32>> {
        Ok(map.data)
    }
    fn conv(
        &self,
        l: &Layer<Vec<f32>>,
        x: &Map<Vec<f32>>,
        y: &mut Map<Vec<f32>>,
        add: Option<&Vec<f32>>,
        skip: Option<&Vec<f32>>,
    ) -> Result<()> {
        let k = l.cin * l.size * l.size;
        let co = l.cout;
        let src = if x.c == 512 && l.cin == 384 { 128 } else { 0 };
        let dst = if y.c == 512 && co == 384 { 128 } else { 0 };
        // Split transpose convolution by output parity. In each of the
        // four products the other taps always multiply inserted zeroes.
        let up = l.stride < 0;
        let step = if up { 2 } else { 1 };
        let mut panels = Vec::new();
        if up {
            for phase in 0..4 {
                let mut weights = Vec::new();
                let mut taps = Vec::new();
                for t in 0..9 {
                    if (t % 3 + 1) % 2 == phase % 2 && (t / 3 + 1) % 2 == phase / 2 {
                        taps.push(t);
                        let n = l.cin * co;
                        weights.extend_from_slice(&l.data[t * n..(t + 1) * n]);
                    }
                }
                panels.push((taps, weights));
            }
        }
        let index = |i: usize, j: usize, n: usize| {
            if up {
                let d = (i + 1 - j) / 2;
                return (d < n).then_some(d);
            }
            let d = (i * l.stride as usize + j).abs_diff(l.size / 2);
            Some(if d < n { d } else { 2 * n - 2 - d })
        };
        let batch = if up { y.w } else { 128 };
        y.data
            .par_chunks_mut(batch * y.c)
            .enumerate()
            .for_each_init(Vec::new, |a, (b, row)| {
                let count = row.len() / y.c / step;
                for phase in 0..step {
                    let (taps, weights) = if up {
                        let (t, w) = &panels[b % 2 * 2 + phase];
                        (t.as_slice(), w.as_slice())
                    } else {
                        (&[][..], l.data.as_slice())
                    };
                    let inner = if up { taps.len() * l.cin } else { k };
                    let (input, pitch) = if l.size == 1 {
                        (&x.data[b * batch * x.c + src..], x.c)
                    } else {
                        a.resize(count * inner, 0.);
                        for (j, p) in a.chunks_exact_mut(inner).enumerate() {
                            let i = b * batch + j * step + phase;
                            for (q, v) in p.chunks_exact_mut(l.cin).enumerate() {
                                let t = if up { taps[q] } else { q };
                                if let (Some(u), Some(r)) = (
                                    index(i % y.w, t % l.size, x.w),
                                    index(i / y.w, t / l.size, x.h),
                                ) {
                                    let start = (r * x.w + u) * x.c + src;
                                    v.copy_from_slice(&x.data[start..start + l.cin]);
                                } else {
                                    v.fill(0.);
                                }
                            }
                        }
                        (a.as_slice(), inner)
                    };
                    // Each worker owns this entire strip. Phases interleave
                    // disjoint pixels, each with co contiguous outputs.
                    unsafe {
                        matrixmultiply::sgemm(
                            count,
                            inner,
                            co,
                            1.,
                            input.as_ptr(),
                            pitch as isize,
                            1,
                            weights.as_ptr(),
                            co as isize,
                            1,
                            0.,
                            row[dst + phase * y.c..].as_mut_ptr(),
                            (y.c * step) as isize,
                            1,
                        );
                    }
                }
                for (j, p) in row.chunks_exact_mut(y.c).enumerate() {
                    let i = b * batch + j;
                    let out = &mut p[dst..dst + co];
                    if let Some(a) = add {
                        for (v, &r) in out.iter_mut().zip(&a[i * co..]) {
                            *v += r;
                        }
                    }
                    for (o, v) in out.iter_mut().enumerate() {
                        *v = *v * l.data[k * co + o] + l.data[(k + 1) * co + o];
                        if l.relu {
                            *v = v.max(0.);
                        }
                    }
                    if let Some(s) = skip {
                        for (v, &r) in out.iter_mut().zip(&s[i * y.c + dst..]) {
                            *v += r;
                        }
                    }
                }
            });
        Ok(())
    }
    fn fft(
        &self,
        x: &Map<Vec<f32>>,
        w: usize,
        inverse: Option<&Vec<f32>>,
    ) -> Result<Map<Vec<f32>>> {
        let inv = inverse.is_some();
        let h = x.h;
        let fw = w / 2 + 1;
        let c = if inv { x.c / 2 } else { x.c };
        let mut plan = FftPlanner::new();
        let mut data = x.data.as_slice();
        let mut tmp = Vec::new();
        for vertical in [inv, !inv] {
            let len = if vertical { h } else { w };
            let fft = if inv {
                plan.plan_fft_inverse(len)
            } else {
                plan.plan_fft_forward(len)
            };
            let (lines, nout) = if vertical {
                (fw, h)
            } else {
                (h, if inv { w } else { fw })
            };
            let scale = (len as f32).sqrt().recip();
            // Transpose between axes. A line and all its channels stay on one worker.
            let mut out = vec![0.; lines * nout * c * if inv && !vertical { 1 } else { 2 }];
            let line_size = out.len() / lines;
            out.par_chunks_mut(line_size).enumerate().for_each_init(
                || {
                    (
                        vec![C::default(); len],
                        vec![C::default(); fft.get_inplace_scratch_len()],
                    )
                },
                |(v, scratch), (i, line)| {
                    for ch in 0..c {
                        for (j, value) in v.iter_mut().enumerate() {
                            let t = if inv && !vertical && j >= fw {
                                w - j
                            } else {
                                j
                            };
                            let ix = (if !vertical && !inv {
                                i * len + t
                            } else {
                                t * lines + i
                            }) * c
                                + ch;
                            *value = if !inv && !vertical {
                                C::new(data[ix], 0.)
                            } else {
                                let a = C::new(data[2 * ix], data[2 * ix + 1]);
                                if j == t { a } else { a.conj() }
                            };
                        }
                        fft.process_with_scratch(v, scratch);
                        for (j, &value) in v[..nout].iter().enumerate() {
                            let ix = j * c + ch;
                            if inv && !vertical {
                                line[ix] = value.re * scale;
                            } else {
                                line[2 * ix] = value.re * scale;
                                line[2 * ix + 1] = value.im * scale;
                            }
                        }
                    }
                },
            );
            tmp = out;
            data = &tmp;
        }
        if let Some(s) = inverse {
            for (v, a) in tmp.iter_mut().zip(s) {
                *v += a;
            }
            Ok(Map { w, h, c, data: tmp })
        } else {
            let mut out = self.output(fw, h, c * 2)?;
            for (i, p) in out.data.chunks_exact_mut(c * 2).enumerate() {
                let src = (i % fw * h + i / fw) * 2 * c;
                p.copy_from_slice(&tmp[src..src + c * 2]);
            }
            Ok(out)
        }
    }
}
