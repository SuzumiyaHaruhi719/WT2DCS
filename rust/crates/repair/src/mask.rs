// Binary square morphology. Outside the image is neutral, as in OpenCV and max_pool2d.
#[derive(Clone)]
pub(crate) struct Mask {
    pub bits: Vec<u64>,
    pub w: usize,
    stride: usize,
}
impl Mask {
    pub fn empty(w: usize, h: usize) -> Self {
        let stride = w.div_ceil(64);
        Self {
            bits: vec![0; stride * h],
            w,
            stride,
        }
    }
    pub fn from_fn(w: usize, h: usize, mut f: impl FnMut(usize) -> bool) -> Self {
        let mut m = Self::empty(w, h);
        for y in 0..h {
            for x in 0..w {
                m.bits[y * m.stride + x / 64] |= (f(y * w + x) as u64) << (x % 64);
            }
        }
        m
    }
    pub fn set(&mut self, i: usize) {
        let x = i % self.w;
        self.bits[i / self.w * self.stride + x / 64] |= 1 << (x % 64);
    }
    #[inline]
    pub fn at(&self, i: usize) -> bool {
        let x = i % self.w;
        self.bits[i / self.w * self.stride + x / 64] >> (x % 64) & 1 != 0
    }
    fn trim(&mut self) {
        let keep = u64::MAX >> ((64 - self.w % 64) % 64);
        for row in self.bits.chunks_exact_mut(self.stride) {
            row[self.stride - 1] &= keep
        }
    }
    fn invert(&mut self) {
        for x in &mut self.bits {
            *x = !*x
        }
        self.trim();
    }
    pub fn shrink(mut self, r: usize) -> Self {
        self.invert();
        let mut out = self.grow(r);
        out.invert();
        out
    }
    pub fn grow(mut self, r: usize) -> Self {
        let mut tmp = vec![0; self.bits.len()];
        let mut reach = 0;
        while reach < r {
            let d = (reach + 1).min(r - reach);
            for (a, b) in self
                .bits
                .chunks_exact(self.stride)
                .zip(tmp.chunks_exact_mut(self.stride))
            {
                for (i, &x) in a.iter().enumerate() {
                    b[i] = x
                        | x << d
                        | x >> d
                        | if i > 0 { a[i - 1] >> (64 - d) } else { 0 }
                        | if i + 1 < a.len() {
                            a[i + 1] << (64 - d)
                        } else {
                            0
                        };
                }
            }
            let j = d * self.stride;
            self.bits.copy_from_slice(&tmp);
            if j < tmp.len() {
                for (a, b) in self.bits[j..].iter_mut().zip(&tmp) {
                    *a |= *b
                }
                for (a, b) in self.bits.iter_mut().zip(&tmp[j..]) {
                    *a |= *b
                }
            }
            reach += d;
        }
        self.trim();
        self
    }
    pub fn or(mut self, other: &Self) -> Self {
        for (a, b) in self.bits.iter_mut().zip(&other.bits) {
            *a |= *b
        }
        self
    }
    pub fn ones(&self) -> impl Iterator<Item = usize> + '_ {
        self.bits.iter().enumerate().flat_map(|(i, &word)| {
            let mut x = word;
            let base = i / self.stride * self.w + i % self.stride * 64;
            std::iter::from_fn(move || {
                if x == 0 {
                    return None;
                }
                let i = x.trailing_zeros() as usize;
                x &= x - 1;
                Some(base + i)
            })
        })
    }
}

pub fn reflect(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let i = i.rem_euclid((2 * n - 2) as isize) as usize;
    i.min(2 * n - 2 - i)
}
#[cfg(test)]
#[test]
fn borders() {
    for w in [2, 63, 64, 65, 201] {
        let m = Mask::from_fn(w, 9, |i| i == w * 4 + 1);
        for r in [1, 2, 6, 12, 24] {
            let a = m.clone().grow(r);
            assert_eq!(a.ones().count(), (2 * r + 1).min(9) * (r + 2).min(w));
            assert!(a.clone().shrink(r).at(4 * w + 1));
        }
    }
}
