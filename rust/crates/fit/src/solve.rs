//! Normal equations on the active lattice. Each node pair has a symmetric 3x3 block.
//! Use the trace/3 of each block for the scalar Cholesky preconditioner: bending
//! is isotropic and the remaining (nn' + .04 I) term has condition number 26.
use super::*;

#[derive(Clone, Copy, Default)]
pub(super) struct Block([f64; 6]);
impl Block {
    pub fn plane(n: V, w: f64) -> Self {
        let [x, y, z] = n.to_array();
        Self(
            [
                x * x + 0.04,
                y * y + 0.04,
                z * z + 0.04,
                x * y,
                x * z,
                y * z,
            ]
            .map(|a| a * w),
        )
    }
    #[inline]
    pub fn add(&mut self, b: Self, k: f64) {
        for (a, v) in self.0.iter_mut().zip(b.0) {
            *a += k * v;
        }
    }
    fn iso(&mut self, x: f64) {
        for v in &mut self.0[..3] {
            *v += x
        }
    }
    #[inline]
    fn mul(self, v: V) -> V {
        let [x, y, z, a, b, c] = self.0;
        V::new(
            v.x * x + v.y * a + v.z * b,
            v.x * a + v.y * y + v.z * c,
            v.x * b + v.y * c + v.z * z,
        )
    }
}
pub(super) struct System {
    n: [usize; 3],
    stride: [usize; 3],
    on: Vec<bool>,
    // Only the positive half of the 7x7x7 neighbourhood.
    rows: Vec<[Block; 172]>,
    g: Vec<V>,
}
impl System {
    pub fn new(n: [usize; 3]) -> Self {
        let size = n.iter().product();
        Self {
            n,
            stride: [n[1] * n[2], n[2], 1],
            on: vec![false; size],
            rows: vec![[Block::default(); 172]; size],
            g: vec![V::ZERO; size],
        }
    }
    pub fn scatter(&mut self, ix: &[usize; 64], g: &[V; 64], h: &[Block; 1000]) {
        // A pair of 4x4x4 basis functions uses one of ten products on each axis.
        let pair = |i: usize, j: usize| i.min(j) + j.max(i) * (1 + j.max(i)) / 2;
        for (i, &u) in ix.iter().enumerate() {
            self.on[u] = true;
            self.g[u] += g[i];
            let a = [i / 16, i / 4 % 4, i % 4];
            for j in i..64 {
                let b = [j / 16, j / 4 % 4, j % 4];
                let k = 100 * pair(a[0], b[0]) + 10 * pair(a[1], b[1]) + pair(a[2], b[2]);
                let delta = 49 * b[0] + 7 * b[1] + b[2] - (49 * a[0] + 7 * a[1] + a[2]);
                self.rows[u][delta].add(h[k], 1.);
            }
        }
    }
    fn penalty<const N: usize>(
        &mut self,
        ix: [usize; N],
        delta: [usize; N],
        coeff: [f64; N],
        mu: f64,
    ) {
        if ix.iter().all(|&i| self.on[i]) {
            for i in 0..N {
                for j in i..N {
                    self.rows[ix[i]][delta[j] - delta[i]].iso(mu * coeff[i] * coeff[j]);
                }
            }
        }
    }
    fn bend(&mut self, mu: f64) {
        let pitch = [49, 7, 1];
        for i in 0..self.on.len() {
            if !self.on[i] {
                continue;
            }
            self.rows[i][0].iso(2e-4);
            let left: [usize; 3] =
                std::array::from_fn(|a| self.n[a] - i / self.stride[a] % self.n[a]);
            for a in 0..3 {
                let (s, x) = (self.stride[a], pitch[a]);
                if left[a] > 2 {
                    self.penalty([i, i + s, i + 2 * s], [0, x, 2 * x], [1., -2., 1.], mu);
                }
                for b in a + 1..3 {
                    let (t, y) = (self.stride[b], pitch[b]);
                    if left[a] > 1 && left[b] > 1 {
                        self.penalty(
                            [i, i + t, i + s, i + s + t],
                            [0, y, x, x + y],
                            [1., -1., -1., 1.],
                            mu * 1.41 * 1.41,
                        );
                    }
                }
            }
        }
    }
    pub fn solve(mut self, stiff: f64) -> Result<Vec<V>> {
        self.bend(stiff * 0.02);
        let active: Vec<_> = (0..self.on.len()).filter(|&i| self.on[i]).collect();
        if active.is_empty() {
            return Err(Error::Skin);
        }
        let m = active.len();
        let mut index = vec![0; self.on.len()];
        for (i, &u) in active.iter().enumerate() {
            index[u] = i
        }
        let off: [isize; 172] = std::array::from_fn(|k| {
            let l = k + 171;
            ((l / 49) as isize - 3) * self.stride[0] as isize
                + ((l / 7 % 7) as isize - 3) * self.stride[1] as isize
                + (l % 7) as isize
                - 3
        });
        let mut links = Vec::new();
        let mut cuts = vec![0];
        let mut band = Vec::with_capacity(m);
        for &u in &active {
            let i = index[u];
            for (&b, &d) in self.rows[u].iter().zip(&off) {
                if b.0[0] == 0. && b.0[1] == 0. && b.0[2] == 0. {
                    continue;
                }
                let j = index[u.wrapping_add_signed(d)];
                links.push((j, b));
            }
            let width = links.last().ok_or(Error::Skin)?.0 + 1 - i;
            let mut row = vec![0.; width];
            for &(j, b) in &links[cuts[i]..] {
                row[j - i] = (b.0[0] + b.0[1] + b.0[2]) / 3.;
            }
            band.push(row);
            cuts.push(links.len());
        }
        drop(self.rows);
        let chol = Cholesky::factor(band)?;
        let mut x = vec![V::ZERO; m];
        let mut r = active.iter().map(|&i| self.g[i]).collect::<Vec<_>>();
        let mut p = r.clone();
        chol.apply(&mut p);
        let dot = |a: &[V], b: &[V]| a.iter().zip(b).map(|(u, v)| u.dot(*v)).sum::<f64>();
        let mut rho = dot(&r, &p);
        let tol = rho * 1e-16;
        let mut q = vec![V::ZERO; m];
        for _ in 0..80 {
            if rho <= tol {
                break;
            }
            q.fill(V::ZERO);
            for i in 0..m {
                let mut v = links[cuts[i]].1.mul(p[i]);
                for &(j, a) in &links[cuts[i] + 1..cuts[i + 1]] {
                    v += a.mul(p[j]);
                    q[j] += a.mul(p[i]);
                }
                q[i] += v;
            }
            let step = rho / dot(&p, &q);
            for i in 0..m {
                x[i] += step * p[i];
                r[i] -= step * q[i];
            }
            q.copy_from_slice(&r);
            chol.apply(&mut q);
            let next = dot(&r, &q);
            let ratio = next / rho;
            for i in 0..m {
                p[i] = q[i] + ratio * p[i];
            }
            rho = next;
        }
        if !rho.is_finite() || rho > tol {
            return Err(Error::Solve);
        }
        let mut out = vec![V::ZERO; self.on.len()];
        for (i, v) in active.into_iter().zip(x) {
            out[i] = v.clamp(V::splat(-0.6), V::splat(0.6))
        }
        Ok(out)
    }
}

struct Cholesky(Vec<Vec<f64>>);
impl Cholesky {
    fn factor(mut a: Vec<Vec<f64>>) -> Result<Self> {
        for i in 0..a.len() {
            let (done, rest) = a.split_at_mut(i + 1);
            let row = &mut done[i];
            if row[0] <= 0. {
                return Err(Error::Solve);
            }
            row[0] = 1. / row[0].sqrt();
            let inv = row[0];
            for v in &mut row[1..] {
                *v *= inv
            }
            for (k, dst) in rest.iter_mut().take(row.len() - 1).enumerate() {
                let src = &row[k + 1..];
                if src[0] == 0. {
                    continue;
                }
                if dst.len() < src.len() {
                    dst.resize(src.len(), 0.)
                }
                for (x, y) in dst.iter_mut().zip(src) {
                    *x -= src[0] * y
                }
            }
        }
        Ok(Self(a))
    }
    fn apply(&self, p: &mut [V]) {
        for (i, row) in self.0.iter().enumerate() {
            p[i] *= row[0];
            let v = p[i];
            for (x, k) in p[i + 1..].iter_mut().zip(&row[1..]) {
                *x -= v * *k
            }
        }
        for (i, row) in self.0.iter().enumerate().rev() {
            let mut v = p[i];
            for (x, k) in p[i + 1..].iter().zip(&row[1..]) {
                v -= *x * *k
            }
            p[i] = v * row[0];
        }
    }
}

#[test]
fn constant_translation_survives_bending() -> Result<()> {
    let mut s = System::new([4, 4, 4]);
    let mut h = [Block::default(); 1000];
    for i in [0, 2, 5, 9] {
        for j in [0, 2, 5, 9] {
            for k in [0, 2, 5, 9] {
                h[100 * i + 10 * j + k] = Block::plane(V::Z, 1.);
            }
        }
    }
    let g = V::new(0.001, 0.002, 0.03);
    s.scatter(&std::array::from_fn(|i| i), &[g; 64], &h);
    let want = g / V::new(0.0402, 0.0402, 1.0402);
    for x in s.solve(60.)? {
        assert!(x.distance(want) < 1e-8)
    }
    Ok(())
}
