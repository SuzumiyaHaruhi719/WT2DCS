use super::*;
use glam::DQuat;

#[derive(Copy, Clone)]
pub(super) struct Xf {
    pub s: f64,
    pub r: M,
    pub t: V,
}
impl Xf {
    pub const ID: Self = Self {
        s: 1.,
        r: M::IDENTITY,
        t: V::ZERO,
    };
    pub fn at(self, p: V) -> V {
        self.s * (self.r * p) + self.t
    }
    pub fn after(self, a: Self) -> Self {
        Self {
            s: self.s * a.s,
            r: self.r * a.r,
            t: self.at(a.t),
        }
    }
    pub fn matrix(self) -> Matrix {
        let mut m = [[0.; 4]; 4];
        for (i, row) in m.iter_mut().take(3).enumerate() {
            *row = (self.s * self.r.row(i)).extend(self.t[i]).to_array()
        }
        m[3][3] = 1.;
        m
    }
    pub fn angle(self) -> f64 {
        ((self.r.x_axis.x + self.r.y_axis.y + self.r.z_axis.z - 1.) * 0.5)
            .clamp(-1., 1.)
            .acos()
            .to_degrees()
    }
}
pub(super) fn outer(a: V, b: V) -> M {
    M::from_cols(a * b.x, a * b.y, a * b.z)
}

// Symmetric Jacobi rotations. Return eigenvectors as rows, in ascending order.
fn eigen<const N: usize>(mut h: [[f64; N]; N]) -> [(f64, [f64; N]); N] {
    let mut v: [[f64; N]; N] = std::array::from_fn(|i| std::array::from_fn(|j| f64::from(i == j)));
    for _ in 0..32 {
        let mut done = true;
        for i in 0..N {
            for j in i + 1..N {
                if h[i][j].abs() <= 1e-15 * (1. + h[i][i].abs() + h[j][j].abs()) {
                    continue;
                }
                done = false;
                let (s, c) = (0.5 * (2. * h[i][j]).atan2(h[j][j] - h[i][i])).sin_cos();
                for k in 0..N {
                    (h[i][k], h[j][k]) = (c * h[i][k] - s * h[j][k], s * h[i][k] + c * h[j][k]);
                    (v[i][k], v[j][k]) = (c * v[i][k] - s * v[j][k], s * v[i][k] + c * v[j][k]);
                }
                for row in &mut h {
                    (row[i], row[j]) = (c * row[i] - s * row[j], s * row[i] + c * row[j]);
                }
            }
        }
        if done {
            break;
        }
    }
    let mut out = std::array::from_fn(|i| (h[i][i], v[i]));
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out
}
pub(super) fn axes(p: &[Point]) -> (V, M, bool) {
    let c = p.iter().map(|x| x.p).sum::<V>() / p.len() as f64;
    let h = p
        .iter()
        .map(|x| outer(x.p - c, x.p - c))
        .fold(M::ZERO, |s, v| s + v);
    let e = eigen(h.to_cols_array_2d());
    (
        c,
        M::from_cols_array_2d(&e.map(|x| x.1)),
        (e[0].0 / e[1].0).sqrt() < 0.15,
    )
}

// Horn's quaternion form of the proper rotation in Umeyama's fit.
pub(super) fn similar(pairs: impl Iterator<Item = (V, V)> + Clone, lo: f64, hi: f64) -> Result<Xf> {
    let (mut a, mut b, mut n) = (V::ZERO, V::ZERO, 0.);
    for (p, q) in pairs.clone() {
        a += p;
        b += q;
        n += 1.;
    }
    if n < 3. {
        return Err(Error::Skin);
    }
    a /= n;
    b /= n;
    let mut h = M::ZERO;
    let mut var = 0.;
    for (p, q) in pairs {
        h += outer(p - a, q - b);
        var += (p - a).length_squared();
    }
    if var <= 1e-16 {
        return Err(Error::Skin);
    }
    let [[xx, yx, zx], [xy, yy, zy], [xz, yz, zz]] = h.to_cols_array_2d();
    let (gain, v) = eigen([
        [xx - yy - zz, xy + yx, xz + zx, yz - zy],
        [xy + yx, yy - xx - zz, yz + zy, zx - xz],
        [xz + zx, yz + zy, zz - xx - yy, xy - yx],
        [yz - zy, zx - xz, xy - yx, xx + yy + zz],
    ])[3];
    let r = M::from_quat(DQuat::from_array(v).normalize());
    let s = (gain / var).clamp(lo, hi);
    if !s.is_finite() || s <= 0. || !r.is_finite() {
        return Err(Error::Skin);
    }
    Ok(Xf {
        s,
        r,
        t: b - s * (r * a),
    })
}

pub(super) fn quantile(x: &mut [f64], frac: f64) -> f64 {
    if x.is_empty() {
        return f64::INFINITY;
    }
    let k = (x.len() - 1) as f64 * frac;
    let (_, v, r) = x.select_nth_unstable_by(k as usize, f64::total_cmp);
    if k.fract() == 0. {
        *v
    } else {
        *v + (r.iter().copied().fold(f64::INFINITY, f64::min) - *v) * k.fract()
    }
}

#[test]
fn rotation_and_scale() -> Result<()> {
    let t = Xf {
        s: 1.044,
        r: M::from_rotation_z(0.72),
        t: V::new(3., -1., 0.5),
    };
    let p = [V::ZERO, V::X, V::Y, V::Z, V::new(2., 3., -1.)];
    let x = similar(p.into_iter().map(|v| (v, t.at(v))), 0.9, 1.1)?;
    for v in p {
        assert!(x.at(v).distance(t.at(v)) < 1e-12)
    }
    Ok(())
}
