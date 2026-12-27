use super::*;
use glam::{DVec2, DVec3, Vec3, Vec4};
use rayon::prelude::*;
use regex::Regex;
use std::collections::HashMap;

pub trait RayCast: Sync {
    fn blocked(&self, origins: [Vec3; 4], d: Vec3) -> bool;
}
struct Bounds {
    lo: Vec3,
    hi: Vec3,
    end: u32,
    start: u32,
    count: u32,
}

struct Tree {
    tris: Vec<[Vec3; 3]>,
    nodes: Vec<Bounds>,
}
impl Tree {
    fn build(src: &[[DVec3; 3]], solid: &[bool]) -> Self {
        let mut tris = Vec::with_capacity(solid.iter().filter(|&&s| s).count());
        for (&p, &s) in src.iter().zip(solid) {
            if s {
                tris.push(p.map(|v| v.as_vec3()))
            }
        }
        let mut t = Self {
            tris,
            nodes: vec![],
        };
        if !t.tris.is_empty() {
            t.branch(0, t.tris.len(), 0)
        }
        t
    }
    fn branch(&mut self, start: usize, n: usize, depth: u32) {
        let mut lo = Vec3::INFINITY;
        let mut hi = Vec3::NEG_INFINITY;
        let mut min = lo;
        let mut max = hi;
        let faces = &mut self.tris[start..start + n];
        for &[a, b, c] in faces.iter() {
            let x = a.min(b).min(c);
            let y = a.max(b).max(c);
            lo = lo.min(x);
            hi = hi.max(y);
            min = min.min(x + y);
            max = max.max(x + y);
        }
        let at = self.nodes.len();
        let leaf = n <= 4;
        self.nodes.push(Bounds {
            lo,
            hi,
            start: start as u32,
            count: if leaf { n as u32 } else { 0 },
            end: 0,
        });
        if !leaf {
            // Bin by box centre. Long, thin panels otherwise straddle most splits.
            let axis = (max - min).max_position();
            let scale = 8. / (max[axis] - min[axis]).max(1e-15);
            let bin =
                |x: Vec3, y: Vec3| (((x[axis] + y[axis] - min[axis]) * scale) as usize).min(7);
            let mut bins = [(Vec3::INFINITY, Vec3::NEG_INFINITY, 0usize); 8];
            for &[a, b, c] in faces.iter() {
                let x = a.min(b).min(c);
                let y = a.max(b).max(c);
                let b = &mut bins[bin(x, y)];
                b.0 = b.0.min(x);
                b.1 = b.1.max(y);
                b.2 += 1;
            }
            let cost = |bins: &[(Vec3, Vec3, usize)]| {
                let (mut a, mut b, mut k) = (Vec3::INFINITY, Vec3::NEG_INFINITY, 0);
                for &(x, y, n) in bins {
                    a = a.min(x);
                    b = b.max(y);
                    k += n
                }
                let e = b - a;
                if k == 0 {
                    f32::INFINITY
                } else {
                    (e.x * e.y + e.y * e.z + e.x * e.z) * k as f32
                }
            };
            let mut split = 0;
            let mut best = f32::INFINITY;
            for j in 1..8 {
                let score = cost(&bins[..j]) + cost(&bins[j..]);
                if score < best {
                    split = j;
                    best = score
                }
            }
            let mut k = 0;
            if depth < 48 && split != 0 {
                for i in 0..n {
                    let [a, b, c] = faces[i];
                    if bin(a.min(b).min(c), a.max(b).max(c)) < split {
                        faces.swap(k, i);
                        k += 1
                    }
                }
            }
            if k == 0 || k == n {
                k = n / 2
            }
            self.branch(start, k, depth + 1);
            self.branch(start + k, n - k, depth + 1)
        }
        self.nodes[at].end = self.nodes.len() as u32;
    }
}
// Four rays per direction, one per surface sample. Test all four together.
impl RayCast for Tree {
    fn blocked(&self, origins: [Vec3; 4], d: Vec3) -> bool {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("fma") {
            // SAFETY: the running CPU supports the required instruction set.
            return unsafe { self.fused(origins, d) };
        }
        self.trace(origins, d)
    }
}
impl Tree {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "fma")]
    unsafe fn fused(&self, origins: [Vec3; 4], d: Vec3) -> bool {
        self.trace(origins, d)
    }
    // Preserve the order of rounded products at grazing edges.
    #[inline(always)]
    fn trace(&self, origins: [Vec3; 4], d: Vec3) -> bool {
        let [x, y, z] = [0, 1, 2].map(|k| Vec4::from_array(origins.map(|p| p[k])));
        let inv = d.recip().clamp(Vec3::splat(-1e30), Vec3::splat(1e30));
        let mut i = 0;
        let mut hits = 0;
        let v = Vec4::splat;
        while i < self.nodes.len() {
            let node = &self.nodes[i];
            let (ax, bx) = ((v(node.lo.x) - x) * inv.x, (v(node.hi.x) - x) * inv.x);
            let (ay, by) = ((v(node.lo.y) - y) * inv.y, (v(node.hi.y) - y) * inv.y);
            let (az, bz) = ((v(node.lo.z) - z) * inv.z, (v(node.hi.z) - z) * inv.z);
            let near = ax.min(bx).max(ay.min(by)).max(az.min(bz)).max(Vec4::ZERO);
            let far = ax.max(bx).min(ay.max(by)).min(az.max(bz));
            let lanes = (near * (1. - 3. * f32::EPSILON))
                .cmple(far * (1. + 3. * f32::EPSILON))
                .bitmask()
                & !hits;
            if lanes == 0 {
                i = node.end as usize;
                continue;
            }
            for &tri in &self.tris[node.start as usize..(node.start + node.count) as usize] {
                // Plücker edge functions on origin-relative vertices preserve shared edges.
                let rel = |q: Vec3| [v(q.x) - x, v(q.y) - y, v(q.z) - z];
                let [a, b, c] = tri.map(rel);
                let sub = |a: [Vec4; 3], b: [Vec4; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
                let add = |a: [Vec4; 3], b: [Vec4; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
                let dir = [v(d.x), v(d.y), v(d.z)];
                let dot = |a: [Vec4; 3], b: [Vec4; 3]| {
                    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]))
                };
                let cross = |a: [Vec4; 3], b: [Vec4; 3]| {
                    [
                        a[1].mul_add(b[2], -a[2] * b[1]),
                        a[2].mul_add(b[0], -a[0] * b[2]),
                        a[0].mul_add(b[1], -a[1] * b[0]),
                    ]
                };
                let (ca, ab, bc) = (sub(c, a), sub(a, b), sub(b, c));
                let u = dot(cross(ca, add(c, a)), dir);
                let w = dot(cross(ab, add(a, b)), dir);
                let h = dot(cross(bc, add(b, c)), dir);
                let eps = (u + w + h).abs() * f32::EPSILON;
                let inside = u.min(w).min(h).cmpge(-eps) | u.max(w).max(h).cmple(eps);
                if inside.bitmask() & lanes == 0 {
                    continue;
                }
                let n1 = cross(ca, ab);
                let n2 = cross(ab, bc);
                let choose = |k: usize| {
                    let i = (k + 2) % 3;
                    let j = (k + 1) % 3;
                    Vec4::select(
                        (ca[i] * ab[j]).abs().cmplt((ab[i] * bc[j]).abs()),
                        n1[k],
                        n2[k],
                    )
                };
                let normal = [choose(0), choose(1), choose(2)];
                let den = dot(normal, dir);
                hits |= lanes
                    & (inside & den.cmpne(Vec4::ZERO) & (dot(normal, a) / den).cmpge(Vec4::ZERO))
                        .bitmask();
                if hits == 15 {
                    return true;
                }
            }
            i += 1;
        }
        false
    }
}
fn open(r: &impl RayCast, p: [DVec3; 3], directions: &[DVec3], front: bool) -> bool {
    let center = (p[0] + p[1] + p[2]) / 3.;
    let normal = if front {
        (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero()
    } else {
        DVec3::ZERO
    };
    for &d in directions {
        if front && normal.dot(d) <= 0.25 {
            continue;
        }

        let pts = [
            center,
            p[0] * 0.75 + center * 0.25,
            p[1] * 0.75 + center * 0.25,
            p[2] * 0.75 + center * 0.25,
        ];
        if !r.blocked(
            pts.map(|q| {
                if front {
                    (q + normal * 0.002 + d * 0.001).as_vec3()
                } else {
                    (q + d * 0.003).as_vec3()
                }
            }),
            d.as_vec3(),
        ) {
            return true;
        }
    }
    false
}
pub(crate) fn raster(map: &mut [bool], uv: [DVec2; 3], res: i32) {
    let [a, b, c] = uv.map(|v| DVec2::new(v.x, 1. - v.y) * res as f64);
    let det = (b.y - c.y) * (a.x - c.x) + (c.x - b.x) * (a.y - c.y);
    if !det.is_finite() || det.abs() <= 1e-12 {
        return;
    }
    let lo = (a.min(b).min(c) - 0.5).floor();
    let hi = (a.max(b).max(c) + 0.5).ceil();
    if (hi - lo).max_element() > 2. * res as f64 {
        return;
    }
    for y in lo.y as i32..=hi.y as i32 {
        for x in lo.x as i32..=hi.x as i32 {
            let dx = x as f64 + 0.5 - c.x;
            let dy = y as f64 + 0.5 - c.y;
            let s = ((b.y - c.y) * dx + (c.x - b.x) * dy) / det;
            let t = ((c.y - a.y) * dx + (a.x - c.x) * dy) / det;
            if s >= -1e-6 && t >= -1e-6 && 1. - s - t >= -1e-6 {
                map[(y.rem_euclid(res) * res + x.rem_euclid(res)) as usize] = true;
            }
        }
    }
}
fn coverage(uv: [DVec2; 3], map: &[bool], res: usize, blind: bool) -> usize {
    let [a, b, c] = uv;
    let (v, w, s, t) = if blind {
        (0.7, 0.15, 0.45, 0.1)
    } else {
        (0.8, 0.1, 0.5, 0.)
    };
    let samples = [
        a * (1. / 3.) + b * (1. / 3.) + c * (1. / 3.),
        a * v + b * w + c * w,
        a * w + b * v + c * w,
        a * w + b * w + c * v,
        a * s + b * s + c * t,
        a * t + b * s + c * s,
        a * s + b * t + c * s,
    ];
    samples
        .into_iter()
        .filter(|q| {
            let px = |x: f64| ((x * res as f64).rem_euclid(res as f64) as usize) % res;
            map[px(1. - q.y) * res + px(q.x)]
        })
        .count()
}
// NumPy default_rng(0), PCG64. Sampling order changes which damaged parts survive.
struct Random(u128);
impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(47026247687942121848144207491837523525)
            .wrapping_add(87136372517582989555478159403783844777);
        let x = (self.0 >> 64) as u64 ^ self.0 as u64;
        (x.rotate_right((self.0 >> 122) as u32) >> 11) as f64 / 9007199254740992.
    }
    fn sample(&mut self, p: [DVec3; 3], mut f: impl FnMut(DVec3)) -> Result<()> {
        let [a, b, c] = p;
        let n = ((b - a).cross(c - a).length() * 0.5 / 0.0009)
            .ceil()
            .min(20000.) as usize
            + 1;
        for _ in 0..n {
            let (mut u, mut v) = (self.next(), self.next());
            if u + v > 1. {
                u = 1. - u;
                v = 1. - v
            }
            f(a + u * (b - a) + v * (c - a))
        }
        Ok(())
    }
}
const R: f64 = 0.045;
fn cell(p: DVec3) -> [i32; 3] {
    (p / R).floor().as_ivec3().to_array()
}
#[derive(Default)]
struct Points {
    grid: HashMap<[i32; 3], u32>,
    points: Vec<(DVec3, u32)>,
}
impl Points {
    fn insert(&mut self, p: DVec3) {
        let old = self.grid.insert(cell(p), self.points.len() as u32);
        self.points.push((p, old.unwrap_or(u32::MAX)))
    }
    fn near(&self, p: DVec3) -> bool {
        let [x, y, z] = cell(p);
        for i in x - 1..=x + 1 {
            for j in y - 1..=y + 1 {
                for k in z - 1..=z + 1 {
                    let Some(mut a) = self.grid.get(&[i, j, k]).copied() else {
                        continue;
                    };
                    while let Some(&(q, b)) = self.points.get(a as usize) {
                        if q.distance_squared(p) < R * R {
                            return true;
                        }
                        a = b
                    }
                }
            }
        }
        false
    }
}
fn group(a: &Aircraft, select: impl Fn(usize) -> bool) -> Vec<Vec<usize>> {
    let mut by = vec![vec![]; a.mesh.mats.len()];
    for (i, &m) in a.mesh.mat.iter().enumerate() {
        if select(i) && a.uv[i].iter().all(|v| v.is_finite()) {
            by[m as usize].push(i)
        }
    }
    by
}
fn doubles(a: &Aircraft, drop: &mut [bool]) -> Result<()> {
    let m = &a.mesh;
    let hidden = &m.hidden;
    if hidden.iter().all(|&x| x) || !hidden.iter().any(|&x| x) {
        return Ok(());
    }
    let mut score = vec![(0., 0.); m.parts.len()];
    for list in group(a, |_| true) {
        if !list.iter().any(|&i| hidden[i]) {
            continue;
        }
        let mut mask = vec![false; 512 * 512];
        for &i in &list {
            if !hidden[i] {
                raster(&mut mask, a.uv[i], 512)
            }
        }
        for i in list {
            if hidden[i] {
                let [p, q, r] = a.p[i];
                let area = (q - p).cross(r - p).length() + 1e-12;
                let t = &mut score[m.part[i] as usize];
                t.0 += area * coverage(a.uv[i], &mask, 512, false) as f64 / 7.;
                t.1 += area;
            }
        }
    }
    let mut points = Points::default();
    let mut rng = Random(35399562948360463058890781895381311971);
    let mut start = 0;
    while start < hidden.len() {
        let obj = m.part[start];
        let mut end = start + 1;
        while end < hidden.len() && m.part[end] == obj {
            end += 1
        }
        if hidden[start] {
            let (sum, area) = score[obj as usize];
            let ratio = sum / area;
            if ratio >= 0.9 {
                drop[start..end].fill(true)
            } else if ratio >= 0.6 {
                if points.points.is_empty() {
                    for (i, &p) in a.p.iter().enumerate() {
                        if !hidden[i] {
                            check(points.points.len() < 12000000)?;
                            rng.sample(p, |q| points.insert(q))?
                        }
                    }
                }
                let (mut n, mut hits) = (0usize, 0usize);
                for &p in &a.p[start..end] {
                    rng.sample(p, |q| {
                        n += 1;
                        hits += points.near(q) as usize
                    })?
                }
                if hits * 5 >= 3 * n {
                    drop[start..end].fill(true)
                }
            }
        }
        start = end;
    }
    Ok(())
}

pub(crate) fn filter(a: &mut Aircraft) -> Result<()> {
    let ghost = Regex::new(r"(?i)vape|_vfx_|^helper$|_owv|_anti_collision_|_position[lrt]$")
        .expect("constant pattern");
    let fx=Regex::new("(?i)glass|steklo|blur|disk|flame|forsa|afterburn|wisp|vapor|skeleton|shadow|light|lamp|bano|banno").expect("constant pattern");
    let flags: Vec<_> = a
        .mesh
        .mats
        .iter()
        .map(|m| {
            (
                ghost.is_match(m),
                fx.is_match(m) || !matches!(a.mats[m].blending, 0 | 2),
            )
        })
        .collect();
    let mut solid: Vec<_> = a
        .mesh
        .hidden
        .iter_mut()
        .zip(&a.mesh.mat)
        .map(|(h, &m)| {
            let (g, f) = flags[m as usize];
            *h |= g;
            !*h && !f
        })
        .collect();
    let mut gone = vec![false; a.p.len()];
    doubles(a, &mut gone)?;
    a.note.hidden_doubles = gone.iter().filter(|&&x| x).count();
    let mut dirs = vec![];
    let mut all = vec![];
    for x in -1i32..=1 {
        for y in -1i32..=1 {
            for z in -1i32..=1 {
                let v = DVec3::new(x as f64, y as f64, z as f64);
                if v == DVec3::ZERO {
                    continue;
                }
                if v.length_squared() != 2. {
                    dirs.push(v.normalize())
                }
                all.push(v.normalize())
            }
        }
    }
    dirs.sort_by_key(|d| d.x.abs().max(d.y.abs()).max(d.z.abs()) < 1.);
    let tree = Tree::build(&a.p, &solid);
    gone.par_iter_mut().enumerate().for_each(|(i, g)| {
        if !*g {
            *g = !open(&tree, a.p[i], &dirs, false)
        }
    });
    drop(tree);
    a.note.enclosed = gone.iter().filter(|&&x| x).count() - a.note.hidden_doubles;
    for (i, s) in solid.iter_mut().enumerate() {
        *s &= !gone[i]
    }
    let tree = Tree::build(&a.p, &solid);
    let seen: Vec<_> = solid
        .par_iter()
        .enumerate()
        .map(|(i, &s)| s && open(&tree, a.p[i], &all, true))
        .collect();
    drop(tree);
    for list in group(a, |i| solid[i]) {
        if !list.iter().any(|&i| seen[i]) || !list.iter().any(|&i| !seen[i]) {
            continue;
        }
        let mut mask = vec![false; 1024 * 1024];
        for &i in &list {
            if seen[i] {
                raster(&mut mask, a.uv[i], 1024)
            }
        }
        for i in list {
            if !seen[i] && coverage(a.uv[i], &mask, 1024, true) >= 6 {
                gone[i] = true;
                a.note.blind += 1
            }
        }
    }
    let m = &mut a.mesh;
    let n = gone.len() - a.note.hidden_doubles - a.note.enclosed - a.note.blind;
    a.note.kept = n;
    m.p.reserve_exact(n);
    m.uv.reserve_exact(n);
    for (i, &skip) in gone.iter().enumerate() {
        if !skip {
            let j = m.p.len();
            m.p.push(a.p[i].map(|v| v.as_vec3()));
            a.p[j] = a.p[i];
            m.uv.push(a.uv[i].map(|v| v.as_vec2()));
            m.uv1[j] = m.uv1[i];
            m.mat[j] = m.mat[i];
            m.part[j] = m.part[i];
            m.hidden[j] = m.hidden[i];
            a.ctl[j] = a.ctl[i];
        }
    }
    a.p.truncate(n);
    a.uv = vec![];
    m.uv1.truncate(n);
    m.mat.truncate(n);
    m.part.truncate(n);
    m.hidden.truncate(n);
    a.ctl.truncate(n);
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rays() {
        let tris = [[DVec3::ZERO, DVec3::X, DVec3::Y]];
        let t = Tree::build(&tris, &[true]);
        let o = Vec3::new(0.2, 0.2, 1.);
        assert!(t.blocked([o; 4], -Vec3::Z));
        assert!(!t.blocked([o; 4], Vec3::Z));
        assert!(!t.blocked([o + Vec3::X; 4], -Vec3::Z));
    }
    #[test]
    fn numpy_rng() {
        assert_eq!(
            Random(35399562948360463058890781895381311971).next(),
            0.6369616873214543
        )
    }
}
