use rayon::prelude::*;

#[derive(Clone, Copy, Debug, Default)]
pub struct Grid {
    pub w: usize,
    pub h: usize,
}
#[derive(Clone, Copy, Default)]
pub(crate) struct Bounds {
    pub x: usize,
    pub y: usize,
    pub right: usize,
    pub bottom: usize,
    pub area: usize,
}
impl Bounds {
    pub fn grid(self) -> Grid {
        Grid {
            w: self.right - self.x,
            h: self.bottom - self.y,
        }
    }
    pub fn expand(self, g: Grid, r: usize) -> Self {
        Self {
            x: self.x.saturating_sub(r),
            y: self.y.saturating_sub(r),
            right: (self.right + r).min(g.w),
            bottom: (self.bottom + r).min(g.h),
            ..self
        }
    }
    pub fn indices(self, g: Grid) -> impl Iterator<Item = usize> {
        (self.y..self.bottom).flat_map(move |y| y * g.w + self.x..y * g.w + self.right)
    }
    pub fn at(self, g: Grid, i: usize) -> usize {
        let w = self.right - self.x;
        (self.y + i / w) * g.w + self.x + i % w
    }
}
pub(crate) struct Labels {
    pub ids: Vec<u32>,
    pub boxes: Vec<Bounds>,
}
impl Labels {
    pub fn at(&self, i: usize) -> usize {
        self.ids[i] as usize
    }
}
impl Grid {
    pub fn len(self) -> usize {
        self.w * self.h
    }
    pub fn is_empty(self) -> bool {
        self.w == 0 || self.h == 0
    }
    pub(crate) fn window(self, i: usize, r: usize) -> Bounds {
        let (x, y) = (i % self.w, i / self.w);
        Bounds {
            x,
            y,
            right: x + 1,
            bottom: y + 1,
            area: 1,
        }
        .expand(self, r)
    }
    pub(crate) fn map<T: Send>(self, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
        (0..self.len()).into_par_iter().map(f).collect()
    }
    pub(crate) fn cc(self, m: &[u8]) -> Labels {
        self.labels(m, true)
    }
    pub(crate) fn labels(self, m: &[u8], diag: bool) -> Labels {
        let w = self.w;
        let mut ids = vec![0u32; self.len()];
        let mut link = vec![0u32];
        fn root(link: &mut [u32], mut i: u32) -> u32 {
            while link[i as usize] != i {
                let q = link[link[i as usize] as usize];
                link[i as usize] = q;
                i = q
            }
            i
        }
        // Join runs, so a solid row needs one union and one bounds update.
        fn runs(row: &[u8], mut visit: impl FnMut(usize, usize)) {
            let mut x = 0;
            while x < row.len() {
                while x + 16 <= row.len() && row[x..x + 16] == [0; 16] {
                    x += 16;
                }
                if x == row.len() {
                    break;
                }
                if row[x] == 0 {
                    x += 1;
                    continue;
                }
                let start = x;
                while x + 16 <= row.len() && row[x..x + 16] == [1; 16] {
                    x += 16;
                }
                while x < row.len() && row[x] != 0 {
                    x += 1;
                }
                visit(start, x);
            }
        }
        let mut prev = Vec::<(usize, usize, u32)>::new();
        let mut curr = Vec::new();
        let pad = usize::from(diag);
        for (row, line) in m.chunks(w).zip(ids.chunks_mut(w)) {
            let mut k = 0;
            runs(row, |x, end| {
                while k < prev.len() && prev[k].1 + pad <= x {
                    k += 1
                }
                let mut label = 0;
                for &(left, _, q) in &prev[k..] {
                    if left >= end + pad {
                        break;
                    }
                    let b = root(&mut link, q);
                    if label == 0 {
                        label = b;
                    } else {
                        link[label.max(b) as usize] = label.min(b);
                        label = label.min(b);
                    }
                }
                if label == 0 {
                    label = link.len() as u32;
                    link.push(label);
                }
                line[x] = label;
                curr.push((x, end, label));
            });
            std::mem::swap(&mut prev, &mut curr);
            curr.clear();
        }
        let mut boxes = vec![Bounds::default()];
        for i in 1..link.len() {
            if link[i] as usize == i {
                link[i] = boxes.len() as u32;
                boxes.push(Bounds {
                    x: w,
                    y: self.h,
                    ..Default::default()
                })
            } else {
                link[i] = link[link[i] as usize]
            }
        }
        for (y, (row, line)) in m.chunks(w).zip(ids.chunks_mut(w)).enumerate() {
            runs(row, |x, end| {
                let label = link[line[x] as usize];
                line[x..end].fill(label);
                let b = &mut boxes[label as usize];
                b.area += end - x;
                b.x = b.x.min(x);
                b.y = b.y.min(y);
                b.right = b.right.max(end);
                b.bottom = y + 1;
            });
        }
        Labels { ids, boxes }
    }
    // Sliding extrema. Vertical strips keep a row of partial results in cache.
    pub(crate) fn wide<T: Copy + Send + Sync + PartialOrd + Default>(
        self,
        m: &[T],
        r: usize,
    ) -> Vec<T> {
        let w = self.w;
        let max = |a: T, b: T| if a > b { a } else { b };
        let mut x = vec![T::default(); m.len()];
        // A pass at offset d extends both sides of the previous window by d.
        // Contiguous rows allow SIMD max even for wide, mostly constant masks.
        x.par_chunks_mut(w).zip(m.par_chunks(w)).for_each_init(
            || vec![T::default(); w + 2 * r],
            |scratch, (o, v)| {
                if r == 0 {
                    o.copy_from_slice(v);
                    return;
                }
                let mut radius = 0;
                while radius < r {
                    let d = (1 + 2 * radius).min(r - radius);
                    let src = if radius == 0 { v } else { &*o };
                    scratch[..d].fill(src[0]);
                    scratch[d..d + w].copy_from_slice(src);
                    scratch[d + w..2 * d + w].fill(src[w - 1]);
                    let (l, c, h) = (
                        &scratch[..w],
                        &scratch[d..d + w],
                        &scratch[2 * d..2 * d + w],
                    );
                    for i in 0..w {
                        o[i] = max(max(l[i], c[i]), h[i]);
                    }
                    radius += d;
                }
            },
        );
        if r == 0 {
            return x;
        }
        let mut out = vec![T::default(); m.len()];
        out.par_chunks_mut(w * (2 * r + 1))
            .enumerate()
            .for_each(|(idx, chunk)| {
                let rows = chunk.len() / w;
                let mid = idx * (2 * r + 1) + r;
                let bottom = self.h - 1;
                let mut acc = vec![T::default(); w];
                for y in (mid.saturating_sub(2 * r)..=mid.min(bottom)).rev() {
                    let off = y * w;
                    for (v, &p) in acc.iter_mut().zip(&x[off..off + w]) {
                        *v = max(*v, p)
                    }
                    if y + r >= mid.saturating_sub(r) && y + r < mid.saturating_sub(r) + rows {
                        let a = (y + 2 * r - mid) * w;
                        chunk[a..a + w].copy_from_slice(&acc);
                    }
                }
                if idx == 0 {
                    for row in chunk.chunks_mut(w).take(r) {
                        row.copy_from_slice(&acc)
                    }
                }
                acc.fill(T::default());
                for dy in 0..rows {
                    let off = (mid + dy).min(bottom) * w;
                    for ((a, v), &p) in chunk[dy * w..][..w]
                        .iter_mut()
                        .zip(&mut acc)
                        .zip(&x[off..off + w])
                    {
                        *v = max(*v, p);
                        *a = max(*a, *v)
                    }
                }
            });
        out
    }
    // A mask has one bit per pixel. Pack eight binary bytes with a diagonal multiply.
    fn binary(self, m: &[u8], r: usize, erode: bool) -> Vec<u8> {
        if !self.w.is_multiple_of(64) || self.len() < 262144 || r > 63 {
            if !erode {
                return self.wide(m, r);
            }
            let mut a = self.wide(&invert(m), r);
            a.iter_mut().for_each(|v| *v ^= 1);
            return a;
        }
        debug_assert!(m.iter().all(|&x| x <= 1));
        let w = self.w / 64;
        let flip = if erode { u64::MAX } else { 0 };
        let mut bits = vec![0u64; w * self.h];
        bits.par_chunks_mut(w)
            .zip(m.par_chunks(self.w))
            .for_each_init(
                || vec![0u64; w + 2],
                |row, (out, src)| {
                    for (v, chunk) in row[1..=w].iter_mut().zip(src.as_chunks::<64>().0) {
                        *v = flip
                            ^ u64::from_le_bytes(std::array::from_fn(|i| {
                                let x =
                                    u64::from_le_bytes(std::array::from_fn(|j| chunk[8 * i + j]));
                                (x.wrapping_mul(0x0102040810204080) >> 56) as u8
                            }));
                    }
                    // A word needs at most 63 bits from either neighbour.
                    for (v, p) in out.iter_mut().zip(row.windows(3)) {
                        let [mut left, mut mid, mut right] = [p[0], p[1], p[2]];
                        let mut n = 0;
                        while n < r {
                            let d = (2 * n + 1).min(r - n);
                            let center = mid;
                            mid |=
                                (mid << d) | (mid >> d) | (left >> (64 - d)) | (right << (64 - d));
                            left |= (left << d) | (left >> d) | (center << (64 - d));
                            right |= (right << d) | (right >> d) | (center >> (64 - d));
                            n += d;
                        }
                        *v = mid;
                    }
                },
            );
        let mut temp = vec![0u64; bits.len()];
        let mut n = 0;
        while n < r {
            let d = (2 * n + 1).min(r - n);
            temp.par_chunks_mut(w).enumerate().for_each(|(y, to)| {
                let a = y.saturating_sub(d) * w;
                let b = (y + d).min(self.h - 1) * w;
                for (x, v) in to.iter_mut().enumerate() {
                    *v = bits[a + x] | bits[y * w + x] | bits[b + x];
                }
            });
            std::mem::swap(&mut temp, &mut bits);
            n += d;
        }
        let mut out = vec![0; m.len()];
        out.par_chunks_mut(64)
            .zip(bits.par_iter())
            .for_each(|(bytes, word)| {
                for (p, x) in bytes
                    .as_chunks_mut::<8>()
                    .0
                    .iter_mut()
                    .zip((word ^ flip).to_le_bytes())
                {
                    // Keep bit 7 separate to prevent a carry from bit 0.
                    let v = (u64::from(x & 127) * 0x0002040810204081) & 0x0101010101010101;
                    p.copy_from_slice(&(v | (u64::from(x & 128) << 49)).to_le_bytes());
                }
            });
        out
    }
    pub(crate) fn dil(self, m: &[u8], r: usize) -> Vec<u8> {
        self.binary(m, r, false)
    }
    pub(crate) fn ero(self, m: &[u8], r: usize) -> Vec<u8> {
        self.binary(m, r, true)
    }
    pub(crate) fn close(self, m: &[u8], r: usize) -> Vec<u8> {
        self.ero(&self.dil(m, r), r)
    }
    pub(crate) fn open(self, m: &[u8], r: usize) -> Vec<u8> {
        self.dil(&self.ero(m, r), r)
    }
    pub(crate) fn reflect(i: isize, n: usize) -> usize {
        if n <= 1 {
            return 0;
        }
        let k = 2 * (n - 1);
        let x = i.rem_euclid(k as isize) as usize;
        x.min(k - x)
    }
    // Retain a ring of horizontal sums, including the reflected halo, per strip.
    pub(crate) fn box_filter<const N: usize, T: Default + Clone + Send>(
        self,
        r: usize,
        sample: impl Fn(usize) -> [f32; N] + Sync,
        emit: impl Fn(usize, [f32; N]) -> T + Sync,
    ) -> Vec<T> {
        let w = self.w;
        let diameter = r * 2 + 1;
        let mut out = vec![T::default(); self.len()];
        let rows = self
            .h
            .div_ceil(rayon::current_num_threads())
            .clamp(128, 1024);
        out.par_chunks_mut(w * rows)
            .enumerate()
            .for_each(|(k, strip)| {
                let mut ring = vec![[0f32; N]; w * diameter];
                let mut vertical = vec![[0f64; N]; w];
                let mut row = vec![[0f32; N]; w + 2 * r];
                for y in 0..strip.len() / w + 2 * r {
                    let sy = Self::reflect((k * rows + y) as isize - r as isize, self.h) * w;
                    for (x, v) in row[r..r + w].iter_mut().enumerate() {
                        *v = sample(sy + x)
                    }
                    for x in 0..r {
                        row[x] = row[r + Self::reflect(x as isize - r as isize, w)];
                        row[r + w + x] = row[r + Self::reflect((w + x) as isize, w)];
                    }
                    let mut acc = [0f64; N];
                    for v in &row[..2 * r] {
                        for c in 0..N {
                            acc[c] += v[c] as f64;
                        }
                    }
                    let start = y % diameter * w;
                    for (x, (old, total)) in ring[start..start + w]
                        .iter_mut()
                        .zip(&mut vertical)
                        .enumerate()
                    {
                        for c in 0..N {
                            acc[c] += row[x + 2 * r][c] as f64;
                            let new = acc[c] as f32;
                            total[c] += new as f64 - old[c] as f64;
                            old[c] = new;
                            acc[c] -= row[x][c] as f64;
                        }
                    }
                    if y >= 2 * r {
                        let off = (y - 2 * r) * w;
                        for (x, v) in strip[off..off + w].iter_mut().enumerate() {
                            *v = emit(k * rows * w + off + x, vertical[x].map(|a| a as f32));
                        }
                    }
                }
            });
        out
    }
    // Only the halo out to the caller's cutoff can affect a strip's answers.
    pub(crate) fn within(
        self,
        seed: &[u8],
        limit: usize,
        want: impl Fn(usize) -> bool + Sync,
    ) -> Vec<u32> {
        let w = self.w;
        let mut out = vec![u32::MAX; self.len()];
        // A narrow feather only needs small tiles straddling the paint boundary.
        let tile = if limit <= 5 { 32 } else { 128 };
        out.par_chunks_mut(tile * w)
            .enumerate()
            .for_each(|(k, chunk)| {
                let y = k * tile;
                for x in (0..w).step_by(tile) {
                    let b = Bounds {
                        x,
                        y,
                        right: (x + tile).min(w),
                        bottom: y + chunk.len() / w,
                        area: 0,
                    };
                    if !b.indices(self).any(&want) {
                        continue;
                    }
                    let area = b.expand(self, limit);
                    let h = area.grid();
                    let rows =
                        || (area.y..area.bottom).map(|y| &seed[y * w + area.x..y * w + area.right]);
                    if !rows().any(|row| row.contains(&1)) {
                        continue;
                    }
                    let mut m = Vec::with_capacity(h.len());
                    for row in rows() {
                        m.extend_from_slice(row);
                    }
                    let (d, idx) = h.near(&m);
                    for i in b.indices(self) {
                        let j = (i / w - area.y) * h.w + i % w - area.x;
                        if d[j] <= limit as f32 && want(i) {
                            chunk[i - y * w] = area.at(self, idx[j] as usize) as u32;
                        }
                    }
                }
            });
        out
    }
    // OpenCV rounds the mask-5 weights to 16.16 before comparing distances.
    pub(crate) fn near(self, seed: &[u8]) -> (Vec<f32>, Vec<u32>) {
        let mut d: Vec<_> = seed
            .iter()
            .map(|&v| if v != 0 { 0. } else { f32::INFINITY })
            .collect();
        let mut at: Vec<u32> = (0..self.len() as u32).collect();
        const KNIGHT: f32 = 143_976. / 65_536.;
        const DIAGONAL: f32 = 91_750. / 65_536.;
        // Reverse both buffers to run the same forward stencil for each sweep.
        let w = self.w;
        for _ in 0..2 {
            for y in 0..self.h {
                let start = y * w;
                for x in 0..w {
                    let i = start + x;
                    if d[i] == 0. {
                        continue;
                    }
                    let mut best = d[i];
                    let mut source = i;
                    let mut visit = |p: usize, c: f32| {
                        let v = d[p] + c;
                        if v < best {
                            best = v;
                            source = p;
                        }
                    };
                    if y >= 2 {
                        if x > 0 {
                            visit(i - 2 * w - 1, KNIGHT);
                        }
                        if x + 1 < w {
                            visit(i - 2 * w + 1, KNIGHT);
                        }
                    }
                    if y >= 1 {
                        if x >= 2 {
                            visit(i - w - 2, KNIGHT);
                        }
                        if x > 0 {
                            visit(i - w - 1, DIAGONAL);
                        }
                        visit(i - w, 1.);
                        if x + 1 < w {
                            visit(i - w + 1, DIAGONAL);
                        }
                        if x + 2 < w {
                            visit(i - w + 2, KNIGHT);
                        }
                    }
                    if x > 0 {
                        visit(i - 1, 1.);
                    }
                    d[i] = best;
                    at[i] = at[source];
                }
            }
            d.reverse();
            at.reverse();
        }
        (d, at)
    }
}
pub(crate) fn invert(a: &[u8]) -> Vec<u8> {
    a.iter().map(|x| x ^ 1).collect()
}

#[test]
fn nearest_mask_five() {
    let g = Grid { w: 5, h: 3 };
    let seed = g.map(|i| u8::from(i == 0 || i == 4));
    let (d, at) = g.near(&seed);
    assert_eq!(d[6], 91_750. / 65_536.);
    assert_eq!(d[11], 143_976. / 65_536.);
    assert_eq!(at[2], 0);
}
#[test]
fn morphology() {
    for g in [Grid { w: 9, h: 17 }, Grid { w: 4, h: 3 }] {
        let a = g.map(|i| ((i * 17 + 3) % 23) as u8);
        for r in 1..=6 {
            assert_eq!(
                g.wide(&a, r),
                g.map(|i| g.window(i, r).indices(g).map(|j| a[j]).max().unwrap())
            );
        }
    }
}
#[test]
fn reflected_box_sum() {
    let g = Grid { w: 5, h: 3 };
    for r in [1isize, 3, 9] {
        let result = g.box_filter(r as usize, |i| [i as f32], |_, [v]| v);
        for (i, v) in result.iter().enumerate() {
            let mut expected = 0;
            for y in -r..=r {
                for x in -r..=r {
                    expected += Grid::reflect((i / g.w) as isize + y, g.h) * g.w
                        + Grid::reflect((i % g.w) as isize + x, g.w);
                }
            }
            assert_eq!(*v, expected as f32);
        }
    }
}
#[test]
fn connectivity() {
    let g = Grid { w: 3, h: 2 };
    let a = [1, 0, 1, 0, 1, 0];
    assert_eq!(g.cc(&a).boxes[1].area, 3);
    assert_eq!(g.labels(&a, false).boxes.len(), 4);
}

#[test]
fn sparse_bands_keep_chamfer_ties() {
    let g = Grid { w: 271, h: 263 };
    let seeds = g.map(|i| u8::from((i * 91 % 673) < 5));
    let (d, near) = g.near(&seeds);
    for limit in [5, 16] {
        let band = g.within(&seeds, limit, |i| !i.is_multiple_of(7));
        for i in 0..g.len() {
            assert_eq!(
                band[i],
                if d[i] <= limit as f32 && !i.is_multiple_of(7) {
                    near[i]
                } else {
                    u32::MAX
                }
            );
        }
    }
}

#[test]
fn runs_keep_first_pixel_order_and_join_nonbinary_values() {
    let g = Grid { w: 39, h: 4 };
    let mut mask = vec![0; g.len()];
    mask[..18].fill(2);
    mask[19..37].fill(1);
    mask[39 + 18] = 1;
    mask[116] = 1;
    mask[117..155].fill(1);
    let lab = g.cc(&mask);
    assert_eq!(lab.boxes.len(), 3);
    assert_eq!(lab.boxes[1].area, 37);
    assert_eq!(lab.boxes[2].area, 39);
    assert_eq!(lab.at(116), 2);
    assert_eq!(g.labels(&mask, false).boxes.len(), 6);
}

#[test]
fn packed_windows_match_byte_extrema_at_edges() {
    let g = Grid { w: 1024, h: 256 };
    let mask = g.map(|i| ((i * 919 + i / 137) % 3011 < 3 || i == g.len() - 1) as u8);
    for r in [0, 1, 2, 4, 7, 12, 25, 30, 63] {
        let expected = g.wide(&mask, r);
        assert!(g.dil(&mask, r) == expected, "dilation radius {r}");
        assert!(
            g.ero(&invert(&mask), r) == invert(&expected),
            "erosion radius {r}"
        );
    }
}
