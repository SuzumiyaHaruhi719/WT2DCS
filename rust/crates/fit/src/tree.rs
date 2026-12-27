//! Exact nearest samples in position alone or position and weighted normal.
use super::*;

struct Node<const N: usize> {
    lo: [f64; N],
    hi: [f64; N],
    start: usize,
    end: usize,
    right: usize,
}
pub(super) struct Tree<const N: usize> {
    data: Vec<([f64; N], usize)>,
    nodes: Vec<Node<N>>,
}
impl<const N: usize> Tree<N> {
    pub fn new(p: impl Iterator<Item = [f64; N]>) -> Self {
        let data = p.enumerate().map(|(i, x)| (x, i)).collect::<Vec<_>>();
        let mut t = Self {
            data,
            nodes: vec![],
        };
        t.build(0, t.data.len());
        t
    }
    fn build(&mut self, start: usize, end: usize) -> usize {
        let mut lo = [f64::INFINITY; N];
        let mut hi = [f64::NEG_INFINITY; N];
        for (x, _) in &self.data[start..end] {
            for i in 0..N {
                lo[i] = lo[i].min(x[i]);
                hi[i] = hi[i].max(x[i]);
            }
        }
        let at = self.nodes.len();
        self.nodes.push(Node {
            lo,
            hi,
            start,
            end,
            right: 0,
        });
        if end - start > 16 {
            let mut a = 0;
            for i in 1..N {
                if hi[i] - lo[i] > hi[a] - lo[a] {
                    a = i
                }
            }
            let mid = (start + end) / 2;
            self.data[start..end]
                .select_nth_unstable_by(mid - start, |x, y| x.0[a].total_cmp(&y.0[a]));
            self.build(start, mid);
            self.nodes[at].right = self.build(mid, end);
        }
        at
    }
    #[inline]
    fn gap(&self, id: usize, p: [f64; N]) -> f64 {
        let node = &self.nodes[id];
        let mut s = 0.;
        for (i, x) in p.into_iter().enumerate() {
            let d = (node.lo[i] - x).max(x - node.hi[i]).max(0.);
            s += d * d;
        }
        s
    }
    fn search(&self, id: usize, p: [f64; N], mut best: (f64, usize)) -> (f64, usize) {
        let node = &self.nodes[id];
        if node.right == 0 {
            for &(q, i) in &self.data[node.start..node.end] {
                let mut d = 0.;
                for a in 0..N {
                    d += (p[a] - q[a]).powi(2);
                }
                if d < best.0 {
                    best = (d, i)
                }
            }
        } else {
            let mut a = (self.gap(id + 1, p), id + 1);
            let mut b = (self.gap(node.right, p), node.right);
            if b.0 < a.0 {
                std::mem::swap(&mut a, &mut b)
            }
            if a.0 < best.0 {
                best = self.search(a.1, p, best)
            }
            if b.0 < best.0 {
                best = self.search(b.1, p, best)
            }
        }
        best
    }
    pub fn near(&self, p: [f64; N], limit: f64) -> (f64, usize) {
        self.search(0, p, (limit * limit, usize::MAX))
    }
}
impl Tree<3> {
    pub fn xyz(p: &[Point]) -> Self {
        Self::new(p.iter().map(|x| x.p.to_array()))
    }
    pub fn dist(&self, p: V) -> (f64, usize) {
        let (d, i) = self.near(p.to_array(), f64::INFINITY);
        (d.sqrt(), i)
    }
}
#[test]
fn nearest() {
    let p: Vec<_> = (0..91)
        .map(|i| [i as f64, (i * 7 % 13) as f64, 0.])
        .collect();
    let t = Tree::new(p.iter().copied());
    for &x in &p {
        let q = V::from(x) + V::new(2., 0.3, 1.);
        let expected = p
            .iter()
            .map(|y| V::from(*y).distance(q))
            .fold(f64::INFINITY, f64::min);
        assert_eq!(t.dist(q).0, expected);
        assert_eq!(t.near(q.to_array(), 0.2).1, usize::MAX);
    }
}
