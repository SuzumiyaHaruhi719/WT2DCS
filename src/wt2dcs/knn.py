"""Nearest neighbours on the graphics card: Tree(P).near(Q, k, bound) with tensors in and out, .query(...) as scipy's cKDTree has it.

The points are sorted along a space-filling curve; boxes hold 8 points each, bigger ones 8 boxes each. A query goes down from the largest, nearest box
first, and leaves out boxes further away than the k-th best so far. Exact like scipy's tree (equal distances may come in another order).
query() with few queries, no bound or no card: scipy does it."""
from .paths import THREADS
import threading
import numpy as np
from scipy.spatial import cKDTree
LOCK = threading.Lock()
GATE = threading.RLock()  # one thread at a time gives the card kernels
LEAST = 30_000  # fewer queries than this are quicker on the processor
_K = None


def card():
    from . import gp
    return gp.DV == "cuda"


def warp():
    """NVIDIA Warp, which compiles kernels written in Python (once per machine)."""
    import warp as wp
    from .paths import W
    if wp.config.kernel_cache_dir != f"{W}/kernels": wp.config.quiet = True; wp.config.kernel_cache_dir = f"{W}/kernels"; wp.init()
    return wp


def launch(kernel, dim, args, dv):
    """Run a kernel on tensors (or Warp arrays) that PyTorch may still be computing, and wait for it: the two have queues of their own."""
    import torch
    wp = warp(); d = wp.device_from_torch(dv)
    with GATE: torch.cuda.current_stream(dv).synchronize(); wp.launch(kernel, dim, args, device=d); wp.synchronize_device(d)


def _kernel():
    """The search as a kernel."""
    global _K
    if _K is None:
        wp = warp()

        @wp.func
        def away(p: wp.vec3, a: wp.vec3, b: wp.vec3):  # squared distance to a box
            x, y, z = wp.max(wp.max(a[0]-p[0], p[0]-b[0]), 0.), wp.max(wp.max(a[1]-p[1], p[1]-b[1]), 0.), wp.max(wp.max(a[2]-p[2], p[2]-b[2]), 0.)
            return x*x+y*y+z*z

        @wp.func
        def down(D: wp.array2d(dtype=float), J: wp.array2d(dtype=int), i: int, n: int, d: float, t: int):  # (d, t) takes the place of the heap's top
            a = int(0)
            while 2*a+1 < n:
                c = 2*a+1
                if c+1 < n and D[i, c+1] > D[i, c]: c = c+1
                if D[i, c] <= d: break
                D[i, a] = D[i, c]; J[i, a] = J[i, c]; a = c
            D[i, a] = d; J[i, a] = t

        @wp.kernel(enable_backward=False, module="unique")
        def near(q: wp.array(dtype=wp.vec3), pts: wp.array(dtype=wp.vec3), order: wp.array(dtype=wp.int32), low: wp.array(dtype=wp.vec3), high: wp.array(dtype=wp.vec3), at: wp.array(dtype=wp.int32),
                 r: float, k: int, D: wp.array2d(dtype=float), J: wp.array2d(dtype=int)):
            i = wp.tid(); p = q[i]; n = int(0); worst = float(r*r); stack = wp.zeros(shape=(80,), dtype=wp.int32); level = wp.zeros(shape=(80,), dtype=wp.int32); dist = wp.zeros(shape=(80,), dtype=float)
            top = int(1); level[0] = at.shape[0]-2; stack[0] = 0; dist[0] = away(p, low[low.shape[0]-1], high[low.shape[0]-1])
            while top > 0:
                top -= 1; b = stack[top]; l = level[top]
                if dist[top] >= worst: continue
                if l == 0:
                    for t in range(b*8, wp.min(b*8+8, pts.shape[0])):
                        d = wp.length_sq(pts[t]-p)
                        if d < worst:
                            if n < k:  # up into a heap with the worst on top
                                a = int(n); n += 1
                                while a > 0:
                                    u = (a-1)//2
                                    if D[i, u] >= d: break
                                    D[i, a] = D[i, u]; J[i, a] = J[i, u]; a = u
                                D[i, a] = d; J[i, a] = t
                            else: down(D, J, i, k, d, t)
                            if n == k: worst = D[i, 0]
                else:
                    first = top; o = at[l-1]
                    for c in range(b*8, wp.min(b*8+8, at[l]-o)):
                        d = away(p, low[o+c], high[o+c])
                        if d < worst:
                            a = int(top)  # the nearest box on top
                            while a > first:
                                if dist[a-1] >= d: break
                                dist[a] = dist[a-1]; stack[a] = stack[a-1]; a -= 1
                            dist[a] = d; stack[a] = c; level[top] = l-1; top += 1
            m = int(n-1)
            while m > 0:  # the heap in order
                d = D[i, m]; t = J[i, m]; D[i, m] = D[i, 0]; J[i, m] = J[i, 0]; down(D, J, i, m, d, t); m -= 1
            for a in range(n): D[i, a] = wp.sqrt(D[i, a]); J[i, a] = order[J[i, a]]
        _K = wp, near
    return _K


def _spread(x):
    """The bits of x (< 2^21) with two empty ones between them."""
    for s, m in ((32, 0x1f00000000ffff), (16, 0x1f0000ff0000ff), (8, 0x100f00f00f00f00f), (4, 0x10c30c30c30c30c3), (2, 0x1249249249249249)): x = (x | (x << s)) & m
    return x


class Tree:
    def __init__(self, P):
        self.P = P; self.n = len(P); self._cpu = self._oct = None

    def cpu(self):
        if self._cpu is None: self._cpu = cKDTree(np.asarray(self.P))
        return self._cpu

    def __getattr__(self, name):  # everything else a tree can do: scipy's
        if name.startswith("_") or name in ("P", "n"): raise AttributeError(name)
        return getattr(self.cpu(), name)

    def query(self, Q, k=1, distance_upper_bound=np.inf, workers=THREADS):
        Q = np.asarray(Q)
        if Q.ndim != 2 or Q.shape[1] != 3 or len(Q) < LEAST or self.n < 1000 or not np.isfinite(distance_upper_bound) or not isinstance(k, (int, np.integer)) or not card():
            return self.cpu().query(Q, k=k, distance_upper_bound=distance_upper_bound, workers=workers)
        import torch; from . import gp
        with LOCK:
            try: lo = self.P.min(0); d, j = (gp.host(x) for x in Tree(gp.up((self.P-lo).astype(np.float32))).near(gp.up((Q-lo).astype(np.float32)), int(k), float(distance_upper_bound)))
            finally: torch.cuda.empty_cache()
        return (d[:, 0], j[:, 0]) if k == 1 else (d, j)

    def _build(self):
        """The points in the order of the curve; the smallest boxes round every 8 of them, round every 8 of those boxes and so on up to one; where each level begins."""
        import torch
        n = self.n; lo = self.P.amin(0); P = self.P-lo; s = float(P.max())/2**20*1.0001+1e-12; c = (P/s).long(); key = _spread(c[:, 0])*4+_spread(c[:, 1])*2+_spread(c[:, 2]); del c; key, order = torch.sort(key); del key; pts = P[order]; del P
        a = b = pts; low, high, at = [], [], [0]
        while True:
            m = -(-len(a)//8); pad = m*8-len(a)
            if pad: a, b = torch.cat([a, a[-1:].expand(pad, 3)]), torch.cat([b, b[-1:].expand(pad, 3)])
            a, b = a.view(m, 8, 3).amin(1), b.view(m, 8, 3).amax(1); low.append(a); high.append(b); at.append(at[-1]+m)
            if m == 1: break
        self._oct = lo, pts.contiguous(), order.int(), torch.cat(low), torch.cat(high), torch.tensor(at, dtype=torch.int32).to(pts.device)

    def near(self, Q, k, r):
        """Q (m, 3) float tensor -> distances (m, k), inf beyond `r`; indices (m, k), n beyond."""
        import torch
        dv = self.P.device; m = len(Q); D = torch.full((m, k), torch.inf, device=dv); J = torch.full((m, k), self.n, dtype=torch.int32, device=dv)
        if not m or not self.n: return D, J
        if dv.type == "cpu":
            d, j = self.cpu().query(Q.numpy(), k=k, distance_upper_bound=r, workers=THREADS); return torch.from_numpy(d.reshape(m, k)).float(), torch.from_numpy(j.reshape(m, k)).int()
        wp, kernel = _kernel()
        if self._oct is None: self._build()
        lo, pts, order, low, high, at = self._oct; a = wp.from_torch
        launch(kernel, m, [a((Q-lo).contiguous(), dtype=wp.vec3), a(pts, dtype=wp.vec3), a(order), a(low, dtype=wp.vec3), a(high, dtype=wp.vec3), a(at), float(r), int(k), a(D), a(J)], dv)
        return D, J
