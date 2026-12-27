"""Image work on the graphics card with OpenCV's results (on the processor if there is no card). Masks are bool tensors (H, W)."""
import numpy as np
import cv2
import torch
import torch.nn.functional as F
DV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_grad_enabled(False)
if DV == "cuda":  # what the card holds counts as committed memory: unused blocks are given back when this is reached instead of growing on
    from .paths import CARD_GB
    _all = torch.cuda.get_device_properties(0).total_memory/2**30; limit = CARD_GB; torch.cuda.set_per_process_memory_fraction(min(1., limit/_all))


def trim():
    """Give back what the allocator keeps: between two stages of a run."""
    if DV == "cuda": torch.cuda.empty_cache()


def within(f):
    """f(), once more with a higher limit if it does not fit."""
    global limit
    while True:
        try: return f()
        except RuntimeError as e:  # (TorchScript reports it as a plain RuntimeError)
            if "out of memory" not in str(e) or DV == "cpu" or limit+.5 > .8*_all: raise
        import gc
        limit += .5; gc.collect(); torch.cuda.empty_cache(); torch.cuda.set_per_process_memory_fraction(limit/_all); print(f"  the graphics card's share raised to {limit:.1f} GB", flush=True)


def up(a, dtype=None):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); t = torch.from_numpy(np.ascontiguousarray(a))  # read-only files give a warning
    return t.to(DV, dtype)


def grey(c): return c[..., 0]*.3+c[..., 1]*.59+c[..., 2]*.11  # (a matrix product would load the card's whole algebra library)


_NP = {torch.float32: np.float32, torch.float64: np.float64, torch.bool: np.bool_, torch.uint8: np.uint8, torch.int8: np.int8, torch.int16: np.int16, torch.int32: np.int32, torch.int64: np.int64, torch.half: np.float16}


def host(t):
    """Tensor -> array. Into numpy's memory: what torch's own allocator gets for the processor it keeps."""
    a = np.empty(tuple(t.shape), _NP[t.dtype]); torch.from_numpy(a).copy_(t); return a


def dil(m, k, k2=None):
    """cv2.dilate by k (rows) x k2 ones."""
    k2 = k if k2 is None else k2; x = m[None, None].to(torch.half if DV == "cuda" else torch.float32)
    if k > 1: x = F.avg_pool2d(x, (k, 1), 1, (k//2, 0))
    if k2 > 1: x = F.avg_pool2d(x, (1, k2), 1, (0, k2//2))
    return x[0, 0] > 1e-6


def ero(m, k): return ~dil(~m, k)
def close(m, k): return ero(dil(m, k), k)
def open_(m, k): return dil(ero(m, k), k)


def grow(m, reach, mask=3):
    """Texels within `reach` of m, by OpenCV's distance transform (L2, 3 x 3)."""
    r = int(reach)+2; o = np.ones((2*r+1, 2*r+1), np.uint8); o[r, r] = 0; f = up((cv2.distanceTransform(o, cv2.DIST_L2, mask) <= reach).astype(np.float32)); return F.conv2d(m[None, None].float(), f[None, None], padding=r)[0, 0] > .5


def box(x, k, norm=False):
    """cv2.boxFilter (borders mirrored)."""
    r = k//2; x = x[None, None].float(); x = F.avg_pool2d(F.pad(x, (0, 0, r, r), mode="reflect"), (k, 1), 1); x = F.avg_pool2d(F.pad(x, (r, r, 0, 0), mode="reflect"), (1, k), 1)[0, 0]; return x if norm else x.mul_(k*k)


def wide(x, k):
    """cv2.dilate of numbers (>= 0) by k x k ones."""
    x = x[None, None].float(); x = F.max_pool2d(x, (k, 1), 1, (k//2, 0)); return F.max_pool2d(x, (1, k), 1, (0, k//2))[0, 0]


_CC = None


def _kernels():
    """Union-find over the pixels of a mask, as kernels of NVIDIA Warp."""
    global _CC
    if _CC is None:
        from . import knn
        wp = knn.warp()

        @wp.func
        def root(p: wp.array(dtype=wp.int32), a: int):
            i = int(a)
            while p[i] != i: i = p[i]
            return i

        @wp.func
        def join(p: wp.array(dtype=wp.int32), i: int, j: int):
            a, b = int(root(p, i)), int(root(p, j))
            while a != b:
                if a < b:
                    t = a; a = b; b = t
                o = wp.atomic_min(p, a, b)
                if o == a: break
                a = root(p, o); b = root(p, b)

        @wp.kernel(enable_backward=False, module="unique")
        def runs(m: wp.array2d(dtype=wp.bool), p: wp.array(dtype=wp.int32)):
            y = wp.tid(); w = m.shape[1]; s = int(-1)
            for x in range(w):  # every run of a row hangs on its first pixel
                if m[y, x]:
                    if s < 0: s = y*w+x
                    p[y*w+x] = s
                else: s = -1

        @wp.kernel(enable_backward=False, module="unique")
        def link(m: wp.array2d(dtype=wp.bool), p: wp.array(dtype=wp.int32)):
            y, x = wp.tid(); y = y+1; w = m.shape[1]
            if m[y, x]:  # two runs are joined where they first touch
                i = y*w+x; left = x > 0 and m[y, x-1]; right = x+1 < w and m[y, x+1]
                if m[y-1, x]:
                    if not left or not m[y-1, x-1]: join(p, i, i-w)
                else:
                    if x > 0 and not left and m[y-1, x-1]: join(p, i, i-w-1)
                    if x+1 < w and not right and m[y-1, x+1]: join(p, i, i-w+1)

        @wp.kernel(enable_backward=False, module="unique")
        def ends(s: wp.array(dtype=wp.int32), p: wp.array(dtype=wp.int32), q: wp.array(dtype=wp.int32)):
            q[wp.tid()] = root(p, s[wp.tid()])

        @wp.kernel(enable_backward=False, module="unique")
        def fill(m: wp.array2d(dtype=wp.bool), p: wp.array(dtype=wp.int32)):
            y = wp.tid(); w = m.shape[1]; v = int(0); on = bool(False)
            for x in range(w):  # the first pixel of a run holds its label
                if m[y, x]:
                    if not on: v = p[y*w+x]
                    p[y*w+x] = v; on = True
                else: p[y*w+x] = 0; on = False
        _CC = wp, runs, link, ends, fill
    return _CC


def cc(m, stats=True):
    """Connected parts (8 neighbours): their number + 1, the labels (int32, on the card, 0 = none), x y w h area as an array. The box that holds something is searched."""
    H, W = m.shape; full = torch.zeros((H, W), dtype=torch.int32, device=m.device); ys, xs = (torch.nonzero(m.any(d)).ravel() for d in (1, 0)); none = np.array([[0, 0, W, H, H*W]], np.int32)
    if not len(ys): return 1, full, none
    y, x = int(ys[0]), int(xs[0]); s = np.s_[y:int(ys[-1])+1, x:int(xs[-1])+1]; a = m[s].contiguous(); h, w = a.shape
    if m.device.type == "cpu": n, lab, st, _ = cv2.connectedComponentsWithStats(host(a.to(torch.uint8)), connectivity=8); st[1:, 0] += x; st[1:, 1] += y; full[s] = torch.from_numpy(lab); return n, full, st
    from . import knn
    wp, runs, link, ends, fill = _kernels(); go = lambda k, n, *x: knn.launch(k, n, list(x), m.device); p = torch.empty(h*w, dtype=torch.int32, device=m.device); A, B = wp.from_torch(a), wp.from_torch(p)
    go(runs, h, A, B); go(link, (h-1, w), A, B)
    b = torch.nn.functional.pad(a, (1, 1)); r0, r1 = (torch.nonzero((a & ~q).ravel()).ravel().int() for q in (b[:, :-2], b[:, 2:])); del b  # first and last pixel of every run
    q = torch.empty_like(r0); go(ends, len(r0), wp.from_torch(r0), B, wp.from_torch(q)); top = r0[q == r0]; n = len(top); l = torch.searchsorted(top, q)  # parts in the order of their first pixel
    p[r0] = l.int()+1; go(fill, h, A, B); full[s] = p.view(h, w); del A, B, p
    if not stats: return n+1, full, None
    def ext(v, o): z = torch.zeros(n, dtype=torch.int32, device=m.device); return z.scatter_reduce_(0, l, v, o, include_self=False)
    fy, x0, x1 = r0//w, ext(r0 % w, "amin"), ext(r1 % w, "amax"); y0, y1 = ext(fy, "amin"), ext(fy, "amax"); st = host(torch.stack([x0+x, y0+y, x1-x0+1, y1-y0+1, torch.zeros(n, dtype=torch.int32, device=m.device).index_add_(0, l, r1-r0+1)], 1)); return n+1, full, np.concatenate([none, st]).astype(np.int32)


def count(l, n, w=None): return torch.bincount(l.long(), weights=None if w is None else w.double(), minlength=n)


def nanmed(x, ok):
    """numpy's nanmedian along the last axis of x where ok; NaN if there is none."""
    x = torch.where(ok, x, torch.inf).sort(-1).values; n = ok.sum(-1, keepdim=True); a, b = x.gather(-1, ((n-1)//2).clamp(min=0)), x.gather(-1, (n//2).clamp(max=x.shape[-1]-1))
    return torch.where(n > 0, torch.where(n % 2 == 1, a, (a+b)/2), torch.nan)[..., 0]


def look(tex, uv, part=2_000_000):
    """Bilinear texture lookup (bytes H, W, 3 -> 0-1) at UVs (N, 2) as cv2.remap does it; the picture repeats."""
    H, W = tex.shape[:2]; out = torch.empty((len(uv), 3), device=uv.device)
    for s in range(0, len(uv), part):
        q = uv[s:s+part].double(); x = ((q[:, 0] % 1)*W-.5).float(); y = ((1-q[:, 1] % 1)*H-.5).float(); X, Y = torch.floor(x), torch.floor(y); fx, fy = x-X, y-Y; X, Y = X.long(), Y.long(); r = 0
        for dy, wy in ((0, 1-fy), (1, fy)):
            for dx, wx in ((0, 1-fx), (1, fx)): r = r+tex[(Y+dy) % H, (X+dx) % W].float()*(wx*wy)[:, None]
        out[s:s+part] = r/255
    return out
