"""Paint a DCS texture from War Thunder's: which hits count, what fills the gaps, the repair of WT's own gap lines.

`m` is what bake.expand gives for one map, on the graphics card: images (cover, fill, row) and tables with one row per covered texel ("per row"). A texel is
projected when its ray hit the WT surface near enough and the surfaces face the same way (WT's winding is not consistent on every part).
"""
from .paths import THREADS
import os

import cv2
import numpy as np
from PIL import Image

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from . import gp  # noqa: E402
from . import lattice  # noqa: E402
from .dds import read_image  # noqa: E402
from .fields import park, scratch, strips  # noqa: E402


def _nbrs(n):
    a = torch.arange(-1, 2, device=n.device)
    return ((a[:, None, None] * n[1] + a[None, :, None]) * n[2] + a[None, None, :]).ravel()


_CARD = {}


def drop_cards():
    _CARD.clear()


def release():
    """Release the painter's persistent tensors before comparing the two aircraft."""
    for cache in (_CARD, _AREA, _PLAIN, _KEEP, _CLOUD, _LAMA):
        cache.clear()


def on_card(t, most=450e6):
    """A WT texture (array of bytes) on the graphics card; the oldest go when they take more than `most` bytes together."""
    k = id(t)
    if k not in _CARD:
        while _CARD and sum(a.nbytes for _, a in _CARD.values()) + t.nbytes > most:
            _CARD.pop(next(iter(_CARD)))
        a = torch.empty(t.shape, dtype=torch.uint8, device=gp.DV)
        for s in strips(len(t), 1024):
            a[s] = gp.up(t[s])
        _CARD[k] = t, a
    return _CARD[k][1]


def skin_at(uv, ids, tex):
    """WT's paint at UVs (N, 2) on materials `ids`; black where the skin has none. `tex`: {material: bytes or "stock"}."""
    c = torch.zeros((len(uv), 3), device=uv.device)
    for k, t in tex.items():
        if not isinstance(t, str):
            e = torch.nonzero(ids == int(k)).ravel()
            if len(e):
                c[e] = gp.look(on_card(t), uv[e])
    return c


def _px(m, rows):
    """Flat texel numbers of rows."""
    return m["px"][rows]


def thin(U, W, most=500_000):
    """For big fill areas: (texels to compute, the rest, the computed texel each of the rest copies). Every second texel per axis."""
    if len(U) <= most:
        return U, U[:0], U[:0]
    even = ((U // W) % 2 == 0) & ((U % W) % 2 == 0)
    r = U[~even]
    return U[even], r, (r // W // 2 * 2) * W + (r % W) // 2 * 2


def uv_px(uv, res):
    """Row and column in a res x res image for UVs (N, 2)."""
    return ((1 - uv[:, 1] % 1) * res).long().clamp(0, res - 1), ((uv[:, 0] % 1) * res).long().clamp(0, res - 1)


def highest_near(P, Q, v, reach):
    """Upper bound, per point of P, of the values `v` of the points Q within `reach` (0 where there are none): voxel maxima."""
    lo = torch.minimum(Q.min(0).values, P.min(0).values) - reach
    f = lambda x: torch.floor((x - lo) / reach).long()
    n = torch.maximum(f(Q.max(0).values), f(P.max(0).values)) + 2
    key = lambda q: (q[:, 0] * n[1] + q[:, 1]) * n[2] + q[:, 2]
    grid = torch.zeros(int(n.prod()), device=P.device).scatter_reduce_(0, key(f(Q)), v, "amax").view(1, 1, *n.tolist())
    return F.max_pool3d(grid, 3, 1, 1).ravel()[key(f(P))]


def spread(P, cell):
    """One point per voxel of edge `cell`: (its index, every point's voxel number). Some DCS triangles have a huge UV area for a
    speck of surface; the hundred thousand texels on one spot made a single neighbour search take minutes."""
    q = torch.floor((P - P.min(0).values) / cell).long()
    n = q.max(0).values + 1
    u, inv = torch.unique((q[:, 0] * n[1] + q[:, 1]) * n[2] + q[:, 2], return_inverse=True)
    at = torch.arange(len(P), device=P.device)
    return torch.full((len(u),), len(P), device=P.device).scatter_reduce_(0, inv, at, "amin"), inv


class Cells:
    """The voxels (edge `reach`) that hold a point of Q, and their neighbours."""

    def __init__(self, Q, reach):
        self.lo = Q.amin(0) - 2 * reach
        self.reach = reach
        self.n = self.of(Q.amax(0) + 2 * reach) + 2
        self.k = torch.unique(torch.cat([self.key(self.of(Q[s])).unique() for s in strips(len(Q), 1_000_000)]))
        self.k = torch.unique((self.k[:, None] + _nbrs(self.n)).ravel())

    def of(self, x):
        return torch.floor((x - self.lo) / self.reach).long()

    def key(self, q):
        return (q[:, 0] * self.n[1] + q[:, 1]) * self.n[2] + q[:, 2]

    def near(self, P):
        out = torch.empty(len(P), dtype=torch.bool, device=P.device)
        for s in strips(len(P), 1_000_000):
            c = self.of(P[s])
            p = self.key(c)
            out[s] = ((c >= 0) & (c < self.n)).all(1) & (self.k[torch.searchsorted(self.k, p).clamp(max=len(self.k) - 1)] == p)
        return out


def close_to(P, Q, reach):
    """Mask over points P: in or next to a voxel (edge `reach`) that holds a point of Q. Keeps the searches small."""
    if not len(Q) or not len(P):
        return torch.zeros(len(P), dtype=torch.bool, device=P.device)
    return Cells(Q, reach).near(P)


def highest_near(P, Q, v, reach):
    """Upper bound, per point of P, of the values `v` of the points Q within `reach` (0 where there are none): voxel maxima."""
    lo = torch.minimum(Q.min(0).values, P.min(0).values) - reach
    f = lambda x: torch.floor((x - lo) / reach).long()
    n = torch.maximum(f(Q.max(0).values), f(P.max(0).values)) + 2
    key = lambda q: (q[:, 0] * n[1] + q[:, 1]) * n[2] + q[:, 2]
    grid = torch.zeros(int(n.prod()), device=P.device).scatter_reduce_(0, key(f(Q)), v, "amax").view(1, 1, *n.tolist())
    return F.max_pool3d(grid, 3, 1, 1).ravel()[key(f(P))]


def spread(P, cell):
    """One point per voxel of edge `cell`: (its index, every point's voxel number). Some DCS triangles have a huge UV area for a
    speck of surface; the hundred thousand texels on one spot made a single neighbour search take minutes."""
    q = torch.floor((P - P.min(0).values) / cell).long()
    n = q.max(0).values + 1
    u, inv = torch.unique((q[:, 0] * n[1] + q[:, 1]) * n[2] + q[:, 2], return_inverse=True)
    at = torch.arange(len(P), device=P.device)
    return torch.full((len(u),), len(P), device=P.device).scatter_reduce_(0, inv, at, "amin"), inv


def close_to(P, Q, reach):
    """Mask over points P: in or next to a voxel (edge `reach`) that holds a point of Q. Keeps the searches small."""
    if not len(Q) or not len(P):
        return torch.zeros(len(P), dtype=torch.bool, device=P.device)
    lo = Q.min(0).values - 2 * reach
    f = lambda x: torch.floor((x - lo) / reach).long()
    n = f(Q.max(0).values + 2 * reach) + 2
    key = lambda q: (q[:, 0] * n[1] + q[:, 1]) * n[2] + q[:, 2]
    k = torch.unique((torch.unique(key(f(Q)))[:, None] + _nbrs(n)).ravel())
    out = torch.empty(len(P), dtype=torch.bool, device=P.device)
    for s in strips(len(P), 1_000_000):
        c = f(P[s])
        p = key(c)
        out[s] = ((c >= 0) & (c < n)).all(1) & (k[torch.searchsorted(k, p).clamp(max=len(k) - 1)] == p)
    return out


def _pad(m):
    """Flat texel number per row; the last row (empty) reads the first texel and is reset by whoever cares."""
    return m["at"]


_AREA = {}


def _area(n):
    """cv2's INTER_AREA from n pixels to (n+1)//2: an output pixel touches three input pixels at most. Their numbers, their weights."""
    if n not in _AREA:
        k = (n + 1) // 2
        s, a = n / k, np.arange(k)
        i = np.floor(a * s + 1e-9).astype(np.int64)[:, None] + np.arange(3)
        w = np.clip(np.minimum((a[:, None] + 1) * s, i + 1) - np.maximum(a[:, None] * s, i), 0, None) / s
        _AREA[n] = gp.up(np.minimum(i, n - 1)), gp.up(w, torch.float32)
    return _AREA[n]


def _half(x):
    """(1, c, h, w) -> half the size (rounded up) as cv2's INTER_AREA does it."""
    h, w = x.shape[2:]
    if h % 2 == w % 2 == 0:
        return F.avg_pool2d(x, 2)
    if h > 1:
        i, a = _area(h)
        x = (x[:, :, i] * a[..., None]).sum(3)
    if w > 1:
        i, a = _area(w)
        x = (x[:, :, :, i] * a).sum(4)
    return x


def pull(img, w):
    """push_pull on the card: `img` (H, W, 3), `w` bool (H, W) -> the smooth picture everywhere; large ones one colour at a time."""
    n, out = 3 if w.numel() < 2_000_000 else 1, torch.empty_like(img)
    W = [w.float()[None, None]]
    while min(W[-1].shape[2:]) > 1:
        W.append(_half(W[-1]))
    for x in range(0, 3, n):
        lv = [img[..., x:x + n].permute(2, 0, 1)[None] * W[0]]
        while min(lv[-1].shape[2:]) > 1:
            lv.append(_half(lv[-1]))
        cur = lv.pop() / W[-1].clamp(min=1e-8)
        while lv:
            c, a = lv.pop(), W[len(lv)]
            cur = F.interpolate(cur, size=c.shape[2:], mode="bilinear", align_corners=False)
            c = torch.where(a > 1e-8, c / a.clamp(min=1e-8), cur)
            a = a.clamp(0, 1)
            cur = c.mul_(a).add_(cur.mul_(1 - a))
        out[..., x:x + n] = cur[0].permute(1, 2, 0)
    return out


def push_pull(img, w):
    """Fill where w == 0 with a weighted image pyramid (smooth, seam-free bleed)."""
    return gp.host(pull(gp.up(img, torch.float32), gp.up(w)))


def sample(tex, uv):
    """Bilinear lookup of the WT texture at WT UVs (OBJ v is bottom-up; texture rows are top-down)."""
    H, W = tex.shape[:2]
    x = (np.mod(uv[..., 0], 1.0) * W - 0.5).astype(np.float32)
    y = ((1 - np.mod(uv[..., 1], 1.0)) * H - 0.5).astype(np.float32)
    return cv2.remap(tex, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def sample_list(tex, uv, row=8192, T=1024):
    """sample() for a list of UVs (N, 2): OpenCV takes at most 32767 per side, so the list is folded into rows. A texture of bytes (load_u8)
    is read tile by tile, only the tiles needed as floats: the same values without 800 MB for an 8192 texture."""
    n = len(uv)
    if tex.dtype == np.uint8:
        H, W = tex.shape[:2]
        out = np.zeros((n, 3), np.float32)
        x = (np.mod(uv[..., 0], 1.0) * W - 0.5).astype(np.float32)
        y = ((1 - np.mod(uv[..., 1], 1.0)) * H - 0.5).astype(np.float32)
        tx, ty = (np.floor(x).astype(np.int32) + 1) // T, (np.floor(y).astype(np.int32) + 1) // T
        t = ty * (W // T + 2) + tx
        order = np.argsort(t, kind="stable")
        for i in np.split(order, np.flatnonzero(np.diff(t[order])) + 1):
            if not len(i):
                continue
            x0, y0 = int(tx[i[0]]) * T - 1, int(ty[i[0]]) * T - 1
            crop = tex[np.arange(y0, y0 + T + 3) % H][:, np.arange(x0, x0 + T + 3) % W].astype(np.float32) / 255
            for a in range(0, len(i), row * 32):
                k = i[a:a + row * 32]
                m = -(-len(k) // row) * row
                mx, my = np.zeros(m, np.float32), np.zeros(m, np.float32)
                mx[:len(k)], my[:len(k)] = x[k] - x0, y[k] - y0
                out[k] = cv2.remap(crop, mx.reshape(-1, row), my.reshape(-1, row), cv2.INTER_LINEAR).reshape(-1, 3)[:len(k)]
        return out
    q = np.zeros((-(-n // row) * row, 2), np.float32)
    q[:n] = uv
    return sample(tex, q.reshape(-1, row, 2)).reshape(-1, 3)[:n]


def island_fill(O, K, C, reach=110, least=40, bleed=16):
    """Paint for covered texels without any, from their own UV island only (push_pull over the whole texture mixed in whatever lies
    beside the island: the Spitfire's chin came out grey). Where the DCS part is larger than WT's (the Mirage F1 fin: 5-7 cm at the
    leading edge and the tip) the rim of the island is empty: it repeats the nearest paint, at most `reach` texels out, so edges stay
    crisp. Holes inside an island get a smooth fill, larger ones LaMa. The bleed margin around a filled rim is redone. Changes `O` (colours 0-1, on the card; K: painted, C: covered); returns the number of rim texels."""
    M = C & ~K
    if not M.any():
        return 0
    n, lab, st = gp.cc(M)
    ok = torch.zeros(n, dtype=torch.bool, device=C.device)
    ok[torch.unique(lab[M & gp.dil(~C, 3)])] = True
    ok &= gp.up(st[:, 4] >= least)
    ok[0] = False
    large = gp.up((st[:, 4] >= 400) & (np.minimum(st[:, 2], st[:, 3]) <= 600))
    rim = ok[lab]
    _, isl, box = gp.cc(C)
    done = 0
    for i in torch.unique(isl[M]).tolist():
        x, y, w, h = (int(v) for v in box[i, :4])
        s = np.s_[y:y + h, x:x + w]
        me = isl[s] == i
        src = me & K[s]
        if min(w, h) < 4 or not src.any():
            continue
        todo, view = me & M[s], O[s]
        r = todo & rim[s]
        if r.any():
            core = gp.ero(src, 5)  # not the last texels: WT's own edge lines
            core = core if core.any() else src
            c = gp.host(core)
            d, near = cv2.distanceTransformWithLabels((~c).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            at = np.zeros(near.max() + 1, np.int32)
            at[near[c]] = np.flatnonzero(c.ravel())
            to = np.flatnonzero(gp.host(r).ravel())
            to = to[d.ravel()[to] <= reach]
            at = gp.up(at[near.ravel()[to]]).long()
            to = gp.up(to)
            del d, near
            r = torch.zeros(h * w, dtype=torch.bool, device=C.device)
            r[to] = True
            r = r.view(h, w)
            if len(to):
                soft = gp.box(core, 5, True).clamp_(min=1e-6).ravel()[at]  # small mean, or single dark texels draw streaks
                view[to // w, to % w] = torch.stack([gp.box(torch.where(core, view[..., v], 0), 5, True).ravel()[at] / soft for v in range(3)], 1)
                done += len(to)
        hole = todo & ~r
        if hole.any():
            f = pull(torch.where(src[..., None], view, 0), src)
            view[hole] = f[hole]
            # a palm-sized hole or more: LaMa carries panel lines and camouflage across it; the smooth fill spread the dark line beside
            # it into a grey cloud (the Bf 109's gun pod panel). Context: this island only.
            big = hole & large[lab[s]]
            if big.any():
                mk = gp.dil(big, 9) & me & ~r
                im = inpaint(gp.host(torch.where(me[..., None], view, f)), gp.host(mk))
                view[mk] = gp.up(im[gp.host(mk)])
    if done:
        cover = gp.host(C)
        d, near = cv2.distanceTransformWithLabels((~cover).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        g = np.flatnonzero((~cover & (d <= bleed)).ravel())
        del d
        at = np.zeros(near.max() + 1, np.int32)
        at[near[cover]] = np.flatnonzero(cover.ravel())
        g, src = gp.up(g.astype(np.int32)), gp.up(at[near.ravel()[g]])
        on = rim.ravel()[src]
        O.view(-1, 3)[g[on]] = O.view(-1, 3)[src[on]]
    return done


def island_fallback(O, K, C, stock, thr=0.35):
    """UV islands the projection mostly missed (a DCS part WT paints with a material the skin does not
    repaint, e.g. the F/A-18 wingtip launcher rails) keep the stock texture instead of a smeared fill. Changes `O`."""
    n, lab, _ = gp.cc(C, stats=False)
    f = torch.nonzero(C.ravel()).ravel()
    l = lab.ravel()[f]
    f = f[(gp.count(l, n, K.ravel()[f]) < thr * gp.count(l, n))[l]]
    O.view(-1, 3)[f] = stock.at(f)


def load_rgb(path, shape=None):
    if path.endswith(".npy"):
        a = np.load(path, mmap_mode="r")[..., :3]
    else:
        a = np.asarray(read_image(path).convert("RGB"))
    a = np.ascontiguousarray(a).astype(np.float32)
    a /= 255
    if shape is not None and a.shape[:2] != shape:
        a = cv2.resize(a, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return a


def load_u8(path):
    """A texture as bytes in a file (a view of the .npy, or its decode moved out of memory): sample_list reads it."""
    if path.endswith(".npy"):
        return np.load(path, mmap_mode="r")[..., :3]
    return park(np.asarray(read_image(path).convert("RGB")))


def shrunk(t, res):
    """The texture (bytes or floats) as a res x res float image, in strips where it is a whole multiple."""
    f = (lambda a: np.ascontiguousarray(a).astype(np.float32) / 255) if t.dtype == np.uint8 else np.ascontiguousarray
    H, W = t.shape[:2]
    if H % res or W % res or H < res or W < res:
        return cv2.resize(f(t), (res, res), interpolation=cv2.INTER_AREA)
    q = H // res
    return np.concatenate([cv2.resize(f(t[s.start * q:s.stop * q]), (res, s.stop - s.start), interpolation=cv2.INTER_AREA) for s in strips(res, max(1, 512 // q))])


SAY = None  # diagnosis (whyflag.py): a texel mask; refined_mask prints how it judged the openings in there


def refined_mask(m, maxdist=0.10, mindot=0.35, strict=0.8, band=6):
    """Two-tier acceptance. A loose hit (<= maxdist, |dot| >= mindot) next to strict hits (close and parallel)
    is a ray that struck a WT gap wall or hinge cove at a grazing angle (the F/A-18 "black edges": 37 % of
    the dark-on-light texels had |dot| < 0.8 against 3 % overall), so within `band` texels of parallel hits
    (|dot| > strict) only those count and the rest is filled from them. Distance is not a criterion: the
    models differ by 4-10 cm over large areas (Flankers), and those hits are right."""
    row, D, dot, cover = m["row"], m["far"], m["dot"].abs(), m["cover"]  # D, dot: per row of the tables; tests are made there and spread over the image
    loose = valid_mask(m, maxdist, mindot)
    good = loose & (dot > strict)[row]
    # non-parallel *and* far: nothing on the WT model corresponds (a DCS flap nose hidden in its cove, which the
    # ground pose exposes: F/A-18 flap/aileron coves were 30-44 % parallel, 31-62 mm away)
    keep = (good | (loose & ~gp.grow(good, band))) & ~((dot < strict) & (D > 0.03))[row]
    del good
    # through a gap: where DCS is closed and WT has a slot (F/A-18 flap and aileron hinges), the ray slips
    # through and hits the cove floor or the part below, parallel but far deeper than the hits around it on
    # the same DCS surface. That painted the black hinge lines. Depth jump vs the local mean of 31x31 texels.
    d = D[row]
    local = gp.box(d * loose, 31)
    local /= gp.box(loose, 31).clamp_(min=1)
    keep &= ~((d > local + 0.025) & (d > 2 * local))
    del local, loose
    op = m["open"]  # the WT surface hit must be open toward the DCS normal (bake.openness)
    # a WT surface within 8 mm of the DCS one and parallel is what DCS shows there, however shut in: slats of a grille see little sky,
    # and dropping some of their texels left rags of the F-15's louvres
    # Only between texels that pass anyway (a grille): along thin edges WT's black inside lies as close (MiG-29 tailplane, Su-25T rudder).
    shut = keep & ((op >= 0.15) & (op < 0.45) & (D < 0.008) & (dot > 0.9))[row]
    keep &= (op >= 0.45)[row]
    if shut.any():
        keep |= shut & gp.close(keep, 41)
    if SAY is not None:
        print("  shut in but close: %d here, %d taken back" % ((shut & SAY).sum(), (shut & keep & SAY).sum()))
    del shut
    # the same step down over a wider opening (the F-4E's spoiler, open in WT and shut in DCS: a hand wide and 90 cm long, painted
    # olive inside): a patch of hits more than 2.5 cm deep with a sharp step all round, whose floor is partly shut in by its walls
    # (the walls and edges are rejected already, so the patch is the floor and whatever is rejected around it)
    deep = keep & (D > 0.025)[row] & cover
    if deep.any():
        n, lab, st = gp.cc(deep | (cover & ~keep))
        ring = gp.wide(lab, 9).int()
        ring[(lab > 0) | ~cover] = 0
        by = lambda l, on: (lambda i: (l.ravel()[i], row.ravel()[i]))(torch.nonzero(on.ravel()).ravel())  # (label, row) of the texels
        ring, floor, edge = by(ring, ring > 0), by(lab, deep), by(lab, deep & ~gp.ero(deep, 5))
        cnt = lambda l: gp.count(l[0], n).clamp(min=1)
        mean = lambda l, v: gp.count(l[0], n, v[l[1]]) / cnt(l)
        gap = (mean(edge, D) - mean(ring, D) > 0.018) & (mean(floor, op) < 0.80) & (cnt(ring) >= 30) & (cnt(floor) >= 30)
        # however few they are: a minimum share left the F-4E its spoiler well, where a handful of accepted texels was spread all over it
        gap &= cnt(floor) <= 0.25 * (len(D) - 1)
        gap[0] = False
        if SAY is not None:
            for i in np.argsort(-np.bincount(gp.host(lab[SAY]), minlength=n))[:8]:
                print("  opening %d: here %d, whole %d, floor %d, ring %d | edge depth %.3f, ring depth %.3f, floor open %.2f -> %s" % (i, (lab[SAY] == i).sum(), st[i, 4], cnt(floor)[i], cnt(ring)[i], mean(edge, D)[i], mean(ring, D)[i], mean(floor, op)[i], "dropped" if gap[i] else "kept"))
        if gap.any():
            keep &= ~(gap[lab] & deep)
        del lab, ring, floor, edge
    # DCS bulges further out than `maxdist` (the Spitfire's chin: 10-20 cm over half a square metre): parallel hits that deep count
    # where they carry on from accepted ones just as deep. A pod's floor above the wing does not: its walls lie between.
    far = m["fill"] & (m["hit"] & (D >= maxdist) & (D < 0.24) & (dot > 0.9) & (op >= 0.45))[row]
    if far.any():
        n, lab, st = gp.cc(far)
        big = st[:, 4] >= 1500
        big[0] = False
        if big.any():
            near = gp.wide(d.mul_(keep), 7)  # deepest accepted hit within 3 texels
            i = torch.nonzero((far & (near > 0)).ravel()).ravel()
            l = lab.ravel()[i]
            touch, deep = gp.count(l, n), gp.count(l, n, near.ravel()[i] > 0.7 * maxdist)
            yes = gp.up(big) & (touch >= 30) & (deep >= 0.6 * touch)
            keep |= yes[lab] & far
    return keep


def bridge_uv(m, src, need, reach=0.15, slack=2.5, island=None, free=None):
    """WT UVs for the texels in `need` (no accepted hit of their own, or on a hidden nose) from the accepted
    texels `src`, bridged in WT UV space: a texel takes the UV interpolated between the nearest accepted texel
    (A) and the first accepted texel straight across the gap, away from A in the surface plane (B), by its
    distance to each. WT lays a control surface's island right beside the wing's, and skin authors paint one
    continuous picture across both (the skin's roundel and letters run from the aileron island
    into the wing island); only WT's dark gap line sits on it. So the interpolated UV lands where the picture
    continues, and clean_wt_textures repaints that line. Bridged when A and B are on the same WT material and
    the UV step is at most `slack` x the local UV-per-metre scale times the 3D step; otherwise the texel takes
    A's UV (a nearest copy, within `reach`). `island(uv, ids)` -> number of the WT UV island (0: none): a bridged UV must land on the
    island both its ends lie on, except for texels in `free` (the hinge band, whose line clean_wt_textures repaints). A straight
    UV line across a concave island leaves it: on the Royal Navy fin it landed in red padding, a red slash
    across the portrait's face (user report, 2026-10-03); between two islands that lie apart it picked up whatever is painted between them (black and
    white specks along the F-16's ventral fins). `src`, `need`, `free`: per row. Returns, per row, (wtuv, wtid, ok,
    bridged, ends): `ends` = (row, UV of A, UV of B) of every bridged texel."""
    from .knn import Tree
    W = m["row"].shape[1]
    uv, ids, ok, bridged = m["wtuv"].clone(), m["wtid"].clone(), src.clone(), torch.zeros_like(src)
    none = lambda: (uv, ids, ok, bridged, (m["px"][:0], uv[:0], uv[:0]))
    U, S = torch.nonzero(need & m["hit"] & ~src).ravel(), torch.nonzero(src).ravel()
    if not len(U) or not len(S):
        return none()
    flat, rest, like = thin(_px(m, U), W)
    row, pos, nrm = m["row"].ravel(), m["pos"], m["nrm"]
    U = row[flat].long()
    if len(S) > 400_000:
        f = _px(m, S)
        S = S[((f // W) % 2 == 0) & ((f % W) % 2 == 0)]
    S = S[close_to(pos[S], pos[U], reach)]
    if not len(S):
        return none()
    S = S[spread(pos[S], 0.0015)[0]]
    tree = Tree(pos[S])
    p = pos[U]
    r, inv = spread(p, 0.0007)
    dr, jr = tree.near(p[r], 12, reach)
    iA, dA, u, scale = torch.zeros_like(U), torch.zeros(len(U), device=p.device), torch.zeros_like(p), torch.zeros(len(U), device=p.device)
    for q in strips(len(U), 200_000):
        d = dr[inv[q]]
        near = torch.isfinite(d)
        nb = S[jr[inv[q]].clamp(max=len(S) - 1)]
        iA[q], dA[q] = nb[:, 0], d[:, 0]
        nq, P = nrm[U[q]], pos[nb]
        v = p[q] - (P * near[..., None]).sum(1) / near.sum(1).clamp(min=1)[:, None]  # away from the near edge
        v -= (v * nq).sum(1, keepdim=True) * nq
        u[q] = v / (v.norm(dim=1, keepdim=True) + 1e-9)
        # local UV per metre around A (median over its neighbours on the same material)
        dx = (P - P[:, :1]).norm(dim=-1)
        V = uv[nb]
        duv = (V - V[:, :1]).norm(dim=-1)
        scale[q] = gp.nanmed(duv / dx, near & (dx > 0.002) & (ids[nb] == ids[nb[:, :1]]))
    del dr, jr
    have = torch.isfinite(dA)
    iB, dB, todo = torch.full_like(U, -1), torch.full_like(dA, torch.inf), have.clone()
    for step in (0.01, 0.02, 0.03, 0.045, 0.065, 0.09, 0.12, 0.15):
        t = torch.nonzero(todo).ravel()
        if not len(t):
            break
        e, jb = tree.near(p[t] + u[t] * step, 1, 0.008)
        f = torch.isfinite(e[:, 0])
        t, jb = t[f], S[jb[f, 0].long()]
        to = pos[jb] - p[t]
        f = (to * u[t]).sum(1) > 0
        t, jb = t[f], jb[f]
        iB[t], dB[t], todo[t] = jb, to[f].norm(dim=1), False
    fine = have & (iB >= 0)
    b0 = uv[iB.clamp(min=0)]
    a0 = uv[iA]
    fine &= (ids[iB.clamp(min=0)] == ids[iA]) & torch.isfinite(scale) & ((b0 - a0).norm(dim=1) <= slack * scale * (dA + dB) + 1e-3)
    t = torch.where(fine, dA / (dA + dB).clamp(min=1e-9), 0)[:, None]
    b = torch.where(fine[:, None], a0 + t * (b0 - a0), a0)
    if island is not None:
        on = island(b, ids[iA])
        off = fine & ((on == 0) | (on != island(a0, ids[iA])) | (on != island(b0, ids[iA])))
        if free is not None:
            off &= ~free[U]
        fine &= ~off
        b[off] = a0[off]
    ends = (U[fine], a0[fine], b0[fine])
    h = U[have]
    uv[h], ids[h], ok[h] = b[have], ids[iA[have]], True
    bridged[U[fine]] = True
    if len(rest):
        done = torch.zeros(m["row"].numel(), dtype=torch.bool, device=p.device)
        done[flat[have]] = True
        k = done[like]
        a, c = row[rest[k]].long(), row[like[k]].long()
        uv[a], ids[a], ok[a], bridged[a] = uv[c], ids[c], True, bridged[c]
    return uv, ids, ok, bridged, ends


def specks(P, c, cell=0.02, r=0.25, thr=0.14, area=0.02):
    """Which of the points P (colours `c`, 0-1) belong to a small patch (below `area`, m2) unlike the paint around it (the median within
    `r`)? Long stripes and large markings do not."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    from .knn import Tree
    f, vox = spread(P, cell)
    if len(f) < 2:
        return torch.zeros(len(P), dtype=torch.bool, device=P.device)
    q, n = P[f], torch.bincount(vox, minlength=len(f)).clamp(min=1)[:, None]
    mean = torch.zeros((len(f), 3), device=P.device).index_add_(0, vox, c) / n
    d, j = Tree(q).near(q, min(96, len(f)), r)
    med = torch.cat([torch.stack([gp.nanmed(mean[:, x][j[e].clamp(max=len(f) - 1)], torch.isfinite(d[e])) for x in range(3)], 1) for e in strips(len(f), 50_000)])
    i = gp.host(torch.nonzero((mean - med).abs().amax(1) > thr).ravel())
    big = np.zeros(len(f), bool)
    if len(i):
        e = cKDTree(gp.host(q)[i]).query_pairs(1.8 * cell, output_type="ndarray")
        n, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(i), len(i))), directed=False)
        big[i] = (np.bincount(lab, minlength=n) * cell ** 2 >= area)[lab]
    return ((c - med[vox]).abs().amax(1) > thr) & ~gp.up(big)[vox]


def plane_fill(p, n, cA, cB, sp, sn, sc, res=0.002, ctx=0.3):
    """Gaps wider than 4 cm with paint on both sides (WT's flap stands off the wing, DCS's is shut): blending from both sides left the
    roundel on the F/A-18's flap with a ragged rim. Each gap is laid flat with 30 cm of paint around it and drawn by LaMa. Plain surroundings
    need none of it. `p, n, cA, cB`: the gap's texels, normals and the colours found on either side; `sp, sn, sc`: the painted ones.
    Returns colours, NaN where nothing was drawn."""
    from scipy import ndimage
    p, n, cA, cB = (gp.host(x) for x in (p, n, cA, cB))
    out = np.full((len(p), 3), np.nan, np.float32)
    cell = 0.02
    k3 = np.floor(p / cell).astype(np.int64)
    k3 -= k3.min(0)
    dims = k3.max(0) + 1
    if np.prod(dims.astype(float)) > 6e7:
        return out
    vol = np.zeros(dims, bool)
    vol[tuple(k3.T)] = True
    lab = ndimage.label(vol, np.ones((3, 3, 3)))[0][tuple(k3.T)]
    if len(sp) < 1000:
        return out
    from .knn import Tree
    pick = np.random.default_rng(0).choice(len(sp), 2000)
    d = gp.host(Tree(sp).near(sp[gp.up(pick)], 4, 0.05)[0][:, 3])
    res = float(np.clip(1.2 * np.quantile(np.minimum(d, 1), 0.6), res, 0.006))  # no finer than the texture, or LaMa copies the holes
    order = np.argsort(lab, kind="stable")
    ends = np.r_[0, np.flatnonzero(np.diff(lab[order])) + 1, len(lab)]
    for a, b in zip(ends[:-1], ends[1:]):
        i = order[a:b]
        if len(i) < 200 or len(np.unique(k3[i], axis=0)) < 8:
            continue
        both = np.concatenate([cA[i], cB[i]])
        if (np.quantile(both, 0.95, 0) - np.quantile(both, 0.05, 0)).max() < 0.10:
            continue
        w = n[i].mean(0)
        if np.linalg.norm(w) < 0.9:
            continue
        w /= np.linalg.norm(w)
        u = np.eye(3)[np.abs(w).argmin()]
        u = u - w * (u @ w)
        u /= np.linalg.norm(u)
        M, o = np.stack([u, np.cross(w, u), w], 1), p[i].mean(0)
        q = (p[i] - o) @ M
        lo, hi = q[:, :2].min(0) - ctx, q[:, :2].max(0) + ctx
        r = max(res, float((hi - lo).max()) / 2600)
        z = sp - gp.up(o, torch.float32)
        near = torch.nonzero((z ** 2).sum(1) < float(np.linalg.norm(q[:, :2], axis=1).max() + 1.5 * ctx) ** 2).ravel()
        along = lambda v, c: v[:, 0] * float(c[0]) + v[:, 1] * float(c[1]) + v[:, 2] * float(c[2])
        z = z[near]
        z = torch.stack([along(z, M[:, x]) for x in range(3)], 1)
        g = (z[:, 0] > float(lo[0])) & (z[:, 1] > float(lo[1])) & (z[:, 0] < float(hi[0])) & (z[:, 1] < float(hi[1])) & (z[:, 2] > float(q[:, 2].min()) - 0.05) & (z[:, 2] < float(q[:, 2].max()) + 0.05) & (along(sn[near], w) > 0.7)
        near, z = near[g], z[g]
        if len(near) < 1000:
            continue
        H, W = (int(x) for x in np.ceil((hi - lo) / r)[::-1])
        at = lambda y: np.clip(((y[:, 1] - lo[1]) / r).astype(int), 0, H - 1) * W + np.clip(((y[:, 0] - lo[0]) / r).astype(int), 0, W - 1)
        f = ((z[:, 1] - float(lo[1])) / r).long().clamp(0, H - 1) * W + ((z[:, 0] - float(lo[0])) / r).long().clamp(0, W - 1)
        cnt = torch.bincount(f, minlength=H * W).float()
        img = torch.stack([gp.count(f, H * W, sc[near, x]).float() for x in range(3)], 1) / cnt.clamp(min=1)[:, None]
        img, cnt = gp.host(img), gp.host(cnt)
        img, kn = img.reshape(H, W, 3), (cnt > 0).reshape(H, W)
        t = at(q)
        gap = np.zeros(H * W, np.uint8)
        gap[t] = 1
        gap = cv2.dilate(cv2.morphologyEx(gap.reshape(H, W), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), np.ones((3, 3), np.uint8)) > 0
        kn &= ~gap
        # places without paint beside the gap are part of it: smoothed over beforehand, their mist was carried on right through the portrait
        gap |= (cv2.morphologyEx(kn.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) == 0) & (cv2.dilate(gap.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0)
        im = np.where(kn[..., None], img, push_pull(img, kn))
        done = np.clip(inpaint(im.astype(np.float32), gap), 0, 1)
        out[i] = done.reshape(-1, 3)[t]
    return out


def bridge_fill(m, col, known, region, reach=0.15, smooth=0.01, flat_only=False, hd=None):
    """Recolour `region` (texels that took another texel's WT hit or colour: bridge_uv copies, hinge_lines) by bridging
    it in 3D: a texel blends the outside colour nearest to it (A) with the first outside colour straight across
    the band, away from A in the surface plane (B), weighted by distance, so a stroke that crosses a hinge
    joins up sharply; a `smooth` mean over the region then removes edge noise. Colours are means of 4 texels
    and the direction comes from 32, so a ragged band edge does not comb. One-sided nearest copies gave the
    skin's aileron hinge a comb of streaks and the Royal Navy portrait blocks; a harmonic
    (Laplace) fill was clean but blurred the "Kozeki" letters into a soft line. Like bridge_uv it crosses UV
    islands, seal strips and hinge gaps. Without a far side (B) the texel takes A. Only for texels
    bridge_uv could not bridge in WT UV space (that path stays sharp). `flat_only`: just the gaps plane_fill draws, the rest keeps its colour.
    Everything per row."""
    from .knn import Tree
    region = region & known
    src = known & ~region
    if not region.any() or not src.any():
        return col
    W, row, pos, nrm = m["row"].shape[1], m["row"].ravel(), m["pos"], m["nrm"]
    c = col.clone()
    all_ = torch.nonzero(src).ravel().int()
    flat, rest, like = thin(_px(m, torch.nonzero(region).ravel()), W)
    every = row[flat].long()
    S = all_[close_to(pos[all_], pos[every], reach)]
    if not len(S):
        return col
    S = S[spread(pos[S], 0.0015)[0]]
    r, inv = spread(pos[every], 0.0007)
    U = every[r]
    p = pos[U]
    tree = Tree(pos[S])

    def both_sides(tree, S, p, nrm, reach):
        def mean_near(q, k, bound):
            d, j = tree.near(q, k, bound)
            mc, mp = torch.zeros_like(q), torch.zeros_like(q)
            for e in strips(len(q), 100_000):
                ok = torch.isfinite(d[e])[..., None]
                i, n = S[j[e].clamp(max=len(S) - 1)], ok.sum(1).clamp(min=1)
                mc[e], mp[e] = (c[i] * ok).sum(1) / n, (pos[i] * ok).sum(1) / n
            return d[:, 0], mc, mp

        dA, cA, _ = mean_near(p, 4, reach)
        have = torch.isfinite(dA)
        u = p - mean_near(p, 32, reach)[2]  # away from the near edge
        u -= (u * nrm).sum(1, keepdim=True) * nrm
        u /= u.norm(dim=1, keepdim=True) + 1e-9
        cB, dB, todo = cA.clone(), torch.full_like(dA, torch.inf), have.clone()
        for step in (0.01, 0.02, 0.03, 0.045, 0.065, 0.09, 0.12, 0.15):
            t = torch.nonzero(todo).ravel()
            if not len(t):
                break
            e, cb, B = mean_near(p[t] + u[t] * step, 4, 0.008)
            to = B - p[t]
            ok = torch.isfinite(e) & ((to * u[t]).sum(1) > 0)
            t = t[ok]
            cB[t], dB[t], todo[t] = cb[ok], to[ok].norm(dim=1), False
        return have, dA, cA, dB, cB

    have, dA, cA, dB, cB = both_sides(tree, S, p, nrm[U], reach)
    # Wide gaps (not hinges) must not take their colour from a speck of something else at their edge: a gun muzzle's black and its yellow
    # ring grew over the Fw 190's wing root, the white end of a rib over the A-10's aileron. Away from every hinge (`hd`) narrow ones neither: the
    # F-16's little scoops beside the ventral fins left a row of black and red specks.
    wide = dA + dB > 0.08
    if hd is not None:
        wide |= (dA + torch.where(torch.isfinite(dB), dB, 0) > 0.012) & (hd[U] > 0.09)
    wide = torch.nonzero(have & wide).ravel()
    if len(wide) > 200 and not flat_only:
        odd = specks(pos[S], c[S])
        if odd.any() and (~odd).sum() > 50:
            t = wide[torch.isfinite(Tree(pos[S[odd]]).near(p[wide], 1, 0.2)[0][:, 0])]
            if len(t):
                good = S[~odd]
                h2, a2, ca2, b2, cb2 = both_sides(Tree(pos[good]), good, p[t], nrm[U[t]], reach + 0.1)
                # never from .paint to black: along a hinge WT's dark insides can outnumber the paint (the Su-25T's rudder, the MiG-29's tailplane)
                h2 &= (gp.grey(ca2) > 0.12) & (gp.grey(cb2) > 0.12) | (gp.grey(ca2) > gp.grey(cA[t]) - 0.03)
                t = t[h2]
                dA[t], cA[t], dB[t], cB[t] = a2[h2], ca2[h2], b2[h2], cb2[h2]
    if flat_only:
        new = c[U]
    else:
        wA = torch.where(torch.isfinite(dB), dB / (dA + dB).clamp(min=1e-6), 1)[:, None]
        # two colours that meet at the hinge (the F-104's white flap on a green wing) get an edge halfway, not a 10 cm gradient
        wA = torch.where((cA - cB).abs().amax(1, keepdim=True) > 0.12, ((wA - 0.5) * 8 + 0.5).clamp(0, 1), wA)
        new = torch.where(have[:, None], wA * cA + (1 - wA) * cB, c[U])
        if smooth:
            ds, js = Tree(p).near(p, 16, smooth)
            raw, new = new, torch.zeros_like(new)
            for e in strips(len(p), 400_000):
                ok = torch.isfinite(ds[e])[..., None]
                new[e] = (raw[js[e].clamp(max=len(U) - 1)] * ok).sum(1) / ok.sum(1)
            del ds, js, raw
    flat_ = torch.nonzero(have & torch.isfinite(dB) & (dA + dB > 0.04)).ravel()
    if len(flat_) > 200:
        full = all_[close_to(pos[all_], p[flat_], 0.3)]
        got = plane_fill(p[flat_], nrm[U[flat_]], cA[flat_], cB[flat_], pos[full], nrm[full], c[full])
        ok = np.isfinite(got[:, 0])
        if ok.any():
            new[flat_[gp.up(ok)]] = gp.up(got[ok], torch.float32)
    c[every] = new[inv]
    if len(rest):
        done = torch.zeros(len(row), dtype=torch.bool, device=p.device)
        done[flat] = True
        k = done[like]
        c[row[rest[k]].long()] = c[row[like[k]].long()]
    return c


HINGE = r"flap|aileron|flaperon|elev|rudder|slat|lef|tef|canard|pgo|stab|airbrake"


def wt_buried(w, sel):
    """Per WT triangle of `sel`: buried (its open side sees less than 45 % of 9 rays within 25 cm), and its area."""
    from . import bake
    if "_open" not in w:
        V = w["v"][w["f"]]
        w["_open"] = bake.openness(V, bake.fnormal(V)).max(1)
        if "_side" in w:
            part = f"{w['_side']}.{os.getpid()}.npy"  # another conversion may be reading it
            np.save(part, w["_open"])
            os.replace(part, w["_side"])
    op = w["_open"][sel]
    q = w["v"][w["f"][sel]]
    return op < 0.45, np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) / 2


def wt_hinge_islands(map_path, res=2048):
    """Per WT material id (wt_mats order), a UV label image (0 = none) of the hinge parts' long, narrow UV
    islands (hinge-named group, PCA sd2 < 10 cm, sd3 > 25 cm): the noses of flaps, ailerons and slats that
    slide under the wing, and narrow visible strips beside them. strip_hits decides which are hidden noses.
    Cached per pair (`hinge_islands.npz`)."""
    import json
    import re
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    pair = os.path.dirname(os.path.dirname(os.path.abspath(map_path)))
    unit = os.path.basename(pair).split("__")[0]
    wt_npz = os.path.join(os.path.dirname(os.path.dirname(pair)), "wt", unit + ".npz")
    wmf = os.path.join(pair, "wt_mats.json")
    if not (os.path.exists(wt_npz) and os.path.exists(wmf)):
        return None
    side = os.path.join(pair, "hinge_islands.npz")
    if os.path.exists(side) and os.path.getmtime(side) > max(os.path.getmtime(wt_npz), os.path.getmtime(wmf)):
        return _labels(side)
    w = dict(np.load(wt_npz, allow_pickle=True))  # an NpzFile re-reads an array on every access
    names, grps = list(w["mats"]), [str(g) for g in w["grps"]]
    hinge = np.array([re.search(HINGE, g) is not None for g in grps])
    wm = json.load(open(wmf))
    labels = np.zeros((len(wm), res, res), np.int16)
    nxt = 1
    for mi, mat in enumerate(wm):
        if mat not in names:
            continue
        sel = np.flatnonzero(w["fmat"] == names.index(mat))
        if not len(sel):
            continue
        ft = w["ft"][sel]
        n, nv = len(sel), len(w["vt"])
        r = np.repeat(np.arange(n), 3)
        g = coo_matrix((np.ones(len(r)), (r, ft.ravel() + n)), shape=(n + nv, n + nv))
        isl = connected_components(g + g.T, directed=False)[1][:n]
        V = w["v"][w["f"][sel]]
        G = w["fgrp"][sel]
        buried, area = wt_buried(w, sel)
        for i in np.unique(isl[hinge[G]]):
            k = np.flatnonzero(isl == i)
            if not hinge[G[k]].mean() > 0.5:
                continue
            q = V[k].reshape(-1, 3)
            sd = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov((q - q.mean(0)).T)), 0))
            if not (sd[1] < 0.10 and sd[2] > 0.25):  # long and narrow
                continue
            hid = (buried[k] * area[k]).sum() / max(area[k].sum(), 1e-9)
            print(f"hinge island {mat} {grps[G[k[0]]]}: sd {sd[1]*100:.1f} x {sd[2]*100:.0f} cm, buried {hid:.2f}", flush=True)
            if hid < 0.5:
                continue
            for t in k:
                uv = w["vt"][w["ft"][sel[t]]]
                pts = np.stack([np.mod(uv[:, 0], 1) * res, (1 - np.mod(uv[:, 1], 1)) * res], 1)
                cv2.fillConvexPoly(labels[mi], np.round(pts * 16).astype(np.int32), nxt, shift=4)
            nxt += 1
    np.savez_compressed(side, labels=labels)
    return labels


def wt_part_cover(map_path, mi, H, W):
    """UV image (H x W) of WT material `mi` (wt_mats order): 0 = no island, 1 = fixed structure, 2 = a hinge part
    (HINGE-named group). Cached per pair (`partcover_<mi>_<W>x<H>.png`)."""
    import json
    import re
    pair = os.path.dirname(os.path.dirname(os.path.abspath(map_path)))
    unit = os.path.basename(pair).split("__")[0]
    wt_npz = os.path.join(os.path.dirname(os.path.dirname(pair)), "wt", unit + ".npz")
    side = os.path.join(pair, f"partcover_{mi}_{W}x{H}.png")
    if os.path.exists(side) and os.path.getmtime(side) > os.path.getmtime(wt_npz):
        return np.asarray(Image.open(side))
    w = dict(np.load(wt_npz, allow_pickle=True))  # an NpzFile re-reads an array on every access
    names, grps = list(w["mats"]), [str(g) for g in w["grps"]]
    hinge = np.array([re.search(HINGE, g) is not None for g in grps])
    mat = json.load(open(os.path.join(pair, "wt_mats.json")))[mi]
    out = np.zeros((H, W), np.uint8)
    if mat in names:
        fs = np.flatnonzero(w["fmat"] == names.index(mat))
        q = w["vt"][w["ft"][fs]]
        pts = np.round(np.stack([np.mod(q[..., 0], 1) * W, (1 - np.mod(q[..., 1], 1)) * H], -1) * 16).astype(np.int32)
        for h in (False, True):  # hinge parts drawn last where UVs overlap
            for t in np.flatnonzero(hinge[w["fgrp"][fs]] == h):
                cv2.fillConvexPoly(out, pts[t], 2 if h else 1, shift=4)
    Image.fromarray(out).save(side)
    return out


_PLAIN = {}
_KEEP = {}


def once(key, make):
    """Keep one value per key for the life of the process (every map of an aircraft asks for the same ones)."""
    if key not in _KEEP:
        _KEEP[key] = make()
    return _KEEP[key]


def big_to_files(z, least=1_000_000):
    """The arrays of an .npz, large ones in temporary files."""
    return {k: (lambda a: park(a) if a.nbytes > least and a.dtype.kind in "biuf" else a)(z[k]) for k in z.files}


def _labels(side):
    return once((side, os.path.getmtime(side)), lambda: park(np.load(side)["labels"]))


def wt_placed(pair):
    """The WT mesh of a pair, its alignment, and its triangles in the DCS frame."""
    import json
    f, a = os.path.join(os.path.dirname(os.path.dirname(pair)), "wt", os.path.basename(pair).split("__")[0] + ".npz"), os.path.join(pair, "align.json")

    def make():
        w, al = big_to_files(np.load(f, allow_pickle=True)), json.load(open(a))
        w["_side"] = f[:-4] + ".sky.npy"
        if os.path.exists(w["_side"]) and os.path.getmtime(w["_side"]) > os.path.getmtime(f):
            w["_open"] = np.load(w["_side"])
        side = os.path.join(pair, "placed.npy")  # a second to compute, the same for every skin
        if os.path.exists(side) and os.path.getmtime(side) > max(os.path.getmtime(f), os.path.getmtime(a)):
            v = np.load(side)
        else:
            v = lattice.place(al, w["v"])
            np.save(side, v)
        return w, al, park(v[w["f"]])
    return once((f, os.path.getmtime(f), os.path.getmtime(a)), make)


def plain_islands(L, t, plain):
    """Per label of `L`: does the skin leave that island plain (>= `plain` of its texels within 0.08 of the median)? Kept per
    texture: every map of an aircraft asks the same question."""
    key = (t if isinstance(t, str) else id(t), int(L.sum()), L.shape, plain)
    if key not in _PLAIN:
        res = L.shape[1]
        T = shrunk(t if isinstance(t, np.ndarray) else load_rgb(t), res).reshape(-1, 3)
        core = np.flatnonzero((cv2.erode((L > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0).ravel())
        lab = L.ravel()[core]
        o = np.argsort(lab, kind="stable")
        core, lab = core[o], lab[o]
        yes = np.zeros(L.max() + 1, bool)
        for k in np.split(np.arange(len(lab)), np.flatnonzero(np.diff(lab)) + 1):
            if len(k):
                px = T[core[k]]
                yes[lab[k[0]]] = (np.abs(px - np.median(px, 0)).max(1) < 0.08).mean() >= plain
        _PLAIN[key] = yes
    return _PLAIN[key]


def strip_hits(map_path, m, tex, reach=0.025, plain=0.7):
    """Texels whose WT hit lies on a hidden hinge nose or, on the WT model, within `reach` of one.
    A nose is a wt_hinge_islands island the skin leaves plain (>= `plain` of its texels within 0.08 of the
    median colour): WT hides it under the wing, so authors leave it plain. Those are the red and black hinge
    lines (Royal Navy GR.1: red aileron noses `flaperon_*`/`flaperon1_*`, grey flap nose `flap_*`; another skin:
    near-black). The DCS F/A-18 seal strips and flap fronts sit where the noses are, and their rays
    land on them. Narrow strips that carry the art are visible and stay (`flap1_*` shroud: 1-30 % plain);
    plain visible surfaces are wider (the skin's dark slats: sd2 >= 11 cm). The `reach` band
    takes the gap line WT shades on the art beside a nose (near-black ~2 cm past it; red dashes where the
    wing island samples the nose's texels). Of these only texels in the nose's colour or black. It is measured between WT hit points, so the band is as wide as
    WT's line, not as wide as the DCS seal strip (14 cm). `tex`: {WT material id: texture array or "stock"}. Returns an image."""
    labels = wt_hinge_islands(map_path)
    row, uv, ids, wp = m["row"], m["wtuv"], m["wtid"], m["wtpos"]
    on = torch.zeros_like(m["hit"])
    if labels is None:
        return on[row]
    res = labels.shape[1]
    for mi, L in enumerate(labels):
        t = tex.get(mi)
        if t is None or isinstance(t, str) or not L.any():
            continue
        mask = once(("nose", id(labels), mi, id(t)), lambda: gp.up(cv2.dilate(plain_islands(L, t, plain)[L].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))
        e = torch.nonzero(m["hit"] & (ids == mi)).ravel()
        on[e] = mask[uv_px(uv[e], res)]
    out = on[row]
    if reach and on.any():
        from .knn import Tree
        nose, hit = torch.nonzero(on).ravel().int(), torch.nonzero(m["hit"] & ~on).ravel().int()
        hit = hit[close_to(wp[hit], wp[nose], reach)]
        if not len(hit):
            return out
        d, j = Tree(wp[nose]).near(wp[hit], 1, reach)
        near = torch.isfinite(d[:, 0])
        hit, j, d = hit[near], nose[j[near, 0].long()], d[near, 0]
        if not len(hit):
            return out
        # only what looks like the line: the nose's own colour or black. Taking all of the band cost the Royal Navy girl on the flap her eyes,
        # though the paint there runs straight across the seam.
        c = skin_at(uv[hit], ids[hit], tex)
        line = ((c - skin_at(uv[j], ids[j], tex)).abs().amax(1) < 0.08) | (gp.grey(c) < 0.11)
        # and only where it is a line: along 15 cm of the seam four fifths of the paint beside it must be so (her irises are the nose's grey)
        g = torch.floor(wp[hit] / 0.05).long()
        g -= g.min(0).values - 1
        n = (g.max(0).values + 2).tolist()
        g = (g[:, 0] * n[1] + g[:, 1]) * n[2] + g[:, 2]
        w = m["mult"][hit].float() * (d < 0.008)
        mean = lambda w: F.avg_pool3d(torch.zeros(n[0] * n[1] * n[2], device=g.device).index_add_(0, g, w).view(1, 1, *n), 3, 1, 1).ravel()
        line &= (mean(w * line) / mean(w).clamp(min=1e-3))[g] > 0.8
        more = torch.zeros_like(on)
        more[hit[line]] = True
        out |= gp.dil(more[row], 3) & m["hit"][row]
    return out


def wt_attached_islands(map_path, res=2048):
    """Per WT material id (wt_mats order), a UV label image (0 = none) of the islands of small parts sitting on
    the skin: round (PCA sd1 > 8 mm: not a flat panel), thin (sd2 < 6 cm), not on a hinge part. The F/A-18 fin-tip
    antenna fairings and their caps, lights, blade antennas. attached_parts decides per skin and per texel.
    Cached per pair (`attached_islands.npz`)."""
    import json
    import re
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    pair = os.path.dirname(os.path.dirname(os.path.abspath(map_path)))
    unit = os.path.basename(pair).split("__")[0]
    wt_npz = os.path.join(os.path.dirname(os.path.dirname(pair)), "wt", unit + ".npz")
    wmf = os.path.join(pair, "wt_mats.json")
    if not (os.path.exists(wt_npz) and os.path.exists(wmf)):
        return None
    side = os.path.join(pair, "attached_islands.npz")
    if os.path.exists(side) and os.path.getmtime(side) > max(os.path.getmtime(wt_npz), os.path.getmtime(wmf)):
        return _labels(side)
    w = dict(np.load(wt_npz, allow_pickle=True))  # an NpzFile re-reads an array on every access
    names, grps = list(w["mats"]), [str(g) for g in w["grps"]]
    hinge = np.array([re.search(HINGE, g) is not None for g in grps])
    wm = json.load(open(wmf))
    labels = np.zeros((len(wm), res, res), np.int16)
    nxt = 1
    for mi, mat in enumerate(wm):
        if mat not in names:
            continue
        sel = np.flatnonzero(w["fmat"] == names.index(mat))
        if not len(sel):
            continue
        ft = w["ft"][sel]
        n, nv = len(sel), len(w["vt"])
        r = np.repeat(np.arange(n), 3)
        g = coo_matrix((np.ones(len(r)), (r, ft.ravel() + n)), shape=(n + nv, n + nv))
        isl = connected_components(g + g.T, directed=False)[1][:n]
        V = w["v"][w["f"][sel]]
        G = w["fgrp"][sel]
        order = np.argsort(isl, kind="stable")
        cuts = np.flatnonzero(np.diff(isl[order])) + 1
        for k in np.split(order, cuts):
            if len(k) < 8 or hinge[G[k]].mean() > 0.5:
                continue
            q = V[k].reshape(-1, 3)
            sd = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov((q - q.mean(0)).T)), 0))
            if not (sd[0] > 0.008 and sd[1] < 0.06):
                continue
            for t in k:
                uv = w["vt"][ft[t]]
                pts = np.stack([np.mod(uv[:, 0], 1) * res, (1 - np.mod(uv[:, 1], 1)) * res], 1)
                cv2.fillConvexPoly(labels[mi], np.round(pts * 16).astype(np.int32), nxt, shift=4)
            nxt += 1
    np.savez_compressed(side, labels=labels)
    return labels


DCS_SURFACE = r"slat|flap|aileron|stab|elev|rudder|canard"


def texel_dcs_surface(m):
    """Per row: on a DCS control surface (object name matches DCS_SURFACE)."""
    import re

    def make():
        d = np.load(m["dump"])
        hit = np.array([re.search(DCS_SURFACE, str(n), re.I) is not None for n in d["objs"]])
        if "ctl" in d:
            hit = hit | (np.bincount(d["obj"], weights=d["ctl"], minlength=len(hit)) > 0)
        return gp.up(np.append(hit[d["obj"]], False))
    return once(("surface", m["dump"]), make)[m["tri"]]


def skin_below(map_path, m, rows, labels, ids_ok, reach=0.08, step=0.008, mindot=0.7, signed=False):
    """WT UV and material for the texels `rows` from the WT surface nearest to them that is not a small
    part (wt_attached_islands `labels`), on a material in `ids_ok`, not moved by a part transform, and
    facing like the DCS texel (|dot| > `mindot`; `signed`: dot > `mindot`, the same side), within `reach`. A dense sample cloud (`step`) of those WT faces
    near them stands in for a ray cast. Returns (uv, ids, found)."""
    import json
    from .knn import Tree
    pair = os.path.dirname(os.path.dirname(os.path.abspath(map_path)))

    def make():
        w, al, V = wt_placed(pair)
        names, grps = list(w["mats"]), [str(g) for g in w["grps"]]
        wm = json.load(open(os.path.join(pair, "wt_mats.json")))
        fid = np.full(len(names), -1)
        for mi in ids_ok:
            if wm[mi] in names:
                fid[names.index(wm[mi])] = mi
        moved = np.array([g in al.get("part_xf", {}) for g in grps])
        fm = fid[w["fmat"]]
        U = w["vt"][w["ft"]]
        res, uc = labels.shape[1], U.mean(1)
        lab = labels[np.maximum(fm, 0), np.clip(((1 - np.mod(uc[:, 1], 1)) * res).astype(int), 0, res - 1), np.clip((np.mod(uc[:, 0], 1) * res).astype(int), 0, res - 1)]
        k = np.flatnonzero((fm >= 0) & ~moved[w["fgrp"]] & (lab == 0))
        return gp.up(V[k], torch.float32), gp.up(U[k], torch.float32), gp.up(fm[k])
    V, U, fm = once(("below", pair, tuple(sorted(ids_ok))), make)
    P, N = m["pos"][rows], m["nrm"][rows]
    lo, hi = P.amin(0) - reach - 0.05, P.amax(0) + reach + 0.05
    f = torch.nonzero(((V.amax(1) >= lo) & (V.amin(1) <= hi)).all(1)).ravel()
    uv, ids, found = torch.zeros((len(rows), 2), device=P.device), torch.zeros(len(rows), dtype=fm.dtype, device=P.device), torch.zeros(len(rows), dtype=torch.bool, device=P.device)
    if not len(f):
        return uv, ids, found
    T = V[f]
    fn = torch.linalg.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    area = fn.norm(dim=1) / 2
    fn /= fn.norm(dim=1, keepdim=True) + 1e-12
    many = torch.ceil(area / step ** 2).clamp(1, 4000).long()
    gen, cells, got = torch.Generator(P.device).manual_seed(0), Cells(P, reach), []
    mix = lambda A, k, r: A[k, 0] * (1 - r.sum(1, keepdim=True)) + A[k, 1] * r[:, :1] + A[k, 2] * r[:, 1:]
    part = torch.div(torch.cumsum(many, 0), 1_000_000, rounding_mode="floor")
    for q in torch.unique(part).tolist():  # samples of the faces, of which only those near the texels stay
        k = torch.nonzero(part == q).ravel()
        k = torch.repeat_interleave(k, many[k])
        r = torch.rand((len(k), 2), device=P.device, generator=gen)
        r = torch.where(r.sum(1, keepdim=True) > 1, 1 - r, r)
        p = mix(T, k, r)
        on = cells.near(p)
        got.append((p[on], k[on], r[on]))
    sp, k, r = (torch.cat(x) for x in zip(*got))
    del got
    if not len(k):
        return uv, ids, found
    tree = Tree(sp)
    for s in strips(len(rows), 400_000):
        d, j = tree.near(P[s], 16, reach)
        jj = j.clamp(max=len(k) - 1).long()
        dn = (fn[k[jj]] * N[s][:, None]).sum(-1)
        good = torch.isfinite(d) & ((dn if signed else dn.abs()) > mindot)
        first = good.to(torch.uint8).argmax(1, keepdim=True)
        h = torch.nonzero(good.any(1)).ravel()
        q = jj.gather(1, first)[h, 0]
        uv[s.start + h], ids[s.start + h], found[s.start + h] = mix(U[f], k[q], r[q]), fm[f[k[q]]], True
    return uv, ids, found


def attached_parts(map_path, m, tex, plain=0.9, rise=0.02, r=0.3, own=0.25, flush=0.02):
    """Paint small parts on their counterparts, not on whatever is near. WT and DCS place the F/A-18 fin-tip
    antenna fairings differently (WT: four, 25-80 cm long, plain dark grey; DCS: three pods, part of the fin
    mesh, elsewhere), so the projection put their grey on the bare DCS fin as bars and the WT fin's art on the
    DCS pods. A WT part is a wt_attached_islands island the skin paints plain (>= `plain` of its texels within
    0.08 of the median). DCS's own parts are its *proud* texels: more than `rise` out of the local surface
    (75th percentile of the signed offsets of the skin hits within `r`). Returns, per row, (`uv`, `ids`, `on`), `on`
    marking texels whose UV was replaced (accepted as they are): a texel that is not proud, hits a part DCS has
    its own version of (median distance from the part's hits to a proud texel <= `own`: the fin fairings 3-19
    cm), and lies within `flush` of the WT skin below the part takes that skin's UV (skin_below). Everything
    else keeps its hit, DCS's proud parts included. Giving them the nearest WT part's UV changed 240 k
    texels of the skin (antennas, pods, caps all over the jet) into dark patchwork. Parts with nothing of DCS's near (the black ovals on the spine, 52 cm) keep
    their paint, because there DCS has only flat skin and the paint is the part. A DCS surface far from the WT
    skin (the arresting hook rod) is a part of its own. Failed tries:
    - rejecting hits > 1.5 cm out of the DCS surface, or from DCS objects over 0.5 m2: this whitened those
      ovals and blackened the rod;
    - bridging instead of skin_below: smeared the dark fairing edges into blotches."""
    from .knn import Tree
    labels = wt_attached_islands(map_path)
    uv, ids, on = m["wtuv"].clone(), m["wtid"].clone(), torch.zeros_like(m["hit"])
    if labels is None:
        return uv, ids, on
    res = labels.shape[1]
    lab = torch.zeros(len(ids), dtype=torch.int32, device=ids.device)  # plain part island id per hit (0 = none)
    for mi, L in enumerate(labels):
        t = tex.get(mi)
        if t is None or isinstance(t, str) or not L.any():
            continue
        plainL = once(("part", id(labels), mi, id(t)), lambda: gp.up(np.where(plain_islands(L, t, plain)[L], L, 0)))
        e = torch.nonzero(m["hit"] & (ids == mi)).ravel()
        lab[e] = plainL[uv_px(uv[e], res)].int()
    att = lab > 0
    if m["sure"] is not None:
        att &= ~m["sure"]  # paired with its counterpart already (relief.py)
    if not att.any():
        return uv, ids, on
    pos, nrm, sv, wp = m["pos"], m["nrm"], m["lift"], m["wtpos"]
    A, skin = torch.nonzero(att).ravel().int(), torch.nonzero(m["hit"] & ~att).ravel().int()
    proud = skin[:0]
    cand = skin[sv[skin] < -rise]
    cand = cand[close_to(pos[cand], wp[A], own + 0.05)]  # only a proud texel within `own` of a part's hits decides anything below
    if len(cand):
        ref = skin[:: max(1, len(skin) // 400_000)]
        tree, out = Tree(pos[ref]), torch.zeros(len(cand), dtype=torch.bool, device=ids.device)
        for s in strips(len(cand), 60_000):
            i = cand[s]
            d, j = tree.near(pos[i], 64, r)
            j = ref[j.clamp(max=len(ref) - 1)]
            use = torch.isfinite(d) & ((nrm[j] * nrm[i][:, None]).sum(-1) > 0.7)
            n = use.sum(1)
            srt = torch.where(use, sv[j], torch.inf).sort(1).values
            p75 = srt.gather(1, torch.round((n - 1).clamp(min=0) * 0.75).long()[:, None])[:, 0]
            out[s] = (n >= 8) & (sv[i] < p75 - rise)
        proud = cand[out]
    if not len(proud):
        return uv, ids, on
    dp = Tree(pos[proud]).near(wp[A], 1, 1.0)[0][:, 0]
    la, w = lab[A], m["mult"][A]
    dp, la = torch.repeat_interleave(dp, w.int()), torch.repeat_interleave(la, w.int())
    o = torch.argsort(dp)
    o = o[torch.argsort(la[o], stable=True)]
    u, n = torch.unique_consecutive(la[o], return_counts=True)
    a = torch.cumsum(n, 0) - n
    rep = torch.zeros(int(lab.max()) + 1, dtype=torch.bool, device=ids.device)
    rep[u] = (dp[o[a + (n - 1) // 2]] + dp[o[a + n // 2]]) / 2 <= own
    under = torch.nonzero(att & rep[lab]).ravel()  # (a proud texel is none of these: it hit the skin)
    if len(under):
        ok_ids = [mi for mi, t in tex.items() if not isinstance(t, str)]
        buv, bid, found = skin_below(map_path, m, under, labels, ok_ids, reach=flush)
        f, buv, bid = under[found], buv[found], bid[found].to(ids.dtype)
        # Skin under a part need not be painted: below the F-15C's Sparrow it is black, and a black smear came out on DCS's grey belly. A part gives way only to
        # skin that suits what lies around it (nearest hits beside the part, 15 cm) at least as well as the part's own colour does.
        if len(f):
            keep, light = torch.zeros(int(lab.max()) + 1, dtype=torch.bool, device=ids.device), torch.zeros(int(lab.max()) + 1, device=ids.device)
            own_c, new_c, l, tree = skin_at(uv[f], ids[f], tex), skin_at(buv, bid, tex), lab[f].long(), Tree(pos[skin])
            for q in torch.unique(l).tolist():
                e = torch.nonzero(l == q).ravel()
                e = e[:: max(1, len(e) // 4000)]
                d, j = tree.near(pos[f[e]], 4, 0.15)
                j = skin[torch.unique(j[torch.isfinite(d)])]
                j = j[(nrm[j] * torch.nn.functional.normalize(nrm[f[e]].mean(0), dim=0)).sum(1) > 0.7]
                if len(j) > 20:
                    ring = skin_at(uv[j], ids[j], tex).median(0).values
                    was, new = ((c[e].median(0).values - ring).abs().mean() for c in (own_c, new_c))
                    keep[q], light[q] = bool(new > was + 0.04), ring.amax()
            black = (light[l] > 0.15) & (new_c.amax(1) < (0.35 * light[l]).clamp(min=0.04)) & (own_c.amax(1) > 0.6 * light[l].clamp(max=0.8))  # nor to a black end of skin that is painted elsewhere (Digital Camo's: dark olive), with its blurred rim
            if bool(black.any()):
                black |= torch.isfinite(Tree(pos[f[black]]).near(pos[f], 1, 0.02)[0][:, 0]) & (light[l] > 0.15)
            go = ~keep[l] & ~black
            if not bool(go.all()):
                print(f"    {int(keep.sum())} parts keep their own colour: the skin under them suits the surroundings less ({int((~go).sum())} texels)", flush=True)
            f, buv, bid = f[go], buv[go], bid[go]
        uv[f], ids[f], on[f] = buv, bid, True
    return uv, ids, on


HD_CAP = 0.1


def dump_hdist_cloud(dump, cell=0.015, coarse=0.03, min_area=0.15, k=64):
    """Surface samples of a DCS dump with each one's distance to the surface of another DCS object (only
    objects of >= `min_area` m2 count, both ways: a 0.055 m2 access panel inside a Royal Navy roundel must
    not make a hinge band). Cached next to the dump. Per texel, `texel_hdist` takes the nearest sample's
    value. It is computed here and not per triangle corner in the bake: interpolated across the F/A-18's
    1 m2 wing triangles, a corner on the aileron seal spread a band over the middle of the roundel. The
    other-object search runs on a coarser cloud (`coarse`), so `k` neighbours reach ~13 cm even where a
    thin strip's two faces crowd the fine cloud (k=48 on the fine one missed the aileron seal's neighbours).
    """
    side = dump[:-4] + ".hdist_cloud.npz"
    if os.path.exists(side) and os.path.getmtime(side) > os.path.getmtime(dump):
        c = np.load(side)
        return c["S"], c["hd"]
    from .knn import Tree as cKDTree
    d = np.load(dump, allow_pickle=True)
    T, O = d["p"], d["obj"]
    if "hid" in d.files and not d["hid"].all():
        T, O, ctl_ = T[~d["hid"]], O[~d["hid"]], d["ctl"][~d["hid"]] if "ctl" in d.files else None
    else:
        ctl_ = d["ctl"] if "ctl" in d.files else None
    ctl = np.bincount(O, weights=ctl_, minlength=O.max() + 1) > 0 if ctl_ is not None else np.ones(O.max() + 1, bool)
    a = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2
    big = np.bincount(O, weights=a, minlength=O.max() + 1) >= min_area
    rng = np.random.default_rng(0)

    def cloud(c, cap):
        i = np.repeat(np.arange(len(T)), np.minimum(np.ceil(a / c ** 2).astype(int), cap) + 1)
        w = rng.random((len(i), 2))
        w[w.sum(1) > 1] = 1 - w[w.sum(1) > 1]
        return (T[i, 0] + w[:, :1] * (T[i, 1] - T[i, 0]) + w[:, 1:] * (T[i, 2] - T[i, 0])).astype(np.float32), O[i]

    S, L = cloud(cell, 4000)
    C, LC = cloud(coarse, 1000)
    keep = big[LC]
    C, LC = C[keep], LC[keep]
    tree = cKDTree(C)
    hd = np.full(len(S), HD_CAP, np.float32)
    for s0 in range(0, len(S), 200_000):
        sl = slice(s0, s0 + 200_000)
        dist, j = tree.query(S[sl], k=k, distance_upper_bound=HD_CAP, workers=THREADS)
        jj = np.minimum(j, len(C) - 1)
        other = np.isfinite(dist) & (LC[jj] != L[sl, None]) & (ctl[LC[jj]] | ctl[L[sl]][:, None])
        hd[sl] = np.where(other, dist, HD_CAP).min(1)
    hd[~big[L]] = HD_CAP
    np.savez(side, S=S, hd=hd.astype(np.float16))
    return S, hd.astype(np.float16)


_CLOUD = {}


def hdist_tree(dump):
    """Search over dump_hdist_cloud, built once per dump."""
    if dump not in _CLOUD:
        from .knn import Tree
        S, hd = dump_hdist_cloud(dump)
        _CLOUD[dump] = (Tree(gp.up(S)), gp.up(hd, torch.float32))
    return _CLOUD[dump]


def texel_hdist(m, dump):
    """Per row the distance to another (large) DCS object, from the dump's sample cloud, looked up once per 4 x 4 texels."""
    tree, hd = hdist_tree(dump)
    H, W = m["row"].shape
    n = len(m["px"])
    y, x = m["px"] // W, m["px"] % W
    cell = (y // 4) * (W // 4 + 1) + x // 4
    u, inv = torch.unique(cell, return_inverse=True)
    first = torch.full((len(u),), n, device=u.device).scatter_reduce_(0, inv, torch.arange(n, device=u.device), "amin")
    v = torch.full((len(u),), HD_CAP, device=u.device)
    p = m["pos"][first]
    todo = torch.arange(len(u), device=u.device)
    for bound in (0.1, 3.0):
        d, j = tree.near(p[todo], 1, bound)
        f = torch.isfinite(d[:, 0])
        v[todo[f]] = hd[j[f, 0].long()]
        todo = todo[~f]
        if not len(todo):
            break
    return torch.cat([v[inv], v.new_full((1,), HD_CAP)])


def hinge_lines(m, col, ok, band=0.08, reach=0.18, k=96, cap=1_500_000, hd=None):
    """Remove the WT gap lines at DCS hinges. WT paints a dark line where its flap/aileron gap is; DCS closes
    the gap with a seal strip, a separate object a few cm wide, and the line sampled onto it read as a black
    seam (F/A-18, user report). Within `band` of another DCS object's surface (`hd`, texel_hdist),
    a texel much darker than the accepted texels around it in 3D outside the band (< 0.5x
    their median luminance, 0.2 below it) is a gap line, unless the darkness continues outside the band
    (>= 2 % of those neighbours about as dark): then it is art crossing the boundary. Both the median and
    the 10th-percentile versions bit notches out of the Royal Navy roundels at the wing-fold line.
    The replacement is the nearest outside-band texel's colour. Per row; returns `col` itself if nothing changed."""
    from .knn import Tree
    inb = ok & (hd < band)
    src, tg = torch.nonzero(ok & ~inb).ravel(), torch.nonzero(inb).ravel()
    if not len(tg) or not len(src):
        return col
    lum, pos = gp.grey(col), m["pos"]
    if len(src) > cap:
        src = src[:: len(src) // cap + 1]
    top = highest_near(pos[tg], pos[src], lum[src], reach)
    tg = tg[(lum[tg] < 0.5 * top) & (top - lum[tg] > 0.2)]  # the median around a texel cannot exceed the highest value there
    if not len(tg):
        return col
    line, first = torch.zeros(len(tg), dtype=torch.bool, device=tg.device), torch.zeros_like(tg)
    src = src[close_to(pos[src], pos[tg], reach)]
    if not len(src):
        return col
    tree = Tree(pos[src])
    for s in strips(len(tg), 60_000):
        d, j = tree.near(pos[tg[s]], k, reach)
        have, j = torch.isfinite(d), src[j.clamp(max=len(src) - 1)]
        nl, l0 = lum[j], lum[tg[s]]
        ref = gp.nanmed(nl, have)
        alike = (have & (nl < l0[:, None] + 0.15)).sum(1) / have.sum(1).clamp(min=1)
        line[s] = torch.isfinite(ref) & (l0 < 0.5 * ref) & (ref - l0 > 0.2) & (alike < 0.02) & have[:, 0]
        first[s] = j[:, 0]
    if not line.any():
        return col
    img = torch.zeros(len(col), dtype=torch.uint8, device=tg.device)
    img[tg[line]] = 1
    img = gp.host(img[m["row"]] * m["cover"])
    keep = np.zeros_like(img)
    for q in cv2.findContours(cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        a, b = cv2.minAreaRect(q)[1]
        if max(a, b) >= 5 * max(min(a, b), 1):  # a gap line is a long thin streak; a digit or a stencil is not
            cv2.drawContours(keep, [q], -1, 1, -1)
    line &= gp.up(keep).ravel()[_px(m, tg)] > 0
    c = col.clone()
    c[tg[line]] = c[first[line]]
    return c


def finish_fill(m, col, known, own, band, hd, grow=3, keep=None):
    """Texels without their own accepted WT hit (`own` False: bridge_uv copied a neighbour's) and the gap lines
    hinge_lines finds are recoloured by bridge_fill. The hidden-nose band (`band`, an image: strip_hits) and those
    lines grow by `grow` texels first, so anti-aliased remnants at their edge are refilled, not smeared in."""
    row, cover = m["row"], m["cover"]
    c2 = hinge_lines(m, col, known, hd=hd)
    if keep is not None:  # dark openings painted whole
        c2 = torch.where(keep[:, None], col, c2)
        own = own | keep
    edge = (((c2 != col).any(-1) & known)[row] & cover) | band
    region = (~own | gp.dil(edge, 2 * grow + 1).ravel()[_pad(m)]) & known
    if keep is not None:
        region &= ~keep
    # a few accepted texels inside a gap are strays (slivers of WT with the colour of a stencil: red smudges at the F-14's wing pivot)
    n, lab, st = gp.cc((known & ~region)[row] & cover)
    few = st[:, 4] < 40
    few[0] = False
    if few.any():
        l = lab.ravel()
        by = torch.zeros(n, dtype=torch.bool, device=l.device)
        by[torch.unique(l[(gp.dil(region[row] & cover, 3)).ravel()])] = True
        region |= (gp.up(few) & by)[l[_pad(m)]] & (known & ~region)
    return bridge_fill(m, c2, known, region, hd=hd)


def hinge_prep(map_path, m, tex, grow=3):
    """WT UVs for one group map with the hinge treatment. The hidden-nose band (strip_hits) and a `grow`-texel
    ring around it (anti-aliased remnants) lose their own hits; they and every rejected texel get a UV from
    bridge_uv; texels on DCS's own small parts and on bare DCS skin under a WT part take their UV from
    attached_parts. Returns, per row, uv/ids/ok for sampling, `own` (texels with a good UV: accepted or
    bridged), `band` (an image: nose texels that could not be bridged: finish_fill repaints their colour) and `fp` (bridged band texels:
    their UVs are the WT texture pixels clean_wt_textures repaints, `ends` their bridge end UVs), `hole` (the
    other bridged texels: clean_wt_textures repaints their UVs only off every island).
    `tex`: {WT material id: array of bytes or "stock"}."""
    st = strip_hits(map_path, m, tex)
    auv, aids, on = attached_parts(map_path, m, tex)
    at, cov = _pad(m), torch.ones_like(m["hit"])
    cov[-1] = False
    ref, st_ = refined_mask(m).ravel()[at] & cov, st.ravel()[at] & cov
    # Control-surface texels whose ray met WT obliquely (|dot| < 0.8) and was rejected take the nearest WT point
    # facing the same way (skin_below, dot > 0.9, 5 cm). At the F/A-18 slat nose, rays ran ~2 cm into WT's
    # slat at dot ~0.6 and brought the skin's black underside onto the top of the leading edge
    # (user: "机翼前缘也很脏"): dark nose texels 75 % -> 6 %.
    obl = torch.nonzero(m["hit"] & ~ref & ~st_ & ~on & (m["dot"].abs() < 0.8) & texel_dcs_surface(m)).ravel()
    if len(obl):
        ok_ids = [mi for mi, t in tex.items() if not isinstance(t, str)]
        nuv, nid, f = skin_below(map_path, m, obl, wt_attached_islands(map_path), ok_ids, reach=0.05, mindot=0.9, signed=True)
        obl = obl[f]
        auv[obl], aids[obl], on[obl] = nuv[f], nid[f].to(aids.dtype), True
    ring = gp.dil(st, 2 * grow + 1).ravel()[at] & cov
    own = (ref | on) & cov & ~st_
    src = own & ~ring
    m = dict(m, wtuv=auv, wtid=aids)
    covers = {int(k): once(("cover", map_path.rsplit("maps", 1)[0], int(k)), lambda: gp.cc(gp.up(wt_part_cover(map_path, int(k), 2048, 2048) > 0), stats=False)[1]) for k, t in tex.items() if not isinstance(t, str)}

    def island(uv, ids):
        on = torch.ones(len(uv), dtype=torch.int32, device=uv.device)
        for k, c in covers.items():  # a cached cover can be non-square (the WT texture's aspect)
            q = torch.nonzero(ids == k).ravel()
            H, W = c.shape
            on[q] = c[((1 - uv[q, 1] % 1) * H).long().clamp(0, H - 1), ((uv[q, 0] % 1) * W).long().clamp(0, W - 1)]
        return on
    uv, ids, ok, br, (bi, ua, ub) = bridge_uv(m, src, cov & (~own | ring), island=island, free=ring)
    keep = ring[bi]
    return dict(uv=uv, ids=ids, ok=ok, own=src | br, band=st & ~((br[m["row"]]) & m["cover"]), fp=br & ring, hole=br & ~ring, map=map_path, share=float(own.sum() / max(len(own) - 1, 1)),
                ends=(bi[keep], ua[keep], ub[keep]))


from .paths import LAMA
DEV = "cuda"
_LAMA = []
_GPU = __import__("threading").Lock()


def lama():
    """The network, loaded once."""
    with _GPU:
        if not _LAMA:
            torch._C._jit_set_profiling_executor(False), torch._C._jit_set_profiling_mode(False)  # it recompiled the network for the first few sizes: 8 s a run
            _LAMA.append(torch.jit.load(LAMA, map_location=DEV if torch.cuda.is_available() else "cpu").eval())
    return _LAMA[0]


def warm():
    """Load it in the background, with one small picture: three seconds nobody waits for."""
    if os.path.exists(LAMA) and not _LAMA:
        z = np.zeros((128, 128), np.float32)
        __import__("threading").Thread(target=lambda: inpaint(np.dstack([z] * 3), z == np.eye(128)), daemon=True).start()


def inpaint(img, mask, pad=96, tile=1024):
    """Fill `mask` in `img` (float RGB 0-1) with LaMa (big-lama TorchScript, `LAMA`), box by box around the
    masked components; OpenCV Telea if the model is missing. LaMa continues edges and shapes across a 40 px
    gap sharply (the roundel arc under the skin's gap line); Telea and any colour blend blur."""
    if img.dtype == np.uint8:
        out = scratch(img.shape)
        for s in strips(len(img)):
            out[s] = img[s].astype(np.float32) / 255
    else:
        out = img.copy() if img.size < 2e7 else park(img)
    if not mask.any():
        return out
    if not os.path.exists(LAMA):
        u8 = (np.clip(out, 0, 1) * 255 + .5).astype(np.uint8)
        return cv2.inpaint(u8, mask.astype(np.uint8), 5, cv2.INPAINT_TELEA).astype(np.float32) / 255
    net = lama()
    H, W = mask.shape
    n, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    boxes = []
    for x, y, w, h, _ in st[1:]:
        b = [max(x - pad, 0), max(y - pad, 0), min(x + w + pad, W), min(y + h + pad, H)]
        for o in boxes[:]:  # merge overlapping boxes
            if b[0] < o[2] and o[0] < b[2] and b[1] < o[3] and o[1] < b[3]:
                boxes.remove(o)
                b = [min(b[0], o[0]), min(b[1], o[1]), max(b[2], o[2]), max(b[3], o[3])]
        boxes.append(b)
    for x0, y0, x1, y1 in boxes:
        for ty in range(y0, y1, tile - 2 * pad):
            for tx in range(x0, x1, tile - 2 * pad):
                ty, tx = max(min(ty, y1 - 128), 0), max(min(tx, x1 - 128), 0)  # a sliver left over at the end is too small for LaMa
                a, b = min(tx + tile, x1), min(ty + tile, y1)
                mk = mask[ty:b, tx:a]
                if not mk.any():
                    continue
                im = out[ty:b, tx:a]
                h, w = mk.shape
                ph, pw = max(128, h + (8 - h % 8) % 8) - h, max(128, w + (8 - w % 8) % 8) - w  # LaMa cannot take less than about 64
                im8 = np.pad(im, ((0, ph), (0, pw), (0, 0)), mode="reflect")
                mk8 = np.pad(mk, ((0, ph), (0, pw)))
                with _GPU, torch.inference_mode():
                    dv = next(net.parameters()).device
                    r = gp.within(lambda: net(torch.from_numpy(np.ascontiguousarray(im8.transpose(2, 0, 1)))[None].float().to(dv),
                                                   torch.from_numpy(mk8.astype(np.float32))[None, None].to(dv)))
                r = np.clip(r[0].permute(1, 2, 0).cpu().numpy()[:h, :w], 0, 1)
                im[mk] = r[mk]
    return out


def clean_wt_textures(preps, tex, out_base, loaded=None):
    """Repaint WT's gap shading where bridged hinge texels read the WT texture (`fp` of hinge_prep, over every
    group map given), so the bridged band shows the picture, not the line. Repainted: footprint pixels outside
    every UV island (the gap between a wing island and its control surface's island) or on the fixed structure's
    island (the Royal Navy's grey strip on the wing's trailing edge, its thin grey strip island), and, within
    8 px (2048 scale) of an island seam and 4 px of the footprint, near-black pixels much darker than *both* ends
    of the bridges that cross there (the jagged black teeth: on the wing's edge at the skin's
    ailerons, on the flap's edge at its flaps, so no side rule alone finds them; also its thin black edge line)
    or much lighter than both (the Royal Navy's grey strip where it crosses its black triangle on the aileron's
    island), in components long and narrow along the seam (>= 50 px at 2048 scale, 4:1), each followed along the
    seam while its colour holds (LaMa continues whatever part of a band stays in its context).
    Everything else keeps its art, above all the control surface's island: its leading edge hides under the wing
    in WT but carries the picture (the top of the skin's roundel), and DCS shows it. Wrong masks
    tried first: every footprint pixel (wiped that roundel top), the structure side only (missed the flap
    teeth), the structure's whole edge band (5.4 M px of good art), darker than the *lighter* end 16 px around
    the footprint (took the Royal Navy's navy roundel ring, black triangle and photo hair: 15.9 M px, LaMa
    deformed them), thin dark lines by black top-hat (took hair strands and glasses in that photo), and dark
    pixels of any shape (took the navy hair right beside the Royal Navy's hinge strip). The mask
    is closed and grown a little, then filled by `inpaint`. Writes `<out_base>wt_<id>_clean.png` (+ `_mask.png`);
    returns `tex` with those paths, and puts the pictures into `loaded` (path -> bytes). `preps`: compose.Packed."""
    new = dict(tex)
    grey = np.array([0.3, 0.59, 0.11], np.float32)
    for k, path in tex.items():
        if isinstance(path, str) and path == "stock":
            continue
        img = path if isinstance(path, np.ndarray) else load_u8(path)
        f = (lambda a: a.astype(np.float32) / 255) if img.dtype == np.uint8 else (lambda a: a)
        if img.shape[1] < 2048:  # every width below is meant for 2048 pixels or more: on a 512 pixel texture the repair took half a star
            q = -(-2048 // img.shape[1])
            img = np.clip(cv2.resize(f(np.ascontiguousarray(img)), None, fx=q, fy=q, interpolation=cv2.INTER_CUBIC), 0, 1)
            f = lambda a: a
        H, W = img.shape[:2]
        lum = scratch((H, W))
        for s in strips(H):
            lum[s] = f(img[s]) @ grey
        fp = np.zeros((H, W), np.uint8)
        fh = np.zeros((H, W), np.uint8)
        ref = scratch((H, W))  # per footprint pixel: the darker / lighter end of the bridges there
        refx = scratch((H, W))
        part = wt_part_cover(preps[0].map, int(k), H, W)
        isl = cv2.connectedComponents((part > 0).astype(np.uint8), labels=scratch((H, W), np.int32), connectivity=8)[1]
        ends = scratch((2, H, W), np.int32)  # per footprint pixel: the UV islands its bridge ends stand on
        for p in preps:
            hs = p.hole & (p.ids == int(k))
            if hs.any():
                uv = p.uv[hs]
                fh[np.clip(((1 - np.mod(uv[:, 1], 1)) * H).astype(int), 0, H - 1),
                   np.clip((np.mod(uv[:, 0], 1) * W).astype(int), 0, W - 1)] = 1
            bi, ua, ub = p.ends
            sel = p.ids[bi] == int(k)
            if not sel.any():
                continue
            uv = p.uv[bi[sel]]
            x = np.clip((np.mod(uv[:, 0], 1) * W).astype(int), 0, W - 1)
            y = np.clip(((1 - np.mod(uv[:, 1], 1)) * H).astype(int), 0, H - 1)
            fp[y, x] = 1
            at = [(np.clip(((1 - np.mod(e[:, 1], 1)) * H).astype(int), 0, H - 1), np.clip((np.mod(e[:, 0], 1) * W).astype(int), 0, W - 1))
                  for e in (ua[sel], ub[sel])]
            la, lb = lum[at[0]], lum[at[1]]
            ends[0][y, x], ends[1][y, x] = isl[at[0]], isl[at[1]]
            np.maximum.at(ref, (y, x), np.minimum(la, lb))
            np.maximum.at(refx, (y, x), np.maximum(la, lb))
        if not fp.any() and not fh.any():
            continue
        r = max(1, W // 2048)  # pixel scale: 1 at 2048, 2 at 4096, 4 at 8192
        # a hinge gap is long; stray single texels along a panel line are not one (a dotted line of repairs crossed the badge and the
        # number on the F-14's fin)
        nf, lf, sf, _ = cv2.connectedComponentsWithStats(cv2.dilate(fp, np.ones((6 * r + 1,) * 2, np.uint8)), labels=scratch((H, W), np.int32), connectivity=8)
        long_ = np.maximum(sf[:, 2], sf[:, 3]) >= 40 * r
        i = np.flatnonzero(fp.ravel())
        li = lf.ravel()[i]
        long_ &= np.bincount(li, minlength=nf) / np.maximum(sf[:, 4], 1) >= 0.1  # dots chained by the dilation cover little of it
        long_[0] = False
        fp.ravel()[i[~long_[li]]] = 0
        del lf
        fpd = cv2.dilate(cv2.morphologyEx(fp, cv2.MORPH_CLOSE, np.ones((4 * r + 1,) * 2, np.uint8)), np.ones((2 * r + 1,) * 2, np.uint8)) > 0
        k8 = np.ones((8 * r + 1,) * 2, np.uint8)
        refd, refxd = cv2.dilate(ref, k8, dst=scratch((H, W))), cv2.dilate(refx, k8, dst=scratch((H, W)))
        seam = cv2.dilate(cv2.morphologyEx(part, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)), np.ones((16 * r + 1,) * 2, np.uint8)) > 0
        dark = np.zeros((H, W), np.uint8)
        for s in strips(H):
            a, lo, hi = lum[s], refd[s], refxd[s]
            dark[s] = seam[s] & (((a < 0.3) & (a < 0.55 * lo) & (lo - a > 0.15)) | ((hi > 0) & (a > hi + 0.25)))
        del refd, refxd
        # Compare with the ends on the same island only. Across the padding lies another part: the MiG-29S's yellow tailplane edge was
        # "much lighter" than the dark top of the tail beside it in the texture, and LaMa painted it black.
        s0 = ref > 0
        if dark.any() and s0.any():
            _, nl = cv2.distanceTransformWithLabels((~s0).astype(np.uint8), cv2.DIST_L2, 5, dst=scratch((H, W)), labels=scratch((H, W), np.int32), labelType=cv2.DIST_LABEL_PIXEL)
            lut = np.zeros(int(nl.max()) + 1, np.int64)
            lut[nl[s0]] = np.flatnonzero(s0)
            dy, dx = np.nonzero(dark)
            j = lut[nl[dy, dx]]
            i0 = isl[dy, dx]
            off = (i0 > 0) & (i0 != ends[0].ravel()[j]) & (i0 != ends[1].ravel()[j])
            dark[dy[off], dx[off]] = 0
            del nl, lut
        del ref, refx, ends, isl, s0
        # a band of teeth or a strip runs along the seam: long and narrow; dark art beside a hinge (the Royal Navy
        # photo's navy hair) is a blob
        joined = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((4 * r + 1,) * 2, np.uint8))
        keep = np.zeros_like(dark)
        bands = []
        for c in cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            w, h = cv2.minAreaRect(c)[1]
            if max(w, h) >= 50 * r and max(w, h) >= 4 * min(w, h):
                # one colour and well filled: eyes, lashes and glasses in a row across a seam make a long narrow shape too
                x0, y0, bw, bh = cv2.boundingRect(c)
                one = np.zeros((bh, bw), np.uint8)
                cv2.drawContours(one, [c], -1, 1, -1, offset=(-x0, -y0))
                q = np.s_[y0:y0 + bh, x0:x0 + bw]
                e = (one > 0) & (dark[q] > 0)
                px = f(img[q][e])
                if not len(px) or e.sum() < 0.4 * w * h or (np.abs(px - np.median(px, 0)).max(1) < 0.10).mean() < 0.75:
                    continue
                cv2.drawContours(keep, [c], -1, 1, -1)
                bands.append((x0, y0, bw, bh))
        dark = (dark & keep) > 0
        # a band runs on where no bridge reads it, and LaMa carried that part back into the fill (the Royal Navy's
        # grey strip came back over its black triangle): follow each band along the seam while the colour holds
        E = 200 * r
        for x, y, w, h in bands:
            win = (slice(max(y - E, 0), y + h + E), slice(max(x - E, 0), x + w + E))
            seed = dark[win]
            if not seed.any():
                continue
            px = f(img[win])
            ok = seam[win] & (np.abs(px - np.median(px[seed], 0)).max(-1) < 0.08)
            n, lab = cv2.connectedComponents((ok | seed).astype(np.uint8))
            dark[win] |= np.isin(lab, np.unique(lab[seed])) & (lab > 0)
        # elsewhere a bridge between texels on one island can cross a hole in it: WT cuts the F/A-18 fin skin's
        # island where its formation light strip sits, and the Royal Navy fills that hole red (a red slash over
        # the fin portrait's face). Off every island only: on an island the bridge reads art.
        fhd = cv2.dilate(cv2.morphologyEx(fh, cv2.MORPH_CLOSE, np.ones((4 * r + 1,) * 2, np.uint8)), np.ones((2 * r + 1,) * 2, np.uint8)) > 0
        # on the structure's island only where the paint is a plain strip. The Royal Navy girl's glasses and eyes lie across the seam of the
        # flap's shroud; painted over here they were lost whatever the later steps did.
        strip = fpd & (part != 2) & (part != 0)
        b = 64 * r
        for y0 in range(0, H, b):
            for x0 in range(0, W, b):
                q = np.s_[y0:y0 + b, x0:x0 + b]
                e = strip[q]
                if e.any():
                    px = f(img[q][e])
                    if (np.abs(px - np.median(px, 0)).max(1) < 0.08).mean() < 0.7:
                        strip[q] = False
        mask = strip | (fpd & (part == 0)) | dark | (fhd & (part == 0))
        # padding outside the islands next to the mask is context LaMa would continue (the grey beside the Royal
        # Navy's wingtip came back along its strip): repaint it too, nobody sees it
        mask |= (part == 0) & (cv2.dilate(mask.astype(np.uint8), np.ones((48 * r // 2 + 1,) * 2, np.uint8)) > 0)
        mask = cv2.dilate(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((2 * r + 1,) * 2, np.uint8)),
                          np.ones((2 * r + 1,) * 2, np.uint8)) > 0
        dst = f"{out_base}wt_{k}_clean.png"
        raw, done, back = inpaint(img, mask, pad=48 * r), scratch((H, W, 3), np.uint8), 0
        for s in strips(H):
            a = np.clip(raw[s], 0, 1)
            # the repair takes dark lines out; where it darkens paint instead (black padding carried in), the paint stays
            worse = mask[s] & (part[s] > 0) & (a @ grey < lum[s] - 0.12) & ~(dark[s] & (lum[s] > 0.3))  # (a light strip across black art may go dark)
            a[worse] = f(img[s][worse])
            back += int(worse.sum())
            done[s] = (a * 255 + .5).astype(np.uint8)
        del raw, lum
        print(f"  WT texture {k}: repaired {(mask & (part > 0)).mean() * 100:.2f}% on islands, {back / mask.size * 100:.2f}% put back", flush=True)
        Image.fromarray(done).save(dst)
        Image.fromarray(mask.astype(np.uint8) * 255).save(f"{out_base}wt_{k}_clean_mask.png")
        new[k] = dst
        if loaded is not None:
            loaded[dst] = done
    return new


def valid_mask(m, maxdist, mindot=0.35):
    return m["fill"] & (m["hit"] & (m["far"] < maxdist) & (m["dot"].abs() > mindot))[m["row"]]
