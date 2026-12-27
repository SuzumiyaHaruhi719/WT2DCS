"""Compose diffuse + decal textures for a DCS model whose diffuse UVs are shared between surfaces.

Some DCS models (the Su-27 and J-11A) mirror their diffuse UVs: the left and right halves of the fuselage and
wings, and a fin's two faces, read the same texels. There one texel can show only one surface's art. The
decal channel (3) has its own UV set (EDM UV set 1: planar-projection islands) with a *different* sharing
pattern, and it alpha-blends over the diffuse. So a surface that loses its diffuse texel can often still
get its own art through the decal.

Input: per diffuse texture and per decal texture, one bl_wt2dcs map per surface group (wt2dcs_groups:
LU/LL/RU/RL), each baked from that group's triangles only (no sharing inside a group).
Decision: diffuse texels are grouped into components (connected shared regions). Every component ranks
the groups' art for the diffuse. The decal is switched on per 8x8 texel block wherever the diffuse errs:
where a decal texel belongs to one surface it shows exactly that surface's art. The objective
is the colour error summed over area-uniform samples of the DCS surface. Each sample's target is its own
group's WT colour, and its rendered colour is the decal if that is on, else the diffuse. This is solved by
alternating: decal choices given the diffuse, then diffuse choices given the decals.
Samples without a WT target (internals) count their current look as the target, so a decal that would cover
them is charged for it.

CFG: {"dump": DCS dump with uv/uv1, "maps": dir with <name>_<group>_map.npz, "out": dir,
      "tex": {"0": wt_c.npy, "1": pylon.png, "2": "stock"},
      "textures": [{"name": "su27_tex01", "materials": [...], "stock": "Su27_tex01.dds", "baseline": "current.png"}],
      "decal": {"name": "su27_decal", "materials": [...]}, "samples": 3000000}
Writes <out>/<name>.png (diffuse), <out>/<decal>.png (RGBA), <out>/compose_report.json.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image

from . import lattice
from . import mem
from . import patches

from .bake import GROUPS  # noqa: E402
import torch  # noqa: E402

from . import gp  # noqa: E402
from .paint import big_to_files, bridge_fill, clean_wt_textures, drop_cards, island_fill, finish_fill, hinge_prep, island_fallback, load_rgb, load_u8, on_card, pull, push_pull, sample_list, texel_hdist, warm  # noqa: E402
from .fields import park, scratch, strips  # noqa: E402


_TEX = {}
STORES = set()  # ids of WT rack/pod materials the skin does not paint: a hit there says nothing about the DCS skin under the rack. The
# Bf 109 K-4 has no wing skin behind its gun pods, and the panel kept DCS's light blue on a cream wing. Parts that are racks on
# both sides stay stock: island_fallback gives whole islands without paint the stock texture.
SAVED = None  # takes each finished texture: (path of its PNG, bytes); run.py writes and compresses it meanwhile
LOAD = None  # path -> full map arrays (set by run.py: bake.expand on the compact map)
W3 = np.array([0.3, 0.59, 0.11], np.float32)


def wt_texture(path):
    if path not in _TEX:
        _TEX[path] = load_u8(path)
    return _TEX[path]


def grey(img):
    """Brightness of an image, strip by strip."""
    return np.concatenate([img[s] @ np.array([0.3, 0.59, 0.11], np.float32) for s in strips(len(img))])


class Stock:
    """The stock texture on the graphics card: bytes, or floats where it was resized."""

    def __init__(self, path, shape):
        a = load_u8(path)
        if a.shape[:2] == tuple(shape):
            self.t = gp.up(a)
        else:
            self.t = gp.up(load_rgb(path, shape))
        self.scale = 1 / 255 if self.t.dtype == torch.uint8 else 1.0
        self.lum = torch.cat([gp.grey(self.t[s].float() * self.scale) for s in strips(shape[0], 512)])

    def at(self, flat):
        c = self.t.reshape(-1, 3)[flat].float()
        return c / 255 if self.t.dtype == torch.uint8 else c


class Window:
    """A piece of the images for work on the processor: w(table) is the table's values there."""

    def __init__(self, m, x, y, a, b, rim):
        H, W = m["row"].shape
        self.s = np.s_[max(y - rim, 0):min(y + b + rim, H), max(x - rim, 0):min(x + a + rim, W)]
        self.row = m["row"][self.s]
        self.cover = gp.host(m["cover"][self.s])
        self.rows = gp.host(self.row)

    def __call__(self, t):
        return gp.host(t[self.row])


def raw_paint(m, tex, sel):
    """The plain projection at rows `sel`: colours, and where the skin has any."""
    rgb, got = torch.zeros((len(sel), 3), device=sel.device), torch.zeros_like(sel)
    for k, path in tex.items():
        if path != "stock" and int(k) not in STORES:
            e = torch.nonzero(sel & (m["wtid"] == int(k))).ravel()
            if len(e):
                rgb[e] = gp.look(on_card(wt_texture(path)), m["wtuv"][e])
                got[e] = True
    return rgb, got


def save(pic, path):
    if SAVED:
        SAVED(path, pic)
    else:
        Image.fromarray(pic).save(path, compress_level=1)


def slots(sel, paint, empty, deep, stock, width=31):
    """The part of a stock-coloured hit mask that is a thin line with paint on both sides: WT's unpainted inside seen through a slot (a
    flap gap), a light blue line across the Bf 109's wing. The wall of a wheel well is as thin but has paint on one side at most. `empty` (no paint found, filled later) counts for neither.
    The same goes for a wider opening whose inside lies more than 2 cm (`deep`) behind the DCS surface: DCS is closed there (the F-4E's
    spoiler, which WT has open: stock camouflage on a blue wing). Where DCS has the recess too, the surfaces meet and stock stays.
    It also stays where the stock texture shows a vent of its own there (much darker than around it): the F-15's louvres came out as rags."""
    thin = sel & (~gp.dil(gp.open_(sel, width), 9) | deep)
    if not thin.any():
        return thin
    n, lab, _ = gp.cc(thin, stats=False)
    ring = gp.wide(lab, 7).int()
    ring[thin | empty] = 0
    a, b = torch.nonzero(lab.ravel()).ravel(), torch.nonzero(ring.ravel()).ravel()
    la, lb, lum = lab.ravel()[a], ring.ravel()[b], stock.lum.ravel()
    yes = gp.count(lb, n, paint.ravel()[b]) >= 0.7 * gp.count(lb, n).clamp(min=1)
    mean = lambda l, i: gp.count(l, n, lum[i]) / gp.count(l, n).clamp(min=1)
    yes &= mean(la, a) > 0.65 * mean(lb, b)
    yes[0] = False
    return yes[lab]


def dark_holes(m, tex, col, known, own, band, size=0.6, dark=0.2):
    """Small dark openings of WT where DCS is closed (chaff dispensers, scoops, gun ports): the depth rules took some of their texels and
    dropped others, and the F-14's dispenser came out half black, half white. They are painted whole, as WT shows them. Not long narrow
    ones: those are the gaps along hinges. Changes col and known; returns the texels painted (per row) or None."""
    ok = m["hit"] & ~own & (m["lift"] < -0.004)  # not bridged ones (they have paint already, from beside the hole); WT's surface lies behind DCS's: a hole, not a rail in front of the skin
    if not ok.any():
        return None
    row, cover = m["row"], m["cover"]
    rgb, got = raw_paint(m, tex, ok)
    # dark by itself, or clearly darker than the paint within half a metre: between the grey slats of the F-15's louvres half the texels were dropped
    a = ((known & own)[row] & cover).float()
    near = gp.box((gp.grey(col))[row] * a, 257)
    near /= gp.box(a, 257).clamp_(min=1)
    hole = got[row] & cover & ((gp.grey(rgb))[row] < (near - 0.22).clamp_(min=dark))
    del a, near
    if not hole.any():
        return None
    n, lab, st = gp.cc(gp.close(hole, 5))
    kept, done = torch.zeros_like(ok), 0
    for i in np.flatnonzero(st[:, 4] >= 60):
        if i == 0:
            continue
        w = Window(m, *st[i, :4], 9)
        me = gp.host(lab[w.s] == int(i))
        e = me & gp.host(hole[w.s])
        q = w(m["pos"])[e]
        if len(q) < 40 or np.linalg.norm(np.ptp(q, axis=0)) > size or gp.host(band[w.s])[me].mean() > 0.3:
            continue
        sd = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov((q - q.mean(0)).T)), 0))
        ring = (cv2.dilate(me.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & ~me & w.cover & w(own & known)
        if sd[1] < 0.22 * sd[2] or ring.sum() < 30 or np.median(w(col)[ring] @ W3) < np.median(w(rgb)[e] @ W3) + 0.15:
            continue
        t = gp.up(w.rows[me & w.cover & w(got)]).long()
        col[t], known[t], kept[t] = rgb[t], True, True
        done += len(t)
    if done:
        print(f"    {done} texels of small dark openings", flush=True)
    return kept if done else None


def grilles(m, tex, col, known, own, band):
    """Louvres and grilles War Thunder builds of slats: rays meet slats and gaps in turn, every other one failed a depth or openness test, and the
    fill made rags of the F-15's louvres while the plain projection shows them perfectly. Where taken and dropped texels alternate closely in a
    compact place that is darker than the paint around it, the projection counts as it is. Returns the texels painted (per row)."""
    row, cover = m["row"], m["cover"]
    kept = torch.zeros_like(own)
    rej = m["hit"] & ~own
    if rej.sum() < 800:
        return kept
    rej = rej[row] & cover
    c = gp.box(cover, 41, True).clamp_(min=1e-3)
    q = (gp.box(gp.dil(rej, 3) & ~rej & cover, 41, True) / c > 0.10) & (gp.box(rej, 41, True) / c > 0.2) & cover
    del c, rej
    n, lab, st = gp.cc(gp.open_(gp.close(q, 21), 21))
    done = 0
    for i in range(1, n):
        if st[i, 4] < 2000:
            continue
        w = Window(m, *st[i, :4], 20)
        me = gp.host(lab[w.s] == int(i))
        p = w(m["pos"])[me & w.cover]
        sd = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov((p - p.mean(0)).T)), 0)) * 3.46
        if not (0.06 < sd[1] and sd[2] < 0.8) or gp.host(band[w.s])[me].mean() > 0.1:
            continue
        ring = (cv2.dilate(me.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0) & ~(cv2.dilate(me.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & w.cover & w(own & known)
        t = torch.zeros_like(own)
        t[gp.up(w.rows[me & w.cover]).long()] = True
        t &= m["hit"]
        raw, got = raw_paint(m, tex, t)
        if ring.sum() < 100 or got.sum() < 0.6 * t.sum() or np.median(gp.host(gp.grey(raw[got]))) > np.median(w(col)[ring] @ W3) - 0.1:
            continue
        col[got] = raw[got]
        known |= got
        kept |= got
        done += 1
    if done:
        print(f"    {done} grilles as projected, {kept.sum()} texels", flush=True)
    return kept


def vents(m, tex, col, known, stock, least=0.04, most=0.7):
    """Grilles and louvres both games have in the same place: DCS's own picture of them, which fits its slats. WT's, laid over bars that
    stand elsewhere and at another depth, came out in rags (the F-15's louvres, one corner white). Only where WT shows a dark opening on
    lighter paint too: on a black skin the vents stay as WT has them. Changes col and known."""
    cover = m["cover"]
    n, lab, st = gp.cc(gp.close((stock.lum < 0.2) & cover, 15))
    done, keep, big = 0, 0, len(known) - 1
    x, y, a, b, area = st.T.astype(np.int64)
    for i in np.flatnonzero((area >= 400) & (area <= 0.1 * big) & (area >= 0.35 * a * b)):  # not: specks, dark camouflage, lines
        if i == 0:
            continue
        w = Window(m, *st[i, :4], 12)
        me = gp.host(lab[w.s] == int(i))
        q = w(m["pos"])[me & w.cover]
        if len(q) < 200:
            continue
        sd = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov((q - q.mean(0)).T)), 0)) * 3.46  # sides of an even patch
        if not (least < sd[1] and sd[2] < most):
            continue
        lum = gp.host(stock.lum[w.s])
        ring = (cv2.dilate(me.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0) & ~(cv2.dilate(me.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & w.cover
        if ring.sum() < 100 or np.median(lum[ring]) < np.median(lum[me & w.cover]) + 0.12:
            continue
        hue = lambda c: c.amax(1) - c.amin(1)
        if (hue(stock.at(m["px"][gp.up(w.rows[me & w.cover]).long()])) > 0.15).float().mean() > 0.2:
            continue  # a badge: the F-16's came out on the fin, between the white letters of a navy blue skin
        e = me & w.cover & w(m["hit"])
        t = torch.zeros_like(known)
        t[gp.up(w.rows[e]).long()] = True
        raw, got = raw_paint(m, tex, t)
        none = [int(k) for k, path in tex.items() if path == "stock" or int(k) in STORES]
        dark = (got & (gp.grey(raw) < 0.25) & (hue(raw) < 0.15)) | (t & torch.isin(m["wtid"], torch.tensor(none, device=t.device)))
        kn = ring & w(known)
        if dark.sum() < 0.3 * max(e.sum(), 1) or np.median(w(col)[kn] @ W3 if kn.any() else [0]) < 0.35:
            continue
        t = gp.up(w.rows[(cv2.dilate(me.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & w.cover]).long()
        col[t], known[t] = stock.at(m["px"][t]), True
        keep += len(t)
        done += 1
    if done:
        print(f"    {done} vents as DCS paints them, {keep} texels", flush=True)
    return col, known


def group_colour(m, tex, stock, hd, prep):
    """WT colour (bytes) a group map gives each texel, and where it is valid, per row. `prep`: hinge_prep's result."""
    uv, ids, ok, row, cover = prep["uv"], prep["ids"], prep["ok"], m["row"], m["cover"]
    col, known = torch.zeros((len(ok), 3), device=ok.device), torch.zeros_like(ok)
    for k, path in sorted(tex.items(), key=lambda q: q[1] == "stock"):  # paint first: slots() looks at what lies around
        sel = ok & (ids == int(k))
        if not sel.any():
            continue
        if path == "stock":
            if stock is None or int(k) in STORES:
                continue
            store = torch.isin(ids, torch.tensor(sorted(STORES), device=ids.device, dtype=ids.dtype))
            out = slots(sel[row] & cover, known[row] & cover, (~ok | store)[row] & cover, (m["far"] > 0.02)[row], stock)
            sel &= ~out.ravel()[m["at"]]
            e = torch.nonzero(sel).ravel()
            col[e] = stock.at(m["px"][e])
        else:
            e = torch.nonzero(sel).ravel()
            col[e] = gp.look(on_card(wt_texture(path)), uv[e])
        known |= sel
    if m["inside"] is not None:  # (cfg "inside") dark paint on War Thunder parts that slide under each other: their covered side
        dark = known & (gp.grey(col) < 0.2)
        dim = (dark & m["inside"])[row] & cover
        dim |= (dark & prep["hole"])[row] & cover & gp.dil(dim, 51)  # copies of it
        dim = gp.dil(dim, 7).ravel()[m["at"]] & known
        prep["own"] = prep["own"] & ~dim
        m = dict(m, hit=m["hit"] & ~dim)
    del uv, ids, ok, prep["uv"], prep["ids"], prep["ok"]
    own = prep["own"] & ~prep["fp"] & ~prep["hole"]
    keep = dark_holes(m, tex, col, known, own, prep["band"])
    slats = grilles(m, tex, col, known, prep["own"] & ~prep["fp"] & ~prep["hole"], prep["band"])
    if slats.any():
        keep = slats if keep is None else keep | slats
    col = finish_fill(m, col, known, prep["own"], prep["band"], hd, keep=keep)
    if prep["fp"].sum() > 500:  # wide gaps along hinges: drawn on the DCS surface instead of in WT's texture, where wing and flap lie apart
        gap = gp.dil((prep["fp"][row] & cover) | prep["band"], 3).ravel()[m["at"]] & known
        col = bridge_fill(m, col, known, gap if keep is None else gap & ~keep, flat_only=True)
    if stock is not None:
        col, known = vents(m, tex, col.clone(), known.clone(), stock)
    return (col.clamp(0, 1) * 255 + .5).to(torch.uint8), known


_OBJ = {}
EDGE_LINES = False  # cfg "edge_lines": this skin's parts end in thin painted lines and DCS's are larger (the F-16's ventral fins)


def next_door(m, col, known, reach=0.10, thr=0.35, share=0.6):
    """Paint for the rims of DCS parts that are larger than WT's, from the nearest paint in space: on the same DCS object, facing the same
    way, within `reach`. The F-14's fin cap is 5 cm higher than WT's, and its top strip is a UV island by itself whose only paint was the
    light grey of the very edge: filled from its own island it stood grey on a black cap. Islands the projection missed altogether are
    treated only if most of their texels have such a neighbour (`share`); the others are parts of their own and stay stock. Another
    object counts too if the surfaces run on flush (within 1.5 cm of one plane): the A-10's aileron tabs stayed stock white.
    `col` (bytes) and `known` per row."""
    from .knn import Tree
    cover, row, at_, dv = m["cover"], m["row"], m["at"], known.device
    miss = ~known
    miss[-1] = False
    if miss.sum() < 50:
        return col, known
    n, lab, _ = gp.cc(cover, stats=False)
    lr = lab.ravel()[at_]
    lr[-1] = 0
    bad = gp.count(lr, n, known) < thr * gp.count(lr, n)
    bad[0] = False
    k, ml, st = gp.cc(miss[row] & cover)
    mr = ml.ravel()[at_]
    rim = torch.zeros(k, dtype=torch.bool, device=dv)
    rim[torch.unique(mr[miss & gp.dil(~cover, 3).ravel()[at_]])] = True
    rim &= gp.up(st[:, 4] >= 40)
    rim[0] = False
    todo = torch.nonzero(miss & (bad[lr] | rim[mr])).ravel()
    if len(todo) < 50:
        return col, known
    if DUMP not in _OBJ:
        _OBJ[DUMP] = gp.up(np.append(np.load(DUMP)["obj"], -1))
    obj, pos, nrm = _OBJ[DUMP][m["tri"]], m["pos"], m["nrm"]
    far = 1.8 * reach  # DCS's F-16 ventral fin is 12 cm longer in front: from the outer half only WT's white edge line was near enough
    lo, hi = pos[todo].amin(0) - far, pos[todo].amax(0) + far
    new = lambda: (torch.zeros(len(todo), dtype=torch.bool, device=dv), torch.zeros_like(todo))
    has, at = new()
    # paint 10 texels (about 15 mm) inside its own edge first: many skins trace the edges with a thin line, and the F-16's ventral fin
    # got a hand's breadth of white streaks from one. Thin parts have nothing that far in: then the outermost paint.
    deep, dat = new()  # the same from 45 mm in, past a 27 mm edge line
    good = known[row] & cover
    for inset, rch in ((61, far), (21, reach), (5, reach))[0 if EDGE_LINES is True else 1:]:
        q = torch.arange(len(todo), device=dv) if inset == 61 else torch.nonzero(~has).ravel()
        src = gp.ero(good, inset).ravel()[at_]
        src[-1] = False
        src = torch.nonzero(src).ravel()
        src = src[((pos[src] >= lo) & (pos[src] <= hi)).all(1)]
        if len(src) < 50 or not len(q):
            continue
        if len(src) > 1_500_000:
            src = src[:: len(src) // 1_500_000 + 1]
        t = todo[q]
        d, j = Tree(pos[src]).near(pos[t], 6, rch)
        jj = src[j.clamp(max=len(src) - 1)]
        dot = (nrm[jj] * nrm[t][:, None]).sum(-1)
        off = ((pos[jj] - pos[t][:, None]) * nrm[t][:, None]).sum(-1).abs()
        fit = torch.isfinite(d) & ((obj[jj] == obj[t][:, None]) & (dot > 0.7) | (dot > 0.95) & (off < 0.015))
        f = fit.any(1)
        h_, a_ = (deep, dat) if inset == 61 else (has, at)
        h_[q[f]] = True
        a_[q[f]] = jj.gather(1, fit.to(torch.uint8).argmax(1, keepdim=True))[f, 0]
    w = good.float()  # small mean of the paint: single dark texels would draw streaks
    wide = gp.box(w, 5, True).clamp_(min=1e-6)

    def soft(at):  # at a list of texels
        return torch.stack([(gp.box(col[:, x].float()[row] * w, 5, True) / wide).ravel()[at] for x in range(3)], -1)
    # (cfg "edge_lines") Deep paint only for a rim whose deep paint is one colour while its edge paint is not (red fin, white edge line). On the Mirage F1's
    # fin it put pieces of the lion outside the yellow stripe that runs along the edge.
    if deep.any():
        ri = mr[todo]

        def spread_of(h, a):
            c, i = soft(m["px"][a[h]]), ri[h]
            nr = gp.count(i, k)
            cnt = nr.clamp(min=1)
            return torch.stack([(gp.count(i, k, c[:, x] ** 2) / cnt - (gp.count(i, k, c[:, x]) / cnt) ** 2).clamp(min=0).sqrt() for x in range(3)], 1).amax(1), nr
        (sd, nd), (se, ne) = spread_of(deep, dat), spread_of(has, at)
        use = (sd < 18) & (se > (1.3 * sd).clamp(min=14)) & (nd >= 0.8 * ne) & (ne > 0)
        for i in torch.argsort(-ne)[:4].tolist():
            if ne[i] > 1500:
                print(f"    rim of {ne[i]} texels: colour spread at the edge {se[i]:.0f}, deeper {sd[i]:.0f} ({nd[i]} texels) -> {'deep' if use[i] else 'edge'}")
        t = deep & use[ri]
        has |= t
        at[t] = dat[t]
        if use.any():
            print(f"  {int(use.sum())} rims painted from behind their edge line", flush=True)
    paint = soft(m["px"][at])
    if EDGE_LINES == "main" and has.any():
        # The main colour around the source instead of the source: 15 mm inside the edge of WT's F-14 fin cap runs the white frame of its
        # formation light, and the 5 cm that DCS's cap is higher became a grey bar as long as the frame. A thin line is never the median.
        u, inv = torch.unique(at[has], return_inverse=True)
        (H, wd), o = cover.shape, torch.arange(-42, 43, 6, device=dv)
        oy, ox = o.repeat_interleave(len(o)), o.repeat(len(o))
        main_, all3 = torch.zeros((len(u), 3), device=dv), torch.stack([(gp.box(col[:, x].float()[row] * w, 5, True) / wide).ravel() for x in range(3)], -1)
        for s in strips(len(u), 40_000):
            f = m["px"][u[s]]
            yy, xx = (f[:, None] // wd + oy).clamp(0, H - 1), (f[:, None] % wd + ox).clamp(0, wd - 1)
            i = yy * wd + xx
            g = good.ravel()[i] & (lab.ravel()[i] == lab.ravel()[f][:, None])
            c = all3[i]
            order = torch.argsort(torch.where(g, c.sum(-1), torch.inf), 1)
            pick_ = order.gather(1, ((g.sum(1) - 1).clamp(min=0) // 2)[:, None])
            main_[s] = c.gather(1, pick_[..., None].expand(-1, -1, 3))[:, 0]
        paint[has] = main_[inv]
    li = lr[todo]
    yes = gp.count(li, n, has) >= share * gp.count(li, n).clamp(min=1)
    has &= yes[li] | ~bad[li]
    if not has.any():
        return col, known
    col, known = col.clone(), known.clone()
    col[todo[has]] = (paint[has] + .5).clamp(0, 255).to(torch.uint8)
    known[todo[has]] = True
    print(f"  {has.sum()} rim texels in {len(torch.unique(li[has]))} islands painted like the same part next to them", flush=True)
    return col, known




class Packed:
    """hinge_prep's result for one map, in files. Everything per row, `band` as texel numbers. `p(m)` gives it back on the graphics card."""

    def __init__(self, r):
        self.map, self.shape = r["map"], tuple(r["band"].shape)
        self.uv, self.ids = park(gp.host(r["uv"])), park(gp.host(r["ids"]))
        self.flags = {k: park(np.packbits(gp.host(r[k]))) for k in ("ok", "own", "fp", "hole")}
        self.band = park(gp.host(torch.nonzero(r["band"].ravel()).ravel().int()))
        self.ends = tuple(park(gp.host(e)) for e in r["ends"])

    def flag(self, k):
        return np.unpackbits(self.flags[k], count=len(self.ids)).astype(bool)

    hole = property(lambda self: self.flag("hole"))

    def p(self, m):
        band = torch.zeros(m["row"].numel(), dtype=torch.bool, device=gp.DV)
        band[gp.up(self.band).long()] = True
        return dict({k: gp.up(self.flag(k)) for k in self.flags}, uv=gp.up(self.uv), ids=gp.up(self.ids), band=band.view(m["row"].shape))


PREP = {}  # map path -> hinge_prep result (main's first pass)


def prepare(paths, tex, out_dir):
    """First pass: hinge_prep for every group map (strip_hits judges plainness on the original textures),
    then one clean_wt_textures over all of them, so every map samples the same repainted WT textures."""
    import time
    wt = {int(k): (wt_texture(v) if v != "stock" else v) for k, v in tex.items()}
    warm()
    for path in paths:
        t0 = time.time()
        r = gp.within(lambda: hinge_prep(path, LOAD(path), wt))
        PREP[path] = Packed(r)
        print(f"  hinge {os.path.basename(path)} {r['share'] * 100:.0f}% own, {time.time() - t0:.2f}s, card {mem.card():.2f} GB", flush=True)
        del r
    drop_cards()
    gp.trim()
    clean = clean_wt_textures([PREP[p] for p in paths], wt, os.path.join(out_dir, ""), _TEX)
    gp.trim()
    return {str(k): (v if isinstance(v, str) else tex[str(k)]) for k, v in clean.items()}


_BITS = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def popcount(mask):
    return _BITS[mask]


def components(mask, min_groups):
    """Decision regions: connected regions of texels with >= min_groups candidate groups (-1 elsewhere),
    and the OR of the candidate bits in each. Deciding per whole region keeps the art coherent: a mirrored
    but whole picture reads as intended, a patchwork of per-texel winners reads as broken."""
    M = gp.up(mask)
    n, lab, _ = gp.cc(sum((M >> g) & 1 for g in range(len(GROUPS))) >= min_groups, stats=False)
    l, bits = lab.ravel(), np.zeros(n, np.uint8)
    for g in range(len(GROUPS)):
        bits |= gp.host(gp.count(l, n, (M.ravel() >> g) & 1) > 0).astype(np.uint8) << g
    return gp.host(lab - 1), n - 1, bits[1:]


def sample_surface(p, n, rng, w=None):
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    area = np.linalg.norm(np.cross(e1, e2), axis=1) * (1 if w is None else w)
    k = rng.choice(len(p), n, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    return k, np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)


def texel(uv, shape):
    H, W = shape
    return (np.clip((1 - uv[:, 1]) * H, 0, H - 1).astype(np.int64), np.clip(uv[:, 0] * W, 0, W - 1).astype(np.int64))


class Layer:
    """One texture (diffuse or decal): per-group colours at the samples, candidate mask, components."""

    def __init__(self, name, maps_dir, tex, stock_path, min_groups=2):
        self.name, self.cols, self.oks = name, [], []
        first = next(g for g in GROUPS if os.path.exists(os.path.join(maps_dir, f"{name}_{g}_map.npz")))  # a one-sided
        self.shape = tuple(int(x) for x in np.load(os.path.join(maps_dir, f"{name}_{first}_map.npz"))["shape"])  # texture lacks groups
        stock = Stock(stock_path, self.shape) if stock_path else None
        self.mask, covers = scratch(self.shape, np.uint8), []
        for gi, g in enumerate(GROUPS):
            path = os.path.join(maps_dir, f"{name}_{g}_map.npz")
            if not os.path.exists(path):
                self.cols.append(None), self.oks.append(None), covers.append(None)
                continue

            def paint():
                m = LOAD(path, hits=False)
                if stock is not None:
                    SAME_PART[path] = same_part(m, [int(k) for k, q in tex.items() if q != "stock"])
                col, ok = group_colour(m, tex, stock, texel_hdist(m, DUMP), PREP[path].p(m))
                return (m["row"], m["cover"]) + (next_door(m, col, ok) if min_groups > 1 else (col, ok))
            row, cov, col, ok = gp.within(paint)
            del PREP[path]
            img, good, cover = scratch(self.shape + (3,), np.uint8), scratch(self.shape, bool), scratch(self.shape, bool)
            for s in strips(self.shape[0], 512):
                r, c = row[s], cov[s]
                img[s], good[s], cover[s] = gp.host(col[r] * c[..., None]), gp.host(ok[r] & c), gp.host(c)
                self.mask[s] |= good[s].astype(np.uint8) << gi
            self.cols.append(img), self.oks.append(good), covers.append(cover)
            print(f"  {name}_{g}: card {mem.card():.2f} GB, committed {mem.now():.1f} GB", flush=True)
            del row, cov, col, ok
        del stock
        if min_groups > 1:
            self.own_fill(covers)
        comp, self.ncomp, self.bits = components(self.mask, min_groups)
        self.comp = park(comp)

    def own_fill(self, covers, most=0.6):
        """Texels a surface shares with others but has no paint for would show the other surface's art: grey glyphs of the left wing's
        camouflage on the Su-27's right wing. Where the rest of the surface's island is painted, its own colours fill them first."""
        for gi, cover in enumerate(covers):
            if cover is None or self.oks[gi] is None:
                continue
            ok = self.oks[gi]
            K, C = gp.up(ok), gp.up(cover)
            need = C & ~K & ((gp.up(self.mask) & ~(1 << gi)) > 0)
            if need.sum() < 50:
                continue
            n, isl, _ = gp.cc(C, stats=False)
            f = torch.nonzero(C.ravel()).ravel()
            l = isl.ravel()[f]
            good = gp.count(l, n, K.ravel()[f]) >= most * gp.count(l, n).clamp(min=1)
            del f, l
            good[0] = False
            need &= good[isl]
            if not need.any():
                continue
            hit = torch.zeros(n, dtype=torch.bool, device=C.device)
            hit[torch.unique(isl[need])] = True
            C &= hit[isl]
            del isl
            ys, xs = (torch.nonzero(C.any(d)).ravel() for d in (1, 0))  # the islands' box and two texels around it
            s = np.s_[max(int(ys[0]) - 2, 0):int(ys[-1]) + 3, max(int(xs[0]) - 2, 0):int(xs[-1]) + 3]
            O = gp.up(self.cols[gi][s]).float().div_(255)
            island_fill(O, K[s], C[s])
            v = gp.host((O[need[s]].clamp(0, 1) * 255 + .5).to(torch.uint8))
            del O, K, C
            need = gp.host(need)
            self.cols[gi][need] = v
            ok |= need
            self.mask |= need.astype(np.uint8) << gi
            print(f"  {self.name} {GROUPS[gi]}: {need.sum()} shared texels without paint filled from the same surface", flush=True)

    def at(self, yx):
        """Per sample: colour of every group (S,G,3) float, validity (S,G), component id (S,)."""
        y, x = yx
        i = y * self.shape[1] + x
        c = np.zeros((len(y), len(GROUPS), 3), np.float32)
        v = np.zeros((len(y), len(GROUPS)), bool)
        for gi in range(len(GROUPS)):
            if self.cols[gi] is not None:
                c[:, gi] = self.cols[gi].reshape(-1, 3)[i]
                v[:, gi] = self.oks[gi].ravel()[i]
        return c, v, self.comp.ravel()[i]

    def chosen(self, order):
        """The texture as decided, on the card: where it is painted, and the colours (0-1), black elsewhere."""
        order, known, out = gp.up(order), torch.zeros(self.shape, dtype=torch.bool, device=gp.DV), torch.zeros(self.shape + (3,), device=gp.DV)
        for y in strips(self.shape[0], 256):
            M, cp = gp.up(self.mask[y]), gp.up(self.comp[y]).long()
            v = torch.stack([(M >> g) & 1 for g in range(len(GROUPS))], -1).bool()
            one = torch.where(v.any(-1), v.to(torch.uint8).argmax(-1), -1)
            o = order[cp.clamp(min=0)] if len(order) else torch.zeros(cp.shape + (len(GROUPS),), dtype=torch.long, device=cp.device)
            w = v.gather(-1, o)
            c = torch.where((cp >= 0) & w.any(-1), o.gather(-1, w.to(torch.uint8).argmax(-1, keepdim=True))[..., 0], one)
            known[y] = c >= 0
            for gi in range(len(GROUPS)):
                if self.cols[gi] is not None:
                    out[y] = torch.where((c == gi)[..., None], gp.up(self.cols[gi][y]).float() / 255, out[y])
        return known, out


MISS = 50.0  # cost of a sample where an option has no WT colour (it falls back to another surface's art)


def total(at, w, shape):
    """Sums of w per index `at` (first dimension of `shape`), exact and the same in every run: added as whole numbers of a millionth."""
    return torch.zeros(shape, dtype=torch.int64, device=at.device).index_add_(0, at, (w.double() * 2 ** 20).round().long()).double() / 2 ** 20


def rank(comp, valid, cost):
    """Per component: options (columns of `cost` (S,O)) ordered by summed cost over its samples, best first.
    valid (C,O): options the component allows at all."""
    ok = torch.nonzero(comp >= 0).ravel()
    tot = total(comp[ok], cost[ok], valid.shape)
    tot[~valid] = torch.inf
    order = torch.argsort(tot, dim=1, stable=True)
    if cost.shape[1] != len(GROUPS) or os.environ.get("WT2DCS_ONE_SIDE") == "0":
        return order
    # A region that runs over the line between upper and lower skin took its upper half from one side of the aircraft and its lower half from the other: a white
    # panel on the Su-33's nose came out in two halves 8 cm apart. One side goes first for both, if what is then really shown costs next to nothing more.
    c, k = comp[ok], cost[ok]
    has = k < MISS

    def shown(o):  # cost per region with these ranks: every sample takes the first group it has
        o = o[c]
        return total(c, (k.gather(1, o.gather(1, has.gather(1, o).to(torch.uint8).argmax(1, keepdim=True))) * has.any(1)[:, None]).to(torch.float32), (len(valid), 1))[:, 0]
    now, best, first = shown(order), None, order
    for s in (0, 1):
        o = order.gather(1, torch.argsort((order // 2 != s).to(torch.uint8), dim=1, stable=True))
        n = shown(o)
        if best is None:
            best, first = n, o
        else:
            first, best = torch.where((n < best)[:, None], o, first), torch.minimum(n, best)
    both = valid[:, :2].any(1) & valid[:, 2:].any(1) & (valid[:, 0] | valid[:, 2]) & (valid[:, 1] | valid[:, 3])
    q = both & (best <= 1.05 * now + 1e-9) & (first != order).any(1)
    if bool(q.any()):
        print(f"  {int(q.sum())} of {int(both.sum())} regions over upper and lower skin now take one side for both (cost {float(now[q].sum()):.0f} -> {float(best[q].sum()):.0f})", flush=True)
        order = torch.where(q[:, None], first, order)
    return order


def pick(order, comp, sval, single):
    """Per sample: the best-ranked option of its component that is valid at the sample (S,O);
    samples outside any component take `single` (their only candidate)."""
    out = single.clone()
    has = torch.nonzero(comp >= 0).ravel()
    o = order[comp[has]]
    v = sval[has].gather(1, o)
    out[has] = torch.where(v.any(1), o.gather(1, v.to(torch.uint8).argmax(1, keepdim=True))[:, 0], single[has])
    return out


def bit_valid(bits):
    return np.stack([(bits >> g) & 1 for g in range(len(GROUPS))], 1).astype(bool)


def contested(good, harm, on, nbw, ratio=4, least=150):
    """Blocks whose decal helps one surface and spoils another that reads the same decal texels (the Su-27's wing tip rails lie on the
    wing's decal island: blocks of the rail's colours stood on the wing as grey glyphs). They stay on only in large patches that gain
    overall, where a whole picture is at stake."""
    c = on & (good < ratio * harm)
    n, lab, st, _ = cv2.connectedComponentsWithStats(c.reshape(-1, nbw).astype(np.uint8), connectivity=8)
    lab = lab.ravel()
    gain = np.bincount(lab, weights=good - harm, minlength=n)
    drop = (st[:, 4] < least) | (gain <= 0)
    drop[0] = False
    return drop[lab]


def solid(on, g, nbw, least=24):
    """Decal blocks as whole patches: per surface group, close pinholes and drop patches under `least` blocks."""
    grid = np.where(on, g, -1).reshape(-1, nbw)
    out = np.full_like(grid, -1)
    for k in range(len(GROUPS)):
        m = cv2.morphologyEx((grid == k).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        _, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        big = st[:, 4] >= least
        big[0] = False
        out[big[lab] & (out < 0)] = k
    return out.ravel() >= 0, np.where(out.ravel() >= 0, out.ravel(), g)


DUMP = None  # the DCS dump, for the hinge bands (texel_hdist)


def raster_tris(uvs, shape):
    """UV triangles (N, 3, 2) -> uint8 mask of the texels they cover."""
    out = np.zeros(shape, np.uint8)
    H, W = shape
    uvs = np.asarray(uvs, np.float64)
    uvs = uvs - np.floor(uvs.mean(1, keepdims=True))  # each triangle as a whole: corner by corner, one at u = 1 went to 0 and the Su-27's intake pylons painted a belt across the texture
    for uv in uvs:
        for du in (0, 1, -1):
            for dv in (0, 1, -1):  # what hangs over an edge comes in at the other side
                if (du or dv) and not ((uv[:, 0] + du).max() > 1e-6 and (uv[:, 0] + du).min() < 1 - 1e-6 and (uv[:, 1] + dv).max() > 1e-6 and (uv[:, 1] + dv).min() < 1 - 1e-6):
                    continue
                pts = np.stack([(uv[:, 0] + du) * W, (1 - uv[:, 1] - dv) * H], 1)
                cv2.fillConvexPoly(out, np.round(pts * 16).astype(np.int32), 1, shift=4)
    return out


def nozzle_texels(cfg, t, shape, pad=0.15, aft=0.2):
    """Texels of texture `t` on the DCS engine nozzle petals, which keep the stock texture (cfg "stock_nozzles").
    WT maps all its Flanker petals onto a few ~80 px islands of near-black template paint ringed by light
    padding, and the DCS petals stand elsewhere, so the projection gave them black-and-white blocks (user
    report: every Flanker). A petal is a DCS object with all its vertices inside the box of a WT `nozzle<N>`
    group grown by `pad` (WT also names intake parts `nozzle3`/`4`: only groups in the aft `aft` of the
    airframe count); a triangle inside the box on a petal material counts too (the Su-27 nozzle ring is part
    of the 2 m nacelle object `Dummy669.013`). Nearness to the WT petals missed half the DCS ones (other
    shape and opening).
    Pair data: <maps>/../align.json, WORK/wt/<unit>.npz."""
    import re
    pair = os.path.dirname(os.path.abspath(cfg["maps"]))
    w = np.load(os.path.join(os.path.dirname(os.path.dirname(pair)), "wt", os.path.basename(pair).split("__")[0] + ".npz"),
                allow_pickle=True)
    v = lattice.place(json.load(open(os.path.join(pair, "align.json"))), w["v"])
    d = np.load(cfg["dump"])
    T, names = d["p"], list(d["mats"])
    # length of the painted airframe only: the dumps also hold hidden parts, and a brake chute behind the tail pushed `cut` past the nozzles
    body = np.isin(d["mat"], [names.index(m) for q in cfg["textures"] for m in q["materials"] if m in names]) & (~d["hid"] if "hid" in d.files else True)
    x0, x1 = np.quantile(T[body][..., 0], (0.0005, 0.9995))
    cut = x0 + (cfg.get("nozzle_aft") or aft) * (x1 - x0)  # the F-4's nozzles end well ahead of its tail
    grps = [str(g) for g in w["grps"]]
    inside = np.zeros(T.shape[:2], bool)
    round_ = np.zeros(len(T), bool)
    for pre in {re.match(r"nozzle\d+", g).group(0) for g in grps if re.match(r"nozzle\d", g)}:
        q = v[w["f"][np.isin(w["fgrp"], [i for i, g in enumerate(grps) if re.match(pre + r"(_|$)", g)])]].reshape(-1, 3)
        if len(q) and q[:, 0].max() < cut:
            inside |= ((T >= q.min(0) - [pad + 0.5, pad, pad]) & (T <= q.max(0) + pad)).all(-1)  # DCS's half-closed nozzles reach further aft
            round_ |= ((T >= q.min(0) - 1.5) & (T <= q.max(0) + 1.5)).all((1, 2))
    tri = inside.all(1)
    petal = (np.bincount(d["obj"], weights=tri) / np.maximum(np.bincount(d["obj"]), 1))[d["obj"]] >= 0.95
    petal &= round_  # the MiG-29's nozzles and the steel plate round its gun muzzle, 10 m ahead, are one object
    tri &= np.isin(d["mat"], np.unique(d["mat"][petal]))  # + the nozzle ring of a nacelle object, same texture
    sel = (petal | tri) & np.isin(d["mat"], [names.index(m) for m in t["materials"] if m in names])
    m = raster_tris(d["uv"][sel], shape) > 0
    if not m.any():
        return m
    # whole UV islands or nothing: the box ends somewhere on the MiG-29's nozzle ring, and half of the ring was stock blue
    on = np.isin(d["mat"], [names.index(q) for q in t["materials"] if q in names]) & (~d["hid"] if "hid" in d.files else True)
    n, lab = cv2.connectedComponents((raster_tris(d["uv"][on], shape) | m).astype(np.uint8), connectivity=8)
    part = np.bincount(lab.ravel(), weights=m.ravel(), minlength=n) / np.maximum(np.bincount(lab.ravel(), minlength=n), 1)
    m = ((part >= 0.4) & (np.arange(n) > 0))[lab]
    m &= ~(raster_tris(d["uv"][on & ~round_], shape) > 0) | (raster_tris(d["uv"][on & round_], shape) > 0)  # islands touch: the gun muzzle's plate again
    return cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0  # the islands' rims


def stock_texels(cfg, t, shape):
    """Texels of texture `t` that keep the stock texture: the nozzle petals (cfg "stock_nozzles",
    nozzle_texels) and the DCS objects whose names match cfg "stock_objects" (a regex). Texels those objects
    share with any other object keep the composed art. Example: the F/A-18 wingtip launchers with their rail
    adapters (`Object1093498489`, `Wing_L_part1_Pylon*`). WT paints its launchers in a material the skin does
    not repaint, and the adapters drew enough rays from the WT wingtip to escape island_fallback's < 35 % rule.
    They showed black and white blotches in game (user report, 2026-10-03)."""
    import re
    nz = cfg.get("stock_nozzles") and re.search(cfg.get("nozzle_tex") or "", t["name"], re.I)  # the F-4's box also catches a strip of fuselage skin
    out = nozzle_texels(cfg, t, shape) if nz else np.zeros(shape, bool)
    if cfg.get("stock_objects"):
        d = np.load(cfg["dump"])
        names = list(d["mats"])
        rx = re.compile(cfg["stock_objects"])
        hit = np.array([bool(rx.search(str(n)) or rx.search(f"{n} @{i}")) for i, n in enumerate(d["objs"])])[d["obj"]]  # by name, or by number: "@604$"
        if cfg.get("stock_tip"):  # and one part's faces beyond |y| = so many metres: the AH-64D's wing tips, where War Thunder has a sensor pod
            hit |= np.array([bool(re.search(cfg["stock_tip"][0], str(n))) for n in d["objs"]])[d["obj"]] & (np.abs(d["p"][:, :, 1]).min(1) > cfg["stock_tip"][1])
        on_t = np.isin(d["mat"], [names.index(m) for m in t["materials"] if m in names])
        if (hit & on_t).any():
            other = cv2.dilate(raster_tris(d["uv"][on_t & ~hit], shape), np.ones((5, 5), np.uint8)) > 0  # + their rims
            out |= (cv2.dilate(raster_tris(d["uv"][hit & on_t], shape), np.ones((5, 5), np.uint8)) > 0) & ~other
    return out


def plain_parts(cfg, t, out, stock=None):
    """DCS objects WT has something else for (cfg "plain_objects", a regex for object or material names): one colour, the main one of WT's paint around them on faces
    that look the same way up or down. The AV-8B's belly strakes: WT hangs the gun packs there, and the strakes came out in streaks.
    With cfg "plain_light" only what the stock texture shows lighter than that, with its shading: the Fw 190A-8's bomb rack is steel in
    front and a fairing in the stock belly's pale grey behind, on any livery."""
    import re
    from .bake import STORE
    from .paint import wt_buried, wt_placed
    d = np.load(cfg["dump"])
    names, rx = list(d["mats"]), re.compile(cfg["plain_objects"])
    sel = np.array([bool(rx.search(str(n))) for n in d["objs"]])[d["obj"]] | np.array([bool(rx.search(str(n))) for n in names])[d["mat"]]
    sel &= np.isin(d["mat"], [names.index(m) for m in t["materials"] if m in names])
    if not sel.any():
        return 0
    pair = os.path.dirname(os.path.abspath(cfg["maps"]))
    w, _, V = wt_placed(pair)
    wm, p = json.load(open(os.path.join(pair, "wt_mats.json"))), d["p"][sel].reshape(-1, 3)
    c, n = V.mean(1), np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
    a = np.linalg.norm(n, axis=1) / 2
    near = ((c > p.min(0) - 0.4) & (c < p.max(0) + 0.4)).all(1) & (np.abs(n[:, 2]) > 1.7 * a) & (a > 1e-5)
    near &= ~np.array([bool(STORE.search(str(g))) for g in w["grps"]])[w["fgrp"]]
    k = np.flatnonzero(near)
    near[k[wt_buried(w, k)[0]]] = False  # not the dark insides of bays
    cols, wgt, wn = [], [], [str(x) for x in w["mats"]]
    for i, path in cfg["tex"].items():
        if path == "stock" or wm[int(i)] not in wn:
            continue
        k = np.flatnonzero(near & (w["fmat"] == wn.index(wm[int(i)])))
        if len(k):
            cols.append(sample_list(wt_texture(path), w["vt"][w["ft"][k]].mean(1).astype(np.float32)))
            wgt.append(a[k])
    if not cols:
        return 0
    cols, wgt = np.concatenate(cols), np.concatenate(wgt)
    key = np.round(cols * 14).astype(int) @ np.array([256, 16, 1])  # the commonest shade; a median mixed the belly's blue with grey doors
    ks, inv = np.unique(key, return_inverse=True)
    best = key == ks[np.bincount(inv.ravel(), weights=wgt).argmax()]
    tone = np.average(cols[best], axis=0, weights=wgt[best]).tolist()
    m = cv2.dilate(raster_tris(d["uv"][sel], out.shape[:2]), np.ones((9, 9), np.uint8)) > 0
    light = cfg.get("plain_light")
    if light and stock is not None:
        lum = stock @ np.array([0.3, 0.59, 0.11], np.float32)
        m &= lum > light
        out[m] = np.array(tone) * np.clip(lum[m] / max(float(np.median(lum[m])) if m.any() else 1, 1e-3), 0.6, 1.25)[:, None]
    else:
        out[m] = tone
    print(f"{t['name']}: {cfg['plain_objects']} in one colour {np.round(np.array(tone) * 255).astype(int).tolist()}, {m.sum()} texels", flush=True)
    return int(m.sum())


def small_parts(cfg, t, out, known, cover, stock, thr=0.35, size=0.6, near=0.15, same=0.14):
    """Little fairings, lamp bases and blisters WT does not have fell back to the stock texture: flecks of DCS's blue camouflage on a grey
    Mirage. Where the stock texture paints such a part like the skin around it, it now gets this livery's paint from around it, with the
    stock shading. Parts that stand out in the stock texture too (vents, lamps, steel) stay as they are."""
    from .paint import once
    from .knn import Tree
    if stock is None:
        return 0
    n, lab = cv2.connectedComponents(cover.astype(np.uint8), connectivity=8)
    cnt = np.maximum(np.bincount(lab[cover], minlength=n), 1)
    bad = np.bincount(lab[cover], weights=known[cover], minlength=n) < thr * cnt
    bad[0] = False
    if not bad.any():
        return 0
    d = once(("rackdump", cfg["dump"]), lambda: big_to_files(np.load(cfg["dump"])))
    pos = scratch((cover.size, 3), fill=np.nan)
    want = (bad[lab] & cover).ravel()
    good = np.flatnonzero((known & cover).ravel())
    good = good[:: max(1, len(good) // 600000)]
    want[good] = True
    for g in GROUPS:
        f = os.path.join(cfg["maps"], f"{t['name']}_{g}_map.npz")
        if os.path.exists(f):
            z = np.load(f)
            px, tri, b = z["px"], z["tri"], z["b"]
            for s in strips(len(px), 400_000):
                k = s.start + np.flatnonzero(want[px[s]] & np.isnan(pos[px[s], 0]) & ~d["hid"][tri[s]])
                w = b[k].astype(np.float32) / 65535
                q = d["p"][tri[k]]
                pos[px[k]] = w[:, :1] * q[:, 0] + w[:, 1:] * q[:, 1] + (1 - w.sum(1, keepdims=True)) * q[:, 2]
    good = good[np.isfinite(pos[good, 0])]
    if len(good) < 100:
        return 0
    tree, S, O = Tree(gp.up(pos[good])), stock.reshape(-1, 3), out.reshape(-1, 3)
    at = np.flatnonzero((bad[lab] & cover).ravel())
    at = at[np.isfinite(pos[at, 0])]
    o = np.argsort(lab.ravel()[at], kind="stable")
    at = at[o]
    done = 0
    for k in np.split(at, np.flatnonzero(np.diff(lab.ravel()[at])) + 1):
        if len(k) < 6 or np.linalg.norm(np.ptp(pos[k], axis=0)) > size:
            continue
        r, j = gp.within(lambda: [gp.host(q) for q in tree.near(gp.up(pos[k]), 8, near)])
        ok = np.isfinite(r)
        if ok[:, 0].mean() < 0.5:
            continue
        j = np.minimum(j, len(good) - 1)
        cs, cn = np.median(S[k], 0), np.median(S[good[j[ok]]], 0)
        if np.abs(cs - cn).max() > same:
            continue
        w = np.where(ok, 1 / (r + 0.01), 0)
        c = (O[good[j]] * w[..., None]).sum(1) / np.maximum(w.sum(1), 1e-6)[:, None]
        c[~ok[:, 0]] = np.median(c[ok[:, 0]], 0)
        lum = lambda x: x @ np.array([0.3, 0.59, 0.11], np.float32)
        O[k] = np.clip(c * np.clip(lum(S[k]) / max(float(lum(cs)), 0.05), 0.6, 1.25)[:, None], 0, 1)
        done += len(k)
    if done:
        print(f"{t['name']}: {done} texels of small parts painted like the skin around them", flush=True)
    return done


def shading(stock, m, low=0.45):
    """The stock texture's light and dark over the parts `m`, 1 on their plain surface: by the 70 % point, as bolts, slots and dirt pull the
    middle down and light pylons came out white."""
    lum = stock @ np.array([0.3, 0.59, 0.11], np.float32)
    return np.clip(lum / max(float(np.quantile(lum[m], 0.7)), 0.05), low, 1.15)[..., None]


def exposed(dump):
    """Per triangle 1 if it can be seen from outside, down to 0.1 inside ducts and wells: the walls of the F-15's intake share texels with a strip of
    its belly, and as they are larger, their black came out there; the inside of the F/A-18's gear doors turned the strip between them grey."""
    from . import bake
    f = dump[:-4] + ".seen.npy"
    if os.path.exists(f) and os.path.getmtime(f) > os.path.getmtime(dump):
        return np.load(f)
    D = bake.dcs(dump)
    hid = D["hid"] if "hid" in D else np.zeros(len(D["p"]), bool)
    sc, best = bake.scene(D["p"][~hid]), np.zeros(len(D["p"]), np.float32)
    for w in ((1, 1, 1), (4, 1, 1), (1, 4, 1), (1, 1, 4)):
        c = np.einsum("k,nkd->nd", np.array(w) / sum(w), D["p"])
        for s in strips(len(c), 200_000):
            best[s] = np.maximum(best[s], bake.open_at(sc, c[s], D["n"][s], 3.0))
    out = np.clip(best / 0.4, 0.1, 1).astype(np.float32)
    np.save(f + f".{os.getpid()}.npy", out)
    os.replace(f + f".{os.getpid()}.npy", f)
    return out


def copies(uv, c, tris, S):
    """Per cell of an S x S grid over the texture: how many places of the aircraft (4 cm apart or more) show it."""
    import numba as nb
    global _COPIES
    if "_COPIES" not in globals():
        @nb.njit(cache=True)
        def _COPIES(uv, c, tris, S, n, last):
            for t in tris:
                ax, ay, bx, by, cx, cy = uv[t, 0, 0]*S, (1-uv[t, 0, 1])*S, uv[t, 1, 0]*S, (1-uv[t, 1, 1])*S, uv[t, 2, 0]*S, (1-uv[t, 2, 1])*S
                d = (by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
                x0, x1, y0, y1 = int(np.floor(min(ax, bx, cx)-.5)), int(np.ceil(max(ax, bx, cx)+.5)), int(np.floor(min(ay, by, cy)-.5)), int(np.ceil(max(ay, by, cy)+.5))
                if not abs(d) > 1e-12 or x1-x0 > 2*S or y1-y0 > 2*S:
                    continue
                for y in range(y0, y1+1):
                    for x in range(x0, x1+1):
                        a, b = ((by-cy)*(x+.5-cx)+(cx-bx)*(y+.5-cy))/d, ((cy-ay)*(x+.5-cx)+(ax-cx)*(y+.5-cy))/d
                        if a >= -1e-6 and b >= -1e-6 and 1-a-b >= -1e-6:
                            q = (y % S)*S+(x % S)
                            new = n[q] < 6
                            for i in range(min(n[q], 6)):
                                if (last[q, i, 0]-c[t, 0])**2+(last[q, i, 1]-c[t, 1])**2+(last[q, i, 2]-c[t, 2])**2 < .0016:
                                    new = False
                            if new:
                                last[q, n[q]] = c[t]
                                n[q] += 1
    n = np.zeros(S*S, np.int32)
    _COPIES(uv.astype(np.float64), c.astype(np.float32), tris.astype(np.int64), S, n, np.zeros((S*S, 6, 3), np.float32))
    return n.reshape(S, S)


def repeats(cfg, t, out, known, cover, stock, nozzle=None):
    """Rows of small covers that all show one patch of the texture (the Su-27's flare dispensers, 28 lids): every lid asks for another bit of the
    picture, the patch came out in rags. They get the commonest colour they were given, with the stock texture's shading."""
    import re
    from .paint import once
    d = once(("rackdump", cfg["dump"]), lambda: big_to_files(np.load(cfg["dump"])))
    names, objs = [str(m) for m in d["mats"]], [str(o) for o in d["objs"]]
    sel = np.flatnonzero(np.isin(d["mat"], [names.index(m) for m in t["materials"] if m in names]) & ~d["hid"] & np.isfinite(d["uv"]).all((1, 2)))
    if stock is None or not len(sel):
        return
    S, tri, uv = 1024, d["p"][sel], d["uv"][sel]
    n = copies(uv, tri.mean(1), np.arange(len(sel)), S)
    c = np.floor((np.stack([uv[..., 0].mean(1), 1 - uv[..., 1].mean(1)], 1) % 1) * S).astype(int)
    many = n[c[:, 1], c[:, 0]] >= 4
    done = np.zeros(out.shape[:2], bool)
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    edge = np.linalg.norm(tri - np.roll(tri, 1, 1), axis=2).max(1)
    for o in np.unique(d["obj"][sel][many]):
        k = np.flatnonzero(d["obj"][sel] == o)
        a = area[k].sum()
        if a < 0.03 or (area[k] * many[k]).sum() < 0.8 * a or (area[k] * (edge[k] > 0.35)).sum() > 0.05 * a or any(re.search(RACK, objs[o] + " " + names[m], re.I) for m in np.unique(d["mat"][sel[k]])):
            continue
        if not (cfg.get("racks") and re.search(cfg["racks"], objs[o] + " ")):  # the object itself holds the copies; not one of a hundred nozzle rods, which darkened their patch a hundred times
            if (area[k] * (copies(uv[k], tri[k].mean(1), np.arange(len(k)), S)[c[k, 1], c[k, 0]] >= 4)).sum() < 0.8 * a:
                continue
        m = (raster_tris(uv[k], out.shape[:2]) > 0) & cover
        if (m & done).sum() > 0.2 * m.sum() or m.sum() < 50 or known[m].mean() < 0.5 or nozzle is not None and nozzle[m].mean() > 0.3:
            continue
        q = out[m & known][::max(1, int(m.sum()) // 20000)]
        u, j = np.unique(np.round(q * 12).astype(int) @ np.array([256, 16, 1]), return_inverse=True)
        cnt = np.bincount(j.ravel())
        first = q[j.ravel() == cnt.argmax()].mean(0)
        on = np.abs(q - first).max(1) < 0.08
        tone = q[on].mean(0)
        f = shading(stock, m, 0.6)
        fat = (cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (m | ~cover)
        out[fat] = np.clip(tone * f[fat], 0, 1)
        done |= m
        print(f"{t['name']}: {objs[o]}: {a:.2f} m2 of small parts that share one patch in {np.round(tone * 255).astype(int).tolist()} ({on.mean() * 100:.0f}% had it)", flush=True)


SAME_PART = {}  # map path -> same_part's result (Layer has the maps at hand)


def same_part(m, paint):
    """Images: where War Thunder has the same painted surface within 3.5 cm, within 10 cm; and the texels covered. `paint`: ids of the painted materials."""
    fits = m["hit"] & torch.isin(m["wtid"], torch.tensor(paint, device=m["wtid"].device)) & (m["dot"].abs() > 0.7)
    img = lambda t: park(gp.host(t[m["row"]] & m["cover"]))
    return img(fits & (m["far"] < 0.035)), img(fits & (m["far"] < 0.10)), park(gp.host(m["cover"]))


RACK = r"pylon|pilon|podves_|missile_rack|lau_?129|apu-?60|p_62"
RACK_NOT = r"bdz|adapt|mau_?12|light|bano|damage|_dem|rocket|plug|launcher_hous|phoenix"


def racks(cfg, t, out, stock, known=None, cover=None):
    """Pylons and rails that are part of the DCS model go with the airframe (the user's choice): the main colour of WT's paint beside them,
    with the shading, rivets and wear of the stock texture. Only where WT has nothing like it that the skin
    paints: the pylons of the black-bellied F-14 are the skin's own black. Objects that share texels get one colour.
    Without a telling name (the F-16's centre-line pylon): parts WT has nothing for and the stock texture paints like its skin.
    `t`: {"name", "materials"}. Returns the texels painted."""
    import re
    from .bake import STORE
    from .paint import once, wt_buried, wt_placed
    d = once(("rackdump", cfg["dump"]), lambda: big_to_files(np.load(cfg["dump"])))
    names, objs = [str(m) for m in d["mats"]], [str(o) for o in d["objs"]]
    mine = [names.index(m) for m in t["materials"] if m in names]
    done = np.zeros(out.shape[:2], bool)
    rack = RACK + ("|" + cfg["racks"] if cfg.get("racks") else "")  # some models leave their rails without a name
    hit = lambda s: re.search(rack, s, re.I) and not re.search(RACK_NOT, s, re.I)
    called = lambda q: f"{objs[q // 10000]} {names[q % 10000]} @{q // 10000}"  # with its number in the dump: some pylons have no name at all (A-10)
    sel = np.flatnonzero(np.isin(d["mat"], mine) & ~d["hid"] & np.isfinite(d["uv"]).all((1, 2)))
    if len(sel):
        key = d["obj"][sel].astype(np.int64) * 10000 + d["mat"][sel]
        extra = []
        if known is not None and stock is not None and (known & cover).any():
            sk = np.round(stock[known & cover][::17] * 10).astype(int) @ np.array([256, 16, 1])
            shades = [np.array([q // 256, q // 16 % 16, q % 16]) / 10 for q in np.unique(sk)[np.argsort(-np.unique(sk, return_counts=True)[1])[:4]]]
            tri = d["p"][sel]
            area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
            ks, inv = np.unique(key, return_inverse=True)
            for i in np.flatnonzero(np.bincount(inv.ravel(), area) > 0.15):
                nm = called(ks[i])
                if hit(nm) or re.search(RACK_NOT + r"|glass|cockpit|pit|seat|wheel|gear|prop|blade|rotor|engine|nozz|sopl", nm, re.I):
                    continue
                m = raster_tris(d["uv"][sel[inv.ravel() == i]], out.shape[:2]) > 0
                m &= cover
                if m.sum() < 200 or known[m].mean() > 0.3:
                    continue
                c = np.median(stock[m], 0)
                if min(np.abs(c - q).max() for q in shades) < 0.12:
                    extra.append(ks[i])
        sel = sel[np.isin(key, extra + [q for q in np.unique(key) if hit(called(q))])]
    if not len(sel):
        return done
    from .bake import weak
    sel = sel[~weak(d, sel, "uv")[sel]]  # the F-15C's pylons have stray triangles that lie right across the wing's picture
    if not len(sel):
        return done
    pair = os.path.dirname(os.path.abspath(cfg["maps"]))
    w, _, V = wt_placed(pair)
    wm, wn = json.load(open(os.path.join(pair, "wt_mats.json"))), [str(x) for x in w["mats"]]

    def skin():  # WT's painted wing and belly faces: centre, size, texture, uv
        n = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
        a = np.linalg.norm(n, axis=1) / 2
        tx = np.full(len(V), -1)
        for i, path in cfg["tex"].items():
            if path != "stock" and wm[int(i)] in wn:
                tx[w["fmat"] == wn.index(wm[int(i)])] = int(i)
        k = np.flatnonzero((tx >= 0) & (np.abs(n[:, 2]) > 1.6 * a) & (a > 1e-5) & ~np.array([bool(STORE.search(str(g))) or "_dmg" in str(g) for g in w["grps"]])[w["fgrp"]])
        k = k[~wt_buried(w, k)[0]]
        return V[k].mean(1), a[k], tx[k], w["vt"][w["ft"][k]].mean(1).astype(np.float32)
    C, A, tx, uv = once(("rackskin", pair, tuple(sorted(cfg["tex"].items()))), skin)

    def pylons():  # the same of WT's own pylons, as far as the skin paints them ; `bare`: the pylon, not a launcher or adapter under it
        n = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
        a = np.linalg.norm(n, axis=1) / 2
        q = np.full(len(V), -1)
        for i, path in cfg["tex"].items():
            if path != "stock" and wm[int(i)] in wn:
                q[w["fmat"] == wn.index(wm[int(i)])] = int(i)
        k = np.flatnonzero((q >= 0) & (a > 1e-6) & np.array([bool(re.search(r"pylon|pilon", str(g), re.I)) and "_dmg" not in str(g) for g in w["grps"]])[w["fgrp"]])
        bare = np.array([not re.search(r"apu|aku|lau_|adapter|dbz|bdz|bd\d|rail|rack|launcher|holder|_pod", str(g), re.I) for g in w["grps"]])[w["fgrp"][k]]
        return V[k].mean(1).reshape(-1, 3), a[k], q[k], w["vt"][w["ft"][k]].mean(1).reshape(-1, 2).astype(np.float32), bare
    def bases():  # the colours the aircraft is painted in (8 % of it or more): beside a picture the commonest colour can be a girl's skin (F-15EX Pepe's pink pylons)
        c = np.concatenate([sample_list(wt_texture(cfg["tex"][str(i)]), uv[tx == i]) for i in np.unique(tx)])
        g = np.concatenate([A[tx == i] for i in np.unique(tx)])
        kq, inv = np.unique(np.round(c * 24).astype(int) @ np.array([1024, 32, 1]), return_inverse=True)
        a = np.bincount(inv.ravel(), g)
        mean = np.stack([np.bincount(inv.ravel(), g * c[:, j]) for j in range(3)], 1) / np.maximum(a, 1e-12)[:, None]
        left, found = np.ones(len(a), bool), []
        while left.any() and len(found) < 12:
            i = np.argmax(np.where(left, a, -1))
            on = left & (np.abs(mean - mean[i]).max(1) < 0.05)
            found.append((a[on].sum() / a.sum(), (mean[on] * a[on, None]).sum(0) / a[on].sum()))
            left &= ~on
        found.sort(key=lambda q: -q[0])
        return np.array([q[1] for q in found if q[0] >= max(0.08, 0.3 * found[0][0]) or q is found[0]])
    BASE = once(("rackbases", pair, tuple(sorted(cfg["tex"].items()))), bases) if len(A) else np.zeros((0, 3))
    PC, PA, pt, puv, bare = once(("rackpylons", pair, tuple(sorted(cfg["tex"].items()))), pylons)
    groups = []  # [mask, triangles]
    for q in np.unique(d["obj"][sel]):
        k = sel[d["obj"][sel] == q]
        m = raster_tris(d["uv"][k], out.shape[:2]) > 0
        same = [g for g in groups if (g[0] & m).sum() > 0.2 * min(g[0].sum(), m.sum())]
        for g in same:
            m, k = m | g[0], np.r_[k, g[1]]
        groups = [g for g in groups if not any(g is s for s in same)] + [[m, k]]
    maps = [q for q in ([os.path.join(cfg["maps"], f"{t['name']}_{g}_map.npz") for g in GROUPS] + [os.path.join(cfg["maps"], f"{t['name']}_map.npz")]) if os.path.exists(q)]
    same, seen, beside = np.zeros(done.shape, bool), np.zeros(done.shape, bool), np.zeros(done.shape, bool)
    paint = [int(i) for i, q in cfg["tex"].items() if q != "stock"]
    for q in maps:
        a, b, c = SAME_PART.pop(q, None) or gp.within(lambda: same_part(LOAD(q, hits=False), paint))
        same |= a
        beside |= b
        seen |= c
    def tone_of(c):  # the commonest colour
        kq = np.round(c * 12).astype(int) @ np.array([256, 16, 1])
        ks, inv = np.unique(kq, return_inverse=True)
        n = np.bincount(inv.ravel())
        return c[kq == ks[n.argmax()]].mean(0)
    shows = []  # (texels, object they show) per map
    for q in maps:
        with np.load(q) as z:
            shows.append((z["px"], d["obj"][z["tri"]]))
    for m, k in groups:
        mine = np.unique(d["obj"][sel])
        m = m.copy()
        for px, o in shows:  # not what a part that is no pylon shows as well
            e = m.ravel()[px]
            m.ravel()[px[e][~np.isin(o[e], mine)]] = False
        own = same[m & seen].mean() if (m & seen).any() else 0
        if own > 0.5:
            rest = m & seen & ~(known if known is not None else np.abs(out - stock).max(2) > 0.004) if stock is not None else np.zeros(m.shape, bool)
            if rest.sum() > 0.03 * m.sum() and (m & same).any():  # what War Thunder's pylon has nothing for stood there in DCS's grey
                out[rest] = np.clip(tone_of(out[m & same][::7]) * shading(stock, m)[rest], 0, 1)
                done |= rest
            print(f"{t['name']}: {sorted({objs[o] for o in np.unique(d['obj'][k])})[:4]} as on the WT skin ({own * 100:.0f}% the same part)", flush=True)
            continue
        # WT has it too, only a hand's breadth off and without a name (the F-14's glove pylons, dark on a white aircraft, belong to its fuselage)
        close = beside[m & seen].mean() if (m & seen).any() else 0
        near, turn = np.zeros(len(C), bool), C * [1, -1, 1]
        for o in np.unique(d["obj"][k]):
            b = d["p"][k[d["obj"][k] == o]].reshape(-1, 3)
            for r in (0.35, 0.8, 1.6):  # beside it and beside its twin on the other wing: both get one colour
                z = ((C > b.min(0) - r) & (C < b.max(0) + r)).all(1) | ((turn > b.min(0) - r) & (turn < b.max(0) + r)).all(1)
                if A[z].sum() > 0.25:
                    break
            near |= z
        if A[near].sum() < 0.05 or not m.any():
            continue
        # a pylon of WT's that the skin paints, in the same place: its colour (the F-14's glove pylons are dark on a white aircraft)
        b = d["p"][k].reshape(-1, 3)
        theirs = ((PC > b.min(0) - 0.1) & (PC < b.max(0) + 0.1)).all(1) if len(PC) else np.zeros(0, bool)
        size = np.linalg.norm(np.cross(d["p"][k][:, 1] - d["p"][k][:, 0], d["p"][k][:, 2] - d["p"][k][:, 0]), axis=1).sum() / 2
        if len(PC) and PA[theirs & bare].sum() > 0.3 * size:  # the Su-35's pylons are light blue, the launchers under them grey
            theirs &= bare
        like = len(PC) and PA[theirs].sum() > 0.3 * size
        for qA, qt, quv, at in ([(PA, pt, puv, theirs)] if like else [])+[(A, tx, uv, near)]:
            cols = np.concatenate([sample_list(wt_texture(cfg["tex"][str(i)]), quv[at & (qt == i)]) for i in np.unique(qt[at])])
            wg = np.concatenate([qA[at & (qt == i)] for i in np.unique(qt[at])])
            real = cols.max(1) > 0.02  # pure black is no paint but empty texture: the Su-35's pylons all took it
            if not like:
                break
            if wg[real].sum() > 0.5 * wg.sum():
                cols, wg = cols[real], wg[real]
                break
            like = False
        kq = np.round(cols * 12).astype(int) @ np.array([256, 16, 1])
        ks, inv = np.unique(kq, return_inverse=True)
        best = kq == ks[np.bincount(inv.ravel(), weights=wg).argmax()]
        tone = np.average(cols[best], axis=0, weights=wg[best])
        if not like and len(BASE):
            by = np.abs(cols[:, None] - BASE[None]).max(2)
            share = np.bincount(by.argmin(1), wg * (by.min(1) < 0.07), len(BASE))
            tone = BASE[share.argmax()] if share.max() > 0.03 * wg.sum() else BASE[0]
        if close > 0.45:
            c = out[m & beside][::7]
            c = c[c.max(1) > 0.02] if (c.max(1) > 0.02).any() else c
            kq = np.round(c * 12).astype(int) @ np.array([256, 16, 1])
            ks, inv = np.unique(kq, return_inverse=True)
            n = np.bincount(inv.ravel())
            if n.max() > 0.4 * n.sum():  # one colour, not a picture that runs over it
                tone, like = c[kq == ks[n.argmax()]].mean(0), True
        fat = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        fat &= ~done & (m | ~seen)
        if stock is not None:
            f = shading(stock, m)
        else:
            f = np.ones(out.shape[:2] + (1,), np.float32)
        out[fat] = np.clip(tone * f[fat], 0, 1)
        done |= fat
        print(f"{t['name']}: {sorted({objs[o] for o in np.unique(d['obj'][k])})[:4]} in the {"WT pylon" if like else "airframe"}'s {np.round(tone * 255).astype(int).tolist()}, {int(m.sum())} texels (WT has the same part on {own * 100:.0f}%, within 10 cm on {close * 100:.0f}%)", flush=True)
    return done


def keep_stock_parts(cfg, t, png):
    """stock_texels for a texture painted outside the compose (wt2dcs_paint.py: the Su-33 `su33_detail01`):
    rewrite `png` with the stock texels there. `t`: {"materials", "stock"}. Returns the texel count."""
    img = np.asarray(Image.open(png).convert("RGB")).copy()
    nz = stock_texels(cfg, t, img.shape[:2])
    if nz.any():
        img[nz] = (np.clip(load_rgb(t["stock"], img.shape[:2]), 0, 1) * 255 + .5).astype(np.uint8)[nz]
        Image.fromarray(img).save(png)
    return int(nz.sum())


def main(cfg):
    global DUMP, EDGE_LINES
    DUMP, EDGE_LINES = cfg["dump"], cfg.get("edge_lines") or False
    STORES.clear()
    STORES.update(int(i) for i in cfg.get("stores", []))
    rng = np.random.default_rng(7)
    d = big_to_files(np.load(cfg["dump"]))
    names = list(d["mats"])
    os.makedirs(cfg["out"], exist_ok=True)
    mat_tex = {m: ti for ti, t in enumerate(cfg["textures"]) for m in t["materials"]}
    sel = np.flatnonzero(np.isin(d["mat"], [names.index(m) for m in mat_tex if m in names]))
    k, bary = sample_surface(d["p"][sel], cfg.get("samples", 3000000), rng, np.where(d["hid"][sel], 0.02, 1.0) if "hid" in d else None)
    tri = sel[k]
    surf = dict(np.load(cfg["dump"][:-4] + ".surf.npz"))
    surf["sal"] = surf["sal"] * exposed(cfg["dump"])
    grp = surf["grp"][tri].astype(np.intp)
    at_uv = lambda q: np.concatenate([(q[tri[s]] * bary[s][..., None]).sum(1) for s in strips(len(tri), 500_000)])
    suv = at_uv(d["uv"])
    uv1 = park(at_uv(d["uv1"])) if cfg.get("decal") else None
    del k, bary, sel
    tri, grp, suv = park(tri), park(grp), park(suv)  # for the choice between the layers, a minute from now
    tex_of = np.array([mat_tex.get(m, -1) for m in names], np.int8)[d["mat"][tri]]
    S = len(tri)
    names_all = [t["name"] for t in cfg["textures"]] + ([cfg["decal"]["name"]] if cfg.get("decal") else [])
    maps = [os.path.join(cfg["maps"], f"{n}_{g}_map.npz") for n in names_all for g in GROUPS]
    cfg["tex"] = prepare([x for x in maps if os.path.exists(x)], cfg["tex"], cfg["out"])
    print("hinge pass: WT textures", cfg["tex"], flush=True)

    def finish(t, out, known, cover):  # on the processor, while the card is busy with the next texture
        stock = park(load_rgb(t["stock"], out.shape[:2])) if t.get("stock") else None
        nz = None
        if (cfg.get("stock_nozzles") or cfg.get("stock_objects")) and stock is not None:
            nz = stock_texels(cfg, t, out.shape[:2])
            out[nz] = stock[nz]
            print(f"{t['name']}: {nz.sum()} texels keep the stock texture (stock_texels)", flush=True)
        if cfg.get("plain_objects"):
            plain_parts(cfg, t, out, stock)
        small_parts(cfg, t, out, known, cover, stock)
        repeats(cfg, t, out, known, cover, stock, nz)
        racks(cfg, t, out, stock, known, cover)
        if nz is not None:  # the steps above took the Mi-24P's rotor blades for parts without paint
            out[nz] = stock[nz]
        for name, (u0, v0, u1, v1), colour, *bare in json.loads(os.environ.get("WT2DCS_TOUCH") or "[]"):  # livery settings: a box of a DCS texture (UV, v from below) in one colour, for what War Thunder has nothing for
            if name == t["name"]:
                H, w_ = out.shape[:2]
                y, x = slice(int((1 - v1) * H), int((1 - v0) * H)), slice(int(u0 * w_), int(u1 * w_))
                at = np.abs(out[y, x] - stock[y, x]).max(2) < 0.016 if bare and stock is not None else np.ones(out[y, x].shape[:2], bool)  # a fourth value: only where DCS's own paint is left
                q = out[y, x]
                q[at] = np.array(colour, np.float32) / 255
                out[y, x] = q
        for old, new, off in json.loads(os.environ.get("WT2DCS_RETINT") or "[]") if stock is not None else []:  # livery settings: where DCS's own paint is left, its base colour becomes the skin's and keeps its shading (the Mi-8's sand on parts War Thunder has nothing for)
            old, new, n = np.array(old, np.float32) / 255, np.array(new, np.float32) / 255, 0
            for y in strips(len(out)):
                k = (stock[y] @ old / (old @ old))[..., None]
                at = (np.abs(out[y] - stock[y]).max(2) < 0.016) & (np.abs(stock[y] - k * old).max(2) < off * np.maximum(k[..., 0], 0.4)) & (k[..., 0] > 0.4) & ~known[y]
                out[y] = np.where(at[..., None], k * new, out[y])
                n += int(at.sum())
            print(f"{t['name']}: {n} texels of DCS's own paint in the skin's colour (retint)", flush=True)
        patches.apply(cfg, t, out, stock, load_rgb)
        pic = scratch(out.shape, np.uint8)
        for y in strips(len(out)):
            pic[y] = np.clip(out[y], 0, 1) * 255 + .5
        save(pic, os.path.join(cfg["out"], t["name"] + ".png"))

    tail, rest = ThreadPoolExecutor(1), []

    def put(L, t, order):  # the texture from its layer, `order` = the groups' ranks per region
        K, O = L.chosen(order)
        filled = pull(O, K)
        for y in strips(L.shape[0], 512):
            O[y] = torch.where(K[y][..., None], O[y], filled[y])
        del filled
        cover = np.zeros(L.shape, bool)
        for gi, g in enumerate(GROUPS):
            pth = os.path.join(cfg["maps"], f"{t['name']}_{g}_map.npz")
            if os.path.exists(pth):
                q_ = np.load(pth); cover.reshape(-1)[q_["px"]] = True
        C = gp.up(cover)
        rim = island_fill(O, K, C)
        print(f"{t['name']}: no paint on {(C & ~K).sum()} texels, {rim} of them at a rim", flush=True)
        if t.get("stock"):
            st = Stock(t["stock"], L.shape)
            island_fallback(O, K, C, st)
            # nothing of WT's there and black in DCS: the inside behind a grille or a gap, not skin
            q = torch.nonzero(gp.open_(C & ~K & (st.t.amax(-1) < 0.12 / st.scale), 5).ravel()).ravel()
            O.view(-1, 3)[q] = st.at(q)
            if len(q):
                print(f"{t['name']}: {len(q)} texels of dark insides left as DCS has them", flush=True)
            del st
        known, out = gp.host(K), scratch(L.shape + (3,))
        for y in strips(L.shape[0], 512):
            out[y] = gp.host(O[y])
        del K, O, C
        gp.trim()
        rest.append(tail.submit(finish, t, out, known, cover))
        if len(rest) > 1:  # two at a time in memory
            rest[-2].result()

    # diffuse candidates per sample
    dcol = scratch((S, len(GROUPS), 3))
    dval = np.zeros((S, len(GROUPS)), bool)
    dcomp = np.full(S, -1, np.int64)
    layers, off, dvalid, early = [], 0, [], []
    for ti, t in enumerate(cfg["textures"]):
        L = Layer(t["name"], cfg["maps"], cfg["tex"], t.get("stock"))
        s = tex_of == ti
        c, v, cp = L.at(texel(suv[s], L.shape))
        dcol[s], dval[s] = c, v
        dcomp[s] = np.where(cp >= 0, cp + off, -1)
        L.off = off
        off += L.ncomp
        dvalid.append(bit_valid(L.bits))
        layers.append(L)
        # Its regions are decided by its own samples unless decals come into play: painted right away, the processor finishes and compresses it
        # while the card is at the next one.
        mine = gp.up(v).gather(1, gp.up(grp[s])[:, None])[:, 0]
        e = torch.cat([(gp.up(c[q]) - gp.up(c[q][np.arange(len(c[q])), grp[s][q]])[:, None]).abs().mean(-1) for q in strips(len(c), 500_000)])
        early.append(gp.host(rank(gp.up(cp).long(), gp.up(dvalid[-1]), torch.where(gp.up(v), e * (gp.up(surf["sal"][tri[s]], torch.float32) * mine)[:, None], MISS))))
        del mine, e, c, v, cp
        print(f"{t['name']}: {L.ncomp} components, shared texels {(popcount(L.mask) >= 2).mean() * 100:.1f}%", flush=True)
        put(L, t, early[-1])
    dvalid = np.concatenate(dvalid)
    gp.trim()
    tval = dval[np.arange(S), grp]  # the sample's own group has a WT colour here
    tgt = dcol[np.arange(S), grp]

    # decal candidates per sample (only decal materials with an in-range decal UV)
    dec = None
    if cfg.get("decal"):
        dec = Layer(cfg["decal"]["name"], cfg["maps"], cfg["tex"], None, min_groups=1)
        dm = np.isin(d["mat"][tri], [names.index(m) for m in cfg["decal"]["materials"] if m in names])
        q1, p_ = d["uv1"], d["p"]
        inr = dm & np.isfinite(uv1).all(1) & ((q1.reshape(len(q1), -1).min(1) > -0.01) & (q1.reshape(len(q1), -1).max(1) < 1.01))[tri]
        # many models park the decal UVs of unmarked triangles in a few collapsed spots: no decal there
        e1, e2 = np.nan_to_num(q1[:, 1] - q1[:, 0]), np.nan_to_num(q1[:, 2] - q1[:, 0])
        uva = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
        pa = np.linalg.norm(np.cross(p_[:, 1] - p_[:, 0], p_[:, 2] - p_[:, 0]), axis=1)
        dens = (uva / np.maximum(pa, 1e-9))[tri]
        del q1, p_, e1, e2
        inr &= dens > 0.1 * np.median(dens[inr]) if inr.any() else inr
        ucol = scratch((S, len(GROUPS), 3))
        uval = np.zeros((S, len(GROUPS)), bool)
        ucomp = np.full(S, -1, np.int64)
        c, v, cp = dec.at(texel(uv1[inr], dec.shape))
        ucol[inr], uval[inr], ucomp[inr] = c, v, cp
        print(f"decal: {dec.ncomp} components; {inr.mean() * 100:.1f}% of samples can take a decal", flush=True)

    # visibility prior (wt2dcs_groups.salience): fin outer faces > tops > sides > bottoms > fin inner faces
    wgt = surf["sal"][tri]

    def err(a, b):
        return np.concatenate([np.abs(a[s] - b[s]).mean(-1) for s in strips(len(a), 500_000)])

    def errors(col):  # what every option (S,G) would be off by, on the card
        return torch.cat([(gp.up(col[s]) - gp.up(tgt[s])[:, None]).abs().mean(-1) for s in strips(S, 500_000)])

    E, V, comp, valid, T, W, grp_ = errors(dcol), gp.up(dval), gp.up(dcomp), gp.up(dvalid), gp.up(tval), gp.up(wgt, torch.float32), gp.up(grp)
    single, on, G = V.to(torch.uint8).argmax(1), torch.zeros(S, dtype=torch.bool, device=gp.DV), len(GROUPS)
    at_ = lambda t, i: t.gather(1, i[:, None])[:, 0]
    if dec is not None:
        # The decal (alpha over the diffuse, its own UV set) fixes the samples the diffuse gets wrong. Where a decal
        # texel belongs to one surface it shows exactly that surface's art, so it is switched on wherever the diffuse
        # errs, decided per 8x8 texel block: each block shows the group losing most to the diffuse, if that gains more
        # than it costs the other surfaces sharing the block. On blocks grow by one block where that is free.
        dy, dx = np.zeros(S, np.int64), np.zeros(S, np.int64)
        dy[inr], dx[inr] = texel(uv1[inr], dec.shape)
        # 8 px blocks held only a handful of samples each, so neighbouring blocks flipped between surfaces at random: dark
        # squares all over the Su-27 fin portraits. Bigger blocks, a real error to repair, and whole patches only (solid()).
        B = 16
        nbw = dec.shape[1] // B
        nbt = (dec.shape[0] // B) * nbw
        bidx = (dy // B) * nbw + dx // B
        live, b, EU, UV = gp.up(inr & tval), gp.up(bidx), errors(ucol), gp.up(uval)
        lb = b[live]
        own = live & at_(UV, grp_)
        blk_g, blk_on = np.zeros(nbt, np.int64), np.zeros(nbt, bool)
    for it in range(4):
        order = rank(comp, valid, torch.where(V, E * (W * (T & ~on))[:, None], MISS))
        dsel = pick(order, comp, V, single)
        off_ = at_(E, dsel)
        if dec is not None:
            e_s = torch.where(T, off_, 0) * W
            loss = total(b[own] * G + grp_[own], e_s[own], (nbt * G,)).view(nbt, G)
            bg = loss.argmax(1)
            g_s = bg[b]
            cost_on = torch.where(at_(UV, g_s), at_(EU, g_s), MISS) * W
            gain = total(lb, (e_s - cost_on)[live], (nbt,))
            n_g = torch.bincount(b[own & (grp_ == g_s)], minlength=nbt)
            blk = (gain > 0) & (n_g >= 6) & (at_(loss, bg) > 20 * n_g.clamp(min=1))
            free = total(lb, cost_on[live], (nbt,)) <= 3 * torch.bincount(lb, minlength=nbt).clamp(min=1)  # turning on costs ~nothing
            grow = gp.dil(blk.view(-1, nbw), 3).ravel() & free & ~blk
            if grow.any():  # a grown block shows its best group: the one most samples there belong to
                bg[grow] = torch.bincount(b[own] * G + grp_[own], minlength=nbt * G).view(nbt, G)[grow].argmax(1)
            blk_on, blk_g = gp.host(blk | grow), gp.host(bg)
            blk_on &= ~contested(gp.host(total(lb, (e_s - cost_on).clamp(min=0)[live], (nbt,))), gp.host(total(lb, (cost_on - e_s).clamp(min=0)[live], (nbt,))), blk_on, nbw)
            blk_on, blk_g = solid(blk_on, blk_g, nbw)
            g_s = gp.up(blk_g).long()[b]
            on = live & gp.up(blk_on)[b] & at_(UV, g_s)
            off_ = torch.where(on, at_(EU, g_s), off_)
        e = gp.host(off_[T])
        wrong = (e > 30).mean() * 100
        print(f"iter {it}: mean colour error {e.mean():.2f}/255, samples off by >30: {wrong:.1f}%, decal on {on.float().mean() * 100:.1f}% of samples", flush=True)
    order, on = gp.host(order), gp.host(on)
    if dec is not None:
        del EU, UV, live, b, lb, own, e_s, loss, cost_on, gain, n_g, blk, free, grow, bg, g_s
    del E, V, comp, valid, T, W, grp_, single, dsel, off_
    gp.trim()
    # baseline for the report: what an arbitrary "last write wins" bake gives (one group per texel, no decal)
    base = np.zeros((S, 3), np.float32)
    for ti, t in enumerate(cfg["textures"]):
        s_ = tex_of == ti
        if t.get("baseline"):
            b_ = np.asarray(Image.open(t["baseline"]).convert("RGB"))
            base[s_] = b_[texel(suv[s_], b_.shape[:2])]
    be = err(base, tgt)[tval]
    rep = dict(samples=int(S), target_samples=int(tval.sum()), error_mean=float(e.mean()), off30_pct=float(wrong),
               baseline_error_mean=float(be.mean()), baseline_off30_pct=float((be > 30).mean() * 100),
               decal_on_pct=float(on.mean() * 100))
    print(json.dumps(rep, indent=1))

    # War Thunder's decals changed which surface a region shows: those textures once more
    for L, t, o in zip(layers, cfg["textures"], early):
        if not np.array_equal(o, order[L.off:L.off + L.ncomp]):
            print(f"{t['name']}: other regions with the decals, painted again", flush=True)
            put(L, t, order[L.off:L.off + L.ncomp])
    [r.result() for r in rest]
    tail.shutdown()
    if dec is not None:
        H, W = dec.shape
        ch = np.where(blk_on, blk_g, -1).astype(np.int8).reshape(-1, nbw)  # per block -> per texel
        ch = np.repeat(np.repeat(ch, B, 0), B, 1)
        assert ch.shape == dec.shape
        valid_px = np.zeros(dec.shape, bool)
        for gi in range(G):
            if dec.oks[gi] is not None:
                valid_px |= (ch == gi) & dec.oks[gi]
        ch[~valid_px] = -1
        rgb = scratch(dec.shape + (3,))
        on_t = ch >= 0
        for gi in range(len(GROUPS)):
            s = ch == gi
            if s.any():
                rgb[s] = dec.cols[gi][s] / 255.0
        fill, rgba = push_pull(rgb, on_t), np.zeros(dec.shape + (4,), np.uint8)
        for y in strips(H):  # bleed colour under alpha 0
            rgba[y][..., :3] = np.clip(np.where(on_t[y][..., None], rgb[y], fill[y]), 0, 1) * 255 + .5
        rgba[..., 3][on_t] = 255
        del fill
        save(rgba, os.path.join(cfg["out"], cfg["decal"]["name"] + ".png"))
        rep["decal_texels_on_pct"] = float(on_t.mean() * 100)
    json.dump(rep, open(os.path.join(cfg["out"], "compose_report.json"), "w"), indent=1)
