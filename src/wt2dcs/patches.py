"""Corrections on a finished texture, per aircraft (airframes.py: `tint`, `flat`) or per livery (livery settings: WT2DCS_TINT, WT2DCS_FLAT).

tint [texture, part, [r, g, b]]     : a part in one colour; DCS's own shading and dark openings stay. For what War Thunder has in another pose or not at all
                                      (propeller blades, pylons).
flat [texture, part, view, (side, how)]: a part takes the colour War Thunder shows at the same place when looked at from `view` (left, right, top, bottom), or
                                      with "near" the colour of the nearest War Thunder surface. For covers and grooves DCS has in depth and War Thunder
                                      only painted. side "L"/"R": only faces of that side, where both sides share texels; how "lighter": only
                                      where War Thunder is lighter than what came out (dark grooves).
`part`: a pattern for DCS object names, or a box [u0, v0, u1, v1] (v from below)."""
import json, os, re
import cv2, numpy as np

LOOK = {"left": (0, -1, 0), "right": (0, 1, 0), "top": (0, 0, -1), "bottom": (0, 0, 1)}  # as in render.VIEWS


def faces(d, t, part, side=None):
    """Numbers of the seen DCS triangles of texture `t` that belong to `part`; UV moved into 0..1."""
    names = [str(m) for m in d["mats"]]
    k = np.isin(d["mat"], [names.index(m) for m in t["materials"] if m in names])
    if "hid" in d:
        k &= ~d["hid"]
    uv = np.nan_to_num(d["uv"], nan=-9.0)
    uv = uv - np.floor(uv.mean(1, keepdims=True))
    if isinstance(part, str):
        k &= np.array([bool(re.search(part, str(n))) for n in d["objs"]])[d["obj"]]
    else:
        u0, v0, u1, v1 = part
        k &= (uv.min(1) >= (u0, v0)).all(1) & (uv.max(1) <= (u1, v1)).all(1)
    if side:
        y = d["p"][:, :, 1].mean(1)
        k &= y > 0 if side == "L" else y < 0  # +y is the left side
    return np.flatnonzero(k), uv


def _outward(d):
    """1 where the triangles' own normals look outward, -1 where the model is wound the other way (upper faces lie higher than lower ones)."""
    if "_out" not in d:
        p = d["p"][~d["hid"]] if "hid" in d else d["p"]
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 2]
        z = p[:, :, 2].mean(1)
        d["_out"] = 1.0 if (n * (z - np.average(z, weights=np.abs(n) + 1e-12))).sum() > 0 else -1.0
    return d["_out"]


def texels(uv, shape):
    """Texels (rows, columns) of the triangles, the triangle of each and its weights there; a rim of one texel comes along."""
    H, W = shape
    own = np.full(shape, -1, np.int32)
    for i, q in enumerate(uv):
        pts = np.round(np.stack([q[:, 0] * W, (1 - q[:, 1]) * H], 1) * 16).astype(np.int32)
        cv2.fillConvexPoly(own, pts, i, shift=4)
    y, x = np.nonzero(own >= 0)
    f = own[y, x]
    p = np.stack([(x + .5) / W, 1 - (y + .5) / H], 1)
    a, b, c = uv[f, 0], uv[f, 1], uv[f, 2]
    cr = lambda m, n: m[:, 0] * n[:, 1] - m[:, 1] * n[:, 0]
    area = cr(b - a, c - a)
    area = np.where(np.abs(area) < 1e-14, 1e-14, area)
    w1, w2 = cr(p - a, c - a) / area, cr(b - a, p - a) / area
    w = np.clip(np.stack([1 - w1 - w2, w1, w2], 1), 0, 1)
    return y, x, f, w / w.sum(1, keepdims=True)


def tint(cfg, t, out, stock, d, jobs):
    for name, part, colour in jobs:
        if name != t["name"] or stock is None:
            continue
        k, uv = faces(d, t, part)
        if not len(k):
            print(f"{name}: tint found no part {part}", flush=True)
            continue
        m = np.zeros(out.shape[:2], np.uint8)
        y, x, *_ = texels(uv[k], out.shape[:2])
        m[y, x] = 1
        m = cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0
        L = np.asarray(stock[m]).mean(1)
        s = np.clip(L / max(float(np.median(L)), 1e-3), 0, 1.25)[:, None]
        out[m] = np.clip(np.array(colour, np.float32) / 255 * s, 0, 1)
        print(f"{name}: {int(m.sum())} texels in one colour (tint {part})", flush=True)


_MESH = {}


def wt_colours(cfg, P, view, load):
    """War Thunder's colour for the points P: what is seen there from `view`, or the nearest surface. Second: where there is one."""
    import warp as wp
    if not _MESH:
        g = np.load(os.path.join(os.path.dirname(cfg["maps"]), "geo.npz"))
        k = np.isin(g["id"], [int(i) for i, f in cfg["tex"].items() if f != "stock"])  # only what the livery paints
        p = g["p"][k].astype(np.float32)
        _MESH.update(uv=g["uv"][k], id=g["id"][k], mesh=wp.Mesh(wp.array(p.reshape(-1, 3), dtype=wp.vec3, device="cpu"), wp.array(np.arange(len(p) * 3, dtype=np.int32), device="cpu")))
    f, u, v = wp.zeros(len(P), dtype=wp.int32, device="cpu"), wp.zeros(len(P), device="cpu"), wp.zeros(len(P), device="cpu")
    q = wp.array(P.astype(np.float32), dtype=wp.vec3, device="cpu")
    if view == "near":
        wp.launch(_near, len(P), [_MESH["mesh"].id, q], [f, u, v], device="cpu")
    else:
        wp.launch(_seen, len(P), [_MESH["mesh"].id, q, wp.vec3(*map(float, LOOK[view]))], [f, u, v], device="cpu")
    f, w = f.numpy(), np.stack([u.numpy(), v.numpy()], 1)
    ok = f >= 0
    uv = (_MESH["uv"][f] * np.concatenate([w, 1 - w.sum(1, keepdims=True)], 1)[:, :, None]).sum(1)
    col = np.zeros((len(P), 3), np.float32)
    for i in np.unique(_MESH["id"][f[ok]]):
        s = ok & (_MESH["id"][f] == i)
        a = load(cfg["tex"][str(i)])
        H, W = a.shape[:2]
        c = cv2.remap(a, ((uv[s, 0] % 1) * W - .5).astype(np.float32)[None], ((1 - uv[s, 1] % 1) * H - .5).astype(np.float32)[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) if s.sum() < 32000 else a[((1 - uv[s, 1] % 1) * H).astype(int) % H, ((uv[s, 0] % 1) * W).astype(int) % W][None]
        col[s] = c[0]
    return col, ok


def flat(cfg, t, out, d, jobs, load):
    for name, part, view, *side in jobs:
        if name != t["name"]:
            continue
        k, uv = faces(d, t, part, side[0] if side else None)
        if view != "near" and len(k):  # faces that look that way
            n = np.cross(d["p"][k, 1] - d["p"][k, 0], d["p"][k, 2] - d["p"][k, 0])
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            k = k[n @ np.array(LOOK[view], float) * _outward(d) < (-.05 if side[1:] == ["lighter"] else -.3)]
        if not len(k):
            print(f"{name}: flat found no part {part}", flush=True)
            continue
        y, x, f, w = texels(uv[k], out.shape[:2])
        P = (d["p"][k][f] * w[:, :, None]).sum(1)
        col, ok = wt_colours(cfg, P, view, load)
        if side[1:] == ["lighter"]:
            for a in (0, 1):  # War Thunder's own hairline may lie just there: the lightest of the places 15 mm around
                for m in (-.015, .015):
                    c2, o2 = wt_colours(cfg, P + np.eye(3)[a] * m, view, load)
                    up = o2 & (~ok | (c2.mean(1) > col.mean(1)))
                    col[up], ok = c2[up], ok | o2
            ok &= col.mean(1) > out[y, x].mean(1) + .08
        new = np.zeros(out.shape[:2], np.uint8)
        new[y[ok], x[ok]] = 1
        out[y[ok], x[ok]] = col[ok]
        rim = (cv2.dilate(new, np.ones((5, 5), np.uint8)) > 0) & (new == 0)  # two texels around, for the small mip levels
        ry, rx = np.nonzero(rim)
        if len(ry):
            _, lab = cv2.distanceTransformWithLabels(1 - new, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            at = np.zeros(lab.max() + 1, np.int64)
            at[lab[new > 0]] = np.flatnonzero(new)
            free = ~shown(d, t, out.shape[:2], k)[ry, rx]  # not over a neighbour's paint
            out[ry[free], rx[free]] = out.reshape(-1, 3)[at[lab[ry[free], rx[free]]]]
        print(f"{name}: {int(ok.sum())} of {len(ok)} texels as seen from {view} (flat {part})", flush=True)


def shown(d, t, shape, but):
    """Texels of texture `t` that other seen faces use."""
    k, uv = faces(d, t, "")
    m = np.zeros(shape, bool)
    y, x, *_ = texels(uv[np.setdiff1d(k, but)], shape)
    m[y, x] = True
    return m


def apply(cfg, t, out, stock, load):
    J = lambda key: (cfg.get(key) or []) + json.loads(os.environ.get("WT2DCS_" + key.upper()) or "[]")
    ti, fl = J("tint"), J("flat")
    if not any(j[0] == t["name"] for j in ti + fl):
        return
    d = np.load(cfg["dump"])
    d = {x: d[x] for x in ("mats", "mat", "uv", "p", "obj", "objs", "hid") if x in d}
    flat(cfg, t, out, d, fl, load)
    tint(cfg, t, out, stock, d, ti)


try:
    import warp as wp
    wp.config.quiet = True

    @wp.kernel
    def _seen(m: wp.uint64, q: wp.array(dtype=wp.vec3), look: wp.vec3, f: wp.array(dtype=wp.int32), u: wp.array(dtype=wp.float32), v: wp.array(dtype=wp.float32)):
        i = wp.tid()
        r = wp.mesh_query_ray(m, q[i] - look * 3.0, look, 6.0)
        f[i] = r.face if r.result else -1
        u[i] = r.u
        v[i] = r.v

    @wp.kernel
    def _near(m: wp.uint64, q: wp.array(dtype=wp.vec3), f: wp.array(dtype=wp.int32), u: wp.array(dtype=wp.float32), v: wp.array(dtype=wp.float32)):
        i = wp.tid()
        r = wp.mesh_query_point_no_sign(m, q[i], 0.5)
        f[i] = r.face if r.result else -1
        u[i] = r.u
        v[i] = r.v
except ImportError:
    pass
