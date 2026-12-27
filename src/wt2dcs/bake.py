"""Correspondence maps DCS texel -> WT surface, without Blender: Numba UV rasteriser + Embree rays.

Same meaning as bl_wt2dcs.bake: from each DCS texel start `extrude` m outside along the face normal, shoot back `ray` m,
take the first WT triangle. A map is stored compactly (texel, DCS triangle + barycentrics, WT triangle + barycentrics);
`expand` rebuilds what the painter uses."""
import os
import numpy as np
from . import lattice
import numba as nb
import cv2
VER = 22  # bump when the bake changes
GROUPS = ["LU", "LL", "RU", "RL"]


@nb.njit(cache=True)
def _raster(uv, order, W, H, tri, bary):
    for k in range(len(order)):
        t = order[k]; ax, ay, bx, by, cx, cy = uv[t, 0, 0]*W, (1-uv[t, 0, 1])*H, uv[t, 1, 0]*W, (1-uv[t, 1, 1])*H, uv[t, 2, 0]*W, (1-uv[t, 2, 1])*H
        d = (by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
        if not abs(d) > 1e-12: continue
        x0, x1 = int(np.floor(min(ax, bx, cx)-.5)), int(np.ceil(max(ax, bx, cx)+.5)); y0, y1 = int(np.floor(min(ay, by, cy)-.5)), int(np.ceil(max(ay, by, cy)+.5))
        if x1-x0 > 2*W or y1-y0 > 2*H: continue
        for y in range(y0, y1+1):
            for x in range(x0, x1+1):
                px, py = x+.5, y+.5; a = ((by-cy)*(px-cx)+(cx-bx)*(py-cy))/d; b = ((cy-ay)*(px-cx)+(ax-cx)*(py-cy))/d; c = 1-a-b
                if a >= -1e-6 and b >= -1e-6 and c >= -1e-6:  # texture repeats: wrap the texel
                    q = (y % H)*W+(x % W); tri[q] = t; bary[q, 0] = a; bary[q, 1] = b


def raster(uv, order, W, H):
    tri = np.full(W*H, -1, np.int32); bary = np.zeros((W*H, 2), np.float32); _raster(uv.astype(np.float64), order.astype(np.int64), W, H, tri, bary)
    return tri, bary


@nb.njit(cache=True)
def _thin(uv, tris, W, H, tri, bary):
    n = 0
    for t in tris:
        x, y = uv[t, :, 0]*W, (1-uv[t, :, 1])*H; i, L = 0, -1.
        for e in range(3):
            l = np.hypot(x[(e+1) % 3]-x[e], y[(e+1) % 3]-y[e])
            if l > L: i, L = e, l
        if not L < 2*W: continue
        j, k = (i+1) % 3, (i+2) % 3; m = int(2*L)+2; w = np.zeros(3)
        for s in range(m):
            f = (s+.5)/m; w[k] = .1; w[i] = .9*(1-f); w[j] = .9*f; px, py = int(np.floor((w*x).sum())), int(np.floor((w*y).sum())); q = (py % H)*W+(px % W)
            if tri[q] < 0: tri[q] = t; bary[q, 0] = w[0]; bary[q, 1] = w[1]; n += 1
    return n


def thin(D, uvkey, order, W, H, tri, bary):
    """Surface too narrow in the texture to hold the middle of a texel (the strip between the F/A-18's nose gear doors) found no paint and showed
    what the file has there. Its triangles take the empty texels they run through, the largest first."""
    got = np.bincount(tri[tri >= 0], minlength=len(D["p"])); k = order[got[order] == 0]; p, u = D["p"][k], D[uvkey][k]; a = np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1)/2; g = (a > 5e-6) & np.isfinite(u).all((1, 2)); k = k[g][np.argsort(-a[g], kind="stable")]
    return _thin(D[uvkey].astype(np.float64), k.astype(np.int64), W, H, tri, bary) if len(k) else 0


def fnormal(t):
    n = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]); return n/(np.linalg.norm(n, axis=1, keepdims=True)+1e-12)


def scene(tris):
    from embreex import rtcore_scene as rs
    from embreex.mesh_construction import TriangleMesh
    s = rs.EmbreeScene(); TriangleMesh(s, tris.astype(np.float32)); return s


def shoot(s, o, d, far):
    r = s.run(o.astype(np.float32), d.astype(np.float32), dists=np.full(len(o), far, np.float32), output=1); return r["primID"].astype(np.int64), r["u"], r["v"], r["tfar"]


def surfaces(p, hid=None):
    """Per DCS triangle: fin flag (thin upright sheet: the opposite face lies within 35 cm), surface group, salience.
    The old rule looked at a fixed box behind and above the origin, which only fits the first six jets."""
    vis = np.flatnonzero(~hid) if hid is not None and not hid.all() else np.arange(len(p)); n, c = fnormal(p), p.mean(1); up = (np.abs(n[:, 2]) < .75) & (np.abs(n[:, 1]) > .45); fin = np.zeros(len(p), bool); k = np.flatnonzero(up)
    if len(k):
        S = scene(p[vis]); o = c[k]-n[k]*.004; pr, *_ = shoot(S, o, -n[k], .35); pr = np.where(pr >= 0, vis[np.maximum(pr, 0)], -1); f = (pr >= 0) & (np.abs((n[np.maximum(pr, 0)]*n[k]).sum(1)) > .6); fin[k[f]] = True
        a = np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1)/2; key = np.floor(c/.5).astype(int); _, inv = np.unique(np.c_[key, np.sign(n[:, 1:2])], axis=0, return_inverse=True); inv = inv.ravel()
        share = np.bincount(inv, a*fin)/np.maximum(np.bincount(inv, a*up), 1e-9); fin = up & (share[inv] > .5)
    outer = np.sign(n[:, 1]) == np.sign(c[:, 1]); upper = np.where(fin, outer, n[:, 2] >= 0)
    grp = np.where(c[:, 1] > 0, 0, 2)+np.where(upper, 0, 1); sal = np.where(fin, np.where(outer, 4., 1.), np.where(n[:, 2] > .3, 3., np.where(n[:, 2] < -.3, 1.5, 2.5)))
    return fin, grp.astype(np.int8), sal.astype(np.float32)


def openness(wp, fn, reach=.25, by=None, low=False):
    """Per WT triangle and side: share of 9 rays (normal + 8 at 50 deg) that leave within `reach` without a hit (of `by`: the triangles
    that may block; War Thunder's racks and pylons cover paint that is bare in DCS)."""
    s = scene(wp if by is None else by); a = np.where(np.abs(fn[:, :1]) < .9, [[1., 0, 0]], [[0, 0, 1.]]); u = np.cross(fn, a); u /= np.linalg.norm(u, axis=1, keepdims=True)+1e-12; v = np.cross(fn, u); out = np.zeros((len(wp), 2), np.float32)
    ca, sa = np.cos(np.radians(50)), np.sin(np.radians(50))
    def at(i, c):
        o = np.zeros((len(i), 2), np.float32)
        for k, g in enumerate((1., -1.)):
            for d in [g*fn[i]]+[g*fn[i]*ca+sa*(np.cos(f)*u[i]+np.sin(f)*v[i]) for f in np.radians(np.arange(0, 360, 45))]: o[:, k] += shoot(s, c+d*.002, d, reach)[0] < 0
        return o/9
    out[:] = at(np.arange(len(wp)), wp.mean(1)); mn = out.copy()
    # a triangle wider than a hand: its centre may lie under a small part while the rest is in plain sight (two big ones on the F-14's fin
    # were dropped for that, with half the badge and a digit). The most open of nine points counts.
    e = np.linalg.norm(np.cross(wp[:, 1]-wp[:, 0], wp[:, 2]-wp[:, 0]), axis=1)/2; i = np.flatnonzero((e > .002) & (out.max(1) < .75))
    if len(i):
        for b in [(4, 1, 1), (1, 4, 1), (1, 1, 4), (5, 5, 2), (5, 2, 5), (2, 5, 5), (10, 1, 1), (1, 10, 1), (1, 1, 10)]: q = at(i, np.einsum("k,nkd->nd", np.array(b)/sum(b), wp[i])); out[i] = np.maximum(out[i], q); mn[i] = np.minimum(mn[i], q)
    return (out, mn) if low else out


def open_at(s, p, n, reach=.25):
    """Openness at single points (one side: n)."""
    a = np.where(np.abs(n[:, :1]) < .9, [[1., 0, 0]], [[0, 0, 1.]]); u = np.cross(n, a); u /= np.linalg.norm(u, axis=1, keepdims=True)+1e-12; v = np.cross(n, u); ca, sa = np.cos(np.radians(50)), np.sin(np.radians(50)); o = np.zeros(len(p), np.float32)
    for d in [n]+[n*ca+sa*(np.cos(f)*u+np.sin(f)*v) for f in np.radians(np.arange(0, 360, 45))]: o += shoot(s, p+d*.002, d, reach)[0] < 0
    return o/9


import re
STORE = re.compile(r"pylon|_pod|^pod|launcher|^lau|_lau_|rail|adapter|rack|^prop\d+_|gpu_|litening|sniper|^an_a|_tank|fuel_tank|rocket|missile|bomb|bazooka|gun_?pod|sta(tion)?_?\d|cannon_r\d|210mm|m61_gun|_container|opo212|(^|_)(apu|aku|bdz|mbd3?|dz|etc|jdc\d*a?)(_|\d|$)|(^|_)er_\d", re.I)
POD = re.compile(r"(^|_)pod(_|\d|$)|gun_?pod|bazooka|kopio|kinzal|mercury|a_a49e|cannon_r\d|210mm_tube|suu_23|sppu", re.I)  # hung under the aircraft, never its skin: the F-5E's pylon took the olive of WT's gun pod. Not
#   "fuel_tank": on the F-15E those are taken to be the conformal tanks, which carry the livery.


class WT:
    """The aligned WT model of a pair (only the materials the bake may hit)."""
    def __init__(self, npz, wt_mats, align):
        w = dict(np.load(npz)); names = [str(m) for m in w["mats"]]; grps = [str(g) for g in w["grps"]]; ids = {names.index(m): i for i, m in enumerate(wt_mats) if m in names}
        s = np.flatnonzero(np.isin(w["fmat"], list(ids)) & ~np.array(["_dmg" in g or bool(POD.search(g)) for g in grps])[w["fgrp"]] & ~np.array([bool(POD.search(n)) for n in names])[w["fmat"]])  # by material too: the AV-8B's gun packs shut in the belly above them, and its paint was thrown away
        self.id = np.array([ids[i] for i in w["fmat"][s]], np.int16); v = lattice.place(align, w["v"][w["f"][s]]); v0 = v.astype(np.float32).copy()  # v0: before single parts and edges are moved
        if align.get("drop"):
            r = np.array([re.search(align["drop"][0], g) is not None for g in grps])[w["fgrp"][s]]; k = np.flatnonzero(r); q = v[k].astype(np.float32); sc, n, c, ar = scene(v.astype(np.float32)), fnormal(q), q.mean(1), np.linalg.norm(np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0]), axis=1)
            o = np.maximum(open_at(sc, c, n, 3.), open_at(sc, c, -n, 3.)) > .4; g = w["fgrp"][s][k]; hid = [i for i in np.unique(g) if ar[(g == i) & o].sum() < .1*ar[g == i].sum()]; k = ~np.isin(w["fgrp"][s], hid); s, self.id, v, v0 = s[k], self.id[k], v[k], v0[k]
            if len(align["drop"]) > 2:  # all of it, seen or not: DCS's aircraft has no such part (the L-39C no gun pack)
                k = ~np.array([re.search(align["drop"][0], g) is not None for g in grps])[w["fgrp"][s]]; s, self.id, v, v0 = s[k], self.id[k], v[k], v0[k]
            if align["drop"][1]:  # and no single face that nothing outside can see: four points, both sides
                q = v.astype(np.float32); sc, n, o = scene(q), fnormal(q), np.zeros(len(q), np.float32)
                for m in ((1/3, 1/3, 1/3), (.8, .1, .1), (.1, .8, .1), (.1, .1, .8)): c = sum(a*q[:, i] for i, a in enumerate(m)); o = np.maximum(o, np.maximum(open_at(sc, c, n, 3.), open_at(sc, c, -n, 3.)))
                k = o > .12; s, self.id, v, v0 = s[k], self.id[k], v[k], v0[k]
        for g, m in (align.get("part_xf") or {}).items():
            k = w["fgrp"][s] == grps.index(g); m = np.array(m); v[k] = v[k] @ m[:3, :3].T+m[:3, 3]
        uv, fg = np.concatenate([w["vt"][w["ft"][s]], v0, v], 2), w["fgrp"][s]  # v: single parts moved, edges not yet: as the check images show it
        if align.get("outline"): from . import outline; sh = outline.load(align["outline"]); outline.strangers(sh, v, fg); v, uv, self.id, fg = outline.refine(sh, v, uv, self.id, fg) if sh else (v, uv, self.id, fg)  # edges onto DCS's edges
        for g, box, d, *band in align.get("nudge") or []:  # a patch of one part a little further on (airframes.NUDGE): all of the way behind x = `full`, none in front of `zero`, between two heights; or a belt: none, all, all, none at four x
            k = np.array([re.search(g, q) is not None for q in grps])[fg]; q = v[k]
            if band: s_ = np.interp(q[..., 0], band[0], [0, 1, 1, 0])
            else: full, zero, z0, z1 = box; s_ = np.clip((zero-q[..., 0])/(zero-full), 0, 1)*((q[..., 2] > z0) & (q[..., 2] < z1))
            q = q+s_[..., None]*np.array(d); v = v.copy(); v[k] = q
        self.p, self.uv, self.n, self.grp, self.grps = v, uv, fnormal(v), fg, grps; self._open = None; self.relief = []
        if align.get("relief"): from . import relief; self.relief = relief.load(align["relief"])
        self.poses = [(q, fnormal(q)) for q in (uv[..., 5:].astype(np.float32), uv[..., 2:5].astype(np.float32))]; self.uv = uv[..., :2]
        sm = np.array([bool(STORE.search(m)) for m in wt_mats]); self.store = np.array([bool(STORE.search(g)) for g in grps])[self.grp] | sm[self.id]; self.skin = np.flatnonzero(~self.store); self._ss = 0
    @property
    def skin_scene(self):  # built when first asked for
        if self._ss == 0: self._ss = scene(self.p[self.skin]) if self.store.any() and len(self.skin) else None
        return self._ss
    def rest(self): self._ss, self.ps, self.poses = 0, None, None  # the maps are made: only what expand() needs stays
    def open(self, cache=None):
        if self._open is None:
            q = np.load(cache) if cache and os.path.exists(cache) else None
            if q is None or q.shape != (len(self.p), 4):
                q = np.concatenate(openness(self.p, self.n, by=self.p[self.skin] if len(self.skin) else None, low=True), 1)
                if cache: np.save(cache, q)
            self._open = q[:, :2]; self.mixed = ((q[:, :2] >= .45) & (q[:, 2:] < .45)).any(1)  # partly under something: judged per texel in bake()
        return self._open


def weak(D, sel, uvkey, stretch=5.):
    """Triangles that must not take a texel from others (flag per dump triangle): hidden parts, and specks of surface with a huge UV
    area. The Flankers' wings have such specks across half a square metre of wing texture; every texel there looked for its paint at one
    point and the wing tip came out as streaks."""
    out = D["hid"].copy() if "hid" in D else np.zeros(len(D["p"]), bool); p, u = D["p"][sel], np.nan_to_num(D[uvkey][sel]); a = np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1)/2
    e, f = u[:, 1]-u[:, 0], u[:, 2]-u[:, 0]; b = np.abs(e[:, 0]*f[:, 1]-e[:, 1]*f[:, 0])/2; k = (a > 1e-7) & (b > 1e-10); q = a/np.maximum(b, 1e-12); ok = k & ~out[sel]
    if ok.any(): o = np.argsort(q[ok]); c = np.cumsum(a[ok][o]); med = q[ok][o][np.searchsorted(c, c[-1]/2)]; out[sel] |= (q < med/stretch**2) & (b > 0)
    return out


def shown_texels(D, sel, uvkey, W, H, wk):
    """Texels painted by a triangle that is not `weak` (None if all are fine)."""
    return raster(D[uvkey], sel[~wk[sel]], W, H)[0] >= 0 if wk[sel].any() else None


HINGED = re.compile(r"flap|aileron|flaperon|elev|rudder|slat|lef|tef|canard|pgo|stab|airbrake", re.I)  # as paint.HINGE


def above(s, n, o, up, far=.04, least=.8):
    """The visible skin over points o: up through the undersides of what covers them (a wing skin is two sheets) to the first face that looks
    out, within `far`. Triangle (-1: nothing above) and barycentrics."""
    t, u, v = np.full(len(o), -1, np.int64), np.zeros(len(o), np.float32), np.zeros(len(o), np.float32); at, k = np.zeros(len(o), np.float32), np.arange(len(o))
    for _ in range(4):
        if not len(k): break
        at[k] += .0004; pr, a, b, d = shoot(s, o[k]+up[k]*at[k][:, None], up[k], far); g = (pr >= 0) & (at[k]+d < far); k, pr, a, b, d = k[g], pr[g], a[g], b[g], d[g]; dot = (n[pr]*up[k]).sum(1); f = dot > least; t[k[f]], u[k[f]], v[k[f]] = pr[f], a[f], b[f]; g = dot < -.3; at[k] += d; k = k[g]
    return t, u, v


def bake(D, sel, uvkey, W, H, wt, wscene, extrude=.12, ray=.36, shown=None, wk=None, step=400_000):
    """One map. sel: DCS triangle indices, drawn least salient first so the most visible surface keeps a shared texel. A `weak`
    triangle never takes a texel (`shown`) from a proper one: hidden parts hang elsewhere and find no paint. `step` texels at a time."""
    wk = D.get("hid", np.zeros(len(D["p"]), bool)) if wk is None else wk; hd = wk[sel]; order = sel[np.lexsort((D["sal"][sel], ~hd))]; tri, bary = raster(D[uvkey], order, W, H)
    if shown is not None: tri[(tri >= 0) & wk[np.maximum(tri, 0)] & shown] = -1
    thin(D, uvkey, order[~wk[order]], W, H, tri, bary)
    px = np.flatnonzero(tri >= 0).astype(np.int32); t, b = tri[px], bary[px]; del tri, bary; N = len(px); parts = [slice(a, min(a+step, N)) for a in range(0, N, step)]
    if "scene" not in D: D["scene"] = scene(D["p"][~D["hid"]]) if "hid" in D else scene(D["p"])
    def at(c): q, w = D["p"][t[c]], b[c]; return w[:, :1]*q[:, 0]+w[:, 1:]*q[:, 1]+(1-w.sum(1, keepdims=True))*q[:, 2], D["n"][t[c]]
    pr, u, v, far = np.empty(N, np.int64), np.empty(N, np.float32), np.empty(N, np.float32), np.empty(N, np.float32); turned = np.zeros(N, bool)
    for c in parts:
        pos, n = at(c); r, a1, a2, f1 = shoot(wscene, pos+n*extrude, -n, ray)
        if wt.skin_scene is not None:
            p2, u2, v2, f2 = shoot(wt.skin_scene, pos+n*extrude, -n, ray); g = (p2 >= 0) & (np.abs(f2-extrude) < .06); g[g] = np.abs((wt.n[wt.skin[p2[g]]]*n[g]).sum(1)) > .6
            r[g], a1[g], a2[g], f1[g] = wt.skin[p2[g]], u2[g], v2[g], f2[g]
        # thin parts (rudders, trailing edges): a hit nearer to the opposite DCS face than to this one is the other side's paint
        # (not a face that looks the same way, up to 3 cm down: under the Spitfire's cowling DCS has a second sheet, and a band of 1.3 m2 went through
        # the letters of its name; only for models whose faces look outward)
        look = (wt.n[np.maximum(r, 0)]*n).sum(1); same = (look > .8) & (f1-extrude < .03) if (look[r >= 0] < -.3).sum() < .2*max((r >= 0).sum(), 1) else np.zeros(len(r), bool)
        dp, _, _, th = shoot(D["scene"], pos-n*.003, -n, ray); k = np.flatnonzero((r >= 0) & (dp >= 0) & (f1-extrude > .5*(th+.003)) & ~same)
        if len(k):  # ... unless WT has another surface behind it: then it is the near face of a thinner WT part
            o = pos[k]+n[k]*(extrude-f1[k][:, None]-.002); q2 = shoot(wscene, o, -n[k], .3)[0]; r[k[q2 < 0]] = -1
        k = np.flatnonzero(r >= 0); turned[c.start+k[(wt.n[r[k]]*n[k]).sum(1) < -.3]] = True; pr[c], u[c], v[c], far[c] = r, a1, a2, f1
    # overlapping flaps (the F-14's glove seals): the ray meets the black back of one just before the painted face of the next. In War Thunder
    # backs are not drawn: take the face within 25 mm behind, if this model's faces look outward at all.
    if turned.sum() >= .2*(pr >= 0).sum(): turned[:] = False
    sk = wt.skin if len(wt.skin) else np.arange(len(wt.p)); wt.ps = getattr(wt, "ps", None) or [scene(q[sk]) for q, _ in wt.poses]
    mov = np.array([bool(HINGED.search(g)) for g in wt.grps])[wt.grp]  # the round noses of flaps look forward, not up: for them also straight up (or out, on a fin)
    mixed = getattr(wt, "mixed", None); s = wt.skin_scene or wscene; sure, oi, ov = [], [], []
    for c in parts:
        pos, n = at(c); pr_, u_, v_, far_ = pr[c], u[c], v[c], far[c]; back = np.flatnonzero(turned[c])
        if len(back):
            to, end = far_[back].copy(), far_[back]+.025
            for _ in range(6):  # several backs may lie on each other
                to += .0003; p2, u2, v2, f2 = shoot(wscene, pos[back]+n[back]*(extrude-to[:, None]), -n[back], .025); to += f2; g = (p2 >= 0) & (to < end); face = g.copy(); face[g] = (wt.n[p2[g]]*n[back[g]]).sum(1) > .8
                bk = back[face]; pr_[bk], u_[bk], v_[bk], far_[bk] = p2[face], u2[face], v2[face], to[face]; g &= ~face; back, to, end = back[g], to[g], end[g]
                if not len(back): break
        # What War Thunder hides must not show: the F-14's glove seals overlap, the covered strip is black, and since every flap was moved by itself
        # the order of two of them can turn. Where another face lies up to 40 mm above the hit in the untouched model, take that one.
        kk = np.flatnonzero(pr_ >= 0)
        for (p0, n0), s0 in zip(wt.poses, wt.ps):
            for straight in (False, True):
                k = kk[mov[pr_[kk]]] if straight else kk
                for _ in range(3):
                    if not len(k): break
                    f = pr_[k]; q = p0[f]; o = (1-u_[k]-v_[k])[:, None]*q[:, 0]+u_[k][:, None]*q[:, 1]+v_[k][:, None]*q[:, 2]; d0 = (n0[f]*n[k]).sum(1); up = n0[f]*np.sign(np.where(np.abs(d0) > .3, d0, (wt.n[f]*n[k]).sum(1)))[:, None]  # by the untouched model: moved edges can turn a small face over (the black inside of the F/A-18's rudder gap)
                    if straight: a = np.where(np.abs(up[:, 2]) >= np.abs(up[:, 1]), 2, 1); h = up[np.arange(len(k)), a]; ok = np.abs(h) > .1; k, o, a, h = k[ok], o[ok], a[ok], h[ok]; up = np.zeros((len(k), 3)); up[np.arange(len(k)), a] = np.sign(h)
                    t2, u2, v2 = above(s0, n0[sk], o, up, least=.5 if straight else .8); g = t2 >= 0; k = k[g]; pr_[k], u_[k], v_[k] = sk[t2[g]], u2[g], v2[g]
        if wt.relief:  # raised parts that stand beside each other in the two models
            from . import relief; hp = pos+n*(extrude-far_[:, None]); i, o, dr, right = relief.redirect(wt.relief, pos, np.where((pr_ >= 0)[:, None], hp, 0), pr_ >= 0)
            if len(i): p2, u2, v2, f2 = shoot(s, o, dr, .06); g = p2 >= 0; i = i[g]; pr_[i], u_[i], v_[i] = (wt.skin[p2[g]] if wt.skin_scene is not None else p2[g]), u2[g], v2[g]; right = np.union1d(right, i)
            sure.append(right+c.start)
        if mixed is not None:
            i = np.flatnonzero((pr_ >= 0) & mixed[np.maximum(pr_, 0)]); f = pr_[i]; w0 = (1-u_[i]-v_[i])[:, None]; hp = w0*wt.p[f, 0]+u_[i][:, None]*wt.p[f, 1]+v_[i][:, None]*wt.p[f, 2]; oi.append(i+c.start)
            ov.append(open_at(s, hp, np.where((wt.n[f]*n[i]).sum(1, keepdims=True) >= 0, wt.n[f], -wt.n[f])).astype(np.float16))
    fx = lambda x: np.round(np.clip(x, 0, 1)*65535).astype(np.uint16); cat = lambda l, d: np.concatenate(l).astype(d) if l else np.zeros(0, d)
    return dict(sure=cat(sure, np.int32), oi=cat(oi, np.int32), ov=cat(ov, np.float16), shape=np.array([H, W]), px=px, tri=t, b=fx(b), wt=pr.astype(np.int32), w=np.stack([fx(u), fx(v)], 1))


class Geo:
    """What expand() needs of the two models, on the graphics card."""
    def __init__(self, D, wt, dump, inside=None):
        """wt: the arrays of geo.npz (run.py); inside: pattern for the War Thunder parts that slide under others."""
        from . import gp; import torch
        f = torch.float32; self.p, self.n = gp.up(D["p"], f), gp.up(D["n"], f); self.wp, self.wuv, self.wn, self.id, self.open = (gp.up(wt[k]) for k in ("p", "uv", "n", "id", "open")); self.dump = dump; self.inside = gp.up(np.array([bool(re.search(inside, str(g))) for g in wt["grps"]])[wt["grp"]]) if inside else None


def rim(m, path, margin=16):
    """The bleed margin around the UV islands: (texel, row it repeats: the nearest covered texel's), kept beside the map."""
    f = path[:-4]+".rim.npy"
    if os.path.exists(f) and os.path.getmtime(f) >= os.path.getmtime(path): return np.load(f)
    H, W = (int(x) for x in m["shape"]); px = m["px"]; c = np.ones(H*W, np.uint8); c[px] = 0; d, lab = cv2.distanceTransformWithLabels(c.reshape(H, W), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); g = np.flatnonzero((d <= margin).ravel() & (c > 0)); del d
    src = np.zeros(int(lab.max())+1, np.int32); src[lab.ravel()[px]] = np.arange(len(px), dtype=np.int32); r = np.stack([g.astype(np.int32), src[lab.ravel()[g]]]); np.save(f+".part.npy", r); os.replace(f+".part.npy", f); return r


class Rows:
    """A table read through another: Rows(normals, triangle per row)[rows]."""
    def __init__(self, of, by): self.of, self.by = of, by
    def __getitem__(self, i): return self.of[self.by[i]]


def expand(path, G, step=1_000_000, hits=True):
    """Map file -> what the painter works on, on the graphics card. Images: row (number of the texel's row in the tables; empty texels have the last
    one, all zeros; the bleed margin shares the row of the texel it repeats), cover, fill (with the margin). Tables, one row per covered texel: pos,
    nrm, tri of DCS; hit, wtid, wtpos, wtuv; far = |wtpos-pos|, dot = the two normals' product, lift = how far the hit lies out of the DCS
    surface, open = how open WT's surface is on the side that looks our way, inside, sure, mult (texels with this row); px, at = the texel of a row. `hits`: with wtpos and mult."""
    from . import gp; import torch
    m = np.load(path); m = {k: m[k] for k in m.files}; H, W = (int(x) for x in m["shape"]); n = len(m["px"]); dv = gp.DV; r = rim(m, path); px = gp.up(m["px"]).long(); at = torch.cat([px.int(), px.new_zeros(1).int()]); add = lambda x: torch.cat([gp.up(x).int(), torch.full((1,), -1, dtype=torch.int32, device=dv)]); tri, k = add(m["tri"]), add(m["wt"])
    tab = lambda *s: torch.zeros((n+1,)+s, device=dv); T = dict(pos=tab(3), wtpos=tab(3) if hits else None, wtuv=tab(2), dot=tab(), lift=tab(), far=tab(), open=tab()); ov = torch.full((n+1,), -1., device=dv)
    if "oi" in m and len(m["oi"]): ov[gp.up(m["oi"]).long()] = gp.up(m["ov"], torch.float32)
    sure = torch.zeros(n+1, dtype=torch.bool, device=dv)
    if "sure" in m and len(m["sure"]): sure[gp.up(m["sure"]).long()] = True
    for a in range(0, n, step):
        c = slice(a, min(a+step, n)); mix = lambda A, i, w: (1-w.sum(1, keepdim=True))*A[i, 0]+w[:, :1]*A[i, 1]+w[:, 1:]*A[i, 2]; b = gp.up(m["b"][c].astype(np.int32)).float()/65535; pos = b[:, :1]*G.p[tri[c], 0]+b[:, 1:]*G.p[tri[c], 1]+(1-b.sum(1, keepdim=True))*G.p[tri[c], 2]; nr = G.n[tri[c]]
        i = k[c].clamp(min=0); w = gp.up(m["w"][c].astype(np.int32)).float()/65535; s = sure[c]; wp = torch.where(s[:, None], pos, mix(G.wp, i, w)); wn = torch.where(s[:, None], nr, G.wn[i])  # sure: looked up beside the texel on purpose, no test of distance or direction applies
        d = wp-pos; dot = (wn*nr).sum(-1); o = torch.where(dot >= 0, G.open[i, 0], G.open[i, 1]); o = torch.where(ov[c] >= 0, ov[c], o)
        for x, y in dict(pos=pos, wtpos=wp, wtuv=mix(G.wuv, i, w), dot=dot, lift=(d*nr).sum(-1), far=d.norm(dim=-1), open=torch.where(s, 1., o)).items():
            if T[x] is not None: T[x][c] = y
    del ov
    row = torch.full((H*W,), n, dtype=torch.int32, device=dv); row[px] = torch.arange(n, dtype=torch.int32, device=dv); cover = torch.zeros(H*W, dtype=torch.bool, device=dv); cover[px] = True; fill = cover.clone(); g = gp.up(r[0]).long(); row[g] = gp.up(r[1]); fill[g] = True; h = k >= 0; del g, px; mult = torch.bincount(row, minlength=n+1).to(torch.int16) if hits else None
    return dict(T, row=row.view(H, W), cover=cover.view(H, W), fill=fill.view(H, W), hit=h, wtid=torch.where(h, G.id[k.clamp(min=0)], -1).to(torch.int8), tri=tri, nrm=Rows(G.n, tri), sure=sure if sure.any() else None, inside=None if G.inside is None else G.inside[k.clamp(min=0)] & h, px=at[:-1], at=at, mult=mult, dump=G.dump)


def dcs(npz):
    """The DCS dump with normals, fin flags, groups and salience (cached beside it)."""
    D = dict(np.load(npz)); D["n"] = fnormal(D["p"]); s = npz[:-4]+".surf.npz"
    if os.path.exists(s) and os.path.getmtime(s) > os.path.getmtime(npz): q = np.load(s); D.update(fin=q["fin"], grp=q["grp"], sal=q["sal"])
    else: D["fin"], D["grp"], D["sal"] = surfaces(D["p"], D.get("hid")); np.savez(s, fin=D["fin"], grp=D["grp"], sal=D["sal"])
    return D
