"""Raised parts on thin sheets (aerial fairings, light housings, hinge covers) that stand a few centimetres apart in the two models.

The F/A-18's fin carries black cylinders on an orange fin; DCS's lie 2 cm beside WT's, so rays took black for the fin and orange for the
cylinder, in rags. Here the skin of both models is measured from both sides of every sheet, what stands out of it is marked, and raised
parts that belong together are paired. A DCS texel on a paired part then takes its paint from the WT part, one beside it from the skin beside.


build(D, R, dsel) -> list of sheet sides; redirect(sides, p, hit, ok) -> texels to look up again, with ray origins and directions."""
import numpy as np, cv2
from . import outline as O
VER = 1
RES, WIDE, HIGH, NEAR = .005, .16, .008, .08  # metres: grid, widest part (disk of the opening), least height, furthest pair


def _fit(xy, h):
    A = np.c_[np.ones(len(xy)), xy]; k = np.ones(len(h), bool)
    for _ in range(3): s = np.linalg.lstsq(A[k], h[k], rcond=None)[0]; r = np.abs(h-A @ s); k = r < max(.02, np.quantile(r, .6))
    return s


def _raised(H, V, mid, rim):
    """Height above the skin (morphological opening) and the raised parts, numbered. What reaches the `rim` of the looked-at area is a wall the
    sheet grows out of, what stands higher than 12 cm a pylon or another part."""
    h = np.where(V, H, mid).astype(np.float32); op = cv2.morphologyEx(h, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(WIDE/RES)|1,)*2)); m = cv2.morphologyEx(((h-op > HIGH) & V).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8); top = np.zeros(n); np.maximum.at(top, lab.ravel(), (h-op).ravel()); ok = (st[:, 4]*RES*RES > .0015) & (top > .012) & (top < .12) & (np.bincount(lab[rim & V], minlength=n) == 0); ok[0] = False; new = np.cumsum(ok)*ok; return op, new[lab].astype(np.int32)


def _nearest(m):
    """Per pixel the row and column of the nearest pixel of m, and the distance in metres."""
    d, l = cv2.distanceTransformWithLabels((~m).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); src = np.zeros(l.max()+1, int); src[l[m]] = np.flatnonzero(m.ravel()); i = src[l]; return i // m.shape[1], i % m.shape[1], d*RES


def build(D, R, dsel, log=print, keep=None):
    from . import bake
    rng = np.random.default_rng(5); dt = D["p"][dsel]; wt = R.p[R.skin] if len(R.skin) else R.p; SD, SW = bake.scene(dt), bake.scene(wt); out = []; k3 = np.ones((3, 3), np.uint8)
    for si, (P, w) in enumerate(O.sheets_of(dt, rng)):
        u = np.eye(3)[0] if abs(w[0]) < .8 else np.eye(3)[2]; u = u-w*(u @ w); u /= np.linalg.norm(u); M = np.stack([u, np.cross(w, u), w], 1); c = P.mean(0); q = (P-c) @ M; o = q[:, :2].min(0)-.3; sz = q[:, :2].max(0)+.3-o; sh = tuple(int(np.ceil(s/RES)) for s in sz[::-1]); hs = tuple(int(np.ceil(s/O.HG))+1 for s in sz[::-1]); lo, hi, away = O._height(q[:, :2], q[:, 2], hs, o)
        big = lambda a: cv2.resize(a.astype(np.float32), (hs[1]*int(O.HG/RES), hs[0]*int(O.HG/RES)), interpolation=cv2.INTER_NEAREST)[:sh[0], :sh[1]]; near = big(away) < .16; rim = cv2.dilate((~near).astype(np.uint8), k3, iterations=2) > 0; yy, xx = np.nonzero(near); xy = np.c_[xx+.5, yy+.5]*RES+o; H = {}
        for s in (1, -1):
            z0 = (big(hi)[near] if s > 0 else -big(lo)[near])+.12; org = c+np.c_[xy, s*z0] @ M.T; dr = np.broadcast_to(-s*w, org.shape)
            for who, S in (("D", SD), ("W", SW)):
                pr, _, _, far = bake.shoot(S, org, dr, .30); h = np.full(sh, np.nan, np.float32); h[yy, xx] = np.where(pr >= 0, z0-far, np.nan); H[who, s] = h
        if np.isfinite(H["D", 1]).sum()*RES*RES < .8: continue
        for s in (1, -1):
            side = {}
            for who in "DW":
                a, b = H[who, s], -H[who, -s]; va, vb = np.isfinite(a), np.isfinite(b)
                if va.sum() < 400 or vb.sum() < 400: break
                gy, gx = np.mgrid[:sh[0], :sh[1]]; f = lambda v, h: _fit(np.c_[gx[v], gy[v]][::7], h[v][::7]); m = (f(va, a)+f(vb, b))/2; mid = m[0]+m[1]*gx+m[2]*gy; op, lab = _raised(a, va, mid, rim); side[who] = (a, va, op, lab)
            if len(side) < 2: continue
            (hd, vd, od, ld), (hw, vw, ow, lw) = side["D"], side["W"]; nd, nw = ld.max()+1, lw.max()+1
            if nd < 2 or nw < 2: continue
            gd, gw = cv2.dilate((ld > 0).astype(np.uint8), k3, iterations=int(.02/RES)) > 0, None; ad, aw = np.bincount(ld.ravel(), minlength=nd), np.bincount(lw.ravel(), minlength=nw); md, mw = np.zeros(sh, bool), np.zeros(sh, bool); pairs = 0
            for i in range(1, nd):
                e = ld == i; near_ = cv2.dilate(e.astype(np.uint8), k3, iterations=int(.025/RES)) > 0; js = np.bincount(lw[near_], minlength=nw); js[0] = 0; js = [j for j in np.flatnonzero(js) if js[j] > .4*min(aw[j], ad[i])]
                if not js or not .33 < sum(aw[j] for j in js)/ad[i] < 3: continue
                f = np.isin(lw, js)
                if (e & f).sum() < .45*(e | f).sum(): continue
                md |= e; mw |= f; pairs += 1
            if not pairs: continue
            md2, mw2 = cv2.dilate(md.astype(np.uint8), k3) > 0, cv2.dilate(mw.astype(np.uint8), k3, iterations=2) > 0; core = cv2.erode(mw.astype(np.uint8), k3) > 0; core = core if core.any() else mw; free = vw & ~mw2
            iy, ix, di = _nearest(core); fy, fx, df = _nearest(free) if free.any() else (iy, ix, np.full(sh, 9.)); ty, tx = np.where(md2, iy, fy), np.where(md2, ix, fx); far = np.where(md2, di, df); go = far < NEAR
            off = np.median(di[md])*1000; diff = (md ^ mw).sum()*RES*RES*1e4; log("  sheet %2d side %+d at %s: %d raised parts in DCS, %d in WT, %d paired (%.0f cm2), %.0f cm2 of them out of place" % (si, s, np.round(c, 1).tolist(), nd-1, nw-1, pairs, md.sum()*RES*RES*1e4, diff))
            if keep is not None: keep.append((si, s, ld > 0, lw > 0, md, mw))
            out.append(dict(M=M, c=c, o=o, s=np.int64(s), od=od.astype(np.float32), hd=np.nan_to_num(hd, nan=-9).astype(np.float32), ow=ow.astype(np.float32), hw=np.nan_to_num(hw, nan=-9).astype(np.float32), md=md2, mw=mw2, ty=np.where(go, ty, -1).astype(np.int16), tx=tx.astype(np.int16)))
    return out


def redirect(sides, p, hit, ok):
    """p: texel positions, hit: where their rays struck WT (ok: they did). Returns indices of the texels whose hit is of the wrong kind, ray origins, directions;
    then the texels of paired parts whose hit is right already."""
    I, A, B, K = [], [], [], []
    for z in sides:
        s, sh = int(z["s"]), z["md"].shape; at = lambda q: ((q[:, :2]-z["o"])/RES).astype(int); inside = lambda g: (g[:, 0] >= 0) & (g[:, 1] >= 0) & (g[:, 0] < sh[1]) & (g[:, 1] < sh[0])
        q = (p-z["c"]) @ z["M"]; k = np.flatnonzero(inside((q[:, :2]-z["o"])/RES)); g = at(q[k]); r = z["md"] | z["mw"]; e = r[g[:, 1], g[:, 0]]; k, g = k[e], g[e]
        if not len(k): continue
        h = q[k, 2]*s; e = (h < z["hd"][g[:, 1], g[:, 0]]+.004) & (h > z["od"][g[:, 1], g[:, 0]]-.02); k, g, h = k[e], g[e], h[e]; on = z["md"][g[:, 1], g[:, 0]] & (h-z["od"][g[:, 1], g[:, 0]] > .004)
        v = (hit[k]-z["c"]) @ z["M"]; gh = at(v); b = inside((v[:, :2]-z["o"])/RES) & ok[k]; gh = np.where(b[:, None], gh, 0); hon = b & z["mw"][gh[:, 1], gh[:, 0]] & (v[:, 2]*s-z["ow"][gh[:, 1], gh[:, 0]] > .004)
        K.append(k[on & hon])
        # beside a DCS part `ty, tx` lead to the skin; on the ring around it a texel of the skin keeps its own hit
        t = (on != hon) & (z["ty"][g[:, 1], g[:, 0]] >= 0) & (on | ~z["md"][g[:, 1], g[:, 0]]); k, g = k[t], g[t]; y, x = z["ty"][g[:, 1], g[:, 0]].astype(int), z["tx"][g[:, 1], g[:, 0]].astype(int)
        I.append(k); A.append(z["c"]+np.c_[(x+.5)*RES+z["o"][0], (y+.5)*RES+z["o"][1], s*(z["hw"][y, x]+.02)] @ z["M"].T); B.append(np.broadcast_to(-s*z["M"][:, 2], (len(k), 3)))
    if not I: return np.zeros(0, int), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, int)
    I, A, B = np.concatenate(I), np.concatenate(A), np.concatenate(B); I, f = np.unique(I, return_index=True); return I, A[f], B[f], np.setdiff1d(np.concatenate(K), I)


save = O.save


def load(path):
    z = np.load(path); return [{k: z[f"{k}{i}"] for k in ("M", "c", "o", "s", "od", "hd", "ow", "hw", "md", "mw", "ty", "tx")} for i in range(int(z["n"]))]
