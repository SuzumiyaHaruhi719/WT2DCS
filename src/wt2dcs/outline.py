"""Bring the outlines of thin parts together: fins, wings, tailplanes, flaps, ventral fins.

After the similarity, the lattice warp and the part fits the flat sides agree within millimetres, but the outlines may not: DCS's F-14
fin cap is 5 cm higher, its F-16 ventral fin 12 cm longer, its AV-8B flap shorter. Paint was then carried past WT's edge by filling, and
a white edge line came to lie a hand's breadth inside the DCS edge. Here every thin sheet of the DCS model is laid in its own plane, the
free edges of both models are drawn there, and WT's edge is moved onto DCS's. The shift in between is as even as the edges allow
(Poisson equation), so pictures keep their shape, and edge lines, tips and trailing edges end where the DCS part ends.


build(D, R) -> list of sheets; move(sheets, p) -> shifts of points; refine(sheets, p, uv, *per triangle) -> finer, moved triangles."""
import numpy as np, cv2
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
VER = 9
RES, HG = .005, .05  # metres per pixel: outline masks, height field
REACH = .35  # no edge is moved further


def _sample(t, n, rng):
    c = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]); a = np.linalg.norm(c, axis=1); k = rng.choice(len(t), n, p=a/a.sum()); s, r = np.sqrt(rng.random(n))[:, None], rng.random(n)[:, None]
    return t[k, 0]*(1-s)+t[k, 1]*s*(1-r)+t[k, 2]*s*r, c[k]/(a[k, None]+1e-12), a.sum()/2


def sheets_of(t, rng, thick=.35, per=320):
    """Thin sheets of a triangle soup: lists of points with their normals (points whose back face lies within `thick`, joined to
    neighbours that look the same way)."""
    from . import bake
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    a = np.linalg.norm(np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]), axis=1).sum()/2; p, n, _ = _sample(t, int(np.clip(a*per, 40000, 400000)), rng); fn = bake.fnormal(t); S = bake.scene(t)
    h, _, _, far = bake.shoot(S, p-n*.003, -n, thick); ok = (h >= 0) & (np.abs((fn[np.maximum(h, 0)]*n).sum(1)) > .5); p, n = p[ok], n[ok]; dens = a/max(len(ok), 1)
    e = cKDTree(p).query_pairs(max(.06, 2.2*np.sqrt(dens)), output_type="ndarray"); e = e[np.abs((n[e[:, 0]]*n[e[:, 1]]).sum(1)) > .95]; lab = connected_components(coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), shape=(len(p),)*2), directed=False)[1]; out = []
    for i in np.flatnonzero(np.bincount(lab)*dens > .12):
        k = lab == i; ev, E = np.linalg.eigh(n[k].T @ n[k]/k.sum())
        if ev[2] > .85: out.append((p[k], E[:, 2]))  # else a tube or a nose
    return sorted(out, key=lambda s: -len(s[0]))


def _draw(q, shape, o):
    m = np.zeros(shape, np.uint8)
    for t in np.round((q-o)/RES*16).astype(np.int32): cv2.fillConvexPoly(m, t, 1, shift=4)
    return m > 0


def _disk(r): k = 2*int(round(r/RES))+1; return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _height(q, h, shape, o):
    """Lowest and highest point per cell of the height field, empty cells from the nearest full one."""
    lo, hi = np.full(shape, np.inf), np.full(shape, -np.inf); i = np.clip(((q-o)/HG).astype(int), 0, np.array(shape)[::-1]-1); np.minimum.at(lo, (i[:, 1], i[:, 0]), h); np.maximum.at(hi, (i[:, 1], i[:, 0]), h)
    e = ~np.isfinite(lo); d, l = cv2.distanceTransformWithLabels(e.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); src = np.zeros(l.max()+1, int); src[l[~e]] = np.flatnonzero(~e.ravel()); lo, hi = lo.ravel()[src[l]], hi.ravel()[src[l]]
    k = np.ones((3, 3)); return cv2.erode(lo, k), cv2.dilate(hi, k), d*HG


def _edge(m, al, o):
    """Outline of a mask, about one point per cm: per closed contour the points, outward directions, and whether nothing of the aircraft goes on there."""
    b = cv2.GaussianBlur(m.astype(np.float32), (0, 0), .02/RES); gx, gy = cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1); out = []
    for c in cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        c = c[::2, 0]
        if len(c)*2*RES < .5: continue
        e = -np.stack([gx[c[:, 1], c[:, 0]], gy[c[:, 1], c[:, 0]]], 1); e /= np.linalg.norm(e, axis=1, keepdims=True)+1e-9; free = np.ones(len(c), bool)
        for s in (.02, .035, .05): q = np.round(c+e*s/RES).astype(int); free &= ~al[np.clip(q[:, 1], 0, m.shape[0]-1), np.clip(q[:, 0], 0, m.shape[1]-1)]
        out.append((c*RES+o, e, free))
    return out


def _match(wt, dc, steps=60, lam=.12):
    """Shift per point of WT's outline onto DCS's: nearest edge that faces the same way, smoothed along the outline, coarse to fine.
    A DCS edge takes the WT edge nearest to it only (WT has lines of its own near the roots); points without a partner go with their
    neighbours. Returns the shifts, which points found a partner, and the share of DCS's edge that got one."""
    X = np.concatenate([c[0][c[2]] for c in dc] or [np.zeros((0, 2))]); E = np.concatenate([c[1][c[2]] for c in dc] or [np.zeros((0, 2))]); D, K = [], []; Y, F = np.concatenate([c[0][c[2]] for c in wt] or [np.zeros((0, 2))]), np.concatenate([c[1][c[2]] for c in wt] or [np.zeros((0, 2))])
    if len(X) < 20 or len(Y) < 20: return None
    T = cKDTree(np.c_[X, E*lam]); r, j = cKDTree(np.c_[Y, F*lam]).query(np.c_[X, E*lam], distance_upper_bound=REACH); ok = np.isfinite(r); j = np.minimum(j, len(Y)-1); ok &= (F[j]*E).sum(1) > .6; own = np.where(ok, np.abs(((Y[j]-X)*E).sum(1))*1.35+.015, -1.)
    for p, e, free in wt:
        d = np.zeros_like(p); sp = 2*RES*1.15; g = lambda a, s: gaussian_filter1d(a, min(s/sp, len(p)/6), axis=0, mode="wrap")
        for s in np.geomspace(.5, .03, steps):
            q = p+d; r, j = T.query(np.c_[q, e*lam], distance_upper_bound=REACH); k = np.isfinite(r) & free; j = np.minimum(j, len(X)-1); k &= ((E[j]*e).sum(1) > .6) & (np.abs(((p-X[j])*E[j]).sum(1)) <= own[j]); v = X[j]-q; nv = (v*E[j]).sum(1, keepdims=True)*E[j]; conf = np.where(k, 1., .06)
            t = np.where(k[:, None], d+nv+.15*(v-nv), d*np.where(free, 1., .96)[:, None]); d = g(t*conf[:, None], s)/g(conf, s)[:, None]
        L = np.linalg.norm(d, axis=1, keepdims=True); D.append(d*np.minimum(1, REACH/np.maximum(L, 1e-9))); K.append(k)
    return D, K, float(ok.mean())


def _runs(k, least):
    """Of a closed row of flags, those in unbroken runs of at least `least` points (gaps of three do not count)."""
    if k.all() or not k.any(): return k
    a = int(np.flatnonzero(~k)[0]); q = np.roll(k, -a); q = cv2.morphologyEx(q.astype(np.uint8)[None], cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))[0] > 0; e = np.flatnonzero(np.diff(np.r_[0, q.astype(int), 0])); o = np.zeros(len(k), bool)
    for x, y in zip(e[::2], e[1::2]):
        if y-x >= least: o[x:y] = True
    return np.roll(o, a) & k


def _spread(m, cs, D, hit, zero, o, g, soft=.08):
    """Shift field on a grid of `g` metres: a thin plate held where the outline has a partner, at rest where the skin runs on smoothly into the
    fuselage (`zero`). A plate stays even between its edges (a field that died away inside slanted the lettering on the F-16's ventral fin)
    and irons out what is shorter than `soft` metres (ripples in the walkway line). Where neighbouring points pull against each other
    and the sheet would fold, those points let go."""
    from scipy.sparse import coo_matrix, diags, vstack
    from scipy.sparse.linalg import splu
    sh = (int(np.ceil(m.shape[0]*RES/g))+1, int(np.ceil(m.shape[1]*RES/g))+1); G = cv2.resize(m.astype(np.float32), (int(m.shape[1]*RES/g), int(m.shape[0]*RES/g)), interpolation=cv2.INTER_AREA) > .3; I = np.zeros(sh, bool); I[:G.shape[0], :G.shape[1]] = G
    fz = np.concatenate(zero); h = np.concatenate(hit) | fz; p, d = np.concatenate([c[0] for c in cs])[h], np.where(fz[:, None], 0, np.concatenate(D))[h]; i = np.clip(np.round((p-o)/g-.5).astype(int), 0, np.array(sh)[::-1]-1); f = i[:, 1]*sh[1]+i[:, 0]; I.ravel()[f] = True; n = np.bincount(f, minlength=I.size); fx = n > 0; val = np.stack([np.bincount(f, d[:, a], I.size)/np.maximum(n, 1) for a in (0, 1)], 1)
    ix = np.full(I.size, -1); u = np.flatnonzero(I.ravel()); ix[u] = np.arange(len(u)); X = ix.reshape(sh); R = []
    for off, cf in (([(0, 0), (0, 1), (0, 2)], (1, -2, 1)), ([(0, 0), (1, 0), (2, 0)], (1, -2, 1)), ([(0, 0), (0, 1), (1, 0), (1, 1)], (1.414, -1.414, -1.414, 1.414))):
        a, b = max(q[0] for q in off), max(q[1] for q in off); T = np.stack([X[y:sh[0]-a+y, x:sh[1]-b+x].ravel() for y, x in off], 1); T = T[(T >= 0).all(1)]; R.append(coo_matrix((np.tile(cf, len(T)), (np.repeat(np.arange(len(T)), len(off)), T.ravel())), shape=(len(T), len(u))))
    R = vstack(R).tocsc(); K = (R.T @ R)*(soft/g)**3+diags(np.full(len(u), 1e-5)); inner = cv2.erode(I.astype(np.uint8), np.ones((3, 3))) > 0
    for _ in range(6):
        w = fx[u].astype(float); F = np.zeros(sh+(2,)); F[I] = splu((K+diags(w)).tocsc()).solve(val[u]*w[:, None]); gy = [np.gradient(F[..., a], g) for a in (0, 1)]; det = (1+gy[0][1])*(1+gy[1][0])-gy[0][0]*gy[1][1]; fold = inner & (det < .45)
        if fold.sum() <= 2: break
        z = (cv2.dilate(fold.astype(np.uint8), np.ones((9, 9))) > 0).ravel() & fx
        if not z.any(): break
        fx &= ~z
    dist, l = cv2.distanceTransformWithLabels((~I).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); src = np.zeros(l.max()+1, int); src[l[I]] = np.flatnonzero(I.ravel()); F = F.reshape(-1, 2)[src[l]]
    def away(pts):
        a = np.ones(sh, np.uint8); q = np.clip(np.round((pts-o)/g-.5).astype(int), 0, np.array(sh)[::-1]-1); a[q[:, 1], q[:, 0]] = 0; return cv2.distanceTransform(a, cv2.DIST_L2, 5)*g if len(q) else np.full(sh, 9., np.float32)
    edge, root = away(np.concatenate([c[0][c[2]] for c in cs])), away(np.concatenate([c[0][~c[2]] for c in cs]))  # distance from the free edges, from the roots
    out = dist*g; return F, np.where(edge < out+2*g, np.clip((.12-out)/.07, 0, 1), np.clip((.03-out)/.02, 0, 1)), edge, root, float(np.quantile(det[inner], .005)) if inner.any() else 1., float(fx.sum()/max((n > 0).sum(), 1))


def build(D, R, dsel, log=print, keep=None):
    """D: DCS dump, dsel: its painted, visible triangles; R: the placed WT model (bake.WT). Returns the sheets that need moving."""
    rng = np.random.default_rng(5); vis = ~D["hid"]; dt, da, wt = D["p"][dsel], D["p"][vis], R.p[R.skin] if len(R.skin) else R.p; nrm = lambda t: (lambda c: c/(np.linalg.norm(c, axis=1, keepdims=True)+1e-12))(np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])); nd, nw = nrm(dt), nrm(wt); out = []; ap, an, _ = _sample(dt, 250000, rng); ta = cKDTree(ap)
    for si, (P, w) in enumerate(sheets_of(dt, rng)):
        u = np.eye(3)[0] if abs(w[0]) < .8 else np.eye(3)[2]; u = u-w*(u @ w); u /= np.linalg.norm(u); M = np.stack([u, np.cross(w, u), w], 1); c = P.mean(0); q = (P-c) @ M; o = q[:, :2].min(0)-.5; sz = q[:, :2].max(0)+.5-o; shape = tuple(int(np.ceil(s/RES)) for s in sz[::-1]); hs = tuple(int(np.ceil(s/HG))+1 for s in sz[::-1]); lo, hi, away = _height(q[:, :2], q[:, 2], hs, o)
        def pick(t, n, near, dw, flat):
            x = (t-c) @ M; m = x.mean(1); i = np.floor((m[:, :2]-o)/HG).astype(int); k = ((i >= 0) & (i < np.array(hs)[::-1])).all(1); i = np.clip(i, 0, np.array(hs)[::-1]-1); l, h, a = (z[i[:, 1], i[:, 0]] for z in (lo, hi, away)); k &= a < near
            k &= (x[..., 2].max(1) > l-dw) & (x[..., 2].min(1) < h+dw)
            if flat: k &= (np.abs(n @ w) > flat) & (m[:, 2] > l-dw) & (m[:, 2] < h+dw)
            return np.flatnonzero(k), x
        kd, xd = pick(dt, nd, .12, .05, .25); kd7, _ = pick(dt, nd, .06, .05, .75); ka, xa = pick(da, None, .5, .08, 0); kw, xw = pick(wt, nw, .40, .10, .25); kw7, _ = pick(wt, nw, .40, .10, .75); kb, xb = pick(R.p, None, .5, .10, 0)
        if len(kd) < 4 or len(kw) < 4: continue
        near = cv2.resize(away.astype(np.float32), (hs[1]*int(HG/RES), hs[0]*int(HG/RES)), interpolation=cv2.INTER_LINEAR)[:shape[0], :shape[1]]; tidy = lambda m: cv2.morphologyEx(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, _disk(.0125)), cv2.MORPH_OPEN, _disk(.015)) > 0
        # steep faces count at the rounded edges only: near its root the F-16's ventral fin took a hand's breadth of the fuselage with it
        both = lambda x, k7, k: (lambda a: a | (cv2.dilate(a.astype(np.uint8), _disk(.03)) > 0) & _draw(x[k][..., :2], shape, o))(_draw(x[k7][..., :2], shape, o))
        md = tidy(both(xd, kd7, kd) & (near < .12)); ad = _draw(xa[ka][..., :2], shape, o) | md; ed = _edge(md, ad, o)
        if not ed: continue
        ec, ef = np.concatenate([e[0] for e in ed]), np.concatenate([e[2] for e in ed]); cv = np.zeros(shape, np.uint8); q = np.round((ec-o)/RES).astype(int); q = np.clip(q, 0, np.array(shape)[::-1]-1); cv[q[:, 1], q[:, 0]] = np.where(ef, 1, 2); dfree, droot = (cv2.distanceTransform((cv != v).astype(np.uint8), cv2.DIST_L2, 5)*RES for v in (1, 2)); reach = md | (dfree < .40) & (dfree <= droot) | (droot < .02)
        mw = tidy(both(xw, kw7, kw) & reach); aw = _draw(xb[kb][..., :2], shape, o) | mw; ew = _edge(mw, aw, o)
        if not ed or not ew: continue
        S = _match(ew, ed)
        if S is None: continue
        S, hit, share = S
        hit = [_runs(h, int(.3/(2*RES*1.15))) for h in hit]
        if not sum(h.sum() for h in hit): continue
        zero = []
        for e in ew:  # the skin runs on without a crease: the picture must not tear there
            x = e[0]+e[1]*.05; hc = np.clip(((x-o)/HG).astype(int), 0, np.array(hs)[::-1]-1); mid = (lo+hi)[hc[:, 1], hc[:, 0]]/2; on = np.zeros(len(x), bool)
            for z in (lo, hi): d_, j_ = ta.query(c+np.c_[x, z[hc[:, 1], hc[:, 0]]] @ M.T, k=6, distance_upper_bound=.09); ok_ = np.isfinite(d_); on |= ((np.abs(an[np.minimum(j_, len(an)-1)] @ w) > .9) & ok_).sum(1) >= 3
            zero.append(_runs(on & ~e[2], 15))
        hit = [h & ~z for h, z in zip(hit, zero)]
        X = np.concatenate([e[0][e[2]] for e in ed]); rim = len(X)/max(sum(len(e[0]) for e in ed), 1); gap = lambda sh: np.quantile(np.minimum(cKDTree(np.concatenate([e[0]+s for e, s in zip(ew, sh)])).query(X)[0], .5), (.5, .9))*1000; g0, g1 = gap([0*s for s in S]), gap(S); mv = np.concatenate([np.linalg.norm(s, axis=1)[h] for s, h in zip(S, hit)]); big = float(np.quantile(mv, .95)); g = .02 if md.sum()*RES*RES < 4 else .03
        F, wg, fe, rt, det, held = _spread(mw, ew, S, hit, zero, o, g)
        zw = xw[kw]; z, zn, _ = _sample(zw, min(60000, max(4000, len(zw)*4)), rng); l2, h2, _ = _height(z[:, :2], z[:, 2], hs, o); good = (g1[1] < .85*g0[1] or g1[0] < .5*g0[0]) and g0[0] < 100 and g1[0] < 12 and g1[1] < 40 and share > .6 and rim > .4 and (md.sum()*RES*RES > .2 or big < .1) and det > .15 and held > .6 and big > .004
        log("  sheet %2d at %s, %4.1f m2: free edge %.1f m = %.0f%% of its rim (%.0f%% has a partner), DCS edge to WT edge p50 %.0f p90 %.0f -> %.0f / %.0f mm, moved p95 %.0f mm, smallest squeeze %.2f, %.0f%% of the points held %s" % (si, np.round(c, 1).tolist(), len(kd) and md.sum()*RES*RES, len(X)*2*RES, rim*100, share*100, *g0, *g1, big*1000, det, held*100, "KEEP" if good else "skip"))
        if keep is not None: keep.append((md, ed, ew, S, o, good, si, F, g, mw))
        if good: out.append(dict(M=M, c=c, o=o, g=np.float64(g), F=F.astype(np.float32), wg=wg.astype(np.float32), fe=fe.astype(np.float32), rt=rt.astype(np.float32), lo=l2.astype(np.float32), hi=h2.astype(np.float32)))
    return out


def _at(a, xy):
    """Bilinear look-up; xy in cells."""
    H, W = a.shape[:2]; x, y = np.clip(xy[:, 0], 0, W-1.001), np.clip(xy[:, 1], 0, H-1.001); i, j = x.astype(int), y.astype(int); f, g = x-i, y-j
    if a.ndim == 3: f, g = f[:, None], g[:, None]
    return (a[j, i]*(1-f)+a[j, i+1]*f)*(1-g)+(a[j+1, i]*(1-f)+a[j+1, i+1]*f)*g


def strangers(sheets, p, grp):
    """Marks per sheet the parts that have no skin in it, only faces that pass close by: an all-moving tailplane stands free of the fuselage, its inner
    edge pulled the fuselage side along (the lettering under the F/A-18's tailplane). And the parts that belong to it as a whole (a rudder): those move
    in one piece, or the walls of the hinge gap stay behind near the root and a 3 cm line becomes a dark patch (the F/A-18's fin)."""
    c = p.mean(1); x = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]); a = np.linalg.norm(x, axis=1); n = x/(a[:, None]+1e-12); m = int(grp.max())+1; own = np.bincount(grp, a, m)
    for s in sheets:
        q = (c-s["c"]) @ s["M"]; g = (q[:, :2]-s["o"])/float(s["g"])-.5; k = np.flatnonzero(((g > -1) & (g < np.array(s["wg"].shape)[::-1])).all(1)); h = np.clip(np.floor((q[k, :2]-s["o"])/HG).astype(int), 0, np.array(s["lo"].shape)[::-1]-1)
        d = np.maximum(s["lo"][h[:, 1], h[:, 0]]-q[k, 2], q[k, 2]-s["hi"][h[:, 1], h[:, 0]]); k = k[(np.abs(n[k] @ s["M"][:, 2]) > .8) & (d < .03) & (_at(s["wg"], g[k]) > .5)]; flat = np.bincount(grp[k], a[k], m); s["far"] = (flat < .03*flat.sum()) & (flat < .1*own); s["whole"] = (flat > .5*own) & (flat > .02*flat.sum())


def move(sheets, p, n, part=None):
    """Shift of points p (N,3) with skin normals n. Near its root a sheet takes only skin that lies in it, not the fuselage side it grows out of
    (the F-16's door legend came out wavy); further out everything inside it goes along, or the F/A-18's rudder nose shows as a black band."""
    d, W, own, todo = np.zeros((len(p), 3)), np.zeros(len(p)), np.zeros(len(p), np.int16), []
    for s in sheets:
        gs = float(s["g"]); q = (p-s["c"]) @ s["M"]; g = (q[:, :2]-s["o"])/gs-.5; k = np.flatnonzero(((g > -1) & (g < np.array(s["wg"].shape)[::-1])).all(1))
        if not len(k): continue
        h = np.floor((q[k, :2]-s["o"])/HG).astype(int); h = np.clip(h, 0, np.array(s["lo"].shape)[::-1]-1); a = np.maximum(s["lo"][h[:, 1], h[:, 0]]-q[k, 2], q[k, 2]-s["hi"][h[:, 1], h[:, 0]]); lies = np.clip((np.abs(n[k] @ s["M"][:, 2])-.7)/.2, 0, 1); w = _at(s["wg"], g[k])*np.clip((.07-a)/.05, 0, 1); lies = lies if part is None else np.where(s["whole"][part[k]], 1, lies); w = w if part is None else np.where(s["far"][part[k]] & (lies < .5), 0, w); mine = (lies > .5) & (w > .5); own[k] += mine; todo.append((s, k, g[k], w, lies, mine))
    for s, k, g, w, lies, mine in todo:  # skin that lies in one sheet is not dragged along by another that cuts through it: a fairing on the Mirage F1's fin tore the flag on the rudder
        w = w*np.where((own[k] > mine) & (lies < .5), 0, np.maximum(lies, np.maximum(np.clip((.08-_at(s["fe"], g))/.04, 0, 1), np.clip((_at(s["rt"], g)-.12)/.12, 0, 1)))); f = _at(s["F"], g)*w[:, None]; d[k] += f @ s["M"][:, :2].T; W[k] += w
    return d/np.maximum(W, 1)[:, None]


def corner_normals(p):
    """Normal per triangle corner, averaged over all triangles that meet in the point."""
    n = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]); _, i = np.unique(np.round(p.reshape(-1, 3)*2000).astype(np.int64), axis=0, return_inverse=True); i = i.ravel(); m = np.stack([np.bincount(i, np.repeat(n[:, a], 3)) for a in range(3)], 1)[i]; return (m/(np.linalg.norm(m, axis=1, keepdims=True)+1e-12)).reshape(-1, 3, 3)


def refine(sheets, p, uv, *per, edge=.07, least=.0015):
    """Triangles (N,3,3) with uv (N,3,2) and per-triangle arrays: split where the shift is not linear across them, then moved."""
    B = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0], [0, .5, .5], [.5, 0, .5]]); C = np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]]); nr = corner_normals(p); part = lambda g, m: np.repeat(g, m)  # the last of `per`: which part of the model
    for _ in range(7):
        L = np.linalg.norm(p-np.roll(p, 1, 1), axis=2).max(1); k = np.flatnonzero(L > edge)
        if not len(k): break
        q, m = np.einsum("bk,nkd->nbd", B, p[k]), np.einsum("bk,nkd->nbd", B, nr[k]); g = move(sheets, q.reshape(-1, 3), m.reshape(-1, 3), part(per[-1][k], 6)).reshape(q.shape); mid = np.stack([g[:, 0]+g[:, 1], g[:, 1]+g[:, 2], g[:, 0]+g[:, 2]], 1)/2; hot = (np.linalg.norm(g, axis=2).max(1) > .002) & ((np.linalg.norm(mid-g[:, 3:], axis=2).max(1) > least) | (L[k] > .4))
        k, q, m = k[hot], q[hot], m[hot]
        if not len(k): break
        t = np.einsum("bk,nkd->nbd", B, uv[k]); o = np.ones(len(p), bool); o[k] = False; p = np.concatenate([p[o], q[:, C].reshape(-1, 3, 3)]); nr = np.concatenate([nr[o], m[:, C].reshape(-1, 3, 3)]); uv = np.concatenate([uv[o], t[:, C].reshape(-1, 3, uv.shape[2]).astype(uv.dtype)]); per = [np.concatenate([a[o], np.repeat(a[k], 4, 0)]) for a in per]
    return (p+move(sheets, p.reshape(-1, 3), nr.reshape(-1, 3), part(per[-1], 3)).reshape(p.shape), uv, *per)


def save(path, sheets):
    np.savez_compressed(path, n=len(sheets), **{f"{k}{i}": v for i, s in enumerate(sheets) for k, v in s.items()})


def load(path):
    z = np.load(path); return [{k: z[f"{k}{i}"] for k in ("M", "c", "o", "g", "F", "wg", "fe", "rt", "lo", "hi")} for i in range(int(z["n"]))]
