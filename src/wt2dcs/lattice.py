"""Smooth deformation of the aligned WT model onto the DCS model.

A similarity fit cannot make two models of one aircraft agree: the DCS Mirage fin stands ~20 cm further forward than WT's, so its
leading edge had no WT paint at all. Here a cubic B-spline lattice (cells of about 1 m) moves the WT skin so that edges meet edges.
It is smooth and continuous over the whole aircraft, so pictures that cross panels, hinges or the fin root stay whole.

align.json gets "warp": {"o": origin, "c": cell, "n": lattice size, "u": displacements}. `place(al, v)` = similarity, then warp."""
from .paths import THREADS
import numpy as np


def _basis(t):
    return np.stack([(1-t)**3, 3*t**3-6*t**2+4, -3*t**3+3*t**2+3*t+1, t**3], -1)/6


def _nodes(p, o, c, n):
    """Lattice cell and the 64 weights of every point (points outside the lattice take its rim)."""
    q = np.clip((p-o)/c, 0, np.array(n)-3-1e-6); i = q.astype(int); f = q-i; bx, by, bz = (_basis(f[:, k]) for k in range(3))
    return i, np.einsum("ni,nj,nk->nijk", bx, by, bz).reshape(len(p), 64)


def _index(i, n):
    a = np.arange(4); g = ((i[:, 0, None]+a)[:, :, None, None]*n[1]+(i[:, 1, None]+a)[:, None, :, None])*n[2]+(i[:, 2, None]+a)[:, None, None, :]; return g.reshape(len(i), 64)


def shift(p, w):
    """Displacement at points p (N,3)."""
    o, c, n, u = np.array(w["o"]), w["c"], w["n"], np.array(w["u"], float).reshape(-1, 3); out = np.zeros((len(p), 3))
    for s in range(0, len(p), 20000):  # 64 nodes a point
        i, b = _nodes(np.asarray(p[s:s+20000], float), o, c, n); out[s:s+20000] = np.einsum("nk,nkd->nd", b, u[_index(i, n)])
    return out


def place(al, v):
    """WT raw vertices (N,3) or triangles (N,3,3) -> DCS frame."""
    xf = np.array(al["xf"]); q = np.asarray(v, float) @ xf[:3, :3].T+xf[:3, 3]
    if al.get("warp"): r = q.reshape(-1, 3); q = (r+shift(r, al["warp"])).reshape(q.shape)
    return q


def _bend(n, on):
    """Second differences of the lattice along and across the axes, on active nodes only: rows (three or four nodes, weights)."""
    N = np.arange(int(np.prod(n))).reshape(n); R = []
    for a in range(3):
        m = np.moveaxis(N, a, 0); t = np.stack([m[:-2], m[1:-1], m[2:]], -1).reshape(-1, 3); R.append((t[on[t].all(1)], np.array([1., -2., 1.])))
        for b in range(a+1, 3):
            m = np.moveaxis(N, (a, b), (0, 1)); t = np.stack([m[1:, 1:], m[:-1, 1:], m[1:, :-1], m[:-1, :-1]], -1).reshape(-1, 4); R.append((t[on[t].all(1)], np.array([1., -1., -1., 1.])*1.41))
    return R


def rarity(cell, nr, cap=12., eps=.02):
    """Weight per sample that evens out the directions inside each lattice cell: on a fin nearly every normal points sideways, so
    without it the few samples on the leading and trailing edges, the only ones that fix it fore and aft, count for nothing."""
    _, c = np.unique(cell, return_inverse=True); c = c.ravel(); m = np.bincount(c); C = np.zeros((len(m), 3, 3))
    for a in range(3):
        for b in range(3): C[:, a, b] = np.bincount(c, nr[:, a]*nr[:, b], len(m))/m
    return np.minimum(np.einsum("na,nab,nb->n", nr, np.linalg.inv(C+eps*np.eye(3))[c], nr)/3, cap)


def fit(wp, wn, dp, dn, area, log=print, cell=1.0, reach=(.7, .6, .5, .4, .3, .22, .17, .13), stiff=(20, 10, 5, 2.5, 1.2, .5, .25, .15), turn=.35, cap=.6, even=True):
    """wp, wn: WT samples with outward normals (after the similarity); dp, dn: DCS samples. Matches in position and direction, so a
    leading edge finds the leading edge; both ways round. `area`: painted surface in m2 (scales data against stiffness)."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu
    lo, hi = np.minimum(wp.min(0), dp.min(0))-.3, np.maximum(wp.max(0), dp.max(0))+.3; n = [int(k) for k in np.ceil((hi-lo)/cell).astype(int)+3]; NN = int(np.prod(n)); u = np.zeros((NN, 3)); w = dict(o=lo.tolist(), c=cell, n=n)
    TD = cKDTree(np.c_[dp, dn*turn]); wi, wb = _nodes(wp, lo, cell, n); wx = _index(wi, n); key = lambda q: (np.floor((q-lo)/cell).astype(int) @ np.array([n[1]*n[2], n[2], 1])); rw = rarity(key(wp), wn) if even else np.ones(len(wp)); rd = rarity(key(dp), dn) if even else np.ones(len(dp))
    def measure(q):
        d, j = cKDTree(q).query(dp, workers=THREADS); k = np.abs(((dp-q[j])*wn[j]).sum(1)); return np.median(k)*1000, np.quantile(k, .9)*1000, np.quantile(d, .9)*1000
    m0 = measure(wp); log("  warp start: DCS->WT plane p50 %.1f p90 %.1f mm, distance p90 %.0f mm" % m0)
    for it, (rc, mu) in enumerate(zip(reach, stiff)):
        q = wp+np.einsum("nk,nkd->nd", wb, u[wx]); a = np.arange(len(q)); d, j = TD.query(np.c_[q, wn*turn], distance_upper_bound=rc*1.5, workers=THREADS); k = np.isfinite(d); A, J = a[k], j[k]
        d2, j2 = cKDTree(np.c_[q, wn*turn]).query(np.c_[dp, dn*turn], distance_upper_bound=rc*1.5, workers=THREADS); k = np.isfinite(d2); A, J = np.r_[A, j2[k]], np.r_[J, np.flatnonzero(k)]
        e = dp[J]-q[A]; dist = np.linalg.norm(e, axis=1); c = (wn[A]*dn[J]).sum(1); k = (dist < rc) & (c > .6); A, J, e, dist, c = A[k], J[k], e[k], dist[k], c[k]
        wt = (1-(dist/rc)**2)**2*c*np.minimum(rw[A], rd[J])*area/(len(wp)+len(dp)); t = e+(q[A]-wp[A]); nd = dn[J]+wn[A]; nd /= np.linalg.norm(nd, axis=1, keepdims=True)
        # per lattice cell: normal equations of  n.(u-t)  (weight 1) and of  u-t  (weight .04)
        ci = wi[A] @ np.array([n[1]*n[2], n[2], 1]); o = np.argsort(ci, kind="stable"); cuts = np.r_[0, np.flatnonzero(np.diff(ci[o]))+1, len(o)]; r_, c_, v_ = [], [], []; g = np.zeros(NN*3); on = np.zeros(NN, bool)
        for s0, s1 in zip(cuts, cuts[1:]):
            s = o[s0:s1]
            if not len(s): continue
            B = wb[A[s]]; ix = wx[A[s[0]]]; on[ix] = True; M = (B[:, :, None]*nd[s][:, None, :]).reshape(len(s), 192); W = wt[s]; H = (M*W[:, None]).T @ M; P = (B*(W*.04)[:, None]).T @ B; H += np.kron(P, np.eye(3))
            dof = (ix[:, None]*3+np.arange(3)).ravel(); r_.append(np.repeat(dof, 192)); c_.append(np.tile(dof, 192)); v_.append(H.ravel()); g[dof] += M.T @ (W*(nd[s]*t[s]).sum(1))+((B*(W*.04)[:, None]).T @ t[s]).ravel()
        for T, cf in _bend(n, on):
            k = T.shape[1]; Q = np.outer(cf, cf).ravel()*mu*.02
            for x in range(3): r_.append(np.repeat(T, k, 1).ravel()*3+x); c_.append(np.tile(T, (1, k)).ravel()*3+x); v_.append(np.tile(Q, len(T)))
        f = np.flatnonzero(np.repeat(on, 3)); H = coo_matrix((np.concatenate(v_), (np.concatenate(r_), np.concatenate(c_))), shape=(NN*3, NN*3)).tocsc()[f][:, f]+coo_matrix((np.full(len(f), 2e-4), (np.arange(len(f)),)*2)).tocsc()
        x = np.zeros(NN*3); x[f] = splu(H).solve(g[f]); u = np.clip(x.reshape(-1, 3), -cap, cap)
    q = wp+np.einsum("nk,nkd->nd", wb, u[wx]); m1 = measure(q); mv = np.linalg.norm(q-wp, axis=1); log("  warp end:   DCS->WT plane p50 %.1f p90 %.1f mm, distance p90 %.0f mm; moved p50 %.0f p90 %.0f max %.0f mm; lattice %s" % (*m1, *(1000*np.quantile(mv, (.5, .9, 1))), n))
    w["u"] = np.round(u, 5).ravel().tolist(); return w, m0, m1
