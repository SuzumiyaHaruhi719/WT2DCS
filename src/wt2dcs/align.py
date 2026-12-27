"""Fit the War Thunder model onto the DCS model: similarity ICP (scale, rotation, translation).

WT raw axes are x fwd, y up, z right (the GSh-30-1 `gunfire` sits at +z, starboard LERX), and the
The DCS frame is x fwd, y left, z up, so the seed is (x, -z, y). ICP then refines it.
OUT.json: {"xf": 4x4 WT raw -> DCS, "scale", "rms", "p50", "p90", "per_group": {...}}
"""
from .paths import THREADS
import argparse
import json
import re

import numpy as np
from .knn import Tree as cKDTree

from . import lattice

SEED = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)


def sample(tris, n, rng):
    """Area-weighted points + unit normals on a triangle soup (T,3,3)."""
    e1, e2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    cr = np.cross(e1, e2)
    area = np.linalg.norm(cr, axis=1)
    k = rng.choice(len(tris), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    pts = tris[k, 0] + (e1[k].T * (s * (1 - r2))).T + (e2[k].T * (s * r2)).T
    return pts, cr[k] / (area[k, None] + 1e-12), k


def umeyama(a, b):
    """Similarity transform minimising |s R a + t - b|."""
    ma, mb = a.mean(0), b.mean(0)
    A, B = a - ma, b - mb
    U, S, Vt = np.linalg.svd(B.T @ A / len(a))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (A ** 2).sum(1).mean()
    return s, R, mb - s * R @ ma


def similar(a, b, lo=0.9, hi=1.1):
    """umeyama with the scale held in range: both games model real sizes, a fit that shrinks the aircraft has gone wrong."""
    s, R, t = umeyama(a, b)
    s = float(np.clip(s, lo, hi))
    return s, R, b.mean(0) - s * R @ a.mean(0)


def best_start(dp, dn, wp, wn, t0, rng, n=12000):
    """Coarse fits from a grid of shifts around the matched box centres (a rotor, a boom or a probe on one model only moves its box):
    the start with the smallest distance both ways."""
    i, j = rng.choice(len(dp), min(n, len(dp)), False), rng.choice(len(wp), min(n, len(wp)), False)
    D, DN, P, PN = dp[i], dn[i], wp[j], wn[j]
    tree, best = cKDTree(D), None
    for dx in (0.0, -0.8, 0.8, -1.6, 1.6):
        for dz in (0.0, -0.5, 0.5):
            s, R, t = 1.0, np.eye(3), t0 + np.array([dx, 0, dz])
            for _ in range(15):
                d, k = tree.query(s * P @ R.T + t, workers=THREADS)
                ok = np.abs((PN @ R.T * DN[k]).sum(1)) > 0.7
                ok &= d < np.quantile(d[ok], 0.8)
                s, R, t = similar(P[ok], D[k[ok]], 0.93, 1.07)
            q = s * P @ R.T + t
            r = float(np.median(tree.query(q, workers=THREADS)[0]) + np.median(cKDTree(q).query(D, workers=THREADS)[0]))
            if best is None or r < best[0]:
                best = (r, s, R, t, dx, dz)
    print(f"start: shift {best[4]:+.1f} m, {best[5]:+.1f} m, residual {best[0] * 1000:.0f} mm, scale {best[1]:.3f}")
    return best[1:4]


def rigid_p2plane(p, q, n, lam=0.05, basis=None):
    """One linearised step of point-to-plane ICP (+ a little point-to-point so flat parts can't slide).
    `basis` (6 x k): solve only in this subspace of (rotation, translation), e.g. a hinge deflection."""
    A = np.concatenate([np.cross(p, n), n], 1)
    b = ((q - p) * n).sum(1)
    H = A.T @ A
    g = A.T @ b
    # point-to-point term: rows for x, y, z
    for ax in range(3):
        e = np.zeros(3)
        e[ax] = 1
        Ap = np.concatenate([np.cross(p, e), np.repeat(e[None], len(p), 0)], 1)
        H += lam * Ap.T @ Ap
        g += lam * Ap.T @ (q - p)[:, ax]
    if basis is None:
        x = np.linalg.solve(H + 1e-9 * np.eye(6), g)
    else:
        x = basis @ np.linalg.solve(basis.T @ H @ basis + 1e-9 * np.eye(basis.shape[1]), basis.T @ g)
    w, t = x[:3], x[3:]
    th = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    R = np.eye(3) + (np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * K @ K if th > 1e-12 else K)
    return R, t


HINGED = re.compile(r"flap|aileron|flaperon|elev|rudder|slat|lef|tef|canard|pgo|stab|airbrake|spoiler|interceptor")


def mirror_turn(p, q, iters=40):
    """Rigid move that lays point cloud p on q, two copies of one part (q: the other side's, mirrored) that may stand at any angle:
    from their principal axes, in all four ways they can match, then ICP. Returns (median distance before, after, R, t)."""
    tree = cKDTree(q)
    r0 = float(np.median(tree.query(p, workers=THREADS)[0]))
    cp, cq = p.mean(0), q.mean(0)
    A, B = np.linalg.eigh(np.cov((p - cp).T))[1], np.linalg.eigh(np.cov((q - cq).T))[1]
    best = (r0, np.eye(3), np.zeros(3))
    starts = [np.eye(3)] + [B @ np.diag(s) @ A.T for s in ((a, b, c) for a in (1, -1) for b in (1, -1) for c in (1, -1))]
    for R in starts:
        if np.linalg.det(R) < 0:
            continue
        t = cq - R @ cp
        for _ in range(iters):
            m = p @ R.T + t
            d, j = tree.query(m, workers=THREADS)
            k = d <= np.quantile(d, 0.9)
            a, b = m[k].mean(0), q[j[k]].mean(0)
            U, _, Vt = np.linalg.svd((m[k] - a).T @ (q[j[k]] - b))
            D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
            dR = Vt.T @ D @ U.T
            R, t = dR @ R, dR @ (t - a) + b
        r = float(np.median(tree.query(p @ R.T + t, workers=THREADS)[0]))
        ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
        if ang < 100 and r < best[0] * 0.9:
            best = (r, R, t)
    return r0, best[0], best[1], best[2]


def refine_parts(wv_xf, w, wsel, dp, dn, rng, skip=(), min_pts=1500, iters=30):
    """Rigid ICP per WT group (control surfaces, slats, canards...) against the DCS surface near it.
    Kept only when it clearly helps and stays a plausible deflection: a big rotation must buy a big gain."""
    tree = cKDTree(dp)
    out, pts = {}, {}
    fg = w["fgrp"][wsel]
    for g in np.unique(fg):
        name = str(w["grps"][g])
        tris = wv_xf[w["f"][wsel[fg == g]]]
        area = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1).sum() / 2
        if name in skip or area < 0.05:
            continue
        p0, pn0, _ = sample(tris, min(max(min_pts, int(area * 4000)), 40000), rng)
        if HINGED.search(name) and "_dmg" not in name:
            pts[name] = (p0, area)
        R, t = np.eye(3), np.zeros(3)

        def resid(R, t):
            p = p0 @ R.T + t
            d, j = tree.query(p, workers=THREADS, distance_upper_bound=0.2)
            ok = np.isfinite(d)
            jj = np.minimum(j, len(dp) - 1)
            pl = np.abs(((p - dp[jj]) * dn[jj]).sum(1))
            ok &= np.abs(((pn0 @ R.T) * dn[jj]).sum(1)) > 0.7
            return p, jj, ok, pl

        _, _, ok0, pl0 = resid(R, t)
        if ok0.mean() < 0.5:
            continue  # mostly not in the DCS skin set (gear, internals)
        base = np.median(pl0[ok0])
        hinge = re.search(r"flap|aileron|flaperon|elev|rudder|slat|lef|tef|canard|pgo|stab|door|airbrake", name) is not None
        c0 = p0.mean(0)
        lam, ev = np.linalg.eigh(np.cov((p0 - c0).T))
        span, chord, nrm = ev[:, 2], ev[:, 1], ev[:, 0]
        flat = np.sqrt(lam[0] / lam[1]) < 0.15
        if hinge:
            # A control surface only deflects about its hinge. Free 6-DOF ICP slides it in its own plane, which
            # costs nothing against the coplanar fin/wing beside it (Su-27 rudders slid 8 cm, F-15 rudders 11 cm)
            # and tears its art off the fixed surface's. Hinge = span axis (largest extent) through the leading
            # edge, the trailing edge or the middle (all-moving stabs); the move also may lift along the normal.
            s = (p0 - c0) @ chord
            Bm = np.zeros((6, 2))
            Bm[:3, 0], Bm[3:, 1] = span, nrm
            cands = [(c0 + chord * x, Bm) for x in (s.min(), 0.0, s.max())]
        elif flat:
            # A flat part (wing panel) is pinned in its plane only by its edges: the F-15 wings slid 15 cm along
            # the swept leading edge to reach a DCS tip 8 cm longer, while the edges matched to 4 cm without it.
            # Keep tilt (dihedral/twist) and the normal offset.
            Bm = np.zeros((6, 3))
            Bm[:3, 0], Bm[:3, 1], Bm[3:, 2] = span, chord, nrm
            cands = [(c0, Bm)]
        else:
            cands = [(c0, None)]
        def fit(c, Bm):
            R, t = np.eye(3), np.zeros(3)
            for _ in range(iters):
                p, jj, ok, pl = resid(R, t)
                if ok.sum() < 30:  # the part slid off: this hinge guess is wrong
                    return np.inf, np.eye(3), np.zeros(3), ok
                keep = ok & (pl < max(np.quantile(pl[ok], 0.85), 0.004))
                dR, dt = rigid_p2plane(p[keep] - c, dp[jj[keep]] - c, dn[jj[keep]], basis=Bm)
                R, t = dR @ R, dR @ (t - c) + c + dt
            _, _, ok1, pl1 = resid(R, t)
            return np.median(pl1[ok1]) if ok1.any() else np.inf, R, t, ok1

        best = min((fit(c, Bm) for c, Bm in cands), key=lambda r: r[0])
        how = "6dof" if cands[0][1] is None else ("hinge" if hinge else "tilt")
        # No free-fit override for hinge/flat parts (tried 2026-10-02): a free fit 3x better than the hinge fit
        # moved the F/A-18 flaps 49 mm in their plane, and the Royal Navy "Kozeki" letters broke across the
        # flap hinge in game. Art continuity with the parent beats a closer fit of the part alone. The black
        # hinge lines it was meant to fix are WT art, handled in the painter (hinge_lines, hidden strips).
        new, R, t, ok1 = best
        ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
        disp = np.abs(p0 @ R.T + t - p0).max()
        droop = hinge and ang < 45 and new < 0.2 * base and new < 0.015  # e.g. WT F-18 ailerons drooped 30 deg on the ground
        turned = hinge and ang < 40 and new < 0.5 * base and new < 0.025 and ok1.mean() > ok0.mean() + (-0.05 if base > 0.015 else 0.02)  # drooped ailerons, open brakes: more of it lies on DCS skin afterwards
        good = droop or turned or (ang < 12 and disp < 0.2 and ok1.mean() >= ok0.mean() - 0.05 and
                ((ang < 2 and new < 0.9 * base) or (ang < 5 and new < 0.8 * base) or (ang < 8 and new < 0.6 * base)
                 or new < 0.5 * base))
        print(f"  part {name:22s} area={area:5.2f}m2 p2plane {base * 1000:5.1f} -> {new * 1000:5.1f}mm "
              f"rot={ang:4.1f}deg maxdisp={disp * 1000:5.0f}mm on {ok0.mean() * 100:.0f}->{ok1.mean() * 100:.0f}% {'KEEP' if good else 'skip'} [{how}]")
        if good:
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = R, t
            out[name] = m.tolist()
    # War Thunder stands some aircraft in a roll: the left spoiler up 50-55 degrees (F-14, F-4E, Mirage F1), too far for the search
    # above. The other side lies flat: its mirror image shows where the part belongs.
    def now(n, xf=None):
        m = np.array(xf if xf is not None else out.get(n, np.eye(4)))
        return pts[n][0] @ m[:3, :3].T + m[:3, 3]
    lies = lambda p: np.isfinite(tree.query(p, workers=THREADS, distance_upper_bound=0.025)[0]).mean()
    for n in sorted(pts):
        o = re.sub(r"_l(\d*)$", r"_r\1", n) if re.search(r"_l\d*$", n) else re.sub(r"_r(\d*)$", r"_l\1", n)
        if o == n or o not in pts or not 0.8 < pts[n][1] / pts[o][1] < 1.25:
            continue
        a, b = lies(now(n)), lies(now(o))
        if b < a + 0.2:
            continue
        r0, r1, R, t = mirror_turn(pts[n][0], now(o) * [1, -1, 1])
        ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = R, t
        c = lies(now(n, m))
        good = r1 < 0.02 and r1 < 0.4 * r0 and 8 < ang < 80 and c > a + 0.15
        print(f"  part {n:22s} like {o} mirrored: {r0 * 1000:5.1f} -> {r1 * 1000:5.1f}mm rot={ang:4.1f}deg on DCS skin {a * 100:.0f}->{c * 100:.0f}% (other side {b * 100:.0f}%) {'KEEP' if good else 'skip'}")
        if good:
            out[n] = m.tolist()
    return out


def smooth_fit(a, d, dsel, w, wsel, res, rng, n=90000):
    """The lattice deformation (lattice.py), fitted between what can be seen of both skins, normals pointing outside."""
    from . import bake
    def outside(t):
        nr = bake.fnormal(t)
        op = bake.openness(t, nr)
        return np.where((op[:, 1] > op[:, 0])[:, None], -nr, nr), op.max(1) > 0.45
    store = np.array([bool(bake.STORE.search(str(g)) or re.search(r"gear|hook|nozzle|door|antenna|pitot", str(g), re.I)) for g in w["grps"]])
    pw = lattice.place(res, w["v"])[w["f"]]
    nw, ow = outside(pw)
    kw = np.zeros(len(pw), bool)
    kw[wsel] = True
    kw &= ow & ~store[w["fgrp"]]
    pd = d["p"][~d["hid"]] if "hid" in d.files else d["p"]
    kd = dsel[~d["hid"]] if "hid" in d.files else dsel
    nd, od = outside(pd)
    kd = kd & od
    ps, _, k = sample(pw[kw], n, rng)
    qs, _, j = sample(pd[kd], n, rng)
    t = pd[kd]
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2
    cell = float(np.clip(np.ptp(qs[:, 0]) / 16, 0.6, 1.25))
    nk, dk = nw[kw][k], nd[kd][j]
    # The similarity fit slides along the fuselage: the J-15T came out 27 cm too far forward, with every part otherwise within
    # 9 mm. A stiff lattice whose edges pull shows the way; its similarity part goes back into the transform, the rest is refitted.
    for _ in range(2):
        wr, *_ = lattice.fit(ps, nk, qs, dk, area, cell=cell, reach=(0.8, 0.7, 0.6, 0.5, 0.4, 0.3), stiff=(60, 40, 30, 20, 15, 10))
        s, R, t = umeyama(ps, ps + lattice.shift(ps, wr))
        ps, nk = s * ps @ R.T + t, nk @ R.T
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = s * R, t
        xf = m @ np.array(res["xf"])
        res["xf"], res["scale"] = xf.tolist(), float(np.cbrt(np.linalg.det(xf[:3, :3])))
        print(f"  refit: moved {np.round(t + (s * R - np.eye(3)) @ ps.mean(0), 3).tolist()} m, scale now {res['scale']:.4f}")
    wr, m0, m1 = lattice.fit(ps, nk, qs, dk, area, cell=cell)
    res["p50_mm"], res["p90_mm"], res["back_p50_mm"], res["back_p90_mm"] = m0[0], m0[1], m1[0], m1[1]
    if m1[0] > m0[0] and m1[2] > m0[2]:
        print("  warp dropped: no gain")
        return None
    return wr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dcs")
    ap.add_argument("wt")
    ap.add_argument("out")
    ap.add_argument("--dcs-mats", required=True)
    ap.add_argument("--wt-mats", required=True)
    ap.add_argument("--n", type=int, default=80000)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--parts", action="store_true", help="also fit each WT group rigidly (moving surfaces)")
    ap.add_argument("--no-warp", action="store_true")
    ap.add_argument("--part-dcs-mats", help="DCS materials the parts fit against (default: --dcs-mats); the global fit "
                    "should see the skin only: internals (intakes, nozzles) pull it ~12 cm fore-aft")
    a = ap.parse_args()
    rng = np.random.default_rng(1)
    d = np.load(a.dcs)
    dm = list(d["mats"])
    dsel = np.isin(d["mat"], [dm.index(m) for m in a.dcs_mats.split(",") if m in dm])
    vis = ~d["hid"] if "hid" in d.files else np.ones(len(dsel), bool)  # no broken-off parts in their damaged pose
    dsel &= vis
    dp, dn, dk = sample(d["p"][dsel], a.n, rng)
    w = np.load(a.wt)
    wm = list(w["mats"])
    wsel = np.flatnonzero(np.isin(w["fmat"], [wm.index(m) for m in a.wt_mats.split(",") if m in wm]))
    loose = np.array([re.search(r"prop\d|rotor|blade|_dmg|gear|wheel|hook|nozzle|pylon", str(g), re.I) is not None for g in w["grps"]])[w["fgrp"][wsel]]
    if loose.mean() < 0.9:  # a helicopter's blades carry the airframe's material and stand at any angle
        wsel = wsel[~loose]
    q = w["v"][w["f"][wsel]]  # the airframe only: wheel wells, racks and rocket tubes have materials of their own
    q = np.bincount(w["fmat"][wsel], np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1), len(wm))
    wsel = wsel[(q >= 0.25 * q.max())[w["fmat"][wsel]]]
    print("fitted on", [str(wm[i]) for i in np.flatnonzero(q >= 0.25 * q.max())])
    wv = w["v"] @ SEED[:3, :3].T
    wp0, wn0, wk = sample(wv[w["f"][wsel]], a.n, rng)
    wgrp = w["fgrp"][wsel][wk]
    # seed translation: bbox centres
    t0 = (dp.min(0) + dp.max(0)) / 2 - (wp0.min(0) + wp0.max(0)) / 2
    box = lambda q: f"{q.min(0).round(1).tolist()} to {q.max(0).round(1).tolist()}"
    print("DCS", box(dp), "| WT", box(wp0), "| WT groups by area", [str(w["grps"][g]) for g in np.argsort(-np.bincount(wgrp))[:8]], "| DCS mats", a.dcs_mats[:300])
    s, R, t = best_start(dp, dn, wp0, wn0, t0, rng)
    tree = cKDTree(dp)
    for it in range(a.iters):
        wp = s * wp0 @ R.T + t
        wn = wn0 @ R.T
        dist, j = tree.query(wp, workers=THREADS)
        ok = np.abs((wn * dn[j]).sum(1)) > 0.7  # faces may be flipped in either model
        keep = ok & (dist < np.quantile(dist[ok], 0.85 if it > 5 else 0.95))
        s, R, t = similar(wp0[keep], dp[j[keep]])
        if it % 10 == 0 or it == a.iters - 1:
            print(f"it {it:2d} s={s:.5f} kept={keep.mean():.2f} p50={np.median(dist) * 1000:.1f}mm "
                  f"p90={np.quantile(dist, .9) * 1000:.1f}mm")
    wp = s * wp0 @ R.T + t
    dist, j = tree.query(wp, workers=THREADS)
    # the other direction: DCS points far from any WT point are parts WT lacks (or posed differently)
    back, jb = cKDTree(wp).query(dp, workers=THREADS)
    wn = wn0 @ R.T
    plane = np.abs(((dp - wp[jb]) * wn[jb]).sum(1))  # point-to-plane: free of sample spacing
    print(f"DCS->WT point-to-plane p50={np.median(plane) * 1000:.1f}mm p75={np.quantile(plane, .75) * 1000:.1f}mm "
          f"p90={np.quantile(plane, .9) * 1000:.1f}mm")
    dmat = d["mat"][dsel][dk]
    for m in np.unique(dmat):
        q = plane[dmat == m]
        print(f"  {dm[m]:20s} p50={np.median(q) * 1000:6.1f}mm p90={np.quantile(q, .9) * 1000:7.1f}mm")
    per = {}
    for g in np.unique(wgrp):
        m = wgrp == g
        per[str(w["grps"][g])] = [int(m.sum()), round(float(np.median(dist[m])) * 1000, 1),
                                  round(float(np.quantile(dist[m], .9)) * 1000, 1)]
    xf = np.eye(4)
    xf[:3, :3] = s * R @ SEED[:3, :3]
    xf[:3, 3] = t
    res = dict(xf=xf.tolist(), scale=s, p50_mm=float(np.median(dist) * 1000), p90_mm=float(np.quantile(dist, .9) * 1000),
               back_p50_mm=float(np.median(back) * 1000), back_p90_mm=float(np.quantile(back, .9) * 1000),
               per_group_mm=dict(sorted(per.items(), key=lambda kv: -kv[1][1])))
    if not a.no_warp:
        res["warp"] = smooth_fit(a, d, dsel, w, wsel, res, rng)
    if a.parts:
        wv_xf = lattice.place(res, w["v"])
        if a.part_dcs_mats:
            psel = np.isin(d["mat"], [dm.index(m) for m in a.part_dcs_mats.split(",") if m in dm]) & vis
            dp, dn, _ = sample(d["p"][psel], a.n, rng)
        res["part_xf"] = refine_parts(wv_xf, w, wsel, dp, dn, rng)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_group_mm", "warp", "part_xf")}, indent=1))
    for k, v in list(res["per_group_mm"].items())[:25]:
        print(f"  {k:28s} n={v[0]:6d} p50={v[1]:7.1f}mm p90={v[2]:7.1f}mm")


if __name__ == "__main__":
    main()
