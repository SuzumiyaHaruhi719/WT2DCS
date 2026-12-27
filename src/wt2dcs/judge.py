"""Decides without a person whether a proposed repair (lookfix.propose) makes the livery better.

A small forest of decision trees, taught with 261 proposals on 79 liveries that were looked at one by one; a second forest, for the last look (lookfix.CLOSE), with 136 more. Tested on aircraft it had not seen. Two fixed rules stand
above it: DCS's own vents and grilles stay, and nothing new is drawn onto the skin (War Thunder's gaps and small parts), only wrong paint is taken away."""
import os
import cv2
import numpy as np

SMALL, WIDE, NEAR = (np.ones((n, n), np.uint8) for n in (3, 5, 13))


def _edges(a):
    g = cv2.GaussianBlur(a, (0, 0), .8)
    return np.maximum(np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)).max(-1), np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)).max(-1)) > .35


def _best(x, W):
    """Difference to the best match in W within two pixels."""
    b = np.full(x.shape[:2], 9., np.float32)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            b = np.minimum(b, np.abs(x - np.roll(W, (dy, dx), (0, 1))).max(-1))
    return b


def own(now, stock):
    """How much the texels (N x 3, 0-255) that would be repainted are DCS's own paint: share alike, correlation, share dark and alike, unrest of the stock paint."""
    a, s = now.astype(float), stock.astype(float)
    la, ls = a.mean(1), s.mean(1)
    d = np.abs(a - s).max(1)
    corr = float(np.corrcoef(la, ls)[0, 1]) if la.std() > 2 and ls.std() > 2 else 0.
    return [float((d < 30).mean()), corr, float(((la < 90) & (d < 40)).mean()), float(ls.std())]


def features(triple, q):
    """triple: War Thunder | now | proposed side by side, RGB; q: the proposal with `own`."""
    a = triple[..., ::-1].astype(np.float32) / 255  # taught with BGR pictures
    n = a.shape[0]
    W, N, P = a[:, :n], a[:, n:2 * n], a[:, 2 * n:3 * n]
    grow = lambda m, k: cv2.dilate(m.astype(np.uint8), k) > 0
    ok = (np.abs(W - np.array([113, 51, 90]) / 255).max(-1) > .02) & (np.abs(W - 128 / 255).max(-1) > .01) & (np.abs(N - 128 / 255).max(-1) > .01)
    ch = np.abs(N - P).max(-1) > .05
    c, near = max(ch.sum(), 1), grow(ch, NEAR)
    m = near & ok
    s = lambda z: float(z.sum()) / max(m.sum(), 1)
    fn, fp, eW, eN, eP = _best(N, W), _best(P, W), _edges(W), _edges(N), _edges(P)
    wide = grow(eW, WIDE)
    f = dict(bad0=s((fn > .14) & m), bad1=s((fp > .14) & m), d0=float(np.abs(W - N).max(-1)[m].mean()) if m.any() else 0, d1=float(np.abs(W - P).max(-1)[m].mean()) if m.any() else 0,
             extra0=s(eN & ~wide & m), extra1=s(eP & ~wide & m), miss0=s(eW & ~grow(eN, WIDE) & m), miss1=s(eW & ~grow(eP, WIDE) & m),
             dark=float((ch & (P.max(-1) < .2) & (N.max(-1) > .3)).sum()) / c, darkW=float((ch & (W.max(-1) < .2)).sum()) / c, blind=float((ch & ~ok).sum()) / c,
             size=float(np.log(c / n / n + 1e-4)), ragged=float(cv2.morphologyEx(ch.astype(np.uint8), cv2.MORPH_GRADIENT, SMALL).sum()) / np.sqrt(c),
             left=float(q["after"] / max(q["before"], 1e-9)), area=float(np.log(q["before"] + 1e-5)), sure=float(q["sure"]), wide=float(q["size"]))
    ring = cv2.dilate(ch.astype(np.uint8), SMALL) - cv2.erode(ch.astype(np.uint8), SMALL) > 0
    r = max(ring.sum(), 1)
    f["cut1"], f["cut0"] = float((eP & ring & ~wide).sum()) / r, float((eN & ring & ~wide).sum()) / r
    f["new"], f["gone"] = float((eP & ~grow(eN, WIDE) & near).sum()) / r, float((eN & ~grow(eP, WIDE) & near).sum()) / r
    f["tidy"] = f["gone"] - f["new"]
    f["purple"] = float((~ok & grow(ch, np.ones((25, 25), np.uint8))).sum()) / c
    f["pstd"], f["nstd"], f["light"] = (float(P[ch].std()), float(N[ch].std()), float((P[ch] - N[ch]).mean())) if ch.any() else (0, 0, 0)
    f["own"], f["corr"], f["darkown"], f["stockstd"] = q["own"]
    f["gain"], f["ratio"], f["dgain"] = f["bad0"] - f["bad1"], f["bad1"] / (f["bad0"] + .01), f["d0"] - f["d1"]
    f["edge"], f["emiss"] = f["extra1"] - f["extra0"], f["miss1"] - f["miss0"]
    return f


_FOREST = {}


def chance(f, near=False):
    """0..1: how sure the forest is that the repair is an improvement. near: the forest of the last look."""
    name = "judge2.npz" if near else "judge.npz"
    if name not in _FOREST:
        with np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), name)) as z:
            _FOREST[name] = {k: z[k] for k in z.files}
    F = _FOREST[name]
    x = np.array([f[str(k)] for k in F["names"]], np.float32)
    at = F["root"].copy()
    while True:
        go = F["left"][at] >= 0
        if not go.any():
            return float(F["value"][at].mean())
        i = at[go]
        at[go] = np.where(x[F["feature"][i]] <= F["cut"][i], F["left"][i], F["right"][i])


def accept(f, near=False):
    """Vents stay as they are; what draws something that was not there (tidy < 0) must be nearly certain. The last look sees only strong differences and must be sure of all."""
    vent = f["stockstd"] > 14 and f["darkown"] > .12 and f["extra0"] > .28 or f["stockstd"] > 9 and f["darkown"] > .12 and f["own"] > .5
    p = chance(f, near)
    if near:
        return p > .7 and not vent and f["tidy"] > -.9
    return p > .55 and not vent and (f["tidy"] >= .03 or p > .7 and f["tidy"] > -.6)
