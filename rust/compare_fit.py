"""Compare completed fits on the same DCS and WT samples, metres in, millimetres out."""
from itertools import combinations
import gzip
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from wt2dcs import align, knn, lattice, run


def reference(base, name, seed, wt, dcs):
    _, key = name.split("__")
    targets = json.loads((base / f"{key}_targets.json").read_text())["textures"]
    skin = sorted({m for t in targets if t["skin"] for m in t["materials"]})
    mats = [m for m in skin if not run.NO_FIT.search(m)] or skin
    parts = sorted({m for t in targets for m in t["materials"]})
    skip = run.AF.AIRFRAMES[key].get("fit_not")
    wm = [m for m in run.wt_tex(wt.with_suffix(".mtl"))
          if not run.WT_NOT.search(m) and not (skip and re.search(skip, m, re.I))]
    wm = [m for m in wm if not re.search("inter?r?ior|inside|cockpit|iterr", m, re.I)] or wm
    sys.argv = ["align", str(dcs), str(wt), str(base / f"{name}-{seed}.json"),
                "--parts", "--dcs-mats", ",".join(mats), "--part-dcs-mats", ",".join(parts),
                "--wt-mats", ",".join(wm)]
    knn.card = lambda: False
    rng = np.random.default_rng
    np.random.default_rng = lambda x=None: rng(seed if x == 1 else x)
    if seed == 2:
        # Keep the first pre-warp cloud in raw WT axes for every candidate.
        smooth, solve = align.smooth_fit, lattice.fit

        def capture(a, d, ds, w, ws, res, *args):
            xf = np.array(res["xf"])
            inv = np.linalg.inv(xf[:3, :3]).T

            def observe(p, n, q, *rest, **kw):
                np.savez(base / f"{name}-cloud.npz", p=(p - xf[:3, 3]) @ inv,
                         n=n @ inv * res["scale"], q=q)
                lattice.fit = solve
                return solve(p, n, q, *rest, **kw)

            lattice.fit = observe
            return smooth(a, d, ds, w, ws, res, *args)

        align.smooth_fit = capture
    align.main()


def distances(fit, p, n, q):
    points = lattice.place(fit, p)
    normal = n @ np.array(fit["xf"])[:3, :3].T / fit["scale"]
    j = cKDTree(points).query(q, workers=4)[1]
    plane = np.abs(((q - points[j]) * normal[j]).sum(1))
    return (1000 * np.quantile(plane, [.5, .9])).tolist()


def parts(a, b, groups):
    def placed(f, group):
        p = lattice.place(f, groups[group])
        m = np.array(f["part_xf"][group])
        return p @ m[:3, :3].T + m[:3, 3]
    left, right = set(a["part_xf"]), set(b["part_xf"])
    diff = {g: float(1000 * np.max(np.linalg.norm(placed(a, g) - placed(b, g), axis=1)))
            for g in sorted(left & right) if g in groups}
    return dict(delta=sorted(left ^ right), worst=max(diff.values(), default=None),
                over=[g for g, v in diff.items() if v > 3])


def compare(base, name, wt, out):
    with gzip.open(Path(__file__).parent.parent / "src/wt2dcs/fits" / f"{name}.json.gz") as f:
        stored = json.load(f)
    rust = json.loads((base / out / name / "align.json").read_text())
    fresh = [json.loads(p.read_text()) for p in sorted(base.glob(f"{name}-[123].json"))]
    candidates = [stored, rust, *fresh]
    with np.load(wt) as w:
        f, v, grp = w["f"], w["v"], w["fgrp"]
        groups = {str(k): v[np.unique(f[grp == i])] for i, k in enumerate(w["grps"])
                  if any(k in x["part_xf"] for x in candidates)}
    result = dict(name=name, scales=[x["scale"] for x in candidates],
                  counts=[len(x["part_xf"]) for x in candidates],
                  stored=[parts(stored, x, groups) for x in candidates[1:]],
                  python=[parts(x, rust, groups) for x in fresh],
                  between_seeds=[parts(a, b, groups) for a, b in combinations(fresh, 2)])
    cloud = base / f"{name}-cloud.npz"
    if cloud.exists():
        with np.load(cloud) as z:
            data = dict(z)
        result["mm"] = [distances(x, **data) for x in candidates]
    print(json.dumps(result))


if __name__ == "__main__":
    base, name, arg = sys.argv[1:]
    base = Path(base)
    unit, key = name.split("__")
    root = Path(os.environ["WT2DCS_REF"])
    if not (root / "wt" / f"{unit}.npz").exists():
        root = base
    wt = root / "wt" / f"{unit}.npz"
    if arg.isdigit():
        reference(base, name, int(arg), wt, root / "dcs" / f"{key}.npz")
    else:
        compare(base, name, wt, arg)
