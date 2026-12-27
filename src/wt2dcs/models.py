"""War Thunder pack index and the converter's triangle and material tables."""
from functools import lru_cache
from pathlib import Path
import re

import numpy as np

from . import wtpack as wt
from .paths import WT_RES, W


@lru_cache
def units():
    root = Path(WT_RES)
    packs = sorted(root.glob("aircrafts/*.grp")) + list(root.glob("heliaircrafts.grp"))
    return {n: p for p in packs for n in wt.Pack(p).names(wt.DYNMODEL)}


@lru_cache
def description():
    return wt.Desc(Path(WT_RES, "dynModelDesc.bin"))


def materials(rows):
    # A texture set can be shared by several shaders. A different set with
    # the same stem needs a suffix, including glass with only a coating.
    used, names, lines = {}, [], []
    for row in rows:
        tex = {k: v.rstrip("*") for k, v in row["tex"].items()}
        stem = "_".join(re.sub("_[acnmt]$", "", v) for k, v in sorted(tex.items())
                        if k not in (2, 3)) if tex else row["cls"]
        name, i = stem, 0
        while name in used and (used[name] != tex or not stem and name != stem):
            i += 1
            name = f"{stem}_{i}"
        used[name] = tex
        names.append(name)
        lines.extend([f"newmtl {name}", "\tillum 3"])
        for slot, label in ((0, "map_Kd"), (2, "map_bump")):
            if slot in tex:
                lines.append(f"\t{label} textures/{tex[slot]}.dds")
    return names, "\n".join(lines) + "\n"


def table(names, ids):
    _, first = np.unique(ids, return_index=True)
    order = dict.fromkeys(names[ids[i]] for i in sorted(first))
    index = {n: i for i, n in enumerate(order)}
    return np.array(list(order)), np.array([index.get(n, -1) for n in names], np.int32)[ids]


def mesh(unit):
    raw = wt.model(wt.Pack(units()[unit]), unit, description(), export_layout=True)
    names, text = materials(raw["mats"])
    mats, fm = table(names, raw["fmat"])
    grps, fg = table(raw["grps"], raw["fgrp"])
    keep = np.array([not re.search(r"_dmg(_|$)", g) for g in grps])[fg]
    if not keep.any():
        keep[:] = True
    # Preserve export precision and winding. The fit samples faces in file order.
    f = raw["f"][keep][:, [0, 2, 1]]
    v = (raw["v"] * [1, 1, -1]).round(4)
    uv = (raw["vt"] * [1, -1] + [0, 1]).round(4)
    return dict(v=v, vt=uv, f=f, ft=f, fmat=fm[keep], fgrp=fg[keep], mats=mats, grps=grps), text


def wt_model(unit):
    folder = Path(W, "wt")
    folder.mkdir(parents=True, exist_ok=True)
    npz, mtl = folder / (unit + ".npz"), folder / (unit + ".mtl")
    data, text = mesh(unit)
    mtl.write_text(text, encoding="utf-8")
    np.savez(npz, **data)
    return str(npz), str(mtl)
