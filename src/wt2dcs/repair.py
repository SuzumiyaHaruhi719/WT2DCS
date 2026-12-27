"""Compare the painted livery with the fitted War Thunder model before DDS compression."""
import gc
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from . import bake, compose, gp, lookfix


HIDE = re.compile(r"skeleton|wisp|vapor|damage|glass|bano|light|lamp|afterburn|_af_ring|flame|forsaz|parachute", re.I)
NO_PAINT = re.compile(r"(^|_)(gear|wheel|hook|strut|nozzle|jet)")


def _wt(geo, materials, textures):
    pics = []
    ids = np.full(len(materials), -1)
    for i, path in textures.items():
        if path != "stock":
            ids[int(i)] = len(pics)
            pics.append(compose.wt_texture(path))
    with np.load(geo) as g:
        mat = g["id"]
        keep = np.array([not HIDE.search(m) for m in materials])[mat]
        # Stores and gear occlude the skin but cannot supply its paint.
        skip = np.array([bool(bake.STORE.search(n) or NO_PAINT.search(n)) for n in g["grps"]])
        tex = np.where(skip[g["grp"][keep]], -1, ids[mat[keep]])
        return lookfix.Model(g["p"][keep], g["uv"][keep], tex, pics)


def _attempt(cfg, geo, materials, blank, log, step):
    out = Path(cfg["out"])
    d = bake.dcs(cfg["dump"])
    names = list(d["mats"])
    ids = np.full(len(names), -1)
    paths, pics, stocks = [], [], []
    for t in cfg["textures"]:
        path = out / (t["name"] + ".png")
        if not path.is_file():
            continue
        ids[np.isin(names, t["materials"])] = len(pics)
        paths.append(path)
        pics.append(np.array(Image.open(path).convert("RGB")))
        stocks.append(compose.load_u8(t["stock"]) if t.get("stock") else None)

    visible = (ids >= 0) | np.array([not (HIDE.search(m) or m in blank) for m in names])
    see = visible[d["mat"]] & ~d["hid"]
    mat = d["mat"][see]
    layer = None
    path = out / "decal.png"
    if cfg.get("decal") and path.is_file():
        rgba = np.array(Image.open(path))
        on = np.isin(names, cfg["decal"]["materials"])[mat]
        layer = len(pics), rgba[..., 3], d["uv1"][see], on
        paths.append(path)
        pics.append(rgba[..., :3].copy())
        stocks.append(None)

    dcs = lookfix.Model(d["p"][see], d["uv"][see], ids[mat], pics, layer=layer)
    del d
    wt = _wt(geo, materials, cfg["tex"])
    before = pics.copy()  # improve replaces entries with the pixels read back from the GPU
    count = lookfix.improve(wt, dcs, stocks, step=step, log=log)
    with TemporaryDirectory(dir=out) as tmp:
        changed = []
        for i, (path, old, new) in enumerate(zip(paths, before, dcs.pics)):
            if np.array_equal(old, new):
                continue
            if i == dcs.layer:
                rgba[..., :3] = new
                new = rgba
            Image.fromarray(new).save(Path(tmp, path.name), compress_level=1)
            changed.append(path)
        for path in changed:
            Path(tmp, path.name).replace(path)
    log(f"Repair complete ({count} accepted, changed {', '.join(p.stem for p in changed) or 'none'})")


def repair(cfg, geo, materials, blank, log):
    gc.collect()
    gp.trim()
    free, total = (b / 2**30 for b in torch.cuda.mem_get_info())
    if min(gp.limit, free) >= 4:
        # Judging a wide airframe can exceed the painter's initial 4 GiB budget.
        budget = min(7., free - .5)
        if budget > gp.limit:
            torch.cuda.set_per_process_memory_fraction(budget / total)
        try:
            return _attempt(cfg, geo, materials, blank, log, .005)
        except RuntimeError as exc:
            if not isinstance(exc, torch.OutOfMemoryError) and "out of memory" not in str(exc).lower():
                raise
        gc.collect()
        gp.trim()
    log("Repair: limited GPU memory, trying a coarser comparison (step .008)")
    _attempt(cfg, geo, materials, blank, log, .008)
