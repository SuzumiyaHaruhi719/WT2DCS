"""Compare shape/project exports with WT2DCS_REF, one map at a time."""
import argparse
import os
from pathlib import Path
import struct
import zlib

import numpy as np


def png(path, image):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    h, w = image.shape
    header = struct.pack(">IIBBBBB", w, h, 8, 3, 0, 0, 0)
    palette = bytes.fromhex("131722 415064 f3bc48 e95555 71eff4")
    rows = b"".join(b"\0" + row.tobytes() for row in image)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"PLTE", palette)
                     + chunk(b"IDAT", zlib.compress(rows, 2)) + chunk(b"IEND", b""))


def points(p, f, w):
    a, b = (w.astype(np.float64) / 65535).T
    t = p[f]
    return t[:, 0] * (1-a-b)[:, None] + t[:, 1] * a[:, None] + t[:, 2] * b[:, None]


def comparison(ref, got, rp, gp, same_faces, picture=None):
    with np.load(ref) as a, np.load(got) as b:
        x, y = a["px"], b["px"]
        n = max(len(x), 1)
        wt, other = a["wt"], b["wt"]
        w, v = a["w"], b["w"]
        if picture:
            im = np.zeros(tuple(a["shape"]), np.uint8)
            im.flat[x] = 2
            im.flat[y] = 2
        common = disagree = miss = 0
        for lo in range(0, len(x), 200000):
            xx = x[lo:lo+200000]
            j = y.searchsorted(xx)
            keep = y[np.minimum(j, len(y)-1)] == xx
            j = j[keep]
            i = lo + np.flatnonzero(keep)
            common += len(j)
            f, g = wt[i], other[j]
            bad = (f >= 0) != (g >= 0)
            miss += bad.sum()
            check = (f >= 0) & (g >= 0) & (f != g)
            # A different topology invalidates equality of numeric face IDs.
            if not same_faces:
                check = (f >= 0) & (g >= 0)
            delta = points(rp, f[check], w[i[check]]) - points(gp, g[check], v[j[check]])
            moved = np.linalg.norm(delta, axis=1) > .0002
            disagree += moved.sum()
            if picture:
                im.flat[x[i]] = 1
                im.flat[x[i[bad]]] = 3
                im.flat[x[i[check][moved]]] = 4
        if picture:
            png(picture, im)
        return (len(x)+len(y)-2*common)/n, (miss+disagree)/n, miss/n


def compare(root, pair, out):
    key = pair.split("__")[1]
    ref = root / "pair" / pair
    with np.load(root / "dcs" / (key+".surf.npz")) as a, np.load(out / (key+".surf.npz")) as b:
        ga, gb = a["grp"], b["grp"]
        grp = np.mean(ga != gb) if ga.shape == gb.shape else float("nan")
        if ga.shape != gb.shape:
            print("DCS face count mismatch", len(ga), len(gb))
    with np.load(ref / "geo.npz") as a, np.load(out / "geo.npz") as b:
        rp, gp = a["p"], b["p"]
        print(pair, "faces", len(rp), len(gp), "group errors", grp)
        # Equal counts can hide different adaptive splits (MiG-15bis).
        same_faces = len(rp) == len(gp) and all(
            np.array_equal(a[k], b[k]) for k in ("grp", "id", "uv")
        )
        ok = grp <= .0001 and same_faces
        if same_faces:
            dist = np.linalg.norm(rp-gp, axis=2)*1000
            op = np.mean(np.abs(a["open"]-b["open"]) > .02)
            print("corners >0.1 mm", np.mean(dist > .1), "max mm", dist.max(),
                  ">2 mm", (dist > 2).sum(), "open errors", op)
            ok &= np.mean(dist > .1) <= .001 and dist.max() <= 2 and op <= .005
        else:
            print("WT subdivision differs, comparing physical hit positions")
    stats = []
    if (out / "maps").exists():
        for a in sorted((ref / "maps").glob("*_map.npz")):
            b = out / "maps" / a.name
            if not b.exists():
                print("missing", a.name)
                ok = False
                continue
            e, d, m = comparison(a, b, rp, gp, same_faces)
            print(a.name, "coverage, correspondence, hit errors", *(f"{x:.7f}" for x in (e, d, m)))
            ok &= e <= .0001 and d <= .002 and m <= .001
            stats.append((e+d, a, b))
        for _, a, b in sorted(stats, reverse=True)[:3]:
            comparison(a, b, rp, gp, same_faces, out / a.with_suffix(".png").name)
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if compare(Path(os.environ["WT2DCS_REF"]), args.pair, args.out) else 1)
