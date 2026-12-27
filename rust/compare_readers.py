"""Compare a release wt2dcs build against installed games. See docs/readers.md."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


def compare(exe, kind):
    import wt2dcs
    from wt2dcs import models, wttex
    from wt2dcs.dds import read_image
    from wt2dcs.run import rules

    work = Path(os.environ["WT2DCS_REF"])
    with TemporaryDirectory() as tmp:
        out = Path(tmp)

        def run(command, name):
            subprocess.run([exe, command, str(name), tmp], check=True, timeout=360)

        if kind == "model":
            for f in sorted((work / "wt").glob("*.npz")):
                run(kind, f.stem)
                expected, text = models.mesh(f.stem)
                with np.load(out / f.name) as actual:
                    for k, value in expected.items():
                        if k in ("v", "vt"):
                            np.testing.assert_allclose(actual[k], value, rtol=0, atol=1e-5)
                        else:
                            np.testing.assert_array_equal(actual[k], value)
                assert text == (out / f.with_suffix(".mtl").name).read_text(encoding="utf8")
                (out / f.name).unlink()
                yield f.stem, True

        elif kind == "aircraft":
            for f in sorted((work / "dcs").glob("*_inv.json")):
                key = f.name.removesuffix("_inv.json")
                run(kind, key)
                ref, got = (json.loads(p.read_text(encoding="utf8")) for p in (f, out / f.name))
                assert ref["mats"] == got["mats"]
                path = out / (key + ".npz")
                with np.load(f.with_name(path.name)) as a, np.load(path) as b:
                    for k in ("objs", "mats"):
                        np.testing.assert_array_equal(a[k], b[k])
                    same = len(a["mat"]) == len(b["mat"])
                    if same:
                        same = all(np.array_equal(a[k], b[k]) for k in ("mat", "obj", "hid", "ctl"))
                    if same:
                        same = all(np.allclose(a[k], b[k], atol=1e-5, rtol=0, equal_nan=True)
                                   for k in ("p", "uv", "uv1"))
                    if not same:
                        print(key, {k: (ref["note"][k], got["note"][k]) for k in
                                    ("hidden_doubles", "enclosed", "blind", "kept")})
                path.unlink()
                yield key, same

        elif kind == "texture":
            MODELS = ("su_33 f_15e f_14b mig_29_9_13 a_10c i_16_type_24 spitfire_mk9c mi_24p "
                      "saab_ajs37 p_51d_20_na").split()
            names = [p.stem for p in (work / "wt_default_hq").glob("*.dds")]
            names += sorted({m["tex"][0] for unit in MODELS for m in
                             models.description().materials(unit) if 0 in m["tex"]})
            tex = wttex.Textures(os.environ["WT_GAME"])
            for name in names:
                run(kind, name)
                expected = hashlib.sha256(tex.read(name)).digest()
                path = out / (name.rstrip("*") + ".png")
                with Image.open(path) as image:
                    ok = expected == hashlib.sha256(image.tobytes()).digest()
                path.unlink()
                yield name, ok

        elif kind == "detect":
            jobs = json.loads((work.parent / "wtpipe/jobs.json").read_text(encoding="utf8"))
            for folder in sorted({Path(j["skin"]).name for j in jobs if j.get("skin")}):
                path = work.parent / "src" / folder
                if not path.exists():
                    continue
                run(kind, path)
                assert wt2dcs.detect(wt2dcs.files(path)) == json.loads((out / "detect.json").read_text(encoding="utf8"))
                files = json.loads((out / "files.json").read_text(encoding="utf8"))
                expected = {(rule, Path(p).relative_to(path)) for d in {f.parent for f in path.rglob("*.blk")}
                            for rule, p in rules(d).items() if Path(p).stat().st_size}
                errors = json.loads((out / "decode_errors.json").read_text(encoding="utf8"))
                failed = {(rule, Path(p)) for rule, p, _ in errors}
                assert {(rule, Path(p)) for rule, p in files} | failed == expected
                for _, rel in failed:
                    try:
                        read_image(path / rel)
                    except (OSError, ValueError, NotImplementedError):
                        continue
                    raise AssertionError(f"Rust failed to decode {rel}")
                for i, (_, rel) in enumerate(files):
                    f = out / f"skin_{i}.png"
                    src = read_image(path / rel).convert("RGB")
                    with Image.open(f) as image:
                        assert image.size == src.size and hashlib.sha256(image.tobytes()).digest() == hashlib.sha256(src.tobytes()).digest(), rel
                    f.unlink()
                yield folder, True


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "src"), str(root)]
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("kind", choices=["model", "aircraft", "texture", "detect"])
    args = parser.parse_args()
    results = list(compare(args.exe.resolve(), args.kind))
    failed = [k for k, ok in results if not ok]
    print(len(results), "cases, failures", failed)
    sys.exit(int(bool(failed) or not results))
