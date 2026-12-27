"""Public conversion API. Runs one job at a time in a separate process."""
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .config import load


def norm(s):
    return re.sub("[^a-z0-9]", "", s.lower())


def detect(names):
    from .airframes import AIRFRAMES
    from .models import units

    keys = {Path(n).stem.lower().replace("-", "_") for n in names if n.lower().endswith(".blk")}
    if not keys:
        raise ValueError("No .blk found. Select a War Thunder user skin folder or ZIP.")
    exact = keys.intersection(units())
    aliases = {norm(k) for k in keys - exact}
    models = [n for n in units() if n in exact or norm(n) in aliases]
    if not models:
        raise ValueError("No installed War Thunder model matches the .blk filenames.")
    results = {n: [k for k, a in AIRFRAMES.items() if n in a["wt"]] for n in models}
    return dict(sorted(results.items(), key=lambda pair: not pair[1]))


def files(path):
    if path.is_dir():
        return [p.relative_to(path).as_posix() for p in path.rglob("*.blk") if p.is_file()]
    if path.is_file() and path.suffix.lower() == ".zip":
        with ZipFile(path) as z:
            return z.namelist()
    raise ValueError(f"Expected a skin folder or .zip file at {path}")


def unpack(path, dst):
    if path.is_dir():
        return path
    with ZipFile(path) as z:
        total = 0
        for info in z.infolist():
            if info.is_dir():
                continue
            rel = PureWindowsPath(info.filename)
            if rel.anchor or ".." in rel.parts or any(
                    p.endswith((" ", ".")) or ":" in p or PureWindowsPath(p).is_reserved() for p in rel.parts):
                raise ValueError("Unsafe ZIP entry")
            total += info.file_size
            if total > 8 * 2**30:
                raise ValueError("Skin ZIP expands beyond 8 GiB.")
            out = dst.joinpath(*rel.parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, out.open("xb") as f:
                shutil.copyfileobj(src, f)
    return dst


def convert(skin=None, aircraft=None, name=None, progress=None, *, settings=None, repair=True):
    """Convert a directory, ZIP or the game paint (skin=None). Return the first livery directory."""
    cfg = load()
    from .airframes import AIRFRAMES, edm
    from .models import units
    callback = progress or (lambda step, done: None)
    callback("Checking input", 0)
    path = Path(skin).resolve() if skin is not None else None
    found = detect(files(path)) if path else {}
    if aircraft is None:
        choices = {k for keys in found.values() for k in keys}
        if len(choices) != 1:
            raise ValueError("Specify --aircraft. Matching keys: " + (", ".join(sorted(choices)) or "none"))
        aircraft = choices.pop()
    if aircraft not in AIRFRAMES:
        raise ValueError(f"Unknown aircraft {aircraft}. Run wt2dcs list.")
    frame = AIRFRAMES[aircraft]
    model_path = edm(aircraft)
    if not model_path or not Path(model_path).is_file():
        raise ValueError(f"Aircraft {aircraft} is not installed. Missing {frame['edm']}.")
    opts = json.loads(Path(settings).read_text(encoding="utf-8-sig")) if settings else {}
    arrays = {"tint", "flat", "nudge", "touch", "retint", "fix"}
    if not isinstance(opts, dict) or opts.keys() - arrays - {"args", "wt"}:
        raise ValueError("Expected a JSON object with supported livery settings.")
    if any(not isinstance(opts[key], list) for key in arrays & opts.keys()) or not isinstance(opts.get("args", {}), dict):
        raise ValueError("Use arrays for livery corrections and an object for args.")
    matches = [u for u in frame["wt"] if u in (found or units())]
    unit = opts.get("wt") or next(iter(matches), None)
    if unit and unit not in matches:
        raise ValueError(f"Invalid wt model. Choose from {matches}.")
    if not unit:
        raise ValueError(f"No matching War Thunder model for {aircraft}. Expected one of {frame['wt']}.")
    if name is None:
        name = (path.name if path and path.is_dir() else path.stem if path else unit) + " (WT)"
    if not name or name.endswith((" ", ".")) or re.search(r'[<>:"/\\|?*\x00-\x1f]', name) or PureWindowsPath(name).is_reserved():
        raise ValueError("Use a valid single folder name for the livery.")
    work = Path(cfg["work"])
    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work) as tmp:
        folder = None
        if path:
            root = unpack(path, Path(tmp))
            folders = {p.parent for p in root.rglob("*.blk") if p.is_file() and norm(p.stem) == norm(unit)}
            if len(folders) != 1:
                raise ValueError("Select a single skin folder for this aircraft.")
            folder = folders.pop()
        job = dict(dcs=aircraft, wt=unit, skin=folder.as_posix() if folder else None,
                   default=not path, name=name, args=opts.get("args"), fix=opts.get("fix"), repair=repair)
        env = dict(os.environ, PYTHONUTF8="1", NUMBA_CACHE_DIR=str(work / "numba"),
                   OMP_NUM_THREADS=str(cfg["threads"]), NUMBA_NUM_THREADS=str(cfg["threads"]),
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENCV_FOR_THREADS_NUM=str(cfg["threads"]))
        for key in ("tint", "flat", "nudge", "touch", "retint"):
            env["WT2DCS_" + key.upper()] = json.dumps(opts.get(key, []))
        with subprocess.Popen([sys.executable, "-u", "-m", "wt2dcs.run"], env=env, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                              errors="replace") as proc, (work / "conversion.log").open("w", encoding="utf-8") as log:
            proc.stdin.write(json.dumps(job))
            proc.stdin.close()
            last = ""
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if line.startswith("WT2DCS "):
                    _, fraction, step = line.strip().split(" ", 2)
                    callback(step, float(fraction))
                elif line.strip():
                    last = line.strip()
            if code := proc.wait():
                raise RuntimeError(f"Conversion exited with code {code}. {last} (see {log.name})")
    callback("Done", 1)
    return work / "liveries" / frame["unit"][0] / name
