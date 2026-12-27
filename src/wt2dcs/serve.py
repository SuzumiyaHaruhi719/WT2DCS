"""Handle one UTF-8 JSON request on stdin. Only JSON lines go to stdout."""
import base64
from contextlib import redirect_stdout
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from . import config, convert, detect, files


def emit(**event):
    print(json.dumps(event), file=sys.__stdout__, flush=True)


def preview(path):
    from PIL import Image, ImageOps

    def thumb(stream):
        with Image.open(stream) as im:
            im = im.convert("RGB")  # DDS alpha often stores surface properties, not opacity.
            im.thumbnail((320, 200))
            out = BytesIO()
            ImageOps.fit(im, (256, 160)).save(out, "JPEG", quality=86)
            return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()

    def rank(name, size):
        # Damage and normal maps are often larger than the actual paint.
        return not Path(name).stem.lower().endswith(("_dmg", "_n", "_normal", "_decal")), size

    extensions = (".dds", ".tga", ".png", ".bmp", ".jpg", ".jpeg")
    try:
        if path.is_dir():
            largest = max((p for p in path.rglob("*") if p.suffix.lower() in extensions and p.is_file()),
                          key=lambda p: rank(p.name, p.stat().st_size))
            return thumb(largest)
        with ZipFile(path) as z:
            largest = max((i for i in z.infolist() if i.filename.lower().endswith(extensions)
                           and i.file_size < 512 * 2**20), key=lambda i: rank(i.filename, i.file_size))
            with z.open(largest) as f:
                return thumb(f)
    except Exception:
        return ""  # A missing preview must not prevent conversion.


def serve(op, path=None, aircraft=None, name=None):
    work = Path(config.load()["work"])
    from .airframes import AIRFRAMES, edm
    from .models import units

    if op in ("list", "detect"):
        if op == "detect":
            keys = dict.fromkeys(k for choices in detect(files(Path(path))).values() for k in choices)
        else:
            keys = [k for k, frame in AIRFRAMES.items() if any(m in units() for m in frame["wt"])]
        emit(result={k: AIRFRAMES[k]["unit"] for k in keys if (p := edm(k)) and Path(p).is_file()},
             image=preview(Path(path)) if path else "")
    elif op == "convert":
        if not (work / "models/big-lama.pt").is_file():
            emit(step="download", done=0)
            try:
                config.repair_model(work)
            except (OSError, ValueError) as e:
                return emit(error="network", details=str(e))
        out = convert(path, aircraft, name, lambda step, done: emit(step=step, done=done))
        emit(result=str(out), image=preview(out))
    else:
        raise ValueError("Unknown operation")


if __name__ == "__main__":
    try:
        with redirect_stdout(sys.stderr):
            serve(**json.load(sys.stdin.buffer))
    except Exception as error:
        emit(error="conversion", details=str(error))

