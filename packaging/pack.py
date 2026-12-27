"""Build the release archive: python packaging/pack.py PROGRAM MODEL CRATES OUT_DIR"""
from hashlib import sha256
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parent.parent
MODEL = "7ba7aa7ac37a4d41fdbbeba3a2af7ead18058552997e3a3cd1a3b2210c9e6b4c"

program, model, crates, out = map(Path, sys.argv[1:])
version = next(line.split('"')[1] for line in (ROOT / "Cargo.toml").read_text("utf8").splitlines()
               if line.startswith("version"))
assert sha256(model.read_bytes()).hexdigest() == MODEL, "wrong model file"
name = out / f"WT2DCS-{version}-windows-x64.zip"
files = {
    "wt2dcs.exe": program,
    "models/big-lama.pt": model,
    "README.txt": ROOT / "packaging/README.txt",
    "LICENSE.txt": ROOT / "LICENSE",
    "THIRD_PARTY.md": ROOT / "THIRD_PARTY.md",
    "licenses/crates.txt": crates,
    "licenses/LaMa.txt": ROOT / "packaging/LaMa-LICENSE.txt",
    "licenses/DCS-EDM-Blender-Importer.txt": ROOT / "src/wt2dcs/edmlib/LICENSE",
}
with ZipFile(name, "w") as z:
    for to, path in files.items():
        data = path.read_bytes()
        if to.endswith(".txt"):
            data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        z.writestr("WT2DCS/" + to, data, ZIP_STORED if to.endswith(".pt") else ZIP_DEFLATED)
print(name.name, name.stat().st_size, sha256(name.read_bytes()).hexdigest())
