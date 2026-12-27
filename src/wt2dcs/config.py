import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen
from http.client import IncompleteRead

HOME = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "wt2dcs"
CONFIG = Path(os.environ.get("WT2DCS_CONFIG", HOME / "config.json"))
LAMA_URL = "https://huggingface.co/okaris/simple-lama/resolve/main/big-lama.pt"
SHA256 = "7ba7aa7ac37a4d41fdbbeba3a2af7ead18058552997e3a3cd1a3b2210c9e6b4c"


def validate(c):
    game, dcs, work = (Path(c[k]) for k in ("game", "dcs", "work"))
    res = game / "content/base/res"
    if not (res / "dynModelDesc.bin").is_file() or not any((res / "aircrafts").glob("*.grp")):
        raise ValueError(f"War Thunder packs missing in {game}. Run setup with the game root.")
    if not all((dcs / p).is_dir() for p in ("Bazar", "CoreMods")):
        raise ValueError(f"DCS Bazar or CoreMods missing in {dcs}. Run setup with the DCS World root.")
    if "saved games" in (part.casefold() for part in work.resolve().parts):
        raise ValueError("Use a staging folder outside Saved Games.")
    if any(work.is_relative_to(p) for p in (game, dcs)):
        raise ValueError("Choose a work folder outside the game installations.")
    if not isinstance(c["threads"], int) or not isinstance(c["card_gb"], (float, int)) or not 1 <= c["threads"] <= (os.cpu_count() or 1) or not 0 <= c["card_gb"] < 1024:
        raise ValueError("Use a valid CPU thread count and a nonnegative GPU budget.")
    return c


def load():
    if not CONFIG.is_file():
        raise ValueError("Run wt2dcs setup --game GAME --dcs DCS first.")
    return validate(json.loads(CONFIG.read_text(encoding="utf-8")))


def setup(game, dcs, work=HOME / "data", mods=None, threads=min(8, os.cpu_count() or 1), card_gb=0):
    c = validate(dict(game=game.resolve().as_posix(), dcs=dcs.resolve().as_posix(),
                      work=work.resolve().as_posix(), mods=mods.resolve().as_posix() if mods else "",
                      threads=threads, card_gb=card_gb))
    work.mkdir(parents=True, exist_ok=True)
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG.with_suffix(".tmp")
    tmp.write_text(json.dumps(c, indent=2), encoding="utf-8")
    tmp.replace(CONFIG)
    print(f"Saved {CONFIG}")


def repair_model(work):
    target = Path(work, "models", "big-lama.pt")
    target.parent.mkdir(parents=True, exist_ok=True)
    source = target
    if not target.is_file():
        print("Downloading LaMa repair model (206 MB)...", flush=True)
        source = target.with_suffix(".part")
        try:
            with urlopen(LAMA_URL, timeout=30) as response, source.open("wb") as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
        except (OSError, IncompleteRead) as e:
            raise ValueError(f"Cannot download LaMa. Check your connection or save {LAMA_URL} to {target}. {e}") from e
    with source.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Invalid LaMa checksum for {source}. Replace it with {LAMA_URL}.")
    if source != target:
        source.replace(target)



def check_card(cuda):
    from . import paths
    if not cuda.is_available():
        raise ValueError("No NVIDIA GPU available. Check the driver and CUDA build of PyTorch.")
    free, total = (b / 2**30 for b in cuda.mem_get_info())
    budget = paths.CARD_GB or max(0., min(4., total / 2, free - .5))
    if budget < 2 or free < budget:
        raise ValueError(f"Too little GPU memory ({free:.1f} GiB free, budget {budget:.1f} GiB). Free memory or adjust --card-gb (minimum 2).")
    paths.CARD_GB = budget
    os.environ["WT2DCS_CARD"] = str(budget)
