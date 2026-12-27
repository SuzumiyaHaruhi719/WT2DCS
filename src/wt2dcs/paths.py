import os
from .config import load

_c = load()
W, GAME, DCS, MODS = (_c[k] for k in ("work", "game", "dcs", "mods"))
WT_RES = GAME + "/content/base/res"
LAMA = W + "/models/big-lama.pt"
THREADS = _c["threads"]
CARD_GB = float(os.environ.get("WT2DCS_CARD", _c["card_gb"]))
