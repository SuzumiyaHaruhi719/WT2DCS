"""BC7 DDS writer (from the 68th store painter)."""
import struct

import numpy as np
from PIL import Image


def read_image(path):
    """Any texture as a loaded PIL image. War Thunder's game files also hold uncompressed DDS whose FourCC is a D3D9 format number
    (21 = A8R8G8B8, 22 = X8R8G8B8), which Pillow does not know."""
    try:
        im = Image.open(path)
        im.load()
        return im
    except NotImplementedError:
        with open(path, "rb") as f:
            raw = f.read()
        h, w = struct.unpack_from("<II", raw, 12)
        code = struct.unpack_from("<I", raw, 84)[0]
        if code not in (21, 22):
            raise
        a = np.frombuffer(raw, np.uint8, w * h * 4, 128).reshape(h, w, 4)[..., [2, 1, 0, 3]]
        return Image.fromarray(a if code == 21 else a[..., :3].copy())


class Press:
    """BC7 in several processes (etcpak holds the interpreter's lock): a picture goes out in strips of 256 rows, the blocks are the same as in one piece."""

    def __init__(self, n=None):
        import os, queue, subprocess, sys
        from concurrent.futures import ThreadPoolExecutor
        from .paths import THREADS
        n = n or min(THREADS, 8)
        self.free, self.ex = queue.SimpleQueue(), ThreadPoolExecutor(n)
        for _ in range(n):
            self.free.put(subprocess.Popen([sys.executable, "-B", os.path.join(os.path.dirname(os.path.abspath(__file__)), "bc7.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)))  # the painting goes first

    def strip(self, img, w, y0, y1):
        data, p = img.crop((0, y0, w, y1)).tobytes(), self.free.get()
        try:
            p.stdin.write(struct.pack("<II", w, y1 - y0))
            p.stdin.write(data)
            p.stdin.flush()
            b = p.stdout.read(struct.unpack("<I", p.stdout.read(4))[0])
        finally:
            self.free.put(p)
        return b

    def add(self, img, w, h):
        """BC7 of an RGBA picture (sides are multiples of 4): a list of futures, in order."""
        return [self.ex.submit(self.strip, img, w, y, min(y + 256, h)) for y in range(0, h, 256)]

    def close(self):
        self.ex.shutdown()
        while not self.free.empty():
            p = self.free.get()
            p.stdin.close()
            p.wait()


def write_dds_bc7(a, path, press=None):
    """BC7_UNORM (DXGI 98, same as the 68th livery files) with a full mip chain. `a`: bytes, or floats 0-1; or a PIL image."""
    own = press is None
    press = press or Press()
    img = a if isinstance(a, Image.Image) else Image.fromarray(a if a.dtype == np.uint8 else (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))
    img = img.convert("RGBA")
    w, h = img.size
    levels, lw, lh = [], w, h
    while True:
        lvl = img if (lw, lh) == (w, h) else img.resize((lw, lh), Image.LANCZOS)
        pw, ph = max(4, (lw + 3) // 4 * 4), max(4, (lh + 3) // 4 * 4)
        if (pw, ph) != (lw, lh):
            pad = Image.new("RGBA", (pw, ph))
            pad.paste(lvl, (0, 0))
            lvl = pad
        levels.append(press.add(lvl, pw, ph))
        if lw == 1 and lh == 1:
            break
        lw, lh = max(1, lw // 2), max(1, lh // 2)
    del img, lvl
    levels = [b"".join(f.result() for f in l) for l in levels]
    if own:
        press.close()
    hdr = struct.pack("<4sIIIIIII44sIIIIIIIIIIIII", b"DDS ", 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000,
                      h, w, len(levels[0]), 0, len(levels), b"\0" * 44,
                      32, 0x4, struct.unpack("<I", b"DX10")[0], 0, 0, 0, 0, 0,
                      0x1000 | 0x400000 | 0x8, 0, 0, 0, 0)
    assert len(hdr) == 128  # magic + DDS_HEADER; DX10 header follows
    dx10 = struct.pack("<IIIII", 98, 3, 0, 1, 0)
    with open(path, "wb") as f:
        f.write(hdr + dx10 + b"".join(levels))
