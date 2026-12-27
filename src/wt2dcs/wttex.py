"""Read top-level aircraft textures from a local War Thunder installation.

Layouts follow GaijinEntertainment/DagorEngine (BSD-3-Clause), prog/engine:
lib3d/texPackMgr2.cpp, sharedInclude/3d/ddsxTex.h and ddsxTexMipOrder.h,
baseUtil/texMetaData.cpp, lib3d/loadDDSx/genmip.inc.cpp and ioSys/lzmaDecIo.cpp.
"""
import json, os, re, struct, tempfile, warnings
import numpy as np
from PIL import Image

U = struct.unpack_from
GEN_BOX, GEN_KAISER, HOLD, PAIRED, REVERSE = 0x2000, 0x4000, 0x10000, 0x20000, 0x40000
PACKING = ("raw", "zstd", "lzma", "oodle", "zlib")
# Pillow's BCN decoder takes a mode, a codec number and a pixel format.
BC = {b"DXT1": ("RGBA", 1, "DXT1"), b"DXT5": ("RGBA", 3, "DXT5"),
      b"ATI1": ("L", 4, "BC4"), b"ATI2": ("RGB", 5, "BC5"), b"BC7 ": ("RGBA", 7, "BC7")}
RAW = {b"\x32\0\0\0": ("L8", "L", "L", 1), b"\x15\0\0\0": ("A8R8G8B8", "RGBA", "BGRA", 4)}


def _packs(folder):
    if not os.path.isdir(folder):
        return
    with os.scandir(folder) as entries:
        for item in entries:
            if item.is_dir(follow_symlinks=False):
                yield from _packs(item.path)
            elif item.name.lower().endswith(".dxp.bin"):
                stat = item.stat()
                yield [item.path, stat.st_size, stat.st_mtime_ns]


def _header(f):
    magic, version, count, size = U("<4sIII", f.read(16))
    if magic != b"DxP2" or version not in (2, 3) or size > 64 << 20:
        raise ValueError("invalid DxP2 header")
    b = f.read(size)
    names, nn, heads, nh, records, nr = U("<II8xII8xII", b)
    stride = 24 if version == 2 else 12
    if not count == nn == nh == nr or len(b) != size or max(
            names + 8 * count, heads + 32 * count, records + stride * count) > size:
        raise ValueError("invalid DxP2 tables")
    return b, names, heads, records, stride, count


def _name(b, names, i):
    pos, = U("<I", b, names + i * 8)
    return b[pos:b.index(b"\0", pos)].decode().lower().partition("*")


def _index(packs):
    index, bases, errors = {}, {}, []
    for pid, (path, _, _) in enumerate(packs):
        try:
            with open(path, "rb") as f:
                b, names, heads, records, stride, count = _header(f)
            for i in range(count):
                raw, _, meta = _name(b, names, i)
                name, _, tier = raw.partition("$")
                if not tier and "s" in meta:
                    match = re.fullmatch(r"\?(?:na\d+)?(?:u[0-9a-f]{2})?s(.+)", meta)
                    if match:
                        bases[name] = match[1]
                w, h = U("<HH", b, heads + 32 * i + 12)
                if w and h:
                    index.setdefault(name, []).append([w * h, pid, i])
        except (OSError, ValueError, struct.error) as e:
            errors.append(f"{path}: {e}")
            warnings.warn(errors[-1], RuntimeWarning)
    for entries in index.values():
        entries.sort(key=lambda row: -row[0])
    return index, bases, errors


def _unpack(kind, data, size):
    if kind == "oodle":
        import ooz
        # DxP2 includes up to seven alignment zeros. A real stream can also end in zero.
        tail = data[-7:]
        for cut in range(len(tail) - len(tail.rstrip(b"\0")), -1, -1):
            try:
                return ooz.decompress(data[:len(data) - cut], size)
            except RuntimeError:
                if not cut:
                    raise
    if kind == "zstd":
        import zstandard
        return zstandard.ZstdDecompressor().decompress(data, max_output_size=size)
    if kind == "zlib":
        import zlib
        return zlib.decompressobj().decompress(data, size + 1)
    if kind == "lzma":
        import lzma
        # Dagor stores five LZMA properties, with the output size in DDSx.
        stream = data[:5] + struct.pack("<Q", size) + data[5:]
        return lzma.LZMADecompressor(lzma.FORMAT_ALONE, memlimit=256 << 20).decompress(stream, size + 1)
    return data


def _patch(data, fmt, base, base_fmt, count):
    """Apply a paired texture's sparse changes directly to compressed DXT blocks."""
    empty, = U("<I", data, 12)  # gamma, Kaiser alpha and stretch precede the count
    if empty > count or fmt not in (b"DXT1", b"DXT5") or base_fmt not in (b"DXT1", b"DXT5"):
        raise ValueError("invalid paired texture")
    offset = 16
    changed = count - empty
    if 0 < empty < count:
        words = (count + 31) // 32
        bits = np.frombuffer(data, "u1", 4 * words, offset)
        which = np.flatnonzero(np.unpackbits(bits, bitorder="little")[:count])
        if len(which) != changed:
            raise ValueError("paired texture mask count mismatch")
        offset += 4 * words
    else:
        which = slice(0, changed)

    stride = 16 if fmt == b"DXT5" else 8
    if len(data) != offset + changed * stride:
        raise ValueError("paired texture data size mismatch")
    src = np.frombuffer(base, "u1").reshape(count, -1)
    out = np.empty((count, stride), "u1")
    out[:, -8:] = src[:, -8:]
    delta = np.frombuffer(data, "u1", offset=offset).reshape(-1, 8)
    if stride == 16:
        alpha = delta[:changed].copy()
        if base_fmt == b"DXT5":
            out[:, :8] = src[:, :8]
            alpha[:, :2] += src[which, :2]
            alpha[:, 2:] ^= src[which, 2:8]
        else:
            out[:, :8] = (255, 255, 0, 0, 0, 0, 0, 0)
        out[which, :8] = alpha
        delta = delta[changed:]

    # RGB565 endpoints add independently modulo their channel widths. Indices XOR.
    color = src[which, -8:]
    a, b = color[:, :4].view("<u2"), delta[:, :4].view("<u2")
    endpoints = np.zeros_like(a)
    for mask in (0x001F, 0x07E0, 0xF800):
        endpoints |= ((a & mask) + (b & mask)) & mask
    out[which, -8:-4] = endpoints.view("u1")
    out[which, -4:] = color[:, 4:] ^ delta[:, 4:]
    return out.tobytes()


def _decode(fmt, w, h, data):
    if fmt in RAW:
        _, mode, layout, _ = RAW[fmt]
        image = Image.frombytes(mode, (w, h), data, "raw", layout)
    else:
        mode, codec, pixel = BC[fmt]
        image = Image.frombytes(mode, (w, h), data, "bcn", codec, pixel)
    if mode != "RGBA":
        image = image.convert("RGBA")
    return np.asarray(image)

class Textures:
    """find returns a pack path and zero-based record number. info describes the selected DDSx.

    The mips count is local to this pack. A higher-resolution pack can omit the small mips.
    """
    def __init__(self, game, cache=None):
        self.packs = [row for root in ("content.hq", "content")
                      for row in sorted(_packs(os.path.join(os.path.abspath(game), root)))]
        self._used, self._errors = {}, []
        if cache is not None:
            path = os.path.join(cache, "wttex-v1.json")
            try:
                with open(path, encoding="utf8") as f:
                    if json.loads(f.readline()) == self.packs:
                        self._entries, self._bases = json.load(f)
                        return
            except (OSError, ValueError):
                pass
        self._entries, self._bases, self._errors = _index(self.packs)
        if cache is not None and not self._errors:
            os.makedirs(cache, exist_ok=True)
            with tempfile.NamedTemporaryFile("w", dir=cache, encoding="utf8", delete=False) as f:
                f.write(json.dumps(self.packs) + "\n")
                f.write(json.dumps([self._entries, self._bases], separators=(",", ":")))
            os.replace(f.name, path)

    def find(self, name):
        name = name.lower().rstrip("*")
        if name in self._used:
            info = self._used[name]
            return info["pack"], info["entry"]
        if name in self._entries:
            _, pid, i = self._entries[name][0]
            return self.packs[pid][0], i
        return None

    def _top(self, name, row, chain=()):
        area, pid, i = row
        path = self.packs[pid][0]
        with open(path, "rb") as f:
            b, names, heads, records, stride, count = _header(f)
            if not 0 <= i < count or _name(b, names, i)[0].partition("$")[0] != name:
                raise ValueError("stale pack index")
            magic, fmt, flags, w, h, levels, bpp, shift, size, packed = U("<4s4sIHHB3xHxBII", b, heads + 32 * i)
            offset, length = U("<II", b, records + stride * i + (12 if stride == 24 else 4))
            if (magic != b"DDSx" or flags & 0x301800 or not 0 < levels <= 32 or w * h != area
                    or not 0 < area <= 16384**2 or not 0 < size <= 512 << 20
                    or length != (packed or size) or length > 512 << 20 or offset < 16 + len(b)):
                raise ValueError("invalid or unsupported 2D DDSx")
            if (fmt not in BC and fmt not in RAW) or flags >> 29 >= len(PACKING):
                raise ValueError(f"unsupported DDSx {fmt!r} flags {flags:#x}")
            kind = PACKING[flags >> 29]
            f.seek(offset)
            payload = f.read(length)
        if len(payload) != length:
            raise ValueError("short payload")
        data = _unpack(kind, payload, size)
        if len(data) != size:
            raise ValueError("wrong unpacked size")
        if fmt in RAW:
            label, _, _, step = RAW[fmt]
            if shift & 15 or bpp != step * 8 or flags & PAIRED:
                raise ValueError("wrong raw pixel layout")
            sizes = [max(1, w >> m) * max(1, h >> m) * step for m in range(levels)]
        else:
            label = fmt.decode().strip()
            block = 8 if BC[fmt][1] in (1, 4) else 16
            if 1 << (shift & 15) != block:
                raise ValueError("wrong block size")
            sizes = [max(w >> (m + 2), 1) * max(h >> (m + 2), 1) * block for m in range(levels)]
        info = dict(width=w, height=h, format=label, mips=levels,
                    pack=path, entry=i, packing=kind)
        if flags & PAIRED:
            base = self._bases.get(name)
            if not base or base in chain or base == name:
                raise ValueError("missing or cyclic paired base")
            for source in self._entries.get(base, ()):
                if source[0] != area:
                    continue
                parent, pf, pi, pflags = self._top(base, source, chain + (name,))
                if pflags & HOLD and (pi["width"], pi["height"]) == (w, h):
                    data = _patch(data, fmt, parent, pf, sizes[0] // block)
                    info["base"] = base
                    break
            else:
                raise ValueError(f"no matching paired base {base}")
        elif flags & (GEN_BOX | GEN_KAISER):
            if size != sizes[0] + (12 if flags & GEN_KAISER else 4):
                raise ValueError("wrong generated mip size")
            data = data[:sizes[0]]
        else:
            if size != sum(sizes):
                raise ValueError("wrong mip chain size")
            data = data[-sizes[0]:] if flags & REVERSE else data[:sizes[0]]
        return data, fmt, info, flags

    def read(self, name):
        name = name.lower().rstrip("*")
        if name not in self._entries:
            raise KeyError(name)
        self._used.pop(name, None)
        skipped = self._errors.copy()
        for row in self._entries[name]:
            try:
                data, fmt, info, _ = self._top(name, row)
                pixels = _decode(fmt, info["width"], info["height"], data)
            except Exception as e:
                skipped.append(f"{self.packs[row[1]][0]}[{row[2]}]: {e}")
                continue
            if skipped:
                info["skipped"] = skipped
            self._used[name] = info
            return pixels
        raise ValueError(f"{name}: " + ", ".join(skipped))

    def info(self, name):
        name = name.lower().rstrip("*")
        if name not in self._used:
            self.read(name)
        return self._used[name].copy()
