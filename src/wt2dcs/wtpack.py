"""Reads aircraft models out of the War Thunder installation the user points to. Nothing of the game comes with this program.

The layouts follow Gaijin's own engine source (github.com/GaijinEntertainment/DagorEngine, BSD-3-Clause): gameRes/grpData.h, shaders/dynSceneRes.cpp,
shaders/matVdataLoad.cpp, shaders/shaderMesh.cpp, math/geomTree.cpp."""
import mmap, struct
import numpy as np

DYNMODEL, SKELETON = 0xB4B7D9C4, 0x56F81B6D
U = struct.unpack_from


def unpack(tag, data):
    """A compressed block: tag 1 zstd, 2 oodle (starts with the unpacked size)."""
    if tag == 1:
        import zstandard
        return zstandard.ZstdDecompressor().decompressobj().decompress(data)
    if tag == 2:
        import ooz
        return ooz.decompress(data[4:], U("<I", data)[0])
    if tag == 0:
        return data
    raise ValueError(f"unknown compression {tag}")


class Pack:
    """A resource pack (.grp): names and places of what is in it."""
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            self.b = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if self.b[:4] not in (b"GRP2", b"GRP3"):
            raise ValueError(f"{path}: not a resource pack")
        (names, nn), (res, nr) = U("<II", self.b, 16), U("<II", self.b, 32)
        at = np.frombuffer(self.b[names:names + 4 * nn], "<i4")
        rows = [U("<IIHH", self.b, res + 12 * i) for i in range(nr)]
        ends = np.array(sorted({r[1] for r in rows}) + [len(self.b)])
        self.res = {}
        for cls, ofs, rid, _ in rows:
            n = bytes(self.b[at[rid]:self.b.find(b"\0", at[rid])]).decode()
            self.res[(cls, n)] = (ofs, int(ends[np.searchsorted(ends, ofs, "right")]))

    def get(self, cls, name):
        a, e = self.res[(cls, name)]
        return bytes(self.b[a:e])

    def names(self, cls):
        return sorted(n for c, n in self.res if c == cls)


class Reader:
    def __init__(self, b):
        self.b, self.at = b, 0

    def take(self, n):
        self.at += n
        return self.b[self.at - n:self.at]

    def ints(self, n, f="i"):
        return U(f"<{n}{f}", self.take(4 * n))

    def block(self):
        n, = self.ints(1, "I")
        return unpack(n >> 30, self.take(n & 0x3FFFFFFF))


# ---------------------------------------------------------------- data blocks (dynModelDesc.bin)
def read_blk(b):
    """A binary data block, plain (1) or packed (2), as nested (name, {parameter: value}, [children])."""
    if b[0] == 2:
        import zstandard
        b = zstandard.ZstdDecompressor().decompressobj().decompress(b[4:4 + int.from_bytes(b[1:4], "little")])
    if b[0] != 1:
        raise ValueError(f"data block of kind {b[0]}")
    at = 1

    def num():
        nonlocal at
        r = s = 0
        while True:
            c = b[at]
            at += 1
            r |= (c & 127) << s
            s += 7
            if c < 128:
                return r
    num_names = num()
    size = num()
    names = b[at:at + size].split(b"\0")[:num_names]
    at += size
    nb, np_, nd = num(), num(), num()
    data = b[at:at + nd]
    at += nd
    par = np.frombuffer(b, "<u4", 2 * np_, at).reshape(-1, 2)
    at += 8 * np_
    blocks = []
    for _ in range(nb):
        n, p, c = num(), num(), num()
        blocks.append((n - 1, p, c, num() if c else 0))

    def value(kind, v):
        if kind == 1:
            return names[v & 0x7FFFFFFF].decode("utf-8", "replace") if v >> 31 else data[v:data.index(b"\0", v)].decode("utf-8", "replace")
        if kind == 2:
            return int(np.uint32(v).astype(np.int32))
        if kind == 3:
            return U("<f", struct.pack("<I", v))[0]
        if kind in (4, 5, 6):
            return U(f"<{kind - 2}f", data, v)
        if kind == 9:
            return bool(v)
        return v
    first = np.cumsum([0] + [x[1] for x in blocks])

    def build(i):
        n, p, c, k = blocks[i]
        rows = [(names[a & 0xFFFFFF].decode(), value(a >> 24, int(v))) for a, v in ((int(x), y) for x, y in par[first[i]:first[i] + p])]
        return names[n].decode() if n >= 0 else "", rows, [(lambda j=j: build(j)) for j in range(k, k + c)], [names[blocks[j][0]].decode() for j in range(k, k + c)]
    return build(0)


class Desc:
    """dynModelDesc.bin: textures and materials of every model."""
    def __init__(self, path):
        with open(path, "rb") as f:
            _, _, self.kids, names = read_blk(f.read())
        self.at = {n: i for i, n in enumerate(names)}

    def materials(self, model, section="matR"):
        _, _, kids, names = self.kids[self.at[model]]()
        tex = [v for _, v in kids[names.index("tex")]()[1]]
        out = []
        for k in kids[names.index(section)]()[2]:
            p = dict(k()[1])
            out.append(dict(cls=p.get("cls", ""), par=p.get("par", ""), tex={int(a[1:]): tex[v] for a, v in p.items() if a[0] == "t" and a[1:].isdigit() and 0 <= v < len(tex)}))
        return out


# ---------------------------------------------------------------- the model
SIZE = {0: 4, 1: 8, 2: 12, 3: 16, 4: 4, 5: 4, 6: 4, 7: 8, 8: 4, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4, 14: 4, 15: 4, 16: 8}  # bytes per kind of vertex channel


def skeleton(b):
    """Node name -> 4 x 4 matrix (rows: the axes, then the place)."""
    r = Reader(b)
    size, n = r.ints(2, "I")
    size &= 0xFFFFF
    d = r.block() if n >> 31 else r.b[r.at:]
    n &= 0x7FFFFFFF
    out = {}
    for i in range(n):
        wtm = np.array(U("<16f", d, 160 * i + 64), np.float64).reshape(4, 4)
        name = U("<Q", d, 160 * i + 152)[0]
        out[d[name:d.index(b"\0", name)].decode()] = wtm
    return out


def _buffers(d, hs):
    import meshoptimizer
    vt_, n = U("<II", d, 16)
    buf, at = [], hs
    for i in range(n):
        cnt, a, b_, fl, dec, nd = U("<IIIIII", d, vt_ + 32 * i)
        stride, packed, idx = a & 255, a >> 8 | (b_ >> 28) << 24, b_ & 0xFFFFFFF
        wide = 4 if fl & 0x40 or cnt > 65536 and not fl & 0x20 else 2
        ch, o = {}, 0
        for k in range(nd):
            t, use, ui, stream = U("<iihH", d, dec + 12 * k)
            ch[(use, ui)] = (t >> 16, o)
            o += SIZE[t >> 16]
        vb = np.frombuffer(d, np.uint8, cnt * stride, at).reshape(cnt, stride)
        at += cnt * stride
        if fl & 0x200:
            ib = np.zeros(idx // wide, np.uint32)
            ib = meshoptimizer.decode_index_sequence(idx // wide, 4, d[at:at + packed]) if packed else ib
            at += packed
        else:
            ib = np.frombuffer(d, f"<u{wide}", idx // wide, at)
            at += idx
        buf.append((vb, np.asarray(ib).astype(np.int64), ch))
    return buf


def model(pack, name, desc, lod=0, *, export_layout=False):
    """The model as triangles: v, vt, f, ft, fmat, fgrp, mats (dicts), grps (node names). x forward, y up."""
    r = Reader(pack.get(DYNMODEL, name))
    size, nt, nm, nv, hs = r.ints(5, "I")
    if nt == 0xFFFFFFFF:
        mats = desc.materials(name)
    else:
        raise ValueError(f"{name}: materials inside the model are not supported yet")
    if hs >> 29 != 6:
        raise ValueError(f"{name}: old model format")
    d, hs = r.block(), hs & 0x1FFFFFFF
    buf = _buffers(d, hs)
    dump = r.take(size)
    lods, nl = U("<II", dump)
    off, mul = np.array(U("<3f", dump, 0x28), np.float64), np.array(U("<3f", dump, 0x38), np.float64)
    s, = r.ints(1)
    nd = r.take(s)
    ids, k = U("<II", nd)
    words = [(lambda o: nd[o:nd.index(b"\0", o)].decode())(U("<Q", nd, ids + 8 * i)[0]) for i in range(k)]  # in alphabetical order
    num, k = U("<II", nd, 16)
    num = U(f"<{k}H", nd, num)  # and the number of each
    names = [""] * (max(num) + 1)
    for w, i in zip(words, num):
        names[i] = w
    sk = skeleton(pack.get(SKELETON, f"{name}_skeleton")) if (SKELETON, f"{name}_skeleton") in pack.res else {}
    V, T, F, M, G, base = [], [], [], [], [], 0
    def append(me, rows, node, buf, first):
        nonlocal base
        for eo, e in ((o, e) for o, en in rows for e in range(en)):
            mat, _, vd, _, _, sv, numv, si, numf, bv = U("<IIIIiiiiii", me, eo + 48 * e + 8)
            vb, ib, ch = buf[vd]
            t, o = ch[(0, 0)]
            tk = ch.get((3, 0))
            # The reference exports read these two interleaved layouts by fixed byte
            # offsets. Keep that convention only for the existing projection pipeline.
            if export_layout and first and (3, 8) in ch and t == 10:
                o, tk = 12, (6, 24)
            elif export_layout and (3, 2) in ch and (3, 3) in ch and o == 8 and t == 10:
                o, tk = 4, (6, 0)
            q = vb[sv + bv:sv + bv + numv]  # indices and `sv` count from `bv`
            raw = lambda o, n, f: np.ascontiguousarray(q[:, o:o + n]).view(f).astype(np.float64)
            p = raw(o, 6, "<i2") / (32768 if export_layout else 32767) * mul + off if t == 10 else raw(o, 12, "<f4") if t in (2, 3) else None
            if p is None:
                raise ValueError(f"{name}: position kind {t}")
            m = sk.get(names[node]) if node < len(names) else None
            if m is not None and not first:
                p = p @ m[:3, :3] + m[3, :3]
            uv = np.zeros((numv, 2)) if tk is None else raw(tk[1], 4, "<i2") / 4096 if tk[0] == 6 else raw(tk[1], 8, "<f4") if tk[0] == 1 else raw(tk[1], 4, "<f2")
            f = ib[si:si + 3 * numf].reshape(-1, 3) - sv + base
            V.append(p); T.append(uv); F.append(f); M.append(np.full(len(f), first + mat)); G.append(np.full(len(f), node)); base += numv

    if not 0 <= lod < nl:
        raise ValueError(f"{name}: LOD {lod} is unavailable")
    scenes = []
    for i in range(nl):
        sc = r.take(U("<I", dump, lods + 16 * i)[0])
        scenes.append(sc)
        rig, k = U("<II", sc)
        for j in range(k):
            ms, = U("<I", sc, rig + 32 * j)
            node, = U("<i", sc, rig + 32 * j + 24)
            me = r.take(ms)
            if i != lod:
                continue
            rows = [U("<II", me)] + ([] if U("<I", me, 32)[0] >> 31 else [U("<II", me, 16)])  # the older kind keeps see-through parts in a second table
            append(me, rows, node, buf, 0)
        if i == lod:
            skins, = U("<I", sc, 20)
        if i == lod and not skins:
            break
    if skins:
        import zlib
        # The skinned LODs have their own material and vertex tables after all rigid LODs.
        count, _ = r.ints(2)
        if count < 1:
            raise ValueError(f"{name}: missing skin data")
        _, skip = r.ints(2)
        r.take(skip)
        nt, nm, nv, hs = r.ints(4, "I")
        if nt != 0xFFFFFFFF or hs >> 29 != 6:
            raise ValueError(f"{name}: unsupported skin format")
        buf = _buffers(r.block(), hs & 0x1FFFFFFF)
        first = len(mats)
        mats.extend(desc.materials(name, "matS"))
        z = Reader(zlib.decompress(r.b[r.at:]))
        for i in range(lod + 1):
            sc = scenes[i]
            k, = U("<I", sc, 20)
            nodes = z.ints(k)
            sizes = U(f"<{k}Q", z.take(8 * k))
            for node, size in zip(nodes, sizes):
                me = z.take(size & 0x3FFFFFFF)
                if i == lod:
                    append(me, [U("<II", me, 56)], node, buf, first)
    c = np.concatenate
    return dict(v=c(V), vt=c(T), f=c(F), fmat=c(M), fgrp=c(G), mats=mats, grps=names, nodes=sk)
