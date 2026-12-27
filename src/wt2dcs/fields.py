"""Values of a map kept only for the texels a triangle covers (17 % of a texture on average; as whole images a map took 1.2 GB and its painting 10).

`row` is an image of row numbers, a field is a table with one row per covered texel and a last row of zeros for the empty ones. The texels of the
bleed margin share the row of the texel they repeat. A field reads and writes like the image it stands for: f[mask], f[rows, columns],
f[rows, columns] = values; slices give a window on the same table, f.reshape(-1, 3)[flat numbers] works, f.full() is the image.

scratch() makes big arrays in files that go with the array or the process: Windows does not count them as committed memory, and writes
them to the disk only when memory is short."""
import mmap, os, threading
import numpy as np


class Flat:
    """field.reshape(-1, k): indexed by flat texel numbers."""
    def __init__(self, f): self.f, self.r = f, f.row.reshape(-1)
    size = property(lambda s: len(s.r))
    def __len__(self): return len(self.r)
    def __getitem__(self, i): return self.f._get(self.r[i])
    def __setitem__(self, i, v): self.f.data[self.r[i]] = v
    def copy(self): return Flat(self.f.copy())
    def reshape(self, *shape): return self.f


class Field:
    def __init__(self, row, data): self.row, self.data = row, data
    shape = property(lambda s: s.row.shape+s.data.shape[1:])
    dtype = property(lambda s: s.data.dtype)
    def _get(self, r): return self.data[r]
    def _on(self, row): return Field(row, self.data)
    def __getitem__(self, k):
        if isinstance(k, slice) or isinstance(k, tuple) and all(isinstance(q, slice) for q in k): return self._on(self.row[k])
        return self._get(self.row[k])
    def __setitem__(self, k, v): self.data[self.row[k]] = v
    def reshape(self, *shape): return Flat(self)
    def ravel(self): return Flat(self)
    def copy(self): return Field(self.row, np.array(self.data))
    def full(self): return self._get(self.row)
    def like(self, data): return Field(self.row, data)


class Normals(Field):
    """Per texel the normal of its triangle: the triangle's number is all that is stored."""
    def __init__(self, row, tri, n): self.row, self.data, self.n = row, tri, n
    shape = property(lambda s: s.row.shape+(3,))
    dtype = property(lambda s: s.n.dtype)
    def _get(self, r): t = self.data[r]; return np.where((t >= 0)[..., None], self.n[np.maximum(t, 0)], 0)
    def _on(self, row): return Normals(row, self.data, self.n)
    def __setitem__(self, k, v): raise TypeError("normals are read only")


_dir, _n, _lock = None, 0, threading.Lock()


def scratch(shape, dtype=np.float32, fill=None):
    """An empty (zero) array in a temporary file; the file is deleted when nothing refers to the array any more."""
    global _dir, _n
    with _lock:
        if _dir is None:
            from .paths import W
            _dir = f"{W}/tmp"; os.makedirs(_dir, exist_ok=True)
        _n += 1; f = f"{_dir}/{os.getpid()}_{_n}.tmp"
    shape = tuple(int(x) for x in np.atleast_1d(shape)); size = int(np.prod(shape))*np.dtype(dtype).itemsize
    if not size: return np.zeros(shape, dtype)
    fd = os.open(f, os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0) | getattr(os, "O_TEMPORARY", 0) | getattr(os, "O_SHORT_LIVED", 0) | getattr(os, "O_NOINHERIT", 0))
    try: m = mmap.mmap(fd, size)
    finally: os.close(fd)
    a = np.frombuffer(m, dtype).reshape(shape)
    if fill is not None: a[...] = fill
    return a


def park(a, to=None):
    """Move an array into such a file."""
    b = scratch(a.shape, to or a.dtype); b[...] = a; return b


def strips(h, step=256):
    """Slices over the rows of an image: whole-image arithmetic in pieces."""
    return [slice(y, min(y+step, h)) for y in range(0, h, step)]
