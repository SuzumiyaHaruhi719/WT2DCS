"""Committed memory of this process (what Windows counts against the page file): now(), peak() in GB; watch() prints where a new peak is reached."""
import ctypes, sys


class _C(ctypes.Structure): _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)]+[(n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "a", "b", "c", "d", "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]


def _get():
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; f = k.K32GetProcessMemoryInfo; f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]; c = _C(); c.cb = ctypes.sizeof(c); f(k.GetCurrentProcess(), ctypes.byref(c), c.cb); return c


def card():
    """Highest use of the graphics card since the last call, in GB (what is in use, not what the allocator keeps)."""
    import torch
    if not torch.cuda.is_available(): return 0.
    m = torch.cuda.max_memory_allocated()/2**30; torch.cuda.reset_peak_memory_stats(); return m


def now(): return _get().PrivateUsage/2**30


def end(code=0):
    """Leave at once, without the libraries' own farewell: the card's sometimes abort in it (0xC0000409), even after os._exit, when Windows unloads them."""
    sys.stdout.flush(); sys.stderr.flush(); k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; k.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]; k.TerminateProcess(k.GetCurrentProcess(), code)
