"""ctypes wrapper over build/libqa.dylib (direct ANE programs compiled from MIL + weight files)."""
import ctypes as C
import os
import time

import numpy as np

from common import ROOT

_lib = C.CDLL(os.path.join(ROOT, "build", "libqa.dylib"))
_lib.qa_compile.restype = C.c_void_p
_lib.qa_compile.argtypes = [C.c_char_p, C.c_char_p, C.c_int, C.POINTER(C.c_int), C.POINTER(C.c_int),
                            C.POINTER(C.c_uint64), C.c_char_p, C.c_int]
_lib.qa_eval.argtypes = [C.c_void_p, C.c_int]
_lib.qa_in.restype = C.c_void_p
_lib.qa_in.argtypes = [C.c_void_p, C.c_int, C.c_int]
_lib.qa_out.restype = C.c_void_p
_lib.qa_out.argtypes = [C.c_void_p, C.c_int, C.c_int]
_lib.qa_name.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_char_p, C.c_int]
_lib.qa_free.argtypes = [C.c_void_p]
_lib.qa_layout.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, C.POINTER(C.c_int64)]
_lib.qa_cached.argtypes = [C.c_void_p]
_lib.qa_surface_new.restype = C.c_void_p
_lib.qa_surface_new.argtypes = [C.c_uint64, C.POINTER(C.c_void_p)]
_lib.qa_surface_free.argtypes = [C.c_void_p]
_lib.qa_bind.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_void_p]
for _f in ("qa_submit", "qa_wait", "qa_clone"):
    getattr(_lib, _f).argtypes = [C.c_void_p, C.c_int]


class SurfacePool:
    """IOSurfaces shared by many programs (one buffer per logical tensor instead of one per program)."""

    def __init__(self):
        self.s = {}

    def get(self, key, nbytes):
        if key not in self.s:
            ptr = C.c_void_p()
            h = _lib.qa_surface_new(nbytes, C.byref(ptr))
            self.s[key] = (h, ptr.value, nbytes)
        h, p, n = self.s[key]
        if n < nbytes:
            raise RuntimeError(f"surface {key}: {n} < {nbytes}")
        return h, p

    def close(self):
        for h, _, _ in self.s.values():
            _lib.qa_surface_free(h)
        self.s = {}
_lib.qa_compile_seconds.argtypes = [C.c_void_p]
_lib.qa_compile_seconds.restype = C.c_double
_lib.qa_load_seconds.argtypes = [C.c_void_p]
_lib.qa_load_seconds.restype = C.c_double


class Program:
    """entry: manifest program entry {mil, bin, procs: [{name, inputs: [[n, shape]], outputs: [[n, shape]]}]}."""

    def __init__(self, entry, base_dir):
        self.entry = entry
        procs = entry["procs"]
        nin = (C.c_int * len(procs))(*[len(p["inputs"]) for p in procs])
        nout = (C.c_int * len(procs))(*[len(p["outputs"]) for p in procs])
        sizes = []
        for p in procs:
            sizes += [int(np.prod(s)) * 2 for _, s in p["inputs"]]
            sizes += [int(np.prod(s)) * 2 for _, s in p["outputs"]]
        arr = (C.c_uint64 * len(sizes))(*sizes)
        err = C.create_string_buffer(4096)
        t0 = time.time()
        binp = os.path.join(base_dir, entry["bin"]).encode() if entry.get("bin") else b""
        self.h = _lib.qa_compile(os.path.join(base_dir, entry["mil"]).encode(), binp, len(procs), nin, nout, arr, err, 4096)
        if not self.h:
            raise RuntimeError(f"{entry['name']}: {err.value.decode(errors='replace')}")
        self.seconds = time.time() - t0
        self.cached = bool(_lib.qa_cached(self.h))
        self.pidx = {p["name"]: i for i, p in enumerate(procs)}
        self.views = {}
        self.slots = {}
        for pi, p in enumerate(procs):
            for io, key in ((0, "inputs"), (1, "outputs")):
                for i, (n, s) in enumerate(p[key]):
                    buf = C.create_string_buffer(256)
                    _lib.qa_name(self.h, pi, io, i, buf, 256)
                    got = buf.value.decode()
                    if io == 0 and got != n and got != "?":
                        raise RuntimeError(f"{entry['name']}/{p['name']}: surface {i} is {got}, expected {n}")
                    ptr = _lib.qa_out(self.h, pi, i) if io else _lib.qa_in(self.h, pi, i)
                    self.slots[(p["name"], n)] = (pi, io, i, s)
                    self.views[(p["name"], n)] = self._view(ptr, pi, io, i, s, f"{entry['name']}/{p['name']}/{n}")

    def layout_bytes(self, proc, name):
        pi, io, i, s = self.slots[(proc, name)]
        lay = (C.c_int64 * 8)()
        if _lib.qa_layout(self.h, pi, io, i, lay) == 0:
            return max(int(lay[6]) * max(int(lay[0]), 1), int(np.prod(s)) * 2), tuple(int(v) for v in lay)
        return int(np.prod(s)) * 2, None

    def bind(self, pool, proc, name, key=None):
        """Use a pool surface for this slot; programs binding the same key share the buffer."""
        pi, io, i, s = self.slots[(proc, name)]
        nbytes, lay = self.layout_bytes(proc, name)
        k = key or (name, tuple(s), lay)
        h, ptr = pool.get(k, nbytes)
        _lib.qa_bind(self.h, pi, io, i, h)
        self.views[(proc, name)] = self._view(ptr, pi, io, i, s, f"{self.entry['name']}/{proc}/{name}")
        return self.views[(proc, name)]

    def _view(self, ptr, pi, io, i, shape, tag):
        lay = (C.c_int64 * 8)()
        n = int(np.prod(shape))
        if _lib.qa_layout(self.h, pi, io, i, lay) != 0:
            a = np.ctypeslib.as_array(C.cast(ptr, C.POINTER(C.c_uint16)), shape=(n,))
            return a.view(np.float16).reshape(shape)
        B, Ch, Hh, W, rs, ps, bs, D = [int(v) for v in lay]
        B = max(B, 1)
        total = bs * B // 2
        flat = np.ctypeslib.as_array(C.cast(ptr, C.POINTER(C.c_uint16)), shape=(max(total, n),)).view(np.float16)
        if rs == W * 2 and ps == Hh * rs and B * Ch * Hh * W == n:
            return flat[:n].reshape(shape)
        v = np.lib.stride_tricks.as_strided(flat, shape=(B, Ch, Hh, W), strides=(bs, ps, rs, 2))
        sq = [d for d in shape]
        while len(sq) > 3 and sq[0] == 1:
            sq = sq[1:]
        if tuple(sq) == (Ch, Hh, W) and B == 1:
            st = (bs, ps, rs, 2) if len(shape) == 4 else (ps, rs, 2)
            return np.lib.stride_tricks.as_strided(flat, shape=tuple(shape), strides=st)
        raise RuntimeError(f"{tag}: unsupported padded layout {list(lay)} for logical shape {shape}")

    def __getitem__(self, key):
        return self.views[key]

    def set(self, proc, name, value):
        self.views[(proc, name)][...] = value

    def eval(self, proc):
        if _lib.qa_eval(self.h, self.pidx[proc]) != 0:
            raise RuntimeError(f"eval failed: {self.entry['name']}/{proc}")

    def submit(self, proc):
        """Queue proc on the ANE and return at once (never queue a request reading/overwriting surfaces of a pending one)."""
        if _lib.qa_submit(self.h, self.pidx[proc]) != 0:
            raise RuntimeError(f"submit failed: {self.entry['name']}/{proc}")

    def wait(self, proc):
        if _lib.qa_wait(self.h, self.pidx[proc]) != 0:
            raise RuntimeError(f"async eval failed: {self.entry['name']}/{proc}")

    def clone(self, proc, name):
        """Copy of procedure proc with fresh surfaces (double buffering); bind shared slots afterwards."""
        src = self.pidx[proc]
        i = _lib.qa_clone(self.h, src)
        self.pidx[name] = i
        p = next(q for q in self.entry["procs"] if q["name"] == proc)
        for io, key in ((0, "inputs"), (1, "outputs")):
            for j, (n, s) in enumerate(p[key]):
                ptr = _lib.qa_out(self.h, i, j) if io else _lib.qa_in(self.h, i, j)
                self.slots[(name, n)] = (i, io, j, s)
                self.views[(name, n)] = self._view(ptr, i, io, j, s, f"{self.entry['name']}/{name}/{n}")
        return i

    def close(self):
        if self.h:
            _lib.qa_free(self.h)
            self.h = None
