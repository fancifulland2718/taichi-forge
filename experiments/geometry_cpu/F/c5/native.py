"""Compile and invoke the independent C++ f64 projected-grid reference."""
from ctypes import CDLL, c_int, c_double, c_void_p
from pathlib import Path
from functools import lru_cache
from hashlib import sha256
import os
import subprocess
import numpy as np
from .inputs import Draw

FLAGS = ['-std=c++17', '-O3', '-ffp-contract=off', '-fPIC', '-shared']


@lru_cache(None)
def load():
    source = Path(__file__).with_suffix('.cpp')
    stamp = sha256(source.read_bytes()+str(FLAGS).encode()).hexdigest()[:16]
    out = source.parents[1]/'.tmp'/('native_c5_'+stamp+'.so')
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        part = out.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++', *FLAGS, str(source), '-o', str(part)], check=True,
                       env={**os.environ, 'TMPDIR':str(out.parent)})
        part.replace(out)
    lib = CDLL(str(out))
    lib.prepare.argtypes = [c_int, c_int, *([c_void_p]*4), c_double]
    lib.prepare.restype = c_int
    lib.draw.argtypes = [c_int, c_int, *([c_void_p]*3), c_double, *([c_void_p]*6)]
    lib.draw.restype = c_int
    return lib


class NativeSampler:
    def __init__(self, m):
        self.v = np.ascontiguousarray(m.vertices, np.float64)
        self.u = np.ascontiguousarray(m.uniforms, np.float64)
        self.r = float(m.radius)
        v, f, u = self.v, m.faces, self.u
        if (f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in 'iu'
                or v.ndim != 2 or v.shape[1] != 3 or u.ndim != 2 or u.shape[1] != 3
                or not len(u) or f.min() < 0 or f.max() >= len(v)
                or max(len(v),len(f),len(u)) >= 2**29 or not np.isfinite(v).all()
                or not np.isfinite(u).all() or not np.isfinite(self.r) or self.r <= 0.
                or u.min() < 0. or u.max() >= 1.):
            raise ValueError('invalid arguments')
        self.f = np.ascontiguousarray(f, np.int32)
        self.cdf, self.params = np.empty(len(f)), np.empty(7)
        self.lib = load()
        rc = self.lib.prepare(len(v), len(f), v.ctypes.data, self.f.ctypes.data,
                              self.cdf.ctypes.data, self.params.ctypes.data, self.r)
        if rc:
            raise ValueError(f'projection setup failed {rc}')

    def solve(self):
        n = len(self.u)
        face = np.empty(n, np.int32)
        bary = np.empty((n,3))
        points = np.empty((n,3))
        keep = np.empty(n, bool)
        rc = self.lib.draw(n, len(self.f), self.v.ctypes.data, self.f.ctypes.data,
                           self.u.ctypes.data, self.r, self.cdf.ctypes.data,
                           self.params.ctypes.data, face.ctypes.data, bary.ctypes.data,
                           points.ctypes.data, keep.ctypes.data)
        if rc:
            raise ArithmeticError(f'native draw failed {rc}')
        return Draw(face, bary, points, keep)


if __name__ == '__main__':
    print(load()._name)
