"""Standalone, serial C++ comparison compiled in the queue's temporary folder."""
from ctypes import CDLL, c_int, c_void_p
from pathlib import Path
from functools import lru_cache
from hashlib import sha256
import os
import subprocess
import numpy as np
from .inputs import Cells

FLAGS = ['-std=c++17', '-O3', '-march=native', '-ffp-contract=off', '-fPIC', '-shared']


@lru_cache(None)
def load():
    src = Path(__file__).with_suffix('.cpp')
    stamp = sha256(src.read_bytes()+str(FLAGS).encode()).hexdigest()[:16]
    out = src.parents[1]/'.tmp'/('native_g8_'+stamp+'.so')
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        dest = out.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++', *FLAGS, str(src), '-o', str(dest)], check=True,
                       env={**os.environ, 'TMPDIR':str(out.parent)})
        dest.replace(out)
    lib = CDLL(str(out))
    lib.quantize.argtypes = [c_int,*([c_void_p]*6)]
    lib.quantize.restype = c_int
    lib.group_points.argtypes = [c_int,*([c_void_p]*4),c_int,c_int,*([c_void_p]*6)]
    lib.group_points.restype = c_int
    return lib


class Native:
    def __init__(self, m):
        self.lib = load()
        p, o, h = (np.ascontiguousarray(x, np.float64) for x in (m.points,m.origin,m.step))
        if (p.ndim!=2 or p.shape[1]!=3 or not 0<len(p)<=2**28 or o.shape!=(3,)
                or h.shape!=(3,) or not np.isfinite(p).all() or not np.isfinite(h).all()
                or not np.isfinite(o).all() or h.min()<2.**-400 or h.max()>2.**400):
            raise ValueError('unsupported cloud')
        self.p = p
        self.coords = np.empty_like(p,dtype=np.int64)
        self.lo, self.shape = np.empty(3,np.int64), np.empty(3,np.int64)
        rc = self.lib.quantize(len(p), *(a.ctypes.data for a in
                                 (p,o,h,self.coords,self.lo,self.shape)))
        if rc:
            raise ValueError('voxel coordinates outside range')
        x,y,z = map(int,self.shape)
        self.dense = x*y*z <= min(4*len(p),2**26)
        self.slots = x*y*z if self.dense else 1 << (2*len(p)-1).bit_length()

    def solve(self):
        n = len(self.p)
        keys, centers = np.empty((n,3),np.int64), np.empty((n,3))
        counts, inv, members = [np.empty(n,np.int32) for _ in range(3)]
        offsets = np.empty(n+1,np.int32)
        g = self.lib.group_points(n, self.p.ctypes.data, self.coords.ctypes.data,
                                  self.lo.ctypes.data, self.shape.ctypes.data,
                                  self.slots, self.dense,
                                  *(x.ctypes.data for x in (keys,inv,counts,offsets,members,centers)))
        if g<=0:
            raise ArithmeticError(f'native grouping failed {g}')
        return Cells(keys[:g].copy(), counts[:g].copy(), inv, offsets[:g+1].copy(),
                     members, centers[:g].copy())


if __name__ == '__main__':
    print(load()._name)
