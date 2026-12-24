"""CDF-guided native control, including its own projection parameter build."""
from ctypes import CDLL, c_int, c_void_p, c_double
from pathlib import Path
from functools import lru_cache
from hashlib import sha256
import os
import subprocess
import numpy as np
from .inputs import Draw
from .native import FLAGS, NativeSampler

COMPILE = [*FLAGS,'-march=native']


@lru_cache(None)
def load_guided():
    src = Path(__file__).with_suffix('.cpp')
    payload = src.read_bytes()+src.with_name('native.cpp').read_bytes()+str(COMPILE).encode()
    out = src.parents[1]/'.tmp'/('guided_c5_'+sha256(payload).hexdigest()[:16]+'.so')
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        dest = out.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++',*COMPILE,str(src),'-o',str(dest)],check=True,
                       env={**os.environ,'TMPDIR':str(out.parent)})
        dest.replace(out)
    lib = CDLL(str(out))
    lib.index_cdf.argtypes = [c_int,c_void_p,c_void_p]
    lib.index_cdf.restype = c_int
    lib.guided.argtypes = [c_int,c_int,*([c_void_p]*3),c_double,*([c_void_p]*7)]
    lib.guided.restype = c_int
    return lib


class Guided(NativeSampler):
    def __init__(self,m):
        super().__init__(m)
        self.guide = load_guided()
        self.bins = np.empty(len(self.f),np.int32)
        rc = self.guide.index_cdf(len(self.f),self.cdf.ctypes.data,self.bins.ctypes.data)
        if rc:
            raise ArithmeticError(f'candidate lookup creation failed {rc}')

    def solve(self):
        n = len(self.u)
        face = np.empty(n,np.int32)
        bary,pts = np.empty((n,3)),np.empty((n,3))
        mask = np.empty(n,bool)
        rc = self.guide.guided(n,len(self.f),self.v.ctypes.data,self.f.ctypes.data,
                               self.u.ctypes.data,self.r,*(a.ctypes.data for a in
                               (self.cdf,self.params,self.bins,face,bary,pts,mask)))
        if rc:
            raise ArithmeticError(f'guided sampling failed {rc}')
        return Draw(face,bary,pts,mask)
