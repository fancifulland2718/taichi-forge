"""Build the local OpenMP control, fail visibly on compiler or budget mismatch."""
import ctypes as c
from functools import lru_cache
import hashlib
from pathlib import Path
import shlex
import subprocess
import numpy as np
from .inputs import NEAR,FAR
from . import planes

ROOT = Path(__file__).resolve().parents[1]
FLAGS = ["-O3","-march=native","-std=c++17","-ffp-contract=off","-fopenmp","-fPIC","-shared"]


@lru_cache
def library():
    src = ROOT/"g10/control.cpp"
    version = subprocess.check_output(["g++","--version"],text=True).splitlines()[0]
    key = hashlib.sha256(src.read_bytes()+repr((version,FLAGS)).encode()).hexdigest()[:16]
    dst = ROOT/"scratch"/f"control_{key}.so"
    dst.parent.mkdir(exist_ok=True)
    cmd = ["g++",*FLAGS,str(src),"-o",str(dst)]
    if not dst.exists():
        subprocess.run(cmd,check=True)
    lib = c.CDLL(str(dst))
    lib.integrate.argtypes = [c.c_int]*6+[c.c_double]*3+[c.c_void_p]*7
    lib.integrate.restype = c.c_int
    return lib,dict(compiler=version,command=shlex.join(cmd),build_hash=key)


def call(v,projection,out,threads):
    if threads not in (1,2):
        raise ValueError("thread budget must be 1 or 2")
    lib,_ = library()
    cnt = lib.integrate(v.n,*v.depth.shape,v.cap,threads,v.mu,NEAR,FAR,
                 v.depth.ctypes.data,v.weight.ctypes.data,v.matrix.ctypes.data,v.intrinsic.ctypes.data,
                 projection.ctypes.data if projection is not None else None,
                 out[0].ctypes.data,out[1].ctypes.data)
    if cnt!=threads:
        raise RuntimeError(f"expected {threads} OpenMP workers, observed {cnt}")


def run(v,clip=True,threads=1):
    planes.validate(v)
    shape = (v.n,)*3
    out = np.empty(shape,np.float64),np.empty(shape,np.int32)
    call(v,planes.build(v) if clip else None,out,threads)
    return out


if __name__=="__main__":
    print(library()[1])
