import ctypes as ct
from pathlib import Path
from functools import lru_cache
import numpy as np
from .wide_ids import validate
from .data import Islands

_I=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
_U=np.ctypeslib.ndpointer(np.uint64,flags="C_CONTIGUOUS")


@lru_cache
def fn():
    lib=ct.CDLL(str(Path(__file__).resolve().parents[1]/"build"/"wide_names.so"))
    lib.wide_components.argtypes=[_U,ct.c_int,ct.c_int]+[_I]*4
    lib.wide_components.restype=ct.c_int
    return lib.wide_components


def native(s):
    validate(s)
    n=len(s.f)
    arrays=[np.empty(k,np.int32) for k in (n,n+1,n,5)]
    cap=1<<(max(16,4*n)-1).bit_length()
    k=fn()(s.f,n,cap,*arrays)
    labels,offsets,members,stats=arrays
    return Islands(labels,offsets[:k+1].copy(),members,*map(int,stats[:4])),int(stats[4])
