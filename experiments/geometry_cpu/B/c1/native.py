"""Native linear counting control for densely numbered indexed triangles."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
from .data import Islands,validate_input

_LIB=Path(__file__).resolve().parents[1]/"build"/"island.so"
_I=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")


@lru_cache
def _components():
    fn=ct.CDLL(str(_LIB)).island_components
    fn.restype=ct.c_int
    fn.argtypes=[_I,ct.c_int,ct.c_int,_I,_I,_I,_I]
    return fn


def native(s):
    validate_input(s)
    n=len(s.f)
    if s.nv>max(8*n,128) or n>=2**29:
        raise ValueError("native control requires densely numbered int32 vertices")
    labels=np.empty(n,np.int32)
    offsets=np.empty(n+1,np.int32)
    members=np.empty(n,np.int32)
    stats=np.empty(4,np.int32)
    count=_components()(s.f,n,s.nv,labels,offsets,members,stats)
    return Islands(labels,offsets[:count+1].copy(),members,*map(int,stats))
