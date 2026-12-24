"""Full uint64 namespace stress. Valid triangles even after losing a tag."""
import numpy as np
from .data import make as source
from .wide_ids import Names


def make(n,family,seed):
    if n<128 or n&(n-1):
        raise ValueError("use a power-of-two base mesh")
    s=source(n,family,seed).source
    rng=np.random.default_rng(seed+104729)
    if family=="regular":
        lo=np.arange(n,dtype=np.uint64)
        lo[-1]=np.uint64(2**32-1)
        hi=rng.integers(0,2**32,n,dtype=np.uint64)
        hi[0],hi[-1]=np.uint64(0),np.uint64(2**32-1)
        names=(hi<<np.uint64(32))|lo
        xor=None
    elif family=="hard":
        # Pair vertices across two namespaces, but never pair two corners
        # of one source face. Thus truncating to uint32 still gives legal
        # triangles, and a wrong island result cannot be caught by checking
        # only for repeated corners.
        f=s.f
        used=(f^np.roll(f,-1,axis=1)).ravel()
        candidates=np.setdiff1d(np.arange(n//2,n,dtype=np.int32),used)
        if not len(candidates):
            raise ValueError("this particular input lacks a usable namespace pairing")
        xor=int(rng.choice(candidates))
        v=np.arange(n,dtype=np.int32)
        second=v>=n//2
        slot=np.where(second,v^xor,v)
        tag=rng.permutation(n//2).astype(np.uint64)
        tag[tag==n//2-1]=np.uint64(2**32-1)
        names=np.where(second,np.uint64(0xffffffff00000000),np.uint64(0))|tag[slot]
    else:
        raise ValueError("unknown source")
    assert len(np.unique(names))==n and names.min()==0 and names.max()==np.uint64(2**64-1)
    data=Names(np.ascontiguousarray(names[s.f]))
    return data,s,xor


def sample(n,family,seed):
    return make(n,family,seed)[0]
