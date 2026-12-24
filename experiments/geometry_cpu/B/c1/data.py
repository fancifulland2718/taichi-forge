"""Triangle edge-connectivity data with known latent islands.

A graph node is a triangle. A ring of w quads has 2w triangles and 2w
vertex IDs. Hard cases mix a long chain, point-only contact, and high-valence
shared edges. Vertices and triangles are shuffled independently.
"""
from dataclasses import dataclass
import numpy as np
import ledger


@dataclass(slots=True)
class Faces:
    f: np.ndarray
    nv: int

    def digest(self):
        return ledger.digest(self.f,[self.nv])


@dataclass(slots=True)
class Example:
    source: Faces
    labels: np.ndarray
    high_fan: int

    def digest(self):
        return self.source.digest()


@dataclass(slots=True)
class Islands:
    labels: np.ndarray
    offsets: np.ndarray
    members: np.ndarray
    edge_count: int
    boundary: int
    nonmanifold: int
    max_fan: int

    def digest(self):
        return ledger.digest(self.labels,self.offsets,self.members,
                             [self.edge_count,self.boundary,self.nonmanifold,self.max_fan])


def validate_input(s):
    f=s.f
    if not (f.ndim==2 and f.shape[1]==3 and f.dtype==np.int32 and f.flags.c_contiguous):
        raise ValueError("need C-contiguous int32[M,3]")
    if not 0 <= s.nv < 2**31:
        raise ValueError("vertex extent out of range")
    if len(f)>0 and (int(f.min())<0 or int(f.max())>=s.nv):
        raise ValueError("vertex index out of range")
    if np.any((f[:,0]==f[:,1])|(f[:,1]==f[:,2])|(f[:,2]==f[:,0])):
        raise ValueError("repeated vertex in triangle")


def _widths(quads,hard,rng):
    low,high = (3,12) if hard else (7,64)
    sizes=[]
    if hard:
        first = int(quads*rng.uniform(.36,.54))
        sizes.append(first)
        quads -= first
    while quads >= 2*low:
        w = int(rng.integers(low,min(high,quads-low)+1))
        sizes.append(w)
        quads -= w
    if quads>=low:
        sizes.append(quads)
    else:
        sizes[-1]+=quads
    return np.asarray(sizes,dtype=np.int32)


def make(size, family="regular",seed=17):
    if size<128 or size%2 or family not in ledger.FAMILIES:
        raise ValueError("need even face count >=128 and a known family")
    rng=np.random.default_rng(seed)
    hard=family=="hard"
    widths=_widths(size//2,hard,rng)
    starts=np.cumsum(widths,dtype=np.int32)-widths
    region=np.repeat(np.arange(len(widths),dtype=np.int32),widths)
    q=np.arange(size//2,dtype=np.int32)
    end=q+1
    end[starts+widths-1]=starts
    a,b,c,d=2*q,2*q+1,2*end,2*end+1
    quads=np.stack((a,c,b,c,d,b),axis=1)
    fan=2
    groups=np.arange(len(widths),dtype=np.int32)
    if hard:
        # All strips meet at vertex 0. Only a subset share edge (0,1).
        # Duplicate the cross-edge halfway along each merged strip to turn
        # cycles into long chains while preserving the number of used IDs.
        fan_strips=min(len(widths),max(3,int(np.sqrt(len(widths))*1.7)))
        merge=starts[1:]
        prev=merge+widths[1:]-1
        quads[merge,0]=0
        quads[prev,1]=0
        quads[prev,3]=0
        halfway=merge+widths[1:]//2-1
        quads[halfway,1]=2*merge
        quads[halfway,3]=2*merge
        share=fan_strips-1
        quads[merge[:share],2]=1
        quads[merge[:share],5]=1
        quads[prev[:share],4]=1
        quads[halfway[:share],4]=2*merge[:share]+1
        groups[:fan_strips]=0
        fan=2*fan_strips
    f=quads.reshape(-1,3)
    # Independent vertex numbering, winding, cyclic order and face permutation.
    f=rng.permutation(size).astype(np.int32)[f]
    random_corners=np.argsort(rng.random((size,3)),axis=1)
    f=np.take_along_axis(f,random_corners,axis=1)
    order=rng.permutation(size)
    expected=np.repeat(groups[region],2)[order]
    idx,inverse=np.unique(expected,return_index=True,return_inverse=True)[1:]
    labels=np.argsort(np.argsort(idx))[inverse].astype(np.int32)
    return Example(Faces(np.ascontiguousarray(f[order]),size),labels,fan)
