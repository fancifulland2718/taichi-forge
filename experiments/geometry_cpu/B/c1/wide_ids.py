"""Exact C1 over full-range uint64 vertex names.

The graph still has one node per triangle. A name can include a part or
namespace prefix. Never use an all-ones sentinel in the key itself. Tables
have explicit occupancy. Every hashed key is compared in full.
"""
from dataclasses import dataclass
import numpy as np
import taichi_forge as ti
from runtime_b import init
from .forge import I,IJ,_join
from .packed import _compact,counting
from .data import Islands
import ledger

U=ti.types.ndarray(dtype=ti.u64,ndim=1)
UJ=ti.types.ndarray(dtype=ti.u64,ndim=2)


@dataclass(slots=True)
class Names:
    f:np.ndarray

    def digest(self):
        return ledger.digest(self.f)


def validate(s):
    f=s.f
    if (f.ndim!=2 or f.shape[1]!=3 or f.dtype!=np.uint64 or not f.flags.c_contiguous or
        not 1<=len(f)<2**26 or np.any((f[:,0]==f[:,1])|(f[:,1]==f[:,2])|(f[:,2]==f[:,0]))):
        raise ValueError("expected nonempty contiguous uint64 triples of distinct names")


@ti.func
def _mix(x):
    x=(x^(x>>30))*ti.u64(0xbf58476d1ce4e5b9)
    x=(x^(x>>27))*ti.u64(0x94d049bb133111eb)
    return x^(x>>31)


@ti.kernel
def direct(f:UJ,key:UJ,first:I,degree:I,parent:I,remap:I,labels:I,offsets:I,
           members:I,stats:I)->ti.i32:
    for i in range(degree.shape[0]):
        degree[i]=0
    for i in range(parent.shape[0]):
        parent[i]=-1
    edges,boundary,nonmanifold,peak,max_walk=0,0,0,0,0
    mask=degree.shape[0]-1
    ti.loop_config(serialize=True)
    for e in range(3*f.shape[0]):
        i=e//3
        k=e%3
        a,b=f[i,k],f[i,(k+1)%3]
        if a>b:
            a,b=b,a
        hash_value=_mix(a+ti.u64(0x9e3779b97f4a7c15))^(_mix(b)*ti.u64(0xd6e8feb86659fd93))
        h=ti.cast(hash_value,ti.i32)&mask
        walks=1
        while degree[h]>0:
            if key[h,0]==a and key[h,1]==b:
                break
            h=(h+1)&mask
            walks+=1
        max_walk=ti.max(max_walk,walks)
        d=degree[h]+1
        degree[h]=d
        if d==1:
            key[h,0],key[h,1]=a,b
            first[h]=i
            edges+=1
            boundary+=1
        else:
            _join(parent,first[h],i)
            if d==2:
                boundary-=1
            if d==3:
                nonmanifold+=1
        peak=ti.max(peak,d)
    stats[0],stats[1],stats[2],stats[3]=edges,boundary,nonmanifold,peak
    stats[4]=max_walk
    n=0
    ti.loop_config(serialize=True)
    for _ in range(1):
        n=_compact(parent,remap,labels,offsets,members)
    return n


@ti.kernel
def compress(f:UJ,keys:U,ids:I,out:IJ,stats:I)->ti.i32:
    for i in range(ids.shape[0]):
        ids[i]=-1
    count,peak=0,0
    mask=keys.shape[0]-1
    ti.loop_config(serialize=True)
    for i in range(f.shape[0]):
        for k in range(3):
            a=f[i,k]
            h=ti.cast(_mix(a),ti.i32)&mask
            steps=1
            while ids[h]>=0:
                if keys[h]==a:
                    break
                steps+=1
                h=(h+1)&mask
            peak=ti.max(peak,steps)
            if ids[h]<0:
                ids[h]=count
                keys[h]=a
                count+=1
            out[i,k]=ids[h]
    stats[4]=peak
    return count


@dataclass(slots=True)
class Buffers:
    method:str
    aux:tuple
    tail:tuple

    @property
    def memory(self):
        return sum(a.nbytes for a in self.aux+self.tail)


def prepare(s,method):
    validate(s)
    n=len(s.f)
    cap=1<<(max(16,4*n)-1).bit_length()
    def i(q):
        return np.empty(q,np.int32)
    if method=="direct":
        aux=(np.empty((cap,2),np.uint64),i(cap),i(cap))
    elif method=="compress":
        aux=(np.empty(cap,np.uint64),i(cap),i((n,3)),i(3*n),i((3*n,2)),i((3*n,3)))
    else:
        raise ValueError("expected direct or compress")
    return Buffers(method,aux,(i(n),i(n),i(n),i(n+1),i(n),i(5)))


def run(s,w):
    if w.method=="direct":
        return direct(s.f,*w.aux,*w.tail)
    key,ids,f,ptr,edge,slots=w.aux
    nv=compress(s.f,key,ids,f,w.tail[-1])
    return counting(f,ptr[:nv],edge,slots[:nv],*w.tail)


def finish(w,n):
    _,_,labels,offsets,members,stats=w.tail
    return Islands(labels,offsets[:n+1].copy(),members,*map(int,stats[:4]))


def solve(s,method="compress"):
    init()
    w=prepare(s,method)
    k=run(s,w)
    ti.sync()
    return finish(w,k),dict(bytes=w.memory,max_walk=int(w.tail[-1][4]))
