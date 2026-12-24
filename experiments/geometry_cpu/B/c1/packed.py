"""Compact alternatives to explicit edge/owner/fan arrays.

For dense vertex IDs, pack the edge and payload into one signed int64. The
grid variant uses only int32 arrays indexed by the two endpoints. All methods
leave output labels in first-face order.
"""
from dataclasses import dataclass
import numpy as np
import taichi_forge as ti
from runtime_b import init
from .data import validate_input,Islands
from .forge import I,I64,IJ,_find,_join


@ti.func
def _compact(parent,remap,labels,offsets,members):
    for i in range(parent.shape[0]):
        remap[i]=-1
    n=0
    offsets[0]=0
    for i in range(parent.shape[0]):
        root=_find(parent,i)
        if remap[root]<0:
            remap[root]=n
            offsets[n+1]=offsets[n]-parent[root]
            n+=1
        labels[i]=remap[root]
    for i in range(n):
        remap[i]=offsets[i]
    for i in range(parent.shape[0]):
        k=labels[i]
        members[remap[k]]=i
        remap[k]=remap[k]+1
    return n


@ti.kernel
def packed_encode(f:IJ,nv:ti.i32,bits:ti.i32,code:I64):
    for i in range(f.shape[0]):
        for k in ti.static(range(3)):
            a,b=f[i,k],f[i,(k+1)%3]
            pair=ti.cast(ti.min(a,b),ti.i64)*nv+ti.max(a,b)
            code[3*i+k]=(pair<<bits)+i


@ti.kernel
def ordered(code:I64,bits:ti.i32,parent:I,remap:I,labels:I,offsets:I,members:I,
            stats:I)->ti.i32:
    mask=(ti.cast(1,ti.i64)<<bits)-1
    for i in range(parent.shape[0]):
        parent[i]=-1
    prev=ti.cast(-1,ti.i64)
    owner,degree=-1,0
    edges,boundary,nonmanifold,peak=0,0,0,0
    ti.loop_config(serialize=True)
    for i in range(code.shape[0]):
        encoded=code[i]
        pair=encoded>>bits
        face=ti.cast(encoded&mask,ti.i32)
        if pair==prev:
            degree+=1
            if degree==2:
                boundary-=1
            if degree==3:
                nonmanifold+=1
            _join(parent,owner,face)
        else:
            edges+=1
            boundary+=1
            prev=pair
            owner=face
            degree=1
        peak=ti.max(peak,degree)
    stats[0],stats[1],stats[2],stats[3]=edges,boundary,nonmanifold,peak
    n=0
    ti.loop_config(serialize=True)
    for _ in range(1):
        n=_compact(parent,remap,labels,offsets,members)
    return n


@ti.kernel
def hash_compact(f:IJ,nv:ti.i32,bits:ti.i32,table:I64,overflow:IJ,parent:I,
                 remap:I,labels:I,offsets:I,members:I,stats:I)->ti.i32:
    payload=(ti.cast(1,ti.i64)<<bits)-1
    mask=table.shape[0]-1
    nf=f.shape[0]
    for i in range(table.shape[0]):
        table[i]=0
    for i in range(nf):
        parent[i]=-1
    edges,boundary,nonmanifold,peak=0,0,0,0
    ti.loop_config(serialize=True)
    for c in range(3*nf):
        i,k=c//3,c%3
        a,b=f[i,k],f[i,(k+1)%3]
        lo,hi=ti.cast(ti.min(a,b),ti.i64),ti.cast(ti.max(a,b),ti.i64)
        pair=lo*nv+hi
        h=(lo*73856093)^(hi*19349663)
        slot=ti.cast((h^(h>>17))&ti.cast(mask,ti.i64),ti.i32)
        while table[slot]!=0 and (table[slot]>>bits)!=pair:
            slot=(slot+1)&mask
        entry=table[slot]
        if entry==0:
            # Repeated-vertex triangles are invalid, so pair > 0.
            table[slot]=(pair<<bits)+i
            edges+=1
            boundary+=1
            peak=ti.max(peak,1)
        else:
            state=ti.cast(entry&payload,ti.i32)
            first=0
            if state<nf:
                # Second visit, mark degree two without a fan counter.
                first=state
                table[slot]=entry+nf
                boundary-=1
                peak=ti.max(peak,2)
            elif state<2*nf:
                # Spill only a nonmanifold edge. At most nf such edges exist.
                first=state-nf
                overflow[nonmanifold,0]=first
                overflow[nonmanifold,1]=3
                table[slot]=(pair<<bits)+2*nf+nonmanifold
                nonmanifold+=1
                peak=ti.max(peak,3)
            else:
                j=state-2*nf
                first=overflow[j,0]
                count=overflow[j,1]+1
                overflow[j,1]=count
                peak=ti.max(peak,count)
            _join(parent,first,i)
    stats[0],stats[1],stats[2],stats[3]=edges,boundary,nonmanifold,peak
    n=0
    ti.loop_config(serialize=True)
    for _ in range(1):
        n=_compact(parent,remap,labels,offsets,members)
    return n


@ti.kernel
def by_endpoint(f:IJ,head:I,nxt:I,high:I,stamp:I,owner:I,degree:I,parent:I,
                remap:I,labels:I,offsets:I,members:I,stats:I)->ti.i32:
    for i in range(head.shape[0]):
        head[i],stamp[i]=-1,-1
    for i in range(parent.shape[0]):
        parent[i]=-1
    # One linked list per lower endpoint. Every edge is inspected once to
    # build the lists and once to consume them, even if all share a vertex.
    ti.loop_config(serialize=True)
    for i in range(f.shape[0]):
        for k in ti.static(range(3)):
            a,b=f[i,k],f[i,(k+1)%3]
            low=ti.min(a,b)
            c=3*i+k
            high[c]=ti.max(a,b)
            nxt[c]=head[low]
            head[low]=c
    edges,boundary,nonmanifold,peak=0,0,0,0
    ti.loop_config(serialize=True)
    for lo in range(head.shape[0]):
        c=head[lo]
        while c>=0:
            hi=high[c]
            if stamp[hi]!=lo:
                stamp[hi]=lo
                owner[hi]=c//3
                degree[hi]=1
                edges+=1
                boundary+=1
            else:
                num=degree[hi]+1
                degree[hi]=num
                if num==2:
                    boundary-=1
                if num==3:
                    nonmanifold+=1
                _join(parent,owner[hi],c//3)
            peak=ti.max(peak,degree[hi])
            c=nxt[c]
    stats[0],stats[1],stats[2],stats[3]=edges,boundary,nonmanifold,peak
    n=0
    ti.loop_config(serialize=True)
    for _ in range(1):
        n=_compact(parent,remap,labels,offsets,members)
    return n


@dataclass(slots=True)
class Buffers:
    method: str
    bits: int
    scratch: tuple
    parent: np.ndarray
    remap: np.ndarray
    labels: np.ndarray
    offsets: np.ndarray
    members: np.ndarray
    stats: np.ndarray

    def tails(self):
        return self.parent,self.remap,self.labels,self.offsets,self.members,self.stats

    def footprint(self):
        return sum(a.nbytes for a in (*self.scratch,*self.tails()))


def prepare(s,method):
    validate_input(s)
    n=len(s.f)
    bits=(max(3*n if method=="compact" else n,2)-1).bit_length()
    def i(shape):
        return np.empty(shape,np.int32)
    if n>=2**29:
        raise ValueError("face extent exceeds int32 scratch contract")
    if method in ("ordered","compact") and (int(s.nv)**2)<<bits > 2**63:
        raise ValueError("packed key exceeds signed 63 bits")
    if method=="ordered":
        scratch=(np.empty(3*n,np.int64),)
    elif method=="compact":
        cap=1<<(max(4*n,16)-1).bit_length()
        scratch=(np.empty(cap,np.int64),i((n,2)))
    elif method in ("endpoint","counting"):
        if s.nv>max(8*n,128):
            raise ValueError("endpoint workspace requires dense vertex IDs")
        if method=="counting":
            scratch=(i(s.nv),i((3*n,2)),i((s.nv,3)))
        else:
            scratch=(i(s.nv),i(3*n),i(3*n),i(s.nv),i(s.nv),i(s.nv))
    else:
        raise ValueError("unknown packed method")
    return Buffers(method,bits,scratch,i(n),i(n),i(n),i(n+1),i(n),i(4))


def run(s,w):
    if w.method=="ordered":
        keys=w.scratch[0]
        packed_encode(s.f,s.nv,w.bits,keys)
        ti.sync()
        keys.sort()
        return ordered(keys,w.bits,*w.tails())
    if w.method=="compact":
        return hash_compact(s.f,s.nv,w.bits,*w.scratch,*w.tails())
    if w.method=="counting":
        return counting(s.f,*w.scratch,*w.tails())
    if w.method=="endpoint":
        return by_endpoint(s.f,*w.scratch,*w.tails())
    raise ValueError("unknown packed method")


def finish(w,n):
    return Islands(w.labels,w.offsets[:n+1].copy(),w.members,*map(int,w.stats))


def packed(s,method):
    init()
    w=prepare(s,method)
    n=run(s,w)
    ti.sync()
    return finish(w,n)


@ti.kernel
def counting(f:IJ,ptr:I,edge:IJ,slots:IJ,parent:I,remap:I,labels:I,offsets:I,
             members:I,stats:I)->ti.i32:
    # Contiguous per-vertex rows, without explicitly materializing a dual CSR.
    for i in range(ptr.shape[0]):
        ptr[i],slots[i,0] = 0,-1
    for i in range(parent.shape[0]):
        parent[i] = -1
    ti.loop_config(serialize=True)
    for i in range(f.shape[0]):
        for k in ti.static(range(3)):
            low = ti.min(f[i,k],f[i,(k+1)%3])
            ptr[low] = ptr[low]+1
    total = 0
    ti.loop_config(serialize=True)
    for i in range(ptr.shape[0]):
        d=ptr[i]
        ptr[i]=total
        total+=d
    ti.loop_config(serialize=True)
    for i in range(f.shape[0]):
        for k in ti.static(range(3)):
            a,b=f[i,k],f[i,(k+1)%3]
            lo,hi=ti.min(a,b),ti.max(a,b)
            j=ptr[lo]
            edge[j,0],edge[j,1]=hi,i
            ptr[lo]=j+1
    edges,boundary,nonmanifold,peak=0,0,0,0
    begin=0
    ti.loop_config(serialize=True)
    for low in range(ptr.shape[0]):
        end=ptr[low]
        for j in range(begin,end):
            hi,face=edge[j,0],edge[j,1]
            if slots[hi,0]!=low:
                slots[hi,0],slots[hi,1],slots[hi,2]=low,face,1
                edges+=1
                boundary+=1
            else:
                fan=slots[hi,2]+1
                slots[hi,2]=fan
                if fan==2:
                    boundary-=1
                if fan==3:
                    nonmanifold+=1
                _join(parent,slots[hi,1],face)
            peak=ti.max(peak,slots[hi,2])
        begin=end
    stats[0],stats[1],stats[2],stats[3]=edges,boundary,nonmanifold,peak
    n=0
    ti.loop_config(serialize=True)
    for _ in range(1):
        n=_compact(parent,remap,labels,offsets,members)
    return n
