"""C1 shared-edge components on indexed triangles, including k-way fans."""
from dataclasses import dataclass
import numpy as np
import taichi_forge as ti
from runtime_b import init
from .data import validate_input, Islands

I = ti.types.ndarray(dtype=ti.i32, ndim=1)
I64 = ti.types.ndarray(dtype=ti.i64, ndim=1)
IJ = ti.types.ndarray(dtype=ti.i32, ndim=2)


@ti.func
def _find(parent,i):
    x = i
    while parent[x] >= 0:
        next_id = parent[x]
        if parent[next_id] >= 0:
            parent[x] = parent[next_id]
        x = next_id
    return x


@ti.func
def _join(parent,a,b):
    x,y = _find(parent,a),_find(parent,b)
    if x != y:
        # Negative cardinality at a root.
        if parent[x] > parent[y]:
            x,y = y,x
        parent[x] = parent[x]+parent[y]
        parent[y] = x


@ti.kernel
def encode(f: IJ, nv: ti.i32, key: I64):
    for i in range(f.shape[0]):
        for k in ti.static(range(3)):
            a,b = f[i,k],f[i,(k+1)%3]
            key[3*i+k] = ti.cast(ti.min(a,b),ti.i64)*nv+ti.max(a,b)


@ti.kernel
def sorted_union(key: I64, order: I, parent: I, stats: I):
    for i in range(parent.shape[0]):
        parent[i] = -1
    edges,boundary,nonmanifold,peak = 0,0,0,0
    prev = ti.cast(-1,ti.i64)
    size,owner = 0,-1
    ti.loop_config(serialize=True)
    for k in range(order.shape[0]):
        idx = order[k]
        h = key[idx]
        if h != prev:
            edges += 1
            boundary += 1
            prev = h
            size = 1
            owner = idx//3
        else:
            size += 1
            if size == 2:
                boundary -= 1
            if size == 3:
                nonmanifold += 1
            _join(parent,owner,idx//3)
        peak = ti.max(peak,size)
    stats[0],stats[1],stats[2],stats[3] = edges,boundary,nonmanifold,peak


@ti.kernel
def hashed_union(f: IJ, nv: ti.i32, table: I64, owner: I, fan: I, parent: I, stats: I):
    for i in range(table.shape[0]):
        table[i] = -1
    for i in range(f.shape[0]):
        parent[i] = -1
    edges,boundary,nonmanifold,peak = 0,0,0,0
    mask = table.shape[0]-1
    ti.loop_config(serialize=True)
    for c in range(3*f.shape[0]):
        i,k = c//3,c%3
        a,b = f[i,k],f[i,(k+1)%3]
        lo,hi = ti.cast(ti.min(a,b),ti.i64),ti.cast(ti.max(a,b),ti.i64)
        pair = lo*nv+hi
        h = (lo*73856093) ^ (hi*19349663)
        slot = ti.cast((h ^ (h>>17)) & ti.cast(mask,ti.i64),ti.i32)
        while table[slot] >= 0 and table[slot] != pair:
            slot = (slot+1)&mask
        if table[slot] < 0:
            table[slot] = pair
            owner[slot] = i
            fan[slot] = 1
            edges += 1
            boundary += 1
        else:
            size = fan[slot]+1
            fan[slot] = size
            if size == 2:
                boundary -= 1
            if size == 3:
                nonmanifold += 1
            _join(parent,owner[slot],i)
        peak = ti.max(peak,fan[slot])
    stats[0],stats[1],stats[2],stats[3] = edges,boundary,nonmanifold,peak


@ti.kernel
def compact(parent: I, remap: I, labels: I, offsets: I, members: I) -> ti.i32:
    for i in range(remap.shape[0]):
        remap[i] = -1
    n = 0
    offsets[0] = 0
    ti.loop_config(serialize=True)
    for i in range(parent.shape[0]):
        root = _find(parent,i)
        if remap[root] < 0:
            remap[root] = n
            offsets[n+1] = offsets[n]-parent[root]
            n += 1
        labels[i] = remap[root]
    for i in range(n):
        remap[i] = offsets[i]
    ti.loop_config(serialize=True)
    for i in range(labels.shape[0]):
        label = labels[i]
        members[remap[label]] = i
        remap[label] = remap[label]+1
    return n


@dataclass(slots=True)
class Work:
    key: np.ndarray
    owner: np.ndarray
    fan: np.ndarray
    parent: np.ndarray
    stats: np.ndarray
    remap: np.ndarray
    labels: np.ndarray
    offsets: np.ndarray
    members: np.ndarray


def workspace(s,method):
    validate_input(s)
    if method not in ('sort','hash'):
        raise ValueError("unknown method")
    n = len(s.f)
    cap = 1 << (max(4*n,16)-1).bit_length() if method=='hash' else 0
    def i(size):
        return np.empty(size,np.int32)
    return Work(np.empty(cap if cap else 3*n,np.int64),i(cap),i(cap),i(n),i(4),i(n),i(n),i(n+1),i(n))


def run(s,w,method):
    if method=='sort':
        encode(s.f,s.nv,w.key)
        ti.sync()
        order=np.argsort(w.key).astype(np.int32)
        sorted_union(w.key,order,w.parent,w.stats)
    elif method=='hash':
        hashed_union(s.f,s.nv,w.key,w.owner,w.fan,w.parent,w.stats)
    else:
        raise ValueError("unknown method")
    return compact(w.parent,w.remap,w.labels,w.offsets,w.members)


def finish(w,ncomp):
    return Islands(w.labels,w.offsets[:ncomp+1].copy(),w.members,*map(int,w.stats))


def islands(s,method='hash'):
    init()
    w=workspace(s,method)
    ncomp=run(s,w,method)
    ti.sync()
    return finish(w,ncomp)
