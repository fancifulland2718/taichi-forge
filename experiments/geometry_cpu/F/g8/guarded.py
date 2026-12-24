"""Bound sparse chaining work, with an explicit deterministic radix path."""
import numpy as np
import taichi_forge as ti
from .forge import L2,I,Cells,_gather,_centers
from .packed import Packed,_mix
from .radix import Radix


@ti.kernel
def _try_chain(xyz:L2,table:I,links:I,keys:L2,counts:I,inverse:I,limit:ti.i32,
               stats:I) -> ti.i32:
    for i in range(table.shape[0]):
        table[i] = -1
    groups,probes = 0,0
    ti.loop_config(serialize=True)
    for i in range(xyz.shape[0]):
        x,y,z = xyz[i,0],xyz[i,1],xyz[i,2]
        pos = _mix(x,y,z,table.shape[0]-1)
        g = table[pos]
        while g>=0 and probes<limit:
            probes += 1
            if keys[g,0]==x and keys[g,1]==y and keys[g,2]==z:
                break
            g = links[g]
        if probes>=limit:
            groups = 0
            break
        if g<0:
            g = groups
            groups += 1
            links[g] = table[pos]
            table[pos] = g
            keys[g,0],keys[g,1],keys[g,2] = x,y,z
            counts[g] = 0
        counts[g] += 1
        inverse[i] = g
    stats[0] = probes
    return groups


class Guarded(Radix):
    """Dense, chained with a total work bound, or exact stable radix grouping."""
    def solve(self):
        self.stats = dict(route='dense',probes=0)
        if self.dense:
            return Packed.solve(self)
        n = len(self.p)
        table = np.empty(self.slots,np.int32)
        links,counts,inverse = [np.empty(n,np.int32) for _ in range(3)]
        keys = np.empty((n,3),np.int64)
        stats = np.empty(1,np.int32)
        g = _try_chain(self.coords,table,links,keys,counts,inverse,4*n,stats)
        self.stats.update(route='chain' if g else 'radix',probes=int(stats[0]))
        if not g:
            del table,links,counts,inverse,keys
            return Radix.solve(self)
        keys.resize((g,3))
        counts.resize(g)
        offsets = np.empty(g+1,np.int32)
        members = np.empty(n,np.int32)
        _gather(counts,inverse,offsets,links,members)
        centers = np.empty((g,3))
        _centers(self.p,offsets,members,centers)
        return Cells(keys,counts,inverse,offsets,members,centers)
