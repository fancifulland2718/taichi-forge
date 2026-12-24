"""Known graph and deterministic CSR-style membership verification."""
import numpy as np


def verify(p, r, ref, v0):
    n=len(p.labels)
    k=int(p.labels.max())+1
    ncomp=len(r.offsets)-1
    start,end=r.offsets[:-1],r.offsets[1:]
    dense = np.array_equal(np.unique(r.labels),np.arange(ncomp))
    membership = (ncomp==k and len(r.members)==n and r.offsets[0]==0
                  and r.offsets[-1]==n and np.all(end>start)
                  and np.array_equal(np.sort(r.members),np.arange(n)))
    if membership:
        row = np.repeat(np.arange(ncomp),end-start)
        membership = (np.array_equal(row,r.labels[r.members]) and
                      np.all((np.diff(r.members)>0)|(np.diff(row)>0)))
    wrong = int(np.count_nonzero(r.labels!=p.labels))
    hashes={"sort":v0.digest(),"hash":r.digest(),"scipy":ref.digest()}
    gates = dict(truth=wrong==0,compact=dense and membership,
                 fan=r.max_fan==p.high_fan,exact=len(set(hashes.values()))==1)
    return dict(ok=bool(all(gates.values())),gates={k:bool(v) for k,v in gates.items()},
                nodes=n,vertices=p.source.nv,components=ncomp,expected_components=k,
                mismatches=wrong,max_component=int(np.max(end-start)),min_component=int(np.min(end-start)),
                unique_edges=r.edge_count,boundary=r.boundary,nonmanifold=r.nonmanifold,
                max_incidence=r.max_fan,hashes=hashes)
