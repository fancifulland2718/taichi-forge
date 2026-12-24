"""Independent grouped lexicographic pairs and ordered SciPy components."""
from types import SimpleNamespace
import numpy as np
from scipy.sparse import coo_matrix
from .wide_ids import validate
from .reference import label
from .certificate import edge_runs,membership,witness,validate_tree


def graph(s):
    validate(s)
    n=len(s.f)
    a,b=s.f.ravel(),s.f[:,[2,0,1]].ravel()
    lo,hi=np.minimum(a,b),np.maximum(a,b)
    order=np.lexsort((lo,hi))
    p,q=order[:-1],order[1:]
    neighbor=(lo[p]==lo[q])&(hi[p]==hi[q])
    i,j=p[neighbor]//3,q[neighbor]//3
    matrix=coo_matrix((np.ones(len(i),np.int8),(i,j)),shape=(n,n)).tocsr()
    fan=np.diff(np.r_[0,np.flatnonzero(~neighbor)+1,len(a)])
    return matrix,(len(fan),int((fan==1).sum()),int((fan>=3).sum()),int(fan.max()))


def reference(s):
    return label(*graph(s))


def proof(s,out):
    validate(s)
    n=len(s.f)
    assert membership(n,out)
    faces,starts,fans=edge_runs(s.f)
    expected=(len(fans),int((fans==1).sum()),int((fans>2).sum()),int(fans.max()))
    assert (out.edge_count,out.boundary,out.nonmanifold,out.max_fan)==expected
    groups=out.labels[faces]
    assert np.array_equal(groups,np.repeat(groups[starts],fans))
    roots=out.members[out.offsets[:-1]]
    rank,parent=witness(faces,starts,fans,roots,n)
    assert validate_tree(SimpleNamespace(f=s.f),out,rank,parent)
    return dict(components=len(roots),forest_edges=int(np.count_nonzero(parent>=0)),
                edges=expected[0],max_fan=expected[-1])
