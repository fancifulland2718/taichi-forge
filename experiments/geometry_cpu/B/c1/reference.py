"""Independent edge grouping and SciPy CSR connected components."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .data import Islands, validate_input


def graph(s):
    validate_input(s)
    n = len(s.f)
    a,b=s.f.ravel(),np.roll(s.f,-1,axis=1).ravel()
    keys = np.minimum(a,b).astype(np.int64)*s.nv+np.maximum(a,b)
    order=np.argsort(keys)
    k=keys[order]
    adjacent=k[1:]==k[:-1]
    # A chain of k-1 links is sufficient for a k-way nonmanifold fan.
    left,right=order[:-1][adjacent]//3,order[1:][adjacent]//3
    agraph=coo_matrix((np.ones(len(left),np.int8),(left,right)),shape=(n,n)).tocsr()
    if not n:
        return agraph,(0,0,0,0)
    degree=np.diff(np.r_[0,np.flatnonzero(~adjacent)+1,len(k)])
    return agraph,(len(degree),int((degree==1).sum()),int((degree>2).sum()),int(degree.max()))


def label(graph,stats):
    count,labels=connected_components(graph,directed=False)
    # Dense labels in order of first input face. Do not rely on library IDs.
    first=np.full(count,len(labels),np.int32)
    np.minimum.at(first,labels,np.arange(len(labels),dtype=np.int32))
    rank=np.empty(count,np.int32)
    rank[np.argsort(first)]=np.arange(count,dtype=np.int32)
    labels=rank[labels]
    members=np.argsort(labels,kind='stable').astype(np.int32)
    offsets=np.empty(count+1,np.int32)
    offsets[0]=0
    offsets[1:]=np.cumsum(np.bincount(labels,minlength=count))
    return Islands(labels,offsets,members,*stats)


def reference(s):
    return label(*graph(s))
