"""Check an edge-component partition by proving both inclusions.

Every occurrence of an unordered edge must have one component label.
Conversely, each face must reach the unique root of its claimed component
along decreasing ranks, with two distinct common vertices per parent step.
The witness generator may be replaced: only direct array checks are trusted.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order
from .data import validate_input
import ledger


def edge_runs(f):
    a=f.ravel()
    b=f[:,[1,2,0]].ravel()
    # IDs are int32. Retain the endpoints as distinct lexicographic fields.
    low,high=np.minimum(a,b),np.maximum(a,b)
    order=np.lexsort((high,low))
    prev,nxt=order[:-1],order[1:]
    same=(low[prev]==low[nxt])&(high[prev]==high[nxt])
    starts=np.flatnonzero(np.r_[True,~same]) if len(a) else np.empty(0,np.int64)
    degree=np.diff(np.r_[starts,len(a)])
    return (order//3).astype(np.int32),starts,degree


def membership(n,out):
    offsets,members,labels=out.offsets,out.members,out.labels
    groups=len(offsets)-1
    if (groups<0 or labels.shape!=(n,) or members.shape!=(n,) or
        offsets.shape!=(groups+1,) or offsets[0]!=0 or offsets[-1]!=n or
        any(a.dtype.kind not in "iu" for a in (labels,members,offsets)) or
        np.any(offsets[1:]<=offsets[:-1]) or
        not np.array_equal(np.sort(members),np.arange(n))):
        return False
    expected=np.repeat(np.arange(groups),np.diff(offsets.astype(np.int64)))
    if not np.array_equal(labels[members],expected):
        return False
    if np.any((expected[1:]==expected[:-1])&(members[1:]<=members[:-1])):
        return False
    roots=members[offsets[:-1]]
    return bool(np.all(roots[1:]>roots[:-1]))


def witness(faces,starts,degree,roots,n):
    # Build stars within edge runs, unlike the chain used by the reference.
    # One auxiliary source reaches all declared roots simultaneously.
    repeat=np.repeat(faces[starts],degree)
    mask=repeat!=faces
    a=np.r_[repeat[mask],np.full(len(roots),n,np.int32)]
    b=np.r_[faces[mask],roots]
    graph=coo_matrix((np.ones(len(a),np.int8),(a,b)),shape=(n+1,n+1)).tocsr()
    order,parent=breadth_first_order(graph,n,directed=False,return_predecessors=True)
    order=order[order!=n]
    parent=parent[:n]
    parent[parent==n]=-1
    return order,parent


def validate_tree(s,out,order,parent):
    n=len(s.f)
    if (order.shape!=(n,) or parent.shape!=(n,) or parent.dtype.kind!="i" or
        order.dtype.kind not in "iu" or not np.array_equal(np.sort(order),np.arange(n)) or
        np.any(parent<-1) or np.any(parent>=n)):
        return False
    root_ids=out.members[out.offsets[:-1]]
    if not np.array_equal(np.flatnonzero(parent==-1),root_ids):
        return False
    rank=np.empty(n,np.int32)
    rank[order]=np.arange(n,dtype=np.int32)
    q=np.flatnonzero(parent>=0)
    pred=parent[q]
    if np.any(rank[q]<=rank[pred]) or np.any(out.labels[q]!=out.labels[pred]):
        return False
    # No edge encoding or graph traversal here, just original triangles.
    f,g=s.f[q],s.f[pred]
    count=np.zeros(len(q),np.int32)
    for j in range(3):
        count+=np.any(f[:,j,None]==g,axis=1)
    return bool(np.all(count>=2))


def certify(s,out):
    validate_input(s)
    n=len(s.f)
    if not membership(n,out):
        return dict(ok=False,gates=dict(membership=False))
    faces,starts,degree=edge_runs(s.f)
    roots=out.members[out.offsets[:-1]]
    expected=np.repeat(out.labels[faces[starts]],degree)
    equal=np.array_equal(expected,out.labels[faces])
    stats=(len(degree),int(np.count_nonzero(degree==1)),
           int(np.count_nonzero(degree>=3)),int(degree.max(initial=0)))
    measured=(out.edge_count,out.boundary,out.nonmanifold,out.max_fan)
    order,parent=witness(faces,starts,degree,roots,n)
    tree=validate_tree(s,out,order,parent)
    gates=dict(membership=True,no_split=equal,no_merge=tree,edge_counts=measured==stats)
    return dict(ok=all(gates.values()),gates=gates,verified_edges=stats[0],nodes=n,
                roots=len(roots),tree_edges=int(np.count_nonzero(parent>=0)),
                rank_and_parent_hash=ledger.digest(order,parent))
