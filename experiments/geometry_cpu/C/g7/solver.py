"""Robust point-to-point ICP with explicit nearest-neighbour engines.

Native Forge transforms and matches every point, then reduces covariance
in blocks. NumPy handles the median gate and 3x3 SVD. The paired control
uses SciPy cKDTree with the same gate, proposal and convergence policy.
"""
from time import perf_counter_ns as now
import numpy as np
from scipy.spatial import cKDTree
import taichi_forge as ti
from g1 import native,forge
from . import kernels
from .reference import Pose,prepare,rank_ok,fit,gate,angle
from .update import extrapolate


def statistics(partial):
    data = partial.sum(axis=0)
    count = int(data[0])
    if count<3:
        return None,count,0.
    x = data[2:5]/count
    y = data[5:8]/count
    C = data[8:].reshape(3,3)-count*np.outer(x,y)
    u,s,vh = np.linalg.svd(C)
    rms = float(np.sqrt(data[1]/count))
    if s[0]<=1.e-20 or s[1]<=s[0]*1.e-12:
        return None,count,rms
    R = vh.T@u.T
    if np.linalg.det(R)<0.:
        vh[-1] *= -1
        R = vh.T@u.T
    return (R,y-R@x),count,rms


def solve_timed(source,target,*,engine="native",workers=1,limit=100,tol=1.e-9,
                maximum=5.,leaf=16):
    """Estimate source to target, from identity. Return pose and measured stages."""
    t0 = now()
    if engine not in ("native","scipy","scan"):
        raise ValueError(engine)
    if limit<1 or not (tol>0.) or not (1.<=maximum<=20.):
        raise ValueError("invalid stopping or extrapolation parameter")
    R,t = np.eye(3),np.zeros(3)
    if source.shape[0]>=3 and np.all(source==source[0]) and np.isfinite(source).all():
        return Pose(R,t,"degenerate",()),dict(e2e_ns=now()-t0)
    p,q,origin,rms = prepare(source,target)
    if not rank_ok(p) or not rank_ok(q):
        return Pose(R,t,"degenerate",()),dict(e2e_ns=now()-t0)
    t1 = now()
    build_call = build_sync = 0
    if engine=="native":
        tree = native.allocate(len(q),leaf)
        b0 = now()
        native.build_kernel(q,tree.orig_id,tree.bounds,tree.meta,tree.xyz,tree.leaves,48)
        b1 = now()
        ti.sync()
        build_call = b1-b0
        build_sync = now()-b1
    elif engine=="scipy":
        tree = cKDTree(q,leafsize=leaf)
    t2 = now()
    if engine=="native":
        pose = np.empty((3,4),np.float64)
        d = np.empty(len(p),np.float64)
        idx = np.empty(len(p),np.int32)
        partial = np.empty(((len(p)-1)//kernels.BLOCK+1,17),np.float64)
    if engine=="scan":
        out = forge.allocate(len(q),len(p),1)
    history = []
    reason = "iteration_limit"
    previous = rollback = None
    rejected = 0
    query_call = stat_call = sync = 0
    for iteration in range(limit):
        if engine=="native":
            pose[:,:3],pose[:,3] = R,t
            q0 = now()
            kernels.match(p,pose,tree.xyz,tree.orig_id,tree.bounds,tree.meta,tree.leaves,d,idx)
            q1 = now()
            ti.sync()
            sync += now()-q1
        elif engine=="scan":
            current = p@R.T+t
            q0 = now()
            forge.scan_kernel(q,current,1,*out)
            q1 = now()
            ti.sync()
            sync += now()-q1
            d,idx = out[0][:,0],out[1][:,0]
        else:
            current = p@R.T+t
            q0 = now()
            d,idx = tree.query(current,k=1,eps=0.,workers=workers)
            q1 = now()
        query_call += q1-q0
        cap = gate(d)
        if rollback is not None and cap>1.02*rollback[2]:
            R,t = rollback[:2]
            rollback = previous = None
            rejected += 1
            continue
        if engine=="native":
            a0 = now()
            kernels.accumulate(p,q,d,idx,cap,partial)
            a1 = now()
            ti.sync()
            sync += now()-a1
            stat_call += a1-a0
            estimate,count,residual = statistics(partial)
        else:
            keep = d<=cap
            count = int(keep.sum())
            estimate = fit(p[keep],q[idx[keep]]) if count>=3 else None
            residual = float(np.sqrt(np.mean(d[keep]**2))) if count else 0.
        if estimate is None:
            reason = "degenerate"
            break
        new_R,new_t = estimate
        delta = max(angle(new_R.T@R),float(np.linalg.norm(new_t-t)))
        R,t,previous,factor = extrapolate(R,t,new_R,new_t,previous,maximum)
        rollback = (new_R,new_t,cap) if factor>1. else None
        history.append((count,residual,cap,delta,factor))
        if delta<=tol:
            reason="converged"
            break
    result = Pose(R,t*rms+(origin-R@origin),reason,tuple(history))
    t3 = now()
    timings = dict(e2e_ns=t3-t0,prepare_ns=t1-t0,build_ns=t2-t1,
                   build_call_ns=build_call if engine=="native" else None,
                   build_sync_ns=build_sync,match_call_ns=query_call,statistics_call_ns=stat_call,
                   solve_ns=t3-t2,sync_ns=sync,
                   host_ns=t3-t0-(t2-t1)-query_call-stat_call-sync,
                   resident_ns=query_call+stat_call+sync if engine!="scipy" else None,
                   transfer_explicit_ns=0,hidden_transfer_ns=None,
                   iterations=iteration+1,accepted_steps=len(history),rejected_extrapolations=rejected)
    return result,timings


def solve(source,target,**kwargs):
    return solve_timed(source,target,**kwargs)[0]
