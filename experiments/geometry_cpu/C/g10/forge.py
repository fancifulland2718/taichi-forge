"""Forge TSDF kernels. All accumulations preserve temporal frame order."""
import numpy as np
import taichi_forge as ti
from .inputs import NEAR,FAR
from .planes import build,validate

F3 = ti.types.ndarray(dtype=ti.f64,ndim=3)
F2 = ti.types.ndarray(dtype=ti.f64,ndim=2)
I3 = ti.types.ndarray(dtype=ti.i32,ndim=3)


@ti.func
def _measure(depth:ti.template(),weight:ti.template(),K:ti.template(),
             f,X,Y,Z,mu,remaining):
    mass = 0
    num = ti.f64(0.)
    if Z>0. and remaining>0:
        # Clip in float before integer conversion, including near Z = 0.
        u = (X/Z)*K[f,0]+K[f,2]+.5
        v = (Y/Z)*K[f,1]+K[f,3]+.5
        if 0.<=u<depth.shape[2] and 0.<=v<depth.shape[1]:
            a,b = ti.cast(u,ti.i32),ti.cast(v,ti.i32)
            d = depth[f,b,a]
            if NEAR<=d<=FAR and d-Z >= -mu:
                mass = ti.min(remaining,weight[f,b,a])
                num = ti.cast(mass,ti.f64)*ti.min(1.,(d-Z)/mu)
    return num,mass


@ti.func
def _observe(depth:ti.template(),weight:ti.template(),E:ti.template(),K:ti.template(),
             f,x,y,z,mu,remaining):
    X = E[f,0,0]*x+E[f,0,1]*y+E[f,0,2]*z+E[f,0,3]
    Y = E[f,1,0]*x+E[f,1,1]*y+E[f,1,2]*z+E[f,1,3]
    Z = E[f,2,0]*x+E[f,2,1]*y+E[f,2,2]*z+E[f,2,3]
    return _measure(depth,weight,K,f,X,Y,Z,mu,remaining)


@ti.kernel
def update_frame(depth:F3,weight:I3,E:F3,K:F2,mu:ti.f64,cap:ti.i32,f:ti.i32,S:F3,W:I3):
    for i,j,k in S:
        n = S.shape[0]
        x,y,z = (i+.5)/n-.5,(j+.5)/n-.5,(k+.5)/n-.5
        num,mass = _observe(depth,weight,E,K,f,x,y,z,mu,cap-W[i,j,k])
        S[i,j,k] += num
        W[i,j,k] += mass


@ti.kernel
def finalize(S:F3,W:I3):
    for i,j,k in S:
        if W[i,j,k]>0:
            S[i,j,k] /= W[i,j,k]
        else:
            S[i,j,k] = 1.


@ti.kernel
def fused(depth:F3,weight:I3,E:F3,K:F2,mu:ti.f64,cap:ti.i32,S:F3,W:I3):
    for i,j,k in S:
        n = S.shape[0]
        x,y,z = (i+.5)/n-.5,(j+.5)/n-.5,(k+.5)/n-.5
        total = ti.f64(0.)
        count = 0
        for f in range(depth.shape[0]):
            if count>=cap:
                break
            num,mass = _observe(depth,weight,E,K,f,x,y,z,mu,cap-count)
            total += num
            count += mass
        value = ti.f64(1.)
        if count>0:
            value = total/count
        S[i,j,k],W[i,j,k] = value,count


@ti.func
def _interval(P:ti.template(),f,x,y,n):
    lo = ti.f64(-.5)
    hi = ti.f64(.5)
    for r in ti.static(range(6)):
        a = P[f,r,0]*x+P[f,r,1]*y+P[f,r,3]
        b = P[f,r,2]
        if b>1.e-20:
            lo = ti.max(lo,-a/b)
        elif b< -1.e-20:
            hi = ti.min(hi,-a/b)
        elif a< -1.e-15:
            lo,hi = 1.,0.
    start,stop = 0,0
    if lo<=hi:
        start = ti.max(0,ti.cast(ti.floor((lo+.5)*n),ti.i32)-1)
        stop = ti.min(n,ti.cast(ti.ceil((hi+.5)*n),ti.i32)+1)
    return start,stop


@ti.kernel
def columns(depth:F3,weight:I3,E:F3,K:F2,mu:ti.f64,cap:ti.i32,P:F3,S:F3,W:I3):
    for i,j in ti.ndrange(S.shape[0],S.shape[1]):
        n = S.shape[0]
        x,y = (i+.5)/n-.5,(j+.5)/n-.5
        for k in range(n):
            S[i,j,k] = 0.
            W[i,j,k] = 0
        for f in range(depth.shape[0]):
            start,stop = _interval(P,f,x,y,n)
            A = E[f,0,0]*x+E[f,0,1]*y
            B = E[f,1,0]*x+E[f,1,1]*y
            C = E[f,2,0]*x+E[f,2,1]*y
            for k in range(start,stop):
                if W[i,j,k]<cap:
                    z = (k+.5)/n-.5
                    X = A+E[f,0,2]*z+E[f,0,3]
                    Y = B+E[f,1,2]*z+E[f,1,3]
                    Z = C+E[f,2,2]*z+E[f,2,3]
                    num,mass = _measure(depth,weight,K,f,X,Y,Z,mu,cap-W[i,j,k])
                    if mass>0:
                        S[i,j,k] += num
                        W[i,j,k] += mass
        for k in range(n):
            if W[i,j,k]>0:
                S[i,j,k] /= W[i,j,k]
            else:
                S[i,j,k] = 1.


def allocate(n,zero=False):
    f = np.zeros if zero else np.empty
    return f((n,n,n),np.float64),f((n,n,n),np.int32)


def run(v,method="columns"):
    validate(v)
    out = allocate(v.n,zero=method=="frame")
    args = v.depth,v.weight,v.matrix,v.intrinsic,v.mu,v.cap
    if method=="columns":
        columns(*args,build(v),*out)
    elif method=="fused":
        fused(*args,*out)
    elif method=="frame":
        for f in range(len(v.depth)):
            update_frame(*args,f,*out)
        finalize(*out)
    else:
        raise ValueError(method)
    ti.sync()
    return out
