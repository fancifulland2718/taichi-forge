"""Numerical interval for flat convex clouds via a section of the difference body.

All query points are used. The reference relies on SciPy for witness
selection; witness weights and projected coordinates use exact integers.
"""
import numpy as np
from scipy.spatial import ConvexHull
from .rod_bound import LD,EPS,_cross


def frame(x):
    words=[float(t).as_integer_ratio() for t in x.flat]
    den=max(q for _,q in words)
    p=np.array([n*(den//d) for n,d in words],dtype=object).reshape(x.shape)
    v=p[:,None]-p[None,:]
    length=(v*v).sum(axis=2)
    i,j=np.unravel_index(np.argmax(length),length.shape)
    d=p[j]-p[i]
    displacement=p-p[i]
    candidates=np.array([_cross(d,r) for r in displacement],dtype=object)
    norms=(candidates*candidates).sum(axis=1)
    normal=candidates[int(np.argmax(norms))]
    axes=np.stack([d,_cross(normal,d),normal])
    lengths=np.sqrt(np.array((axes*axes).sum(axis=1),LD))
    if min(lengths)<=0:
        raise ValueError('planar rank below two')
    return displacement@axes.T,1/(lengths*LD(den)),axes.astype(LD)/lengths[:,None]


def witness(dots,scale):
    # Intersect the vertical ray with conv(P-P). A supporting facet
    # gives both a lower witness and slopes for an upper candidate.
    n=len(dots)
    q=dots.astype(LD)*scale
    width=np.ptp(q,axis=0)
    if np.any(width<=0):
        raise ValueError('dimension below three')
    body=((q[:,None]-q[None,:])/width).reshape(-1,3)
    hull=ConvexHull(body.astype(np.float64))
    eq=hull.equations
    ids=np.flatnonzero(eq[:,2]>0)
    ids=ids[np.argsort(-eq[ids,3]/eq[ids,2])]
    for f in ids:
        pairs=hull.simplices[f]
        i,j=pairs//n,pairs%n
        diff=dots[i]-dots[j]
        t=_cross(diff[:,0],diff[:,1])
        if max(t)<=0:
            t=-t
        total=t.sum()
        if min(t)<0 or total<=0:
            continue
        value=t@diff[:,2]
        if value<=0:
            continue
        h=(LD(value)/LD(total))*scale[2]
        normal=eq[f,:3].astype(LD)/width
        normal/=np.sqrt(normal@normal)
        return h,normal,[int(z) for z in pairs],int((t>0).sum())
    raise ValueError('no exact vertical witness found')


def horizontal(points):
    xy=points[:,:2]
    i,j=np.triu_indices(len(xy),1)
    d=xy[i]-xy[j]
    norms=np.sqrt((d*d).sum(axis=1))
    diameter=norms.max()
    unit=d[norms>0]/norms[norms>0,None]
    y=unit[:,[1,0]]*[-1,1]
    margin=LD(1024)*EPS*diameter
    a=np.ptp(unit@xy.T,axis=1)-margin
    b=np.ptp(y@xy.T,axis=1)-margin
    return np.min(a*b),np.min(b),diameter+margin


def feasible(points,normal,diameter):
    i,j=np.triu_indices(len(points),1)
    edges=points[i]-points[j]
    y=np.cross(normal[None],edges)
    norm=np.sqrt((y*y).sum(axis=1))
    y=y[norm>diameter*1e-12]/norm[norm>diameter*1e-12,None]
    u=np.cross(y,normal[None])
    u/=np.sqrt((u*u).sum(axis=1))[:,None]
    slack=1024*EPS*diameter
    a=np.ptp(u@points.T,axis=1)+slack
    b=np.ptp(y@points.T,axis=1)+slack
    k=int(np.argmin(a*b))
    c=np.ptp(points@normal)
    vertical_scale=np.ptp(points[:,2])+diameter*max(abs(normal[0]),abs(normal[1]))
    value=a[k]*b[k]*(c+2048*EPS*vertical_scale)
    return value,np.stack([u[k],y[k],normal])


def bound(x):
    dots,scale,basis=frame(x)
    points=dots.astype(LD)*scale
    height,normal,pairs,count=witness(dots,scale)
    area,r,D=horizontal(points)
    T=np.ptp(points[:,2])*(1+1024*EPS)
    upper,frame_local=feasible(points,normal,D)
    h=height*(1-1024*EPS)
    delta=LD(1)
    lower=LD(0)
    if r>T:
        delta=(T+2*upper/(r-T)**2)/r
        if delta<np.sqrt(LD(.5)):
            eta=delta*delta/(1-delta*delta)
            tilt=np.sqrt(1-delta*delta)
            horizontal_factor=max(LD(0),tilt-delta*T/r)
            perpendicular=max(LD(0),np.sqrt(1-eta*eta)-eta*D/r)
            lower=area*h*tilt*horizontal_factor**2*perpendicular*(1-2048*EPS)
    if lower>upper:
        raise ArithmeticError((lower,upper))
    return dict(lower=float(lower),upper=float(upper),gap=float(upper/lower-1) if lower>0 else None,
        height_witness=float(h),vertical_width=float(T),diameter=float(D),min_width=float(r),
        base_min_area=float(area),slope_upper=float(delta),pairs=pairs,positive_weights=count,
        approximate_witness_axes=np.asarray(frame_local@basis,np.float64).tolist())
