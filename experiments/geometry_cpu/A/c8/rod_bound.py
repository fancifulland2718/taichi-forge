"""Independent numerical volume interval for elongated convex hulls.

Form the transverse section of the difference body. Integer dot products
avoid losing narrow widths before the final long-double division. The
SO(3) relaxation and angular loss terms are derived in WHY_EDGES.md.
"""
import numpy as np
from scipy.spatial import ConvexHull

LD=np.longdouble
EPS=np.finfo(LD).eps


def _cross(a,b):
    return a[[1,2,0]]*b[[2,0,1]]-a[[2,0,1]]*b[[1,2,0]]


def _basis(x):
    words=[float(v).as_integer_ratio() for v in x.flat]
    scale=max(q for _,q in words)
    points=np.array([z*(scale//q) for z,q in words],dtype=object).reshape(x.shape)
    delta=points[:,None]-points[None,:]
    lengths=(delta*delta).sum(axis=2)
    i,j=np.unravel_index(np.argmax(lengths),lengths.shape)
    d=points[j]-points[i]
    e=np.array([0,0,0],dtype=object)
    e[int(np.argmin(abs(d)))]=1
    p=_cross(d,e)
    q=_cross(d,p)
    base=np.stack([d,p,q])
    norm=np.sqrt(np.array((base*base).sum(axis=1),LD))
    dots=(points-points[i])@base.T
    multipliers=1/(norm*LD(scale))
    return dots,multipliers,base.astype(LD)/norm[:,None]


def _section(dots,scale):
    n=len(dots)
    i,j=np.triu_indices(n,1)
    a=dots[:,0]
    t=dots[:,1:]
    level=a[i]==a[j]
    flat=(t[i[level]]-t[j[level]]).astype(LD)
    i,j=i[~level],j[~level]
    i,j=np.where(a[i]<a[j],i,j),np.where(a[i]<a[j],j,i)
    row,k=np.nonzero((a[i,None]<a[None,:])&(a[j,None]>a[None,:]))
    u,v=i[row],j[row]
    z=a[v]-a[u]
    # Vertices of {alpha,beta in two simplices : a.alpha=a.beta}
    # have at most three positive entries.
    num=(t[k]-t[u])*z[:,None]-(t[v]-t[u])*(a[k]-a[u])[:,None]
    body=np.vstack([flat,num.astype(LD)/z.astype(LD)[:,None]])*scale[None,1:]
    return np.vstack([body,-body])


def _rectangle(body):
    radius=np.sqrt((body*body).sum(axis=1)).max()
    selected=ConvexHull(np.asarray(body/radius,dtype=np.float64)).vertices
    h=body[selected]
    h=np.unique(np.vstack([h,-h]),axis=0)
    # Any subset is valid for a lower bound. Use directions perpendicular
    # to all pairs, avoiding reliance on Qhull connectivity or winding.
    i,j=np.triu_indices(len(h),1)
    edges=h[i]-h[j]
    length=np.sqrt((edges*edges).sum(axis=1))
    edges=edges[length>0]/length[length>0,None]
    perpendicular=edges[:,[1,0]]*[-1,1]
    slack=LD(512)*EPS*radius
    w=np.maximum(0,np.max(abs(edges@h.T),axis=1)-slack)
    v=np.maximum(0,np.max(abs(perpendicular@h.T),axis=1)-slack)
    index=int(np.argmin(w*v))
    return (w[index]*v[index],min(v),radius+slack,edges[index],
            perpendicular[index],len(h))


def _slope(points,direction):
    y=points[:,1:]@direction
    t=points[:,0]
    i,j=np.triu_indices(len(points),1)
    distinct=t[i]!=t[j]
    i,j=i[distinct],j[distinct]
    slopes=np.r_[LD(0),(y[i]-y[j])/(t[j]-t[i])]
    widths=np.ptp(y[None]+t[None]*slopes[:,None],axis=1)
    return slopes[int(np.argmin(widths))]


def bound(x):
    dots,scale,base=_basis(x)
    body=_section(dots,scale)
    area,r,R,n,m,vertices=_rectangle(body)
    points=dots.astype(LD)*scale
    D=np.ptp(points[:,0])*(1-512*EPS)
    # Reconstruct a feasible three-dimensional frame independently.
    u=np.array([_slope(points,n),*n],LD)
    v=np.array([_slope(points,m),*m],LD)
    u/=np.sqrt(u@u)
    v-=u*(u@v)
    v/=np.sqrt(v@v)
    w=_cross(u,v)
    axes=np.stack((u,v,w))
    upper=np.prod(np.ptp(points@axes.T,axis=0))*(1+8192*EPS)
    delta=(3/np.sqrt(LD(2)))*upper/(D*D*r)
    factor=LD(0)
    if 0<delta<np.sqrt(LD(.5)):
        eta=delta*delta/(1-delta*delta)
        factor=np.sqrt(1-2*delta*delta)*(1-delta*delta)*max(LD(0),np.sqrt(1-eta*eta)-eta*R/r)
    lower=max(LD(0),D*area*factor*(1-8192*EPS))
    if lower>upper:
        raise ArithmeticError((lower,upper))
    return dict(lower=float(lower),upper=float(upper),gap=float(upper/lower-1) if lower>0 else None,
                transverse_radius=float(R),transverse_inradius_lower=float(r),diameter=float(D),
                axial_leakage_upper=float(delta),polygon_vertices=vertices,
                approximate_witness_axes=np.asarray(axes@base,np.float64).tolist())
