"""Independent NumPy pinhole reprojection with slabbed whole-volume checks."""
import numpy as np
from .inputs import NEAR,FAR


def centers(n):
    return (np.arange(n,dtype=np.float64)+.5)/n-.5


def sample(views,world):
    """Fuse any list of test points using explicit homogeneous coordinates."""
    homogeneous = np.column_stack((world,np.ones(len(world))))
    sums = np.zeros(len(world),np.float64)
    weights = np.zeros(len(world),np.int32)
    height,width = views.depth.shape[1:]
    for d,w,E,K in zip(views.depth,views.weight,views.matrix,views.intrinsic):
        camera = homogeneous@E.T
        z = camera[:,2]
        alive = np.flatnonzero((z>0.)&(weights<views.cap))
        uv = camera[alive,:2]/z[alive,None]*K[:2]+K[2:]
        pixels = np.floor(uv+.5).astype(np.int64)
        u,v = pixels[:,0],pixels[:,1]
        inside = (u>=0)&(v>=0)&(u<width)&(v<height)
        rows = alive[inside]
        src = (v[inside],u[inside])
        measured = d[src]
        actual = np.minimum(w[src],views.cap-weights[rows])
        signed = measured-z[rows]
        ok = (actual>0)&(signed>=-views.mu)&(measured>=NEAR)&(measured<=FAR)
        selected = rows[ok]
        sums[selected] += actual[ok]*np.minimum(1.,signed[ok]/views.mu)
        weights[selected] += actual[ok]
    return np.divide(sums,weights,out=np.ones_like(sums),where=weights!=0),weights


def volume(views):
    axis = centers(views.n)
    shape = (views.n,)*3
    field = np.empty(shape,np.float64)
    weight = np.empty(shape,np.int32)
    slab = max(1,2**16//(views.n*views.n))
    for i in range(0,views.n,slab):
        sl = slice(i,i+slab)
        world = np.stack(np.meshgrid(axis[sl],axis,axis,indexing="ij"),axis=-1).reshape(-1,3)
        phi,w = sample(views,world)
        field[sl] = phi.reshape(field[sl].shape)
        weight[sl] = w.reshape(field[sl].shape)
    return field,weight


def assess(scene,result):
    """True front crossing, interior coverage and known/unknown invariants."""
    v = scene.views
    n = v.n
    phi,W = result
    if phi.shape!=(n,n,n) or W.shape!=phi.shape or phi.dtype!=np.float64 or W.dtype!=np.int32:
        return dict(valid=False,reason="shape or dtype")
    z = centers(n)
    x,y = np.meshgrid(z,z,indexing="ij")
    if scene.kind=="plane":
        a,b,c = scene.shape
        expected = a*x+b*y+c
        core = (np.abs(x)<=.26)&(np.abs(y)<=.26)
    else:
        a,b,c,r = scene.shape
        rho2 = (x-a)**2+(y-b)**2
        expected = c-np.sqrt(np.maximum(0.,r*r-rho2))
        core = rho2<(.66*r)**2
    good = (W>0)
    crossing = (phi[:,:,:-1]>=0.)&(phi[:,:,1:]<0.)&good[:,:,:-1]&good[:,:,1:]
    ix,iy = np.nonzero(core&crossing.any(axis=2))
    k = crossing[ix,iy].argmax(axis=1)
    a,b = phi[ix,iy,k],phi[ix,iy,k+1]
    interpolated = z[k]+(a/(a-b))/n
    err = n*np.abs(interpolated-expected[ix,iy])
    coverage = len(ix)/core.sum()
    max_error = float(err.max()) if len(err) else None
    multiple = int((core&(crossing.sum(axis=2)>1)).sum())
    unknown = int((~good).sum())
    saturated = int((W==v.cap).sum())
    valid_weights = bool(((W>=0)&(W<=v.cap)).all())
    finite = bool(np.isfinite(phi).all() and np.abs(phi).max()<=1.+1.e-13)
    fill = bool((phi[~good]==1.).all())
    # The back of the central volume is behind both analytic surfaces.
    back_unknown = bool((W[core,-1]==0).all())
    tolerance = .30 if scene.kind=="plane" else .80
    return dict(valid=bool(finite and valid_weights and fill and unknown>0 and saturated>0 and back_unknown
                          and coverage>=.95 and max_error is not None and max_error<=tolerance and multiple==0),
                n=n,frames=len(v.depth),geometry=scene.kind,unknown=unknown,saturated=saturated,
                finite_in_range=finite,weight_range_ok=valid_weights,unknown_fill_ok=fill,back_unknown=back_unknown,
                interior_columns=int(core.sum()),crossed=len(ix),multiple_crossings=multiple,coverage=float(coverage),
                max_voxel_error=max_error,p95_voxel_error=float(np.percentile(err,95)) if len(err) else None,
                min_coverage=.95,max_allowed_voxel_error=tolerance)
