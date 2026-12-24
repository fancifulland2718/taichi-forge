"""Conservative per-frame frusta from valid-pixel bounds and maximum depth."""
import numpy as np
from .inputs import NEAR,FAR


def validate(v):
    if not (1<=v.n<=2048 and 1<=v.cap<=2**31-1 and 0.<v.mu<1.e6):
        raise ValueError("invalid grid size, weight cap or truncation band")
    if v.depth.ndim!=3 or not all(v.depth.shape):
        raise ValueError("empty depth stack")
    m = len(v.depth)
    if (v.depth.shape!=v.weight.shape or v.matrix.shape!=(m,3,4) or v.intrinsic.shape!=(m,4)):
        raise ValueError("inconsistent frame dimensions")
    for a,dtype in ((v.depth,np.float64),(v.weight,np.int32),(v.matrix,np.float64),(v.intrinsic,np.float64)):
        if a.dtype!=dtype or not a.flags.c_contiguous:
            raise ValueError("invalid dtype or non-contiguous input")
    if not (np.isfinite(v.matrix).all() and np.isfinite(v.intrinsic).all()
            and np.abs(v.matrix).max()<=1.e6 and np.abs(v.intrinsic).max()<=1.e8
            and (v.intrinsic[:,:2]>0).all() and (v.weight>=0).all()):
        raise ValueError("bad camera or confidence")


def build(v):
    """Rows of P define P @ [x,y,z,1] >= 0, in world coordinates."""
    planes = np.zeros((len(v.depth),6,4),np.float64)
    for frame,(d,w,E,K) in enumerate(zip(v.depth,v.weight,v.matrix,v.intrinsic)):
        valid = (w>0)&(d>=NEAR)&(d<=FAR)
        if not valid.any():
            planes[frame,0,3] = -1.  # empty half-space
            continue
        x = np.flatnonzero(valid.any(axis=0))
        y = np.flatnonzero(valid.any(axis=1))
        fx,fy,cx,cy = K
        a,b,c = E
        P = planes[frame]
        P[0] = c
        P[1] = -c
        P[1,3] += d.max(where=valid,initial=NEAR)+v.mu
        P[2] = +fx*a+(cx-x[0]+.5)*c
        P[3] = -fx*a+(x[-1]+.5-cx)*c
        P[4] = +fy*b+(cy-y[0]+.5)*c
        P[5] = -fy*b+(y[-1]+.5-cy)*c
        # Inflate each half-space using the magnitudes before cancellation.
        # Larger input coordinates are rejected by validate; all points
        # belong to the centered unit cube.
        guard = 256*np.finfo(float).eps*(1.+np.max(np.abs(E)))*(2.+max(d.shape)+np.max(np.abs(K)))
        P[:,3] += guard
    return planes
