"""Analytic multi-view depth images, pinhole z-depth in world units."""
from dataclasses import dataclass
import numpy as np

SIZES = (32,64,128)
NEAR,FAR = .12,2.5


@dataclass(frozen=True)
class Views:
    n: int
    depth: np.ndarray         # [frame, v, u] camera-space z
    weight: np.ndarray        # non-negative integer confidence
    matrix: np.ndarray        # [frame,3,4] world to camera
    intrinsic: np.ndarray     # [frame,4] fx, fy, cx, cy
    mu: float                 # truncation band
    cap: int                  # maximum total confidence


@dataclass(frozen=True)
class Scene:
    views: Views
    kind: str
    shape: np.ndarray         # plane (ax,by,z0) or sphere (cx,cy,cz,r)


def camera(position,aim):
    z = aim-position
    z /= np.linalg.norm(z)
    x = np.cross([0.,1.,0.],z)
    x /= np.linalg.norm(x)
    y = np.cross(z,x)
    R = np.stack((x,y,z))
    return np.column_stack((R,-R@position))


def render(kind,shape,position,matrix,intrinsic,width):
    v,u = np.mgrid[:width,:width]
    fx,fy,cx,cy = intrinsic
    rays = np.stack(((u-cx)/fx,(v-cy)/fy,np.ones_like(v)),axis=-1)@matrix[:,:3]
    if kind=="plane":
        ax,by,z0 = shape
        normal = np.array([-ax,-by,1.])
        return (z0-position@normal)/(rays@normal)
    center,radius = shape[:3],shape[3]
    d = position-center
    a = np.sum(rays*rays,axis=-1)
    b = rays@d
    c = d@d-radius**2
    disc = b*b-a*c
    root = (-b-np.sqrt(np.maximum(disc,0.)))/a
    return np.where(disc>=0.,root,0.)


def make_case(n,family,seed,frames=8):
    if family not in ("regular","hard"):
        raise ValueError(family)
    hard = family=="hard"
    r = np.random.default_rng([seed,n,110])
    width = 2*n
    kind = "sphere" if hard else "plane"
    if hard:
        shape = np.r_[r.uniform(-.035,.035,3),r.uniform(.29,.345)]
    else:
        shape = np.r_[r.uniform(-.17,.17,2),r.uniform(-.075,.075)]
    depth = np.empty((frames,width,width),np.float64)
    weight = r.integers(1,5,size=depth.shape,dtype=np.int32)
    matrix = np.empty((frames,3,4),np.float64)
    intrinsic = np.empty((frames,4),np.float64)
    phase = r.uniform(0.,2*np.pi)
    for f in range(frames):
        theta = phase+2*np.pi*f/frames
        rad = r.uniform(.10,.22)
        position = np.array([rad*np.cos(theta),rad*np.sin(theta),r.uniform(-1.28,-1.12)])
        matrix[f] = camera(position,r.uniform(-.025,.025,3))
        intrinsic[f] = np.r_[r.uniform(2.16,2.55,2)*n,(width-1)*.5+r.uniform(-.25,.25,2)]
        depth[f] = render(kind,shape,position,matrix[f],intrinsic[f],width)
        if hard:
            # A moving stripe, missing depth in several encodings, and
            # independent zero-confidence pixels. No noisy ground truth.
            col = int(r.integers(0,width))
            weight[f,:,col:col+max(1,width//18)] = 0
            flags = r.integers(0,100,(width,width))
            weight[f][flags<5] = 0
            for flag,bad in zip(range(5,11),(0.,np.nan,np.inf,-1.,.05,3.)):
                depth[f][flags==flag] = bad
    return Scene(Views(n,depth,weight,matrix,intrinsic,3./n,12),kind,shape)
