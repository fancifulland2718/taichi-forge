"""Known-transform 3D scans. Ground truth is separate from the solver API."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation

SIZES = (512,4096,32768)


@dataclass(frozen=True)
class Scan:
    source: np.ndarray
    target: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray
    target_to_source: np.ndarray
    sigma: float
    family: str


def make_case(n,family,seed):
    if family not in ("regular","hard"):
        raise ValueError(family)
    r = np.random.default_rng([seed,n,107])
    hard = family=="hard"
    centers = np.array([[-.50,-.27, .19],[.37,-.21,-.16],[.15,.47,.26],
                        [-.38,.31,-.24],[.32,.12,-.39],[.14,-.36,.37]])
    width = np.array([[.16,.068,.036],[.075,.12,.065],[.144,.055,.12],
                      [.05,.12,.065],[.126,.09,.055],[.06,.086,.075]])
    labels = r.choice(len(centers),n,p=[.2,.2,.18,.16,.15,.11])
    p = centers[labels]+width[labels]*r.normal(size=(n,3))
    # A random global frame prevents axis-aligned solver assumptions.
    p = np.ascontiguousarray(p @ Rotation.random(random_state=r).as_matrix())
    axis = r.normal(size=3)
    angle = r.uniform(3.,6.) * np.pi/180
    R = Rotation.from_rotvec(axis*(angle/np.linalg.norm(axis))).as_matrix()
    t = r.uniform(-.025,.025,3)
    sigma = .0004 if hard else .0001
    visible = np.arange(n,dtype=np.int64)
    if hard:
        # A contiguous occluded region, independent of correspondences.
        direction = r.normal(size=3)
        cut = int(n*r.uniform(.20,.27))
        visible = np.sort(np.argsort(p@direction)[cut:])
    target = p[visible]@R.T + t + r.normal(scale=sigma,size=(len(visible),3))
    if hard:
        # Extra unrelated points plus repeated measured locations maintain
        # both input row counts. Repeats retain their true source ID.
        added = n-len(visible)
        dup = r.integers(len(target),size=added//6)
        distractor = r.uniform(.92,1.21,3)+r.normal(scale=.095,size=(added-len(dup),3))
        target = np.vstack((target,target[dup],distractor))
        visible = np.r_[visible,visible[dup],np.full(len(distractor),-1,np.int64)]
    order = r.permutation(n)
    return Scan(p,np.ascontiguousarray(target[order]),R,t,visible[order],sigma,family)
