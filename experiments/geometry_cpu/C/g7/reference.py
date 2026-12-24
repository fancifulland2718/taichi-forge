"""Point-to-point ICP with exact SciPy neighbours and host Kabsch updates."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Pose:
    rotation: np.ndarray
    translation: np.ndarray
    reason: str
    history: tuple

    def apply(self,p):
        return p@self.rotation.T+self.translation


def prepare(source,target):
    for a in (source,target):
        if a.ndim!=2 or a.shape[1]!=3 or a.dtype!=np.float64 or not np.isfinite(a).all():
            raise ValueError("expected finite float64 3D point sets")
    if min(len(source),len(target)) < 3:
        raise ValueError("at least 3 rows per point cloud")
    origin = source[0]+(source-source[0]).mean(axis=0)
    centered = source-origin
    rms = np.sqrt(np.mean(np.sum(centered**2,axis=1)))
    if rms<=1.e-140 or rms>=1.e140:
        raise ValueError("degenerate or unsafe length scale")
    return np.ascontiguousarray(centered/rms),np.ascontiguousarray((target-origin)/rms),origin,rms


def rank_ok(points):
    s = np.linalg.svd(points-points.mean(axis=0),compute_uv=False)
    return bool(s[0]>1.e-14 and s[1]>s[0]*1.e-7)


def angle(R):
    skew = np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]])
    return float(np.arctan2(np.linalg.norm(skew),np.trace(R)-1.))


def fit(source,target):
    x,y = source.mean(axis=0), target.mean(axis=0)
    u,s,vh = np.linalg.svd((source-x).T@(target-y))
    if s[0]<=1.e-20 or s[1]<=s[0]*1.e-12:
        return None
    R = vh.T@u.T
    if np.linalg.det(R)<0.:
        vh[-1]*=-1
        R=vh.T@u.T
    return R,y-R@x


def gate(dist):
    return max(2.5*float(np.median(dist)),1e-10)


def solve(source,target,*,workers=1,limit=100,tol=1e-9):
    p,q,origin,rms = prepare(source,target)
    R,t = np.eye(3),np.zeros(3)
    if not rank_ok(p) or not rank_ok(q):
        return Pose(R,t,"degenerate",())
    tree = cKDTree(q)
    history = []
    reason = "iteration_limit"
    for _ in range(limit):
        current = p@R.T+t
        d,idx = tree.query(current,k=1,eps=0.,workers=workers)
        cap = gate(d)
        keep = d<=cap
        updates = fit(p[keep],q[idx[keep]])
        if updates is None:
            reason = "degenerate"
            break
        new_R,new_t = updates
        delta = max(angle(R.T@new_R),float(np.linalg.norm(new_t-t)))
        history.append((int(keep.sum()),float(np.sqrt(np.mean(d[keep]**2))),cap,delta))
        R,t = new_R,new_t
        if delta<=tol:
            reason = "converged"
            break
    return Pose(R,t*rms + origin-R@origin,reason,tuple(history))


def metrics(scan,pose):
    visible = np.unique(scan.target_to_source[scan.target_to_source>=0])
    valid_ids = np.flatnonzero(scan.target_to_source>=0)
    angular = angle(pose.rotation.T@scan.rotation)
    delta = np.linalg.norm(pose.translation-scan.translation)
    placed = pose.apply(scan.source)
    expected = scan.source@scan.rotation.T+scan.translation
    true_rms = np.sqrt(np.mean(np.sum((placed-expected)**2,axis=1)))
    measured_rms = np.sqrt(np.mean(np.sum((placed[scan.target_to_source[valid_ids]]-scan.target[valid_ids])**2,axis=1)))
    d,closest = cKDTree(scan.target).query(placed[visible])
    correct = (scan.target_to_source[closest]==visible).mean()
    return dict(steps=len(pose.history),reason=pose.reason,rotation_rad=angular,
                translation=float(delta),noise_free_rms=float(true_rms),measured_rms=float(measured_rms),
                nearest_visible_rms=float(np.sqrt(np.mean(d**2))),correspondence_recall=float(correct),
                det=float(np.linalg.det(pose.rotation)),
                orthogonality_linf=float(np.max(np.abs(pose.rotation@pose.rotation.T-np.eye(3)))),
                overlap=float(len(visible)/len(scan.source)))
