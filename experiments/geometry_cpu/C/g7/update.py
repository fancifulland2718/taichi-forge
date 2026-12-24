"""Guarded local extrapolation of rigid Kabsch proposals."""
import numpy as np
from scipy.spatial.transform import Rotation


def motion(R,t,Rnext,tnext):
    w = Rotation.from_matrix(Rnext@R.T).as_rotvec()
    return np.r_[w,tnext-t]


def extrapolate(R,t,Rnext,tnext,previous,maximum):
    """Only accelerate aligned, slowly decaying steps; cap motion in RMS units."""
    step = motion(R,t,Rnext,tnext)
    size = np.linalg.norm(step)
    factor = 1.
    if previous is not None and size>1.e-6:
        last = np.linalg.norm(previous)
        if last>1.e-12:
            cosine = float(np.dot(step,previous)/(size*last))
            ratio = size/last
            if cosine>.94 and .60 < ratio < 1.6:
                factor = max(1.,min(maximum,.06/size))
    if factor==1.:
        return Rnext,tnext,step,1.
    update = Rotation.from_rotvec(factor*step[:3]).as_matrix()
    return update@R,t+factor*step[3:],step,factor
