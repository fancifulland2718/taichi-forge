"""C5 -> G8 using one binary64 reference point shared by all returned arrays."""
from dataclasses import dataclass,replace
import numpy as np
from c5.inputs import Draw
from c5.balanced import Balanced
from g8.inputs import Cloud,Cells
from g8.guarded import Guarded


@dataclass(frozen=True)
class AnchoredCells:
    anchor: np.ndarray
    relative_origin: np.ndarray
    step: np.ndarray
    local: Cells
    source_ids: np.ndarray

    def candidate_members(self,k):
        """Recover indices in the original C5 stream, before the mask."""
        cells = self.local
        if not 0<=k<len(cells.keys):
            raise IndexError(k)
        a,b = cells.offsets[k:k+2]
        return self.source_ids[cells.members[a:b]]


@dataclass(frozen=True)
class AnchoredDraw:
    anchor: np.ndarray
    local: Draw

    def downsample(self,step,relative_origin=None):
        """Voxel origin = anchor + relative_origin, with no absolute rounding."""
        o = (np.zeros(3) if relative_origin is None else
             np.ascontiguousarray(relative_origin,np.float64).copy())
        h = np.ascontiguousarray(step,np.float64).copy()
        ids = np.flatnonzero(self.local.mask).astype(np.int32)
        m = Cloud('C5 to G8',self.local.points[ids],o,h)
        return AnchoredCells(self.anchor.copy(),o,h,Guarded(m).solve(),ids)


def sample(surface):
    """Return an explicit local-coordinate stream and its shared world anchor."""
    v = np.ascontiguousarray(surface.vertices,np.float64)
    if v.ndim!=2 or v.shape[1]!=3 or not len(v):
        raise ValueError('expected a nonempty N x 3 vertex array')
    anchor = v[0].copy()
    draw = Balanced(replace(surface,vertices=v-anchor)).solve()
    return AnchoredDraw(anchor,draw)
