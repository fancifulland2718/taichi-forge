"""Host experiment for one already classified, weighted 3D sample group.

The caller owns the material predicate. It must reject uncertain points.
An output with multiple rows needs a consumer that supports multiple points
per group. This example assigns no new cell, region or particle identifiers.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Representatives:
    positions: np.ndarray
    weights: np.ndarray
    # Local input rows for retained nodes. A new centroid has no source row.
    rows: Optional[np.ndarray]


def _support(points, weights, center):
    """Eliminate affine dependence among five active columns at a time."""
    delta = points - center
    extent = np.max(abs(delta), axis=0)
    local = delta / np.where(extent > 0, extent, 1)
    columns = np.column_stack((np.ones(len(local)), local))
    active = []
    w = weights.copy()
    for row in range(len(points)):
        active.append(row)
        if len(active) < 5:
            continue
        # The last right singular vector of a 4x5 matrix annihilates
        # both the total weight and all three first moments.
        _, _, vh = np.linalg.svd(columns[active].T, full_matrices=True)
        v = vh[-1]
        v = v * np.sign(v[np.argmax(abs(v))])
        ratio = np.divide(w[active], v, out=np.full(5, np.inf), where=v > 0)
        pivot = ratio.argmin()
        w[active] -= ratio[pivot] * v
        w[active[pivot]] = 0
        active = [i for i in active if w[i] > 0]
    ids = np.asarray(active, dtype=np.intp)
    # Check the unrounded rule before storing the coordinates. Never fix
    # a failed reduction by changing the total volume.
    if (
        not len(ids)
        or not np.isfinite(w[ids]).all()
        or not np.allclose(w[ids] @ columns[ids], weights @ columns, rtol=0, atol=1e-12 * weights.sum())
    ):
        raise ArithmeticError("unresolved weighted moments")
    return ids, w[ids]


def represent(points, weights, inside):
    """Return a checked f32 centroid or up to four positive original nodes.

    Input weights are volumes. Moments of order zero and one refer to the
    quadrature group before storage rounding. Neither quadrature error nor
    second-moment error is corrected. Pass a vectorized strict membership
    test that works on the actual output coordinates.
    """
    p = np.asarray(points, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not len(p)
        or w.shape != (len(p),)
        or not np.isfinite(p).all()
        or np.max(abs(p)) > np.finfo(np.float32).max
        or not np.isfinite(w).all()
        or not (w > 0).all()
        or not np.isfinite(w.sum())
    ):
        raise ValueError("expected finite f32-range triples with positive volumes")

    def accepted(x):
        mask = np.asarray(inside(x))
        if mask.shape != (len(x),) or mask.dtype.kind != "b":
            raise ValueError("expected one boolean per point")
        return mask.all()

    if not accepted(p):
        raise ValueError("unconfirmed material at input")
    # Work relative to one node to avoid accumulating a large common offset.
    center = p[0] + (w / w.sum()) @ (p - p[0])
    single = center[None].astype(np.float32)
    if accepted(center[None]) and accepted(single):
        return Representatives(single, np.array([w.sum()]), None)
    ids, values = _support(p, w, center)
    stored = p[ids].astype(np.float32)
    if not accepted(stored):
        raise ValueError("unconfirmed material after storage")
    return Representatives(stored, values, ids)


if __name__ == "__main__":
    # A ring of nodes whose mean lies inside the bore.
    angle = np.arange(12) * np.pi / 6
    xyz = np.column_stack((np.cos(angle), np.sin(angle), np.arange(12) % 2))
    result = represent(xyz, np.ones(12) / 12, lambda p: np.linalg.norm(p[:, :2], axis=1) > 0.6)
    print(result.rows, result.weights)
