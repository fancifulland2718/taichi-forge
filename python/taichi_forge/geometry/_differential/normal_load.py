"""Host-side normal impulse columns and their exact-index corner maps.

One map describes one directional region in one stored pose. It never
chooses a pressure distribution or implicitly combines manifolds.
"""

from dataclasses import dataclass
from operator import index

import numpy as np

from .._core.host import _budget


@dataclass(frozen=True)
class Side:
    """One row per polygon vertex, without welding layers or coincident points."""

    instance: int
    block: np.ndarray
    triangle: np.ndarray
    weights: np.ndarray
    world: np.ndarray

    def key(self, i):
        return (self.instance, int(self.block[i]), int(self.triangle[i]))

    def gather(self, corners):
        """Gather per-corner scalar or vector values from a keyed table."""
        if not len(self.world):
            return np.empty(0)
        values = np.asarray([corners[self.key(i)] for i in range(len(self.world))], dtype=float)
        if values.shape[:2] != self.weights.shape:
            raise ValueError("three values per triangle in original corner order required")
        return np.einsum("ij,ij...->i...", self.weights, values)

    def scatter(self, values):
        """Transpose of gather. Repeated slots sum only the assigned loads."""
        v = np.asarray(values, dtype=float)
        if not v.ndim or len(v) != len(self.world) or not np.isfinite(v).all():
            raise ValueError("one finite value per anchor required")
        out = {}
        for i, row in enumerate(self.weights):
            key = self.key(i)
            if key not in out:
                out[key] = np.zeros((3, *v.shape[1:]))
            out[key] += np.multiply.outer(row, v[i])
        return out


@dataclass(frozen=True)
class NormalMap:
    status: str
    origin: np.ndarray
    direction: np.ndarray
    fragment: np.ndarray
    vertex: np.ndarray
    uncertain: np.ndarray
    a: Side
    b: Side
    columns: np.ndarray

    def apply(self, amounts):
        """Return separate A and B impulse tables, including their signs."""
        values = np.asarray(amounts, dtype=float)
        if self.status not in ("ok", "partial") or values.shape != (len(self.vertex),) or np.any(values < 0):
            raise ValueError("expected a usable map and one nonnegative load per column")
        v = values[:, None] * self.direction
        return self.a.scatter(-v), self.b.scatter(v)


def _side(fragments, side, instance):
    anchors = [getattr(f, side) for f in fragments]
    n = np.array([len(v.world) for v in anchors], int)
    return Side(
        instance,
        np.repeat(np.array([v.block for v in anchors], int), n),
        np.repeat(np.array([v.triangle for v in anchors], int), n),
        np.vstack([v.weights for v in anchors]) if len(n) else np.empty((0, 3)),
        np.vstack([v.world for v in anchors]) if len(n) else np.empty((0, 3)),
    )


def normal_map(region, origin, *, instances=(0, 0), outer=False, capacity=65536):
    """Build columns for the B side. A receives the opposite impulse.

    The caller labels the two instances. fragment and vertex locate the
    anchor within the original confirmed (or, if flagged, uncertain) tuple.
    Outer maps are optimistic diagnostic bounds. Zero columns do not prove
    separation. Always inspect status before treating the map as complete.
    """
    o = np.array(origin, dtype=float)
    ia, ib = map(index, instances)
    if min(ia, ib) < 0 or o.shape != (3,) or not np.isfinite(o).all():
        raise ValueError("invalid instance labels or origin")
    n = region.frame[2].copy()
    status = region.status
    count = len(region.fragments)
    pieces = region.fragments + (region.uncertain if outer else ())
    if sum(len(f.xy) for f in pieces) > _budget(capacity):
        status = "capacity"
    if status not in ("ok", "partial"):
        pieces = ()
    lengths = np.array([len(f.xy) for f in pieces], int)
    ids = np.repeat(np.arange(len(pieces)), lengths)
    uncertain = ids >= count
    ids[uncertain] -= count
    vertex = np.concatenate([np.arange(k) for k in lengths]) if len(ids) else np.empty(0, int)
    a, b = _side(pieces, "a", ia), _side(pieces, "b", ib)
    forces = np.broadcast_to(n, b.world.shape)
    columns = np.vstack((forces.T, np.cross(b.world - o, forces).T))
    return NormalMap(status, o, n, ids, vertex, uncertain, a, b, columns)
