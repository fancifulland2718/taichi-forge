"""Host example for oriented triangle chains with closed manifold connectivity.

The caller supplies material-outward winding, including inward cavity walls.
This computes algebraic integrals. It cannot certify embedding, containment,
material, or even positivity. Use a separate solid admission step for dynamics.
"""

from dataclasses import dataclass
from math import fsum

import numpy as np
import taichi_forge as ti


@dataclass(frozen=True)
class Moments:
    """Signed volume integrals of 1, x and xx^T with x relative to origin."""

    area: float
    volume: float
    origin: np.ndarray
    first: np.ndarray
    second: np.ndarray

    def central(self):
        """Return the centroid and unit-mass central covariance."""
        if not self.volume:
            raise ValueError("zero signed volume")
        offset = self.first / self.volume
        return self.origin + offset, self.second / self.volume - np.outer(offset, offset)


def inertia(covariance):
    """Unit-mass inertia, summing the other two axes for small axial moments."""
    tensor = -np.asarray(covariance)
    d = np.diag(covariance)
    np.fill_diagonal(tensor, np.roll(d, 1) + np.roll(d, -1))
    return tensor


def _tetrahedra(topology, positions):
    p = np.asarray(positions)
    if p.shape != (topology.vertex_count, 3) or p.dtype.kind not in "fiu" or not np.isfinite(p).all():
        raise ValueError("expected finite positions in logical vertex order")
    p = p.astype(np.float64, copy=False)
    t = topology.triangles
    # One common frame for combining raw moments, one local apex per shell.
    # Compute edge differences before shifting to the common frame.
    tri = p[t]
    a, b, c = tri.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    size = np.linalg.norm(normal, axis=1)
    if np.any(size == 0):
        raise ValueError("zero or unresolved face area")
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    origin = (lo.min(axis=0) + hi.max(axis=0)) * 0.5
    apex = np.empty_like(a)
    for component in topology.diagnostics.components:
        if not component.volume_applicable:
            raise ValueError("expected consistently oriented closed manifold components")
        ids = component.faces
        apex[ids] = (lo[ids].min(axis=0) + hi[ids].max(axis=0)) * 0.5
    weights = np.einsum("ij,ij->i", a - apex, normal)
    tri -= origin
    apex -= origin
    return origin, size, weights, tri, apex


def _terms(w, tri, apex):
    # Uniform tetrahedron barycentrics have E[l_i] = 1/4 and
    # E[l_i l_j] = (1 + delta_ij)/20. Defer all constant divisors.
    total = tri.sum(axis=1) + apex
    yield w
    for v in total.T:
        yield w * v
    for i, j in zip(*np.triu_indices(3)):
        products = np.einsum("ij,ij->i", tri[:, :, i], tri[:, :, j]) + apex[:, i] * apex[:, j]
        yield w * (total[:, i] * total[:, j] + products)


def integrate(topology, positions):
    """Integrate one host snapshot, reusing SurfaceTopology diagnostics.

    Use finite f32-scale inputs. No welding, reorientation, density or device
    readback. Area is unsigned. A global winding reversal negates all volume
    integrals. A zero total is allowed until normalization.
    """
    with np.errstate(over="raise", invalid="raise"):
        origin, size, w, tri, apex = _tetrahedra(topology, positions)
        sums = np.array([fsum(v) for v in _terms(w, tri, apex)])
        if not np.isfinite(sums).all():
            raise ValueError("rescale coordinates for f64 integration")
        second = np.empty((3, 3))
        i, j = np.triu_indices(3)
        second[i, j] = second[j, i] = sums[4:] / 120
        return Moments(fsum(size) / 2, sums[0] / 6, origin, sums[1:4] / 24, second)


if __name__ == "__main__":
    data = ti.geometry.SurfaceData.box([1, 2, 3])
    moments = integrate(data.topology, data.positions)
    center, covariance = moments.central()
    print(moments.area, moments.volume, center, inertia(covariance))
