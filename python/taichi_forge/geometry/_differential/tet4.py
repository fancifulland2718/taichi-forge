"""Signed tetrahedral differentials and volume moments."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import taichi_forge as ti

from .._core.integer import _ints, _units
from .._core.topology import _area_vectors


@ti.func
def signed_tet_volume(a, b, c, d):
    """Signed volume and its four position gradients in input order.

    For 3D floating-point positions, volume = det[b-a, c-a, d-a] / 6.
    The blocks g0..g3 differentiate this volume, including the factor 1/6.
    A coplanar tet can have nonzero gradients. No rest pose is required.
    Pass four vec3s of the same floating-point type. For extra precision
    near coplanarity, cast all four positions to f64 before calling.

    Check valid before consuming the result. It only tests finiteness of
    the computed value and gradients. It does not certify the sign near
    cancellation, invertibility, or a nonzero constraint denominator.
    """
    edges = ti.Matrix.cols([b - a, c - a, d - a])
    cof = ti.linalg.small.cofactor(edges)
    volume = edges[:, 0].dot(cof[:, 0]) / 6.0
    # Moving the common origin changes all three edge columns.
    g0 = -(cof[:, 0] + cof[:, 1] + cof[:, 2]) / 6.0
    g = cof / 6.0
    valid = not (
        ti.math.isnan(volume)
        | ti.math.isinf(volume)
        | (ti.math.isnan(g0) | ti.math.isinf(g0)).any()
        | (ti.math.isnan(g) | ti.math.isinf(g)).any()
    )
    return ti.Struct(volume=volume, g0=g0, g1=g[:, 0], g2=g[:, 1], g3=g[:, 2], valid=valid)


@ti.func
def signed_tet_moments(a, b, c, d):
    """Signed integrals of 1, r and rr^T over (a,b,c,d), with r = x - a.

    Use the same apex a for all faces of a shell. Check valid for finite
    arithmetic only, as in signed_tet_volume. Do not normalize per face.
    """
    u, v, w = b - a, c - a, d - a
    # Same triple product as signed_tet_volume, without its gradient checks.
    volume = u.dot(v.cross(w)) / 6.0
    s = u + v + w
    first = volume * s / 4.0
    second = volume * (s.outer_product(s) + u.outer_product(u) + v.outer_product(v) + w.outer_product(w)) / 20.0
    valid = not (
        ti.math.isnan(volume)
        | ti.math.isinf(volume)
        | (ti.math.isnan(first) | ti.math.isinf(first)).any()
        | (ti.math.isnan(second) | ti.math.isinf(second)).any()
    )
    return ti.Struct(volume=volume, first=first, second=second, valid=valid)


@dataclass(frozen=True)
class VolumeMoments:
    """Signed integrals about origin, in units L^3, L^4 and L^5.

    Reversing all faces negates volume, first, second and central_second.
    The centroid is unchanged. central_second integrates (x-c)(x-c)^T
    about the centroid c, without dividing by volume. Both centroid and
    central_second are None for zero algebraic volume.
    """

    origin: np.ndarray
    volume: float
    first: np.ndarray
    second: np.ndarray
    centroid: Optional[np.ndarray]
    central_second: Optional[np.ndarray]

    def about(self, origin):
        """Return first and second integrals about another point in f64."""
        point = np.asarray(origin, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("expected a finite 3D origin")
        with np.errstate(over="raise", invalid="raise"):
            d = self.origin - point
            cross = np.outer(d, self.first)
            return self.first + self.volume * d, self.second + cross + cross.T + self.volume * np.outer(d, d)


def _sums(tri, w, starts):
    # For a uniform tet, E[l_i] = 1/4 and E[l_i l_j] = (1 + delta_ij)/20
    # in barycentric coordinates. Its apex is zero in the component frame.
    s = tri.sum(axis=1)
    q = tri.transpose(0, 2, 1) @ tri + s[:, :, None] * s[:, None, :]
    return (
        np.add.reduceat(w, starts),
        np.add.reduceat(w[:, None] * s, starts),
        np.add.reduceat(w[:, None, None] * q, starts),
    )


def _resolve(x, faces):
    # A tiny residual on an exactly flat shell must not become a divisor.
    # Re-evaluate just this component in integer units of the stored points.
    ids, rows = np.unique(faces, return_inverse=True)
    scale = _units(x[ids])
    points = np.asarray(_ints(x[ids], scale), dtype=object)
    tri = (points - points[0])[rows.reshape(-1, 3)]
    a, b, c = tri.transpose(1, 0, 2)
    w = (a * np.cross(b, c)).sum(axis=1)
    for power, values in enumerate(_sums(tri, w, [0]), 3):
        yield values[0] / scale**power


def volume_moments(topology, positions):
    """Return a tuple of signed host integrals in diagnostics.components order.

    Each component uses its lowest indexed vertex as local origin. An
    ineligible component (e.g. open or inconsistently wound) or one with
    a zero-area face gets None. Flat shells with nondegenerate faces retain
    their algebraic moments. Self-intersection and nesting are unchecked.
    Supply embedded shells for a physical interpretation. Products through
    degree five must be representable in f64.
    """
    x = topology._coordinates(positions)
    parts = topology.diagnostics.components
    eligible = [i for i, part in enumerate(parts) if part.volume_applicable]
    result = [None] * len(parts)
    if not eligible:
        return tuple(result)

    # Group once, then reduce all shells together without changing face winding.
    groups = [parts[i].faces for i in eligible]
    counts = np.array([len(g) for g in groups])
    starts = counts.cumsum() - counts
    faces = topology.triangles[np.concatenate(groups)]
    origins = x[np.minimum.reduceat(faces.min(axis=1), starts)]
    try:
        with np.errstate(over="raise", under="raise", invalid="raise", divide="raise"):
            tri = x[faces]
            normals = _area_vectors(*tri.transpose(1, 0, 2))
            bad = np.logical_or.reduceat(~normals.any(axis=1), starts)
            tri -= np.repeat(origins, counts, axis=0)[:, None, :]
            w = (tri[:, 0] * normals).sum(axis=1)
            det, first, second = _sums(tri, w, starts)

            # Scale the cancellation screen by coordinate products and
            # reduction length. It selects extra work, never a volume cutoff.
            bounds = np.abs(tri).max(axis=1).prod(axis=1)
            error = 16 * np.finfo(float).eps * (counts + 8) * np.add.reduceat(bounds, starts)
            for j in np.flatnonzero((np.abs(det) <= error) & ~bad):
                det[j], first[j], second[j] = _resolve(x, topology.triangles[groups[j]])

            volume = det / 6
            first /= 24
            second /= 120
            usable = (volume != 0) & ~bad
            offset = np.zeros_like(first)
            np.divide(first, volume[:, None], out=offset, where=usable[:, None])
            center = origins + offset
            central = second - volume[:, None, None] * (offset[:, :, None] * offset[:, None, :])
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("rescale geometry for f64 moments") from exc

    for j, i in enumerate(eligible):
        if not bad[j]:
            result[i] = VolumeMoments(
                origins[j],
                float(volume[j]),
                first[j],
                second[j],
                center[j] if usable[j] else None,
                central[j] if usable[j] else None,
            )
    return tuple(result)
