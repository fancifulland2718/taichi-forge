"""Admission and exact embeddedness checks for consistently wound shells."""

from fractions import Fraction as F

import numpy as np

from .homogeneous import _clip, _cross, _delta, _dot, _lift, _neg, _plane


def _pairs(lo, hi):
    """Sweep the axis with fewest interval overlaps, including touching boxes."""
    n = len(lo)
    if n < 2:
        return
    ids = np.arange(n)
    best = None
    for k in range(3):
        order = np.argsort(lo[:, k], kind="stable")
        ends = np.searchsorted(lo[order, k], hi[order, k], side="right")
        offsets = np.cumsum(ends - ids - 1, dtype=np.int64)
        if best is None or offsets[-1] < best[0]:
            best = (offsets[-1], order, offsets, ends)
    total, order, offsets, ends = best
    # Bound temporary storage even for a dense set of coplanar triangles.
    for start in range(0, total, 65536):
        pos = np.arange(start, min(total, start + 65536), dtype=np.int64)
        row = np.searchsorted(offsets, pos, side="right")
        a, b = order[row], order[ends[row] - (offsets[row] - pos)]
        keep = np.all((lo[a] <= hi[b]) & (lo[b] <= hi[a]), axis=1)
        yield a[keep], b[keep]


def _embedded(points, faces, polygons, planes):
    # For a validated oriented manifold the common edge already accounts
    # for the entire intersection unless the two triangles fold back onto
    # the same half-plane. Compare primitive normals, not rounded angles.
    xyz = points[faces]
    lo, hi = xyz.min(1), xyz.max(1)
    for left, right in _pairs(lo, hi):
        # Interval contact on a coordinate forces any common point onto
        # the corresponding exposed vertex or edge of each triangle.
        touch = (lo[left] == hi[right]) | (hi[left] == lo[right])
        known = np.zeros(len(left), dtype=bool)
        coords = np.maximum(lo[left], lo[right])
        for i, j in ((left, right), (right, left)):
            viable = np.all(~touch[:, None, :] | (xyz[i] == coords[:, None, :]), axis=2)
            common = np.any(faces[i, :, None] == faces[j, None, :], axis=2)
            known |= np.all(~viable | common, axis=1)
        for i, j in zip(left[~known].tolist(), right[~known].tolist()):
            tri, other = polygons[i], polygons[j]
            shared = set(tri).intersection(other)
            pi, pj = planes[i], planes[j]
            if len(shared) == 2:
                if pi == _neg(pj):
                    raise ValueError(f"self-intersection at faces {i}, {j}")
                continue
            # A plane on which only the shared corner lies proves the
            # intersection is confined to that corner. Without a common
            # corner require strictly one-sided vertices.
            a, b, c = tri
            da, db, dc = _dot(a, pj), _dot(b, pj), _dot(c, pj)
            if min(da, db, dc) > 0 or max(da, db, dc) < 0:
                continue
            if shared:
                if da * db > 0 or db * dc > 0 or dc * da > 0:
                    continue
                a, b, c = other
                da, db, dc = _dot(a, pi), _dot(b, pi), _dot(c, pi)
                if da * db > 0 or db * dc > 0 or dc * da > 0:
                    continue
            test = _clip(_clip(tri, pj), _neg(pj))
            for a, b in zip(other, other[1:] + other[:1]):
                m = _cross(_delta(b, a), pj[:3])
                wall = (*[v * a[3] for v in m], -_dot(m, a))
                test = _clip(test, wall)
                if not test or (len(test) == 1 and test[0] in shared):
                    break
            if any(q not in shared for q in test):
                raise ValueError(f"self-intersection at faces {i}, {j}")


def _six_volume(polys):
    # Accumulate numerators by denominator before constructing Fractions.
    terms = {}
    for poly in polys:
        a = poly[0]
        for b, c in zip(poly[1:], poly[2:]):
            den = a[3] * b[3] * c[3]
            terms[den] = terms.get(den, 0) + _dot(a[:3], _cross(b[:3], c[:3]))
    return sum((F(num, den) for den, num in terms.items()), F(0))


def _admit(topology, x, t):
    comps = topology.diagnostics.components
    if (
        len(comps) != 1
        or not comps[0].volume_applicable
        or len(topology.diagnostics.isolated)
    ):
        raise ValueError("one consistently wound closed manifold required")
    points = list(map(_lift, x))
    if len(set(points)) != len(points):
        raise ValueError("coincident vertices")
    polys = [tuple(points[i] for i in row) for row in t]
    planes = [_plane(*poly) for poly in polys]
    volume = _six_volume(polys)
    if volume <= 0:
        raise ValueError("nonpositive oriented volume")
    return points, polys, planes, volume


def _checked_shell(topology, positions, max_error):
    x = np.asarray(positions)
    if x.dtype != np.float32 or x.shape != (topology.vertex_count, 3) or not np.isfinite(x).all():
        raise ValueError("expected finite float32 triples")
    if not np.isfinite(max_error) or max_error < 0:
        raise ValueError("invalid error budget")
    x = x.astype(float)
    t = topology.triangles.copy()
    points, polys, planes, volume = _admit(topology, x, t)
    _embedded(x, t, polys, planes)
    x.flags.writeable = t.flags.writeable = False
    return x, t, points, planes, volume
