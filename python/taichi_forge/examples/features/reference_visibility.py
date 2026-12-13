"""Host reference for the open start of a finite surface-to-sample query.

The caller supplies a previously qualified closed triangle boundary and
strictly interior samples in the same reference frame. Only CLEAR candidates
are usable. A touch is deliberately left unresolved. This small exact check
is intended for validating faster occlusion queries on stored f32 inputs.
"""

from fractions import Fraction

import numpy as np
import taichi_forge as ti

CLEAR, TOUCH, BLOCKED = range(3)


def _sub(a, b):
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _det(a, b, c):
    return a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])


def _coplanar(o, p, tri):
    # Project onto a nonsingular coordinate plane and clip against the
    # three closed half-planes. Only an interval ending at zero is exempt.
    for axis in ((0, 0, 1), (0, 1, 0), (1, 0, 0)):
        a, b, c = tri
        area = _det(_sub(b, a), _sub(c, a), axis)
        if area:
            break
    else:
        raise ValueError("degenerate triangle")
    lo, hi = 0, 1
    for a, b in zip(tri, tri[1:] + tri[:1]):
        edge = _sub(b, a)
        start = _det(edge, _sub(o, a), axis) * area
        end = _det(edge, _sub(p, a), axis) * area
        if start < 0 and end < 0:
            return CLEAR
        if start < 0:
            lo = max(lo, Fraction(start, start - end))
        if end < 0:
            hi = min(hi, Fraction(start, start - end))
    return TOUCH if hi > 0 and lo <= hi else CLEAR


def _classify(o, p, tri):
    a, b, c = tri
    e, f = _sub(b, a), _sub(c, a)
    start = _det(e, f, _sub(o, a))
    end = _det(e, f, _sub(p, a))
    if not start:
        return _coplanar(o, p, tri) if not end else CLEAR
    if start * end > 0:
        return CLEAR
    # The three oriented tetrahedra about the segment must agree in sign.
    direction = _sub(p, o)
    a, b, c = (_sub(x, o) for x in tri)
    signs = (_det(direction, a, b), _det(direction, b, c), _det(direction, c, a))
    if min(signs) < 0 < max(signs):
        return CLEAR
    return TOUCH if not end or 0 in signs else BLOCKED


def visibility(vertices, triangles, source, targets):
    """Classify (vertex, target] against all facets, independent of winding.

    The open interval excludes only the exact source point. Segments along
    a wall, edge or vertex hits and boundary endpoints never count as clear.
    """
    p, q = np.asarray(vertices), np.asarray(targets)
    for x in (p, q):
        if x.ndim != 2 or x.shape[1] != 3 or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError("expected finite f32 coordinate triples")
    if not 0 <= source < len(p):
        raise ValueError("invalid source vertex")
    t = np.asarray(triangles)
    if t.ndim != 2 or t.shape[1] != 3 or not len(t) or t.dtype.kind not in "iu" or t.min() < 0 or t.max() >= len(p):
        raise ValueError("invalid triangle array")
    # Common power-of-two units turn all differences and determinants into
    # Python integer operations. Bounding boxes use only stored coordinates.
    ratios = [float(x).as_integer_ratio() for x in np.concatenate((p, q)).flat]
    scale = max(d for _, d in ratios)
    values = [n * (scale // d) for n, d in ratios]
    xyz = list(zip(values[::3], values[1::3], values[2::3]))
    o = xyz[source]
    lower, upper = p[t].min(1), p[t].max(1)
    result = np.zeros(len(q), np.int8)
    for i, point in enumerate(q):
        if np.array_equal(p[source], point):
            result[i] = TOUCH
            continue
        overlap = (lower <= np.maximum(p[source], point)) & (upper >= np.minimum(p[source], point))
        for face in t[overlap.all(axis=1)]:
            status = _classify(o, xyz[len(p) + i], tuple(xyz[j] for j in face))
            result[i] = max(status, result[i])
            if status == BLOCKED:
                break
    return result


if __name__ == "__main__":
    ring = ti.geometry.SurfaceData.washer(1, 2, 0.5, segments=16)
    row = np.argmin(np.linalg.norm(ring.positions - [1, 0, 0.5], axis=1))
    samples = np.array([[1.5, 0, 0], [-1.5, 0.1, 0]], np.float32)
    status = visibility(ring.positions, ring.triangles, row, samples)
    print("Visible sample rows", np.flatnonzero(status == CLEAR))
