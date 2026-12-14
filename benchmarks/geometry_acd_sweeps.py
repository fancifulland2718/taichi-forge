"""Independent predicates for unions of packed convex polyhedra and full-stroke cylindrical gauges."""

from dataclasses import dataclass
from math import gcd

import numpy as np
from taichi_forge.geometry._core.homogeneous import _cross, _dot


def _sub(a, b):
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _axis(d):
    v = _integer(d, max(float(k).as_integer_ratio()[1] for k in d))
    g = gcd(*v)
    return tuple(k // g for k in v)


def _units(x, scale):
    n, d = float(x).as_integer_ratio()
    return n * (scale // d)


def _integer(x, scale):
    return tuple(_units(k, scale) for k in x)


def _den(values):
    return max(float(k).as_integer_ratio()[1] for k in values)


def _edge(a, b, r2):
    # a,b are endpoint offsets crossed with d. The threshold is r^2 |d|^2.
    delta = _sub(b, a)
    t = -_dot(a, delta)
    span = _dot(delta, delta)
    if t <= 0:
        return _dot(a, a) <= r2
    if t >= span:
        return _dot(b, b) <= r2
    return (_dot(a, a) - r2) * span <= t * t


def _touches(poly, origin, d, radius):
    radius2 = radius**2 * _dot(d, d)
    vertical = d[:2] == (0, 0)
    for xyz, faces, lo, hi in poly:
        if vertical and any(origin[k] + radius < lo[k] or origin[k] - radius > hi[k] for k in (0, 1)):
            continue
        v = [_cross(_sub(x, origin), d) for x in xyz]
        for i, j, k in faces:
            a, b, c = v[i], v[j], v[k]
            if _edge(a, b, radius2) or _edge(b, c, radius2) or _edge(c, a, radius2):
                return True
            # If the projected axis goes through the relative interior
            # of a non-degenerate triangle, no edge contact is needed.
            u = _dot(_cross(a, b), d)
            if u and u * _dot(_cross(b, c), d) > 0 and u * _dot(_cross(c, a), d) > 0:
                return True
    return False


def _inside(poly, q):
    for xyz, faces, lo, hi in poly:
        if any(v < a or v > b for v, a, b in zip(q, lo, hi)):
            continue
        for i, j, k in faces:
            a, b, c = xyz[i], xyz[j], xyz[k]
            if _dot(_cross(_sub(b, a), _sub(c, a)), _sub(q, a)) > 0:
                break
        else:
            return True
    return False


@dataclass(frozen=True)
class Verdict:
    blocked: tuple
    missed: tuple
    lost: tuple

    @property
    def passed(self):
        return not (self.blocked or self.missed or self.lost)


def check(pieces, req, guard=0.0):
    """Use the exact binary values, inflating clear radii and shrinking stop radii by guard."""
    if not pieces or not np.isfinite(guard) or guard < 0 or any(p.radius <= guard for p in req.stops):
        raise ValueError("invalid pieces or guard")
    values = [guard]
    for s in req.clear + req.stops:
        values.extend((*s.origin, s.radius))
    for q in req.material:
        values.extend(q)
    for p in pieces:
        values.extend(p.vertices.ravel())
    scale = _den(values)
    poly = []
    for p in pieces:
        xyz = [_integer(x, scale) for x in p.vertices]
        lo = tuple(map(min, zip(*xyz)))
        hi = tuple(map(max, zip(*xyz)))
        poly.append((xyz, p.triangles.tolist(), lo, hi))

    def hit(s, offset):
        return _touches(
            poly, _integer(s.origin, scale), _axis(s.direction), _units(s.radius, scale) + _units(offset, scale)
        )

    return Verdict(
        tuple(i for i, s in enumerate(req.clear) if hit(s, guard)),
        tuple(i for i, s in enumerate(req.stops) if not hit(s, -guard)),
        tuple(i for i, q in enumerate(req.material) if not _inside(poly, _integer(q, scale))),
    )


def lower_bound(req):
    """Greedy clique of mutually incompatible stops, for parallel full strokes only."""
    best = ()
    for sweep in req.clear:
        d = _axis(sweep.direction)
        ids = [i for i, p in enumerate(req.stops) if _axis(p.direction) in (d, tuple(-v for v in d))]
        scale = _den(v for p in [sweep] + [req.stops[i] for i in ids] for v in (*p.origin, p.radius))
        base = _integer(sweep.origin, scale)
        center = {i: _sub(_integer(req.stops[i].origin, scale), base) for i in ids}
        radius = _units(sweep.radius, scale)
        clique = []
        for i in sorted(ids, key=lambda i: req.stops[i].radius):
            for j in clique:
                h = 2 * radius - _units(req.stops[i].radius, scale) - _units(req.stops[j].radius, scale)
                v = _cross(tuple(a + b for a, b in zip(center[i], center[j])), d)
                if h <= 0 or _dot(v, v) >= h * h * _dot(d, d):
                    break
            else:
                clique.append(i)
        if len(clique) > len(best):
            best = tuple(clique)
    return best
