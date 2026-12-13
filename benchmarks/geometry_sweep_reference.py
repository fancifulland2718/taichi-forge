"""Independent time isolation by exact static projection and convexity.

The swept implementation solves feature quadratics on compacted pending rows.
This oracle never constructs those quadratics. It works in integer grid units
and uses the existing static closed-triangle projection at rational times.
"""

from fractions import Fraction as F

import numpy as np
from taichi_forge.geometry._compound_exact import _triangle


def _units(x):
    return max(float(v).as_integer_ratio()[1] for v in x.flat)


def _integer(x, scale):
    return np.array([[int(F(float(z)) * scale) for z in row] for row in x], object)


def _bracket(p, v, r, triangle):
    def measure(t):
        n, d = t.numerator, t.denominator
        q = [d * a + n * b for a, b in zip(p, v)]
        u = [[d * x for x in point] for point in triangle]
        _, num, den, w, _ = _triangle(q, *u)
        # Half the derivative of the squared distance to a convex set.
        grad = sum(v[k] * (q[k] * den - sum(w[j] * u[j][k] for j in range(3))) for k in range(3))
        return num - r * r * d * d * den, F(grad, d * den), tuple(z > 0 for z in w)

    a, b = F(0), F(1)
    fa, ga, ia = measure(a)
    if fa <= 0:
        return a, a
    if ga >= 0:
        return None
    fb, gb, ib = measure(b)
    if fb > 0:
        if gb <= 0:
            return None
        for _ in range(128):
            # Equal active regions have an affine gradient along their
            # joining segment. This also detects isolated non-dyadic tangency.
            t = (a * gb - b * ga) / (gb - ga) if ia == ib else (a + b) / 2
            f, g, ids = measure(t)
            if f <= 0:
                b = t
                break
            if not g:
                return None
            if g < 0:
                a, ga, ia = t, g, ids
            else:
                b, gb, ib = t, g, ids
        else:
            raise ArithmeticError("reference minimum not isolated")
    for _ in range(78):
        t = (a + b) / 2
        if measure(t)[0] <= 0:
            b = t
        else:
            a = t
    return a, b


def isolate(x, t, pose, rows):
    """Outside-shell starts or a single embedded outward shell.

    Use the independent winding-number reference only for starts potentially
    inside. For the compound calibration all starts are below its lowest cap.
    """
    from benchmarks.geometry_solid import reference

    sx, sr = _units(x), _units(pose)
    s = max(sx * sr, _units(rows))
    world = (_integer(x, sx) @ _integer(pose[:, :3], sr).T) * (s // (sx * sr)) + _integer(pose[:, 3][None], s)
    triangles = world[t]
    low, high = triangles.min(1), triangles.max(1)
    q = _integer(rows, s)
    d, inside = reference(x, t, pose, rows[:, [0, 1, 2, 6, 7]])
    result = []
    for i, row in enumerate(q):
        p = row[:3]
        v = row[3:6] - p
        r = row[6] + row[7]
        if inside[i] and d[i] > 1.0e-13:
            result.append((2, F(0), F(0)))
            continue
        left = np.minimum(p, row[3:6]) - r
        right = np.maximum(p, row[3:6]) + r
        active = np.flatnonzero(np.all((high >= left) & (low <= right), axis=1))
        intervals = []
        for j in active:
            z = _bracket(p, v, r, triangles[j])
            if z is not None:
                intervals.append(z)
                if z[1] == 0:
                    break
        if intervals:
            l, h = map(min, zip(*intervals))
            result.append((2 if h == 0 else 1, l, h))
        else:
            result.append((0, F(1), F(1)))
    return result


def axial(x, t, rows, *, inspect_gaps=False):
    """Extra bore-only check. Prove the minimum XY gap is attained at the bottom.

    The caller supplies upward axial sweeps starting below the shape. All
    projections use integer half-spaces and finite edge coordinates. Refuse
    the shortcut if a taper or overhang can precede the proposed hit.
    """
    from decimal import Decimal, localcontext

    scale = max(_units(x), _units(rows))
    tri = _integer(x, scale)[t]
    zmin = min(tri[:, :, 2].flat)
    cap = tri[:, :, 2].max(1) == zmin
    xy = tri[:, :, :2]
    lo, hi = xy.min(1), xy.max(1)

    def cross(a, b):
        return a[0] * b[1] - a[1] * b[0]

    def distance(p, points):
        sides = []
        best = None
        for j in range(3):
            a = points[j]
            b = points[(j + 1) % 3]
            e = (b[0] - a[0], b[1] - a[1])
            d = (p[0] - a[0], p[1] - a[1])
            sides.append(cross(e, d))
            den = e[0] ** 2 + e[1] ** 2
            h = d[0] * e[0] + d[1] * e[1]
            v = F(d[0] ** 2 + d[1] ** 2)
            if den:
                w = max(0, min(h, den))
                v -= F(w * (2 * h - w), den)
            best = v if best is None else min(v, best)
        if sum(sides) != 0 and (min(sides) >= 0 or max(sides) <= 0):
            return F(0)
        return best

    times = []
    with localcontext() as ctx:
        ctx.prec = 75
        for row in _integer(rows, scale):
            p = row[:2]
            r = row[6] + row[7]
            assert (p == row[3:5]).all() and row[2] + r < zmin <= row[5]
            candidates = np.flatnonzero(((hi >= p - r) & (lo <= p + r)).all(1))
            if inspect_gaps:
                candidates = range(len(tri))
            hits = [(distance(p, xy[j]), j) for j in candidates]
            d2 = min((d for d, j in hits), default=F(r * r + 1))
            if inspect_gaps:
                assert any(d == d2 and cap[j] for d, j in hits)
                print("minimum gap um", (np.sqrt(float(d2)) - r) * 1.0e6 / scale)
            if d2 > r * r:
                times.append(None)
            else:
                assert any(d == d2 and cap[j] for d, j in hits)
                h = F(r * r) - d2
                times.append(
                    (Decimal(zmin - row[2]) - (Decimal(h.numerator) / Decimal(h.denominator)).sqrt())
                    / Decimal(row[5] - row[2])
                )
    return times
