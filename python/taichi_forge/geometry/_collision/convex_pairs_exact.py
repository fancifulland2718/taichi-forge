"""Opt-in row retry for small compounds using integer support and simplex tests."""

from fractions import Fraction
from itertools import combinations
from math import ldexp, sqrt

import numpy as np

from .._core.homogeneous import _cross, _dot
from .._core.integer import _blocks, _ints, _sub, _units


def _det(a, b, c):
    return _dot(a, _cross(b, c))


def _interior(points):
    # Homogeneous weights of the orthogonal projection onto the affine
    # span. Enumerating subsets separately covers every closed boundary.
    if len(points) == 1:
        return (1,)
    a, b = points[:2]
    e = _sub(b, a)
    if len(points) == 2:
        t = -_dot(e, a)
        return _dot(e, e) - t, t
    c = points[2]
    if len(points) == 3:
        f = _sub(c, a)
        n = _cross(e, f)
        u = -_dot(_cross(a, f), n)
        v = -_dot(_cross(e, a), n)
        return _dot(n, n) - u - v, u, v
    d = points[3]
    w = (_det(b, c, d), -_det(a, c, d), _det(a, b, d), -_det(a, b, c))
    return tuple(-v for v in w) if w[0] < 0 else w


def _project(vertices):
    best = None
    for n in range(1, len(vertices) + 1):
        for subset in combinations(vertices, n):
            w = _interior([v[0] for v in subset])
            if min(w) <= 0:
                continue
            u = tuple(sum(weight * point[k] for weight, (point, _) in zip(w, subset)) for k in range(3))
            d2 = _dot(u, u)
            den = sum(w)
            if best is None or d2 * best[1] ** 2 < best[0] * den**2:
                best = d2, den, u, subset, w
    return best


def _distance(a, b, sa, sb, v):
    def support(u):
        i = min(range(*sa), key=lambda k: _dot(a[k], u))
        j = max(range(*sb), key=lambda k: _dot(b[k], u))
        end = int(_dot(u, v) < 0)
        z = tuple(a[i][k] - b[j][k] + end * v[k] for k in range(3))
        return z, (i, j, end)

    vertices = [support((0, 0, 0))]
    for _ in range(128):
        d2, den, u, simplex, w = _project(vertices)
        p = support(u)
        if _dot(u, p[0]) * den == d2:
            return Fraction(d2, den * den), [key for _, key in simplex], [weight / den for weight in w]
        if p in simplex or len(simplex) >= 4:
            break
        vertices = [*simplex, p]
    return None


def _cloud(c, i, scale):
    # One complete transformed cloud shared across its block spans.
    _, points, _ = next(_blocks(c._x, c._t, [(0, len(c._x), 0, 0)], c._poses[i : i + 1], scale))
    return points


def _bounds(points, spans, v):
    for start, stop, _, _ in spans:
        yield tuple((min(col) + min(0, d), max(col) + max(0, d)) for col, d in zip(zip(*points[start:stop]), v))


def retry(a, b, pair, q, out):
    """Publish only after every possible winning pair has a certificate."""
    i, j = pair
    scale = max(_units(a._x) * _units(a._poses[i]), _units(b._x) * _units(b._poses[j]), _units(q))
    a_xyz, b_xyz = _cloud(a, i, scale), _cloud(b, j, scale)
    row = _ints(q[None], scale)[0]
    v, margin = row[:3], row[3]
    ba = list(_bounds(a_xyz, a._spans, v))
    bb = list(_bounds(b_xyz, b._spans, (0, 0, 0)))
    best = None
    tied = False
    for ka, xa in enumerate(ba):
        for kb, xb in enumerate(bb):
            bound = sum(max(0, l - r, t - s) ** 2 for (l, s), (t, r) in zip(xa, xb))
            if best is not None and bound > best:
                continue
            hit = _distance(a_xyz, b_xyz, a._spans[ka, :2], b._spans[kb, :2], v)
            if hit is None:
                return False
            if best is None or hit[0] < best:
                best, ids, weights = hit
                chosen = ka * len(bb) + kb
                tied = False
            elif hit[0] == best:
                tied = True
    d2 = best / (scale * scale)
    exponent = (d2.numerator.bit_length() - d2.denominator.bit_length()) // 2
    f = ldexp(sqrt(float(d2 * Fraction(2) ** (-2 * exponent))), exponent)
    lo, hi = f, f
    while Fraction(lo) ** 2 > d2:
        lo = np.nextafter(lo, 0.0)
    while Fraction(hi) ** 2 < d2:
        hi = np.nextafter(hi, np.inf)
    out[:6] = int(best <= margin**2), lo, hi, chosen, tied, 6
    out[11] = np.inf
    out[12:] = 0.0
    for k, (w, key) in enumerate(zip(weights, ids)):
        out[12 + 4 * k : 16 + 4 * k] = w, *key
    return True
