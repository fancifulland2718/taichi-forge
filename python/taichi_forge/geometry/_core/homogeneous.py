"""Exact homogeneous predicates, clipping and oriented planar rings."""

from fractions import Fraction as F
from math import gcd


class _Unresolved(Exception):
    pass


def _primitive(x):
    g = gcd(*x)
    if not g:
        raise ValueError("degenerate triangle")
    return tuple(v // g for v in x)


def _neg(x):
    return tuple(-v for v in x)


def _dot(a, b):
    xyz = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    return xyz + a[3] * b[3] if len(a) == 4 else xyz


def _cross(a, b):
    x, y, z = a
    i, j, k = b
    return y * k - z * j, z * i - x * k, x * j - y * i


def _delta(a, b):
    return tuple(a[i] * b[3] - b[i] * a[3] for i in range(3))


def _plane(a, b, c):
    n = _cross(_delta(b, a), _delta(c, a))
    return _primitive((*[v * a[3] for v in n], -_dot(n, a)))


def _key(p):
    return max(p, _neg(p))


def _lift(x):
    ratios = [float(t).as_integer_ratio() for t in x]
    w = max(d for _, d in ratios)
    return _primitive((*[n * (w // d) for n, d in ratios], w))


def _xyz(a):
    return tuple(F(x, a[3]) for x in a[:3])


def _clip(poly, p):
    """Closed negative side. Preserve point and segment intersections for admission."""
    if not poly:
        return ()
    out = []
    a = poly[-1]
    da = _dot(a, p)
    for b in poly:
        db = _dot(b, p)
        if da * db < 0:
            out.append(_primitive(tuple(abs(db) * x + abs(da) * y for x, y in zip(a, b))))
        if db <= 0:
            out.append(b)
        a, da = b, db
    return tuple(dict.fromkeys(out))


def _ring(points, plane):
    # Exact planar monotone chain, oriented to the given outward normal.
    k = max(range(3), key=lambda i: abs(plane[i]))
    i, j = (k + 1) % 3, (k + 2) % 3
    pts = sorted(set(points), key=lambda p: (F(p[i], p[3]), F(p[j], p[3])))

    def half(seq):
        stack = []
        for p in seq:
            while len(stack) >= 2:
                a, b = stack[-2:]
                if _cross(_delta(b, a), _delta(p, a))[k] > 0:
                    break
                stack.pop()
            stack.append(p)
        return stack[:-1]

    ring = tuple(half(pts) + half(reversed(pts)))
    if len(ring) < 3:
        raise _Unresolved("flat section")
    return ring if plane[k] > 0 else ring[::-1]
