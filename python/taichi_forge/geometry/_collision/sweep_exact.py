"""Opt-in CPU resolution of linear sphere events on a fixed source shell.

Intersect each feature's affine parameter domain with a quadratic sublevel
set in integer units. No speed floor, sign-change test or sampled clearance.
"""

from fractions import Fraction as F
from math import isqrt

import numpy as np

from .._core.homogeneous import _cross, _dot
from .._core.integer import _blocks, _ints, _sub, _units
from .solid_exact import _one


def _enter(a, b, c, domain):
    # a*t*t + 2*b*t + c <= 0, with affine inequalities g+h*t >= 0.
    left, right = F(0), F(1)
    for g, h in domain:
        if h > 0:
            left = max(left, F(-g, h))
        elif h < 0:
            right = min(right, F(-g, h))
        elif g < 0:
            return None
    if left > right:
        return None

    def value(t):
        return (a * t + 2 * b) * t + c

    if value(left) <= 0:
        return left, left
    if not a or a * left + b >= 0:
        return None
    det = b * b - a * c
    if det < 0 or (a * right + b < 0 and value(right) > 0):
        return None
    # The first root is in the closed domain. Even a double root counts.
    unit = 1 << 112
    root = isqrt(det * unit * unit)
    upper = F(-b * unit - root, a * unit)
    lower = upper if root * root == det * unit * unit else F(-b * unit - root - 1, a * unit)
    return max(left, lower), min(right, upper)


def _features(p, v, r, tri):
    for i in range(3):
        j = (i + 1) % 3
        d = _sub(p, tri[i])
        interval = _enter(_dot(v, v), _dot(v, d), _dot(d, d) - r * r, ())
        if interval is not None:
            yield interval, tuple(int(i == k) for k in range(3))
        e = _sub(tri[j], tri[i])
        den = _dot(e, e)
        u, w = _dot(e, d), _dot(e, v)
        x, y = _cross(d, e), _cross(v, e)
        interval = _enter(_dot(y, y), _dot(x, y), _dot(x, x) - den * r * r, ((u, w), (den - u, -w)))
        if interval is not None:
            s = (u + w * sum(interval) / 2) / den
            weights = [0, 0, 0]
            weights[i], weights[j] = 1 - s, s
            yield interval, weights
    a, b, c = tri
    e, f, d = _sub(b, a), _sub(c, a), _sub(p, a)
    n = _cross(e, f)
    den = _dot(n, n)
    h, k = _dot(n, d), _dot(n, v)
    x, y = _dot(_cross(d, f), n), _dot(_cross(v, f), n)
    z, w = _dot(_cross(e, d), n), _dot(_cross(e, v), n)
    domain = ((den - x - z, -y - w), (x, y), (z, w))
    interval = _enter(k * k, k * h, h * h - den * r * r, domain)
    if interval is not None:
        t = sum(interval) / 2
        yield interval, [(u + t * s) / den for u, s in domain]


def _outward(t, up):
    f = float(t)
    if (up and F(f) < t) or (not up and F(f) > t):
        f = np.nextafter(f, np.inf if up else 0.0)
    return f


def events(p, end, r, vertices, faces, *, known_clear=False):
    """Integer-grid reference for one shell. Also used by the budgeted fallback."""
    if not known_clear:
        inside, tied, num, den, face, weights = _one(p, vertices, faces)
        if inside or num <= r * r * den:
            return 2, 0.0, 0.0, face, tied, [z / den for z in weights], num == r * r * den and (not inside or num == 0)
    v = _sub(end, p)
    bounds = [(min(a, b) - r, max(a, b) + r) for a, b in zip(p, end)]
    hits = []
    for face, ids in enumerate(faces):
        tri = [vertices[j] for j in ids]
        if any(max(axis) < lo or min(axis) > hi for axis, (lo, hi) in zip(zip(*tri), bounds)):
            continue
        for interval, w in _features(p, v, r, tri):
            hits.append((*interval, face, w))
    if not hits:
        return 0, 1.0, 1.0, -1, False, [0.0, 0.0, 0.0], False
    _, high, face, w = min(hits, key=lambda z: (z[1], z[2]))
    low = min(z[0] for z in hits)
    tied = any(z[0] <= high and z[2] != face for z in hits)
    return 1, _outward(low, False), _outward(high, True), face, tied, list(map(float, w)), False


def resolve(instance, rows, ids, initial, out):
    x, t, pose = instance.asset.x, instance.asset.t, instance.pose
    batch = rows[ids]
    scale = max(_units(x) * _units(pose), _units(batch))
    _, world, faces = next(_blocks(x, t, [(0, len(x), 0, len(t))], pose[None], scale))
    for i, row in zip(ids, _ints(batch, scale)):
        state, l, h, f, tie, w, touch = events(
            row[:3], row[3:6], row[6] + row[7], world, faces, known_clear=initial[i] == 0
        )
        out[i, :9] = state, l, h, f, int(tie), *w, int(touch)
