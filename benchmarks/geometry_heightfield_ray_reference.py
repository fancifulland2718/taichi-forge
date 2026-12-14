"""Independent slab enumeration and integer discriminant for small test grids."""

from bisect import bisect_right
from decimal import Decimal, localcontext
from fractions import Fraction as F
from math import isqrt, lcm

import numpy as np


def _decimal(x):
    return Decimal(x.numerator) / Decimal(x.denominator)


def _slabs(axis, o, d, left, right):
    if not d:
        k = min(len(axis) - 2, bisect_right(axis, o) - 1)
        return [(left, right, k)]
    times = [(x - o) / d for x in axis]
    spans = []
    for i, (u, v) in enumerate(zip(times, times[1:])):
        a, b = max(left, min(u, v)), min(right, max(u, v))
        if a < b:
            spans.append((a, b, i))
    return spans


def _first(a, b, c, lo, hi):
    """Power polynomial in global t. Rational comparisons include both ends."""
    if not a:
        if not b:
            if not c:
                return _decimal(lo), "level"
        elif lo <= -c / b <= hi:
            return _decimal(-c / b), "boundary" if -c / b in (lo, hi) else "cross"
        return None
    unit = lcm(a.denominator, b.denominator, c.denominator)
    a, b, c = (int(x * unit) * (1 if a > 0 else -1) for x in (a, b, c))
    disc = b * b - 4 * a * c
    if disc < 0:
        return None
    root = isqrt(disc)
    for sign in (-1, 1):
        if root * root == disc:
            t = F(-b + sign * root, 2 * a)
            if lo <= t <= hi:
                kind = "boundary" if t in (lo, hi) else ("cross" if disc else "touch")
                return _decimal(t), kind
        else:
            # The irrational root cannot coincide with a rational endpoint.
            def before(x):
                y = 2 * a * x + b
                return (
                    (y >= 0 and y * y > disc) if sign > 0 else (y >= 0 or y * y < disc)
                )

            if not before(lo) and before(hi):
                return (Decimal(-b) + sign * Decimal(disc).sqrt()) / (2 * a), "cross"
    return None


def _row(axes, h, row):
    ox, oy, oz, dx, dy, dz, left, right = map(F, map(float, row))
    for knots, o, d in zip(axes, (ox, oy), (dx, dy)):
        if d:
            a, b = sorted(((knots[0] - o) / d, (knots[-1] - o) / d))
            left, right = max(a, left), min(b, right)
        elif not knots[0] <= o <= knots[-1]:
            return ("miss", 0)
    if left > right:
        return ("miss", 0)
    if left == right:
        i, j = [
            min(len(axis) - 2, bisect_right(axis, o + d * left) - 1)
            for axis, o, d in zip(axes, (ox, oy), (dx, dy))
        ]
        cells = [(left, right, i, j)]
    else:
        xs = _slabs(axes[0], ox, dx, left, right)
        ys = _slabs(axes[1], oy, dy, left, right)
        cells = sorted(
            (max(a, c), min(b, d), i, j)
            for a, b, i in xs
            for c, d, j in ys
            if a < d and c < b
        )
    for lo, hi, i, j in cells:
        x, y = axes[0][i], axes[1][j]
        sx, sy = axes[0][i + 1] - x, axes[1][j + 1] - y
        u, v, du, dv = (ox - x) / sx, (oy - y) / sy, dx / sx, dy / sy
        z = h[j, i]
        bx, by = h[j, i + 1] - z, h[j + 1, i] - z
        twist = h[j + 1, i + 1] - z - bx - by
        a = -twist * du * dv
        b = dz - bx * du - by * dv - twist * (du * v + dv * u)
        c = oz - z - bx * u - by * v - twist * u * v
        if lo == left:
            value = (a * left + b) * left + c
            side = int(value > 0) - int(value < 0)
        result = _first(a, b, c, lo, hi)
        if result:
            t, kind = result
            U, V = _decimal(u) + t * _decimal(du), _decimal(v) + t * _decimal(dv)
            w = [(1 - U) * (1 - V), U * (1 - V), (1 - U) * V, U * V]
            n = np.array(
                [
                    -(_decimal(bx) + V * _decimal(twist)) / _decimal(sx),
                    -(_decimal(by) + U * _decimal(twist)) / _decimal(sy),
                    1,
                ],
                float,
            )
            p = [
                _decimal(o) + t * _decimal(d)
                for o, d in zip((ox, oy, oz), (dx, dy, dz))
            ]
            return (
                "endpoint" if left == right else kind,
                side,
                float(t),
                (j, i),
                w,
                p,
                n / np.linalg.norm(n),
            )
    return "miss", side


def reference(field, q):
    grid = field.vertices.reshape(field.rows, field.cols, 3)
    axes = [list(map(F, map(float, a))) for a in (grid[0, :, 0], grid[:, 0, 1])]
    h = np.array([F(float(z)) for z in grid[:, :, 2].flat], object).reshape(
        grid.shape[:2]
    )
    n = len(q)
    kind = np.empty(n, "U8")
    side = np.empty(n, int)
    t = np.full(n, np.inf)
    cell = np.full((n, 2), -1, int)
    weights = np.full((n, 4), np.nan)
    point = np.full((n, 3), np.nan)
    normal = np.full_like(point, np.nan)
    with localcontext() as ctx:
        ctx.prec = 120
        for k, row in enumerate(q):
            kind[k], side[k], *hit = _row(axes, h, row)
            if hit:
                t[k], cell[k], weights[k], point[k], normal[k] = hit
    return dict(
        kind=kind,
        start_side=side,
        t=t,
        cell=cell,
        weights=weights,
        point=point,
        normal=normal,
    )
