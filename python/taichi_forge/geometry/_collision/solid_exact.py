"""Exact contact on compacted rows, using the same stored forward map."""

from fractions import Fraction

import numpy as np

from .._core.homogeneous import _cross
from .._core.integer import _blocks, _ints, _sub, _triangle, _units


def _sign(v):
    # Dot with (1,eps,eps**2) in the positive infinitesimal limit.
    return next(((z > 0) - (z < 0) for z in v if z), 0)


def _one(q, x, t):
    inside = False
    best = None
    for i, (a, b, c) in enumerate(t):
        h, num, den, w, _ = _triangle(q, x[a], x[b], x[c])
        if best is None or num * best[1] < best[0] * den:
            best = num, den, i, w
            tied = False
        elif num * best[1] == best[0] * den:
            tied = True
        if h:
            u, v, z = _sub(x[a], q), _sub(x[b], q), _sub(x[c], q)
            direction = -1 if h > 0 else 1
            if (
                _sign(_cross(u, v)) == direction
                and _sign(_cross(v, z)) == direction
                and _sign(_cross(z, u)) == direction
            ):
                inside = not inside
    return inside or best[0] == 0, tied, *best


def refine(x, t, pose, q, ids, out, witness):
    rows = q[ids]
    scale = max(_units(x) * _units(pose), _units(rows))
    _, world, faces = next(_blocks(x, t, [(0, len(x), 0, len(t))], pose[None], scale))
    for i, row in zip(ids, _ints(rows, scale)):
        inside, tied, num, den, face, w = _one(row[:3], world, faces)
        out[i, 0] = int(inside or num <= den * (row[3] + row[4]) ** 2)
        if witness:
            z = float(Fraction(num, den * scale**2))
            out[i, 3] = int(inside)
            out[i, 4:6] = (np.nextafter(z, 0.0), np.nextafter(z, np.inf)) if num else (0.0, 0.0)
            out[i, 6:8] = face, int(tied)
            out[i, 8:11] = [k / den for k in w]
