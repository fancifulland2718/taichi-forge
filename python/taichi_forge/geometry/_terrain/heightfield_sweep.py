"""Host first contact of a translating sphere with a finite height graph."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction as F
from heapq import heappop, heappush

import numpy as np

from .._core.homogeneous import _dot
from .._core.integer import _ints, _sub, _units
from .heightfield import Batch, _rows, _split, _weights
from .heightfield_segment import _scale
from .._core.host import _budget
from .._collision.sweep import CLEAR, CONTACT, INITIAL, UNKNOWN
from .._collision.sweep_exact import _features, _outward


@dataclass(frozen=True)
class Entry:
    """An isolated entry on the contracted triangle, not a first-site claim.

    Start at cell (column,row), descend via _split in path order. With
    vertices (a,b,c,d) use (a,b,c) or (d,c,b) for half 0 or 1. The exact
    feature interval occurs at radius R - contraction. Lifting vertically
    by at most contraction proves a graph event *by* the interval end.
    """

    cell: tuple
    path: tuple
    half: int
    contraction: F
    interval: tuple
    # A zero non-anchor weight identifies a true constant-u or constant-v
    # patch edge. The diagonal opposite the anchor is never sufficient.
    zero_weight: int = -1


@dataclass(frozen=True)
class Point:
    """Dyadic graph coordinates feasible at the reported upper time."""

    cell: tuple
    uv: tuple
    time: float


@dataclass(frozen=True)
class Sweep:
    state: int
    lower: float
    upper: float
    proof: Entry | Point | None
    normal: tuple
    safe32: np.float32
    position32: tuple
    patches: int
    check_patches: int
    reason: str = ""


def _eligible(field, p, q, linear):
    coords = []
    for axis, a, b in zip(field.axes, p, q):
        if not axis[0] <= min(a, b) <= max(a, b) <= axis[-1]:
            return "outside"
        k = min(len(axis) - 2, bisect_right(axis, a) - 1)
        coords.append((k, (a - axis[k]) / (axis[k + 1] - axis[k])))
    (i, u), (j, v) = coords
    h = sum(z * w for z, w in zip(field.corners(i, j), _weights(u, v, linear)))
    return "below" if p[2] < h else ""


def _search(field, row, radius, linear, tol, limit, *, edges=False):
    unit = max(field.unit, _units(row), radius.denominator)
    p, q = _ints(row[:6].reshape(2, 3), unit)
    velocity = _sub(q, p)
    r = int(radius * unit)
    ratio = unit // field.unit
    ranges = []
    for axis, a, b in zip(field.xy, p, q):
        lo = -((r - min(a, b)) // ratio)
        hi = (max(a, b) + r) // ratio
        ranges.append(
            range(
                max(0, bisect_left(axis, lo) - 1),
                min(len(axis) - 1, bisect_right(axis, hi)),
            )
        )
    vv = _dot(velocity, velocity)
    work = 0
    queue = []
    best = None

    def visit(i, j, path, points):
        nonlocal work, best
        work += 1
        k = 4 ** len(path)
        z = [x[2] for x in points]
        if min(z) > k * (max(p[2], q[2]) + r) or max(z) < k * (min(p[2], q[2]) - r):
            return
        # The projection of the patch centroid onto the segment suggests
        # a separating axis. Only an integer support test may reject.
        base = _scale(p, k)
        diff = _sub(tuple(map(sum, zip(*points))), _scale(base, 4))
        s = _dot(diff, velocity)
        if 0 < s < 4 * k * vv:
            axis = _sub(_scale(diff, vv), _scale(velocity, s))
        else:
            axis = diff if s <= 0 else _sub(diff, _scale(velocity, 4 * k))
        gap = min(_dot(axis, x) for x in points) - max(
            _dot(axis, base), _dot(axis, _scale(q, k))
        )
        if gap > 0 and gap * gap > (k * r) ** 2 * _dot(axis, axis):
            return
        # Error at (u,v) on the lower half is twist*u*v. On the
        # upper half use (1-u)*(1-v). Scale everything by four.
        err = 0 if linear else abs(z[0] - z[1] - z[2] + z[3])
        start, v = _scale(p, 4 * k), _scale(velocity, 4 * k)
        a, b, c, d = (_scale(x, 4) for x in points)
        low = None
        for half, tri in enumerate(((a, b, c), (d, c, b))):
            outer = [span for span, _ in _features(start, v, 4 * k * r + err, tri)]
            if not outer:
                continue
            first = min(x[0] for x in outer)
            low = first if low is None else min(low, first)
            if edges and err:
                # The feature domain is closed. A nonnegative affine weight
                # zero at its bracket midpoint vanishes at the isolated root.
                for span, weights in _features(start, v, 4 * k * r, tri):
                    if best is None or span[1] < best.interval[1]:
                        for index in (1, 2):
                            if weights[index] == 0:
                                best = Entry((i, j), path, half, F(0), span, index)
                                break
            if err > 4 * k * r:
                continue
            inner = (
                outer
                if not err
                else (span for span, _ in _features(start, v, 4 * k * r - err, tri))
            )
            for span in inner:
                if best is None or span[1] < best.interval[1]:
                    best = Entry((i, j), path, half, F(err, 4 * k * unit), span)
        if low is not None:
            heappush(queue, (low, work, i, j, path, points))

    for j in ranges[1]:
        for i in ranges[0]:
            if work >= limit:
                return UNKNOWN, 0.0, np.inf, None, work
            h = j * field.cols + i
            visit(
                i,
                j,
                (),
                tuple(
                    _scale(field.nodes[a], ratio)
                    for a in (h, h + 1, h + field.cols, h + field.cols + 1)
                ),
            )
            if best and best.interval[1] == 0:
                return INITIAL, 0.0, 0.0, best, work
    while queue:
        low, _, i, j, path, points = queue[0]
        if best:
            if best.interval[1] == 0:
                return INITIAL, 0.0, 0.0, best, work
            left, right = _outward(low, False), _outward(best.interval[1], True)
            if left > 0 and F(right) - F(left) <= tol:
                return CONTACT, left, right, best, work
        # Never drop an earlier unresolved patch, even for a grazing event.
        if linear or work + 4 > limit or len(path) >= 32:
            return UNKNOWN, 0.0, np.inf, None, work
        heappop(queue)
        for child, sub in enumerate(_split(points)):
            visit(i, j, path + (child,), sub)
    return CLEAR, 1.0, 1.0, None, work


def _one(field, row, offset, linear, time_tol, space_tol, budget, flat, *, edges=False):
    p = tuple(map(F, map(float, row[:3])))
    q = tuple(map(F, map(float, row[3:6])))
    radius = F(float(row[6])) + offset
    if radius < 0:
        raise ValueError("negative effective radius")
    reason = _eligible(field, p, q, linear)
    zero = np.float32(0)
    start = tuple(row[:3])
    if reason:
        return Sweep(UNKNOWN, 0.0, np.inf, None, (), zero, start, 0, 0, reason)
    speed = sum(map(abs, _sub(q, p)))
    tol = min(time_tol, space_tol / speed) if speed else time_tol
    state, lo, hi, proof, work = _search(
        field, row, radius, linear, tol, budget, edges=edges
    )
    normal = (
        (0.0, 0.0, 1.0)
        if flat and proof and radius > 0 and p[2] > F(float(field.heights[0, 0]))
        else ()
    )
    safe, position, checks = zero, start, 0
    if state == UNKNOWN:
        reason = "unresolved"
    elif state == CLEAR:
        safe, position = np.float32(1), tuple(row[3:6])
    elif state == CONTACT:
        t = np.float32(lo)
        if t >= lo:
            t = np.nextafter(t, zero)
        # The stored endpoint may round onto the surface. Validate the
        # actual chord separately. Do not silently substitute its end
        # for an endpoint in the first-time search.
        for candidate in (t, np.float32(t * (1 - 2**-20)), np.float32(t / 2)):
            if not candidate or checks + work >= budget:
                break
            a = row[:3].astype(float)
            end = (a + float(candidate) * (row[3:6].astype(float) - a)).astype("f")
            if np.array_equal(end, row[:3]):
                continue
            prefix = row.copy()
            prefix[3:6] = end
            test, _, _, _, count = _search(
                field, prefix, radius, linear, tol, budget - checks - work
            )
            checks += count
            if test == CLEAR:
                safe, position = candidate, tuple(end)
                break
    return Sweep(state, lo, hi, proof, normal, safe, position, work, checks, reason)


def sweep(
    field, rows, offset=0.0, *, linear=False, time_tol=1e-6, space_tol=1e-6, budget=4096
):
    """Closed [0,1], f32 [start,end,radius]. Add signed offset exactly.

    Both XY endpoints must be in the closed rectangle. Only the start
    must be on or above the graph. No skirts, response or automatic skin.
    CONTACT bounds the earliest time and center travel. Only the returned
    f32 position (straight chord from start) is checked for advancement.
    Zero safe32 means do not advance. UNKNOWN includes ineligible rows.
    The per-row patch limit includes checks and may prevent positive progress.
    """
    field.check()
    q = _rows(rows, 7)
    if (
        not np.isfinite([offset, time_tol, space_tol]).all()
        or min(time_tol, space_tol) <= 0
        or (q[:, 6] < 0).any()
    ):
        raise ValueError("invalid radius, offset or tolerance")
    flat = bool(np.all(field.heights == field.heights.flat[0]))
    args = (
        F(float(offset)),
        linear,
        F(float(time_tol)),
        F(float(space_tol)),
        _budget(budget),
        flat,
    )
    return Batch(field, tuple(_one(field, row, *args) for row in q))
