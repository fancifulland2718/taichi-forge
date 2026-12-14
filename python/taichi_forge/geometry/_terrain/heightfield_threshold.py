"""Optional threshold-only refinement of unresolved closed-axis rows."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction as F

import numpy as np

import taichi_forge as ti

from .._core.homogeneous import _dot
from .._collision.compound import CLEAR, HIT, UNKNOWN
from .._core.integer import _ints, _units
from .heightfield import Batch, _split, _weights
from .heightfield_screen import _PAD, _corners, _eval, _range
from .heightfield_segment import _nearest, _projection, _scale, _side
from .heightfield_segment_screen import screen
from .._core.host import _budget, _freeze

DECIDED, INELIGIBLE, LIMIT, UNCERTAIN, DEFERRED = range(5)


def _test(points, p, q, r):
    # The projected triangle is within delta of the graph in both directions.
    a, b, c, d = points
    twist = a[2] - b[2] - c[2] + d[2]
    delta = F(abs(twist), 4)
    possible = False
    for tri in ((a, b, c), (d, c, b)):
        d2, t, _, _ = _nearest(p, q, tri)
        if d2 > (r + delta) ** 2:
            continue
        if delta <= r and d2 <= (r - delta) ** 2:
            return HIT
        _, _, lifted = _projection(p, q, tri, t, twist)
        if _dot(lifted, lifted) <= r * r:
            return HIT
        possible = True
    return UNKNOWN if possible else CLEAR


def _review(field, row, margin, limit):
    """Exact side followed by a bounded, threshold-directed dyadic tree."""
    if not limit:
        return UNKNOWN, LIMIT, 0
    unit = max(field.unit, _units(row))
    p, q = _ints(row[:6].reshape(2, 3), unit)
    a, b = [tuple(F(x, unit) for x in v) for v in (p, q)]
    # Reject an ineligible endpoint before constructing the XY partition.
    x, y = field.axes
    for u, v, z in (a, b):
        if not (x[0] <= u <= x[-1] and y[0] <= v <= y[-1]):
            return UNKNOWN, INELIGIBLE, 0
        i = min(len(x) - 2, bisect_right(x, u) - 1)
        j = min(len(y) - 2, bisect_right(y, v) - 1)
        s = (u - x[i]) / (x[i + 1] - x[i])
        t = (v - y[j]) / (y[j + 1] - y[j])
        if z <= sum(h * w for h, w in zip(field.corners(i, j), _weights(s, t, False))):
            return UNKNOWN, INELIGIBLE, 0
    if _side(field, a, b, False)[0] != "above":
        return UNKNOWN, INELIGIBLE, 0
    # Axis knots and search radius stay in world units. Only patch tests use ticks.
    r = F(float(row[6])) + F(margin)

    def reach(axis, k):
        return range(
            max(0, bisect_left(axis, min(a[k], b[k]) - r) - 1),
            min(len(axis) - 1, bisect_right(axis, max(a[k], b[k]) + r)),
        )

    ratio = unit // field.unit
    ticks = r * unit
    used = 0
    uncertain = False
    for j in reach(y, 1):
        for i in reach(x, 0):
            k = j * field.cols + i
            points = tuple(
                _scale(field.nodes[s], ratio)
                for s in (k, k + 1, k + field.cols, k + field.cols + 1)
            )
            stack = [(points, 1)]
            while stack:
                if used >= limit:
                    return UNKNOWN, LIMIT, used
                corners, factor = stack.pop()
                used += 1
                state = _test(
                    corners, _scale(p, factor), _scale(q, factor), ticks * factor
                )
                if state == HIT:
                    return HIT, DECIDED, used
                if state == UNKNOWN:
                    if factor >= 1 << 48:
                        uncertain = True
                    else:
                        stack.extend((child, factor * 4) for child in _split(corners))
    if uncertain:
        return UNKNOWN, UNCERTAIN, used
    return CLEAR, DECIDED, used


@ti.func
def _minimum(x, y, v, vv):
    # (x-tv).(y-tv) = |(x+y)/2-tv|^2 - |(x-y)/2|^2.
    mid = (x + y) * 0.5
    t = ti.f64(0.0)
    if vv > 0:
        t = ti.math.clamp(mid.dot(v) / vv, ti.f64(0.0), ti.f64(1.0))
    return (mid - t * v).norm_sqr() - (x - y).norm_sqr() * 0.25


@ti.func
def _bounds(a, b, c, d, v, vv, x, y, w):
    # Reconstruct from the original relative corners even at the deepest level.
    u, s = x * w, y * w
    g = _eval(a, b, c, d, u, s)
    h = _eval(a, b, c, d, u + w, s)
    i = _eval(a, b, c, d, u, s + w)
    j = _eval(a, b, c, d, u + w, s + w)
    center = _eval(a, b, c, d, u + 0.5 * w, s + 0.5 * w)
    corner = ti.min(
        _minimum(g, g, v, vv),
        _minimum(h, h, v, vv),
        _minimum(i, i, v, vv),
        _minimum(j, j, v, vv),
    )
    low = ti.min(
        corner,
        _minimum(g, h, v, vv),
        _minimum(g, i, v, vv),
        _minimum(g, j, v, vv),
        _minimum(h, i, v, vv),
        _minimum(h, j, v, vv),
        _minimum(i, j, v, vv),
    )
    return low, ti.min(corner, _minimum(center, center, v, vv))


@ti.func
def _walk(a, b, c, d, v, vv, r2, hit_before, depth, limit):
    pad = ti.f64(2.0**-38) * ti.max(a.dot(a), b.dot(b), c.dot(c), d.dot(d), vv, r2)
    x, y, level, work, max_level = 0, 0, 0, 0, 0
    w = ti.f64(1.0)
    state = UNKNOWN
    hit = hit_before
    while work < limit:
        low, high = _bounds(a, b, c, d, v, vv, x, y, w)
        work += 1
        max_level = ti.max(max_level, level)
        if high + pad < r2:
            hit = True
        # Once a feasible point is known only strict positivity remains.
        if low > r2 + pad or (hit and low > pad):
            while (x & 1) != 0 and (y & 1) != 0:
                x, y, level, w = x >> 1, y >> 1, level - 1, w * 2
            if level == 0:
                state = ti.select(hit, HIT, CLEAR)
                break
            if (x & 1) != 0:
                x, y = x - 1, y + 1
            else:
                x += 1
        else:
            if level >= depth:
                break
            x, y, level, w = x * 2, y * 2, level + 1, w * 0.5
    return state, work, max_level


@ti.kernel
def _refine(
    field: ti.template(),
    q: ti.types.ndarray(ti.f32, 2),
    margin: ti.f64,
    depth: ti.i32,
    limit: ti.i32,
    out: ti.types.ndarray(ti.i32, 2),
):
    # Only rows that passed the original endpoint and initial side checks.
    for k in range(q.shape[0]):
        p = ti.Vector([ti.cast(q[k, j], ti.f64) for j in ti.static(range(3))])
        b = ti.Vector([ti.cast(q[k, j + 3], ti.f64) for j in ti.static(range(3))])
        v = b - p
        r = ti.cast(q[k, 6], ti.f64) + margin
        wide = r + ti.f64(_PAD) * r
        x0, _ = _range(field, 0, ti.min(p.x, b.x), wide, field.cols, 1)
        _, x1 = _range(field, 0, ti.max(p.x, b.x), wide, field.cols, 1)
        y0, _ = _range(field, 1, ti.min(p.y, b.y), wide, field.rows, field.cols)
        _, y1 = _range(field, 1, ti.max(p.y, b.y), wide, field.rows, field.cols)
        i, j = x0, y0
        state, work, level = UNKNOWN, 0, 0
        hit = False
        while j < y1 and work < limit:
            a, c, d, e = _corners(field, i, j, p)
            result, steps, reached = _walk(
                a, c, d, e, v, v.dot(v), r * r, hit, depth, limit - work
            )
            work += steps
            level = ti.max(level, reached)
            if result == UNKNOWN:
                break
            if result == HIT:
                hit = True
            i += 1
            if i == x1:
                i = x0
                j += 1
        if j == y1:
            state = ti.select(hit, HIT, CLEAR)
        out[k, 0], out[k, 1], out[k, 2] = state, work, level


@dataclass(frozen=True)
class Threshold:
    initial: np.ndarray
    raw: np.ndarray
    state: np.ndarray
    cells: np.ndarray
    patches: np.ndarray
    depth: np.ndarray
    reviewed_ids: np.ndarray
    host_patches: np.ndarray
    reason: np.ndarray


def threshold(
    field,
    rows,
    margin=0.0,
    *,
    cell_budget=256,
    depth=14,
    patch_budget=2048,
    review_budget=None,
    host_budget=4096,
):
    """Retain the original screen. Refine only unresolved rows in input order."""
    if _budget(depth) > 20 or _budget(patch_budget) >= 2**31:
        raise ValueError("invalid subdivision depth or work limit")
    _budget(host_budget)
    q = np.asarray(rows)
    m = float(margin)
    first = screen(field, q, m, cell_budget=cell_budget, review_budget=0).check()
    n = len(q)
    limit = n if review_budget is None else _budget(review_budget)
    raw = first.raw.copy()
    work = np.zeros(n, "i")
    levels = np.zeros(n, "i")
    pending = np.flatnonzero((raw == UNKNOWN) & (first.cells > 0))
    if len(pending) and patch_budget:
        out = np.empty((len(pending), 3), "i")
        _refine(field, q[pending], m, depth, patch_budget, out)
        raw[pending], work[pending], levels[pending] = out.T
    state = raw.copy()
    ids = np.flatnonzero(raw == UNKNOWN)[:limit]
    costs = np.zeros(n, "i")
    why = np.where(raw == UNKNOWN, DEFERRED, DECIDED).astype("i")
    for k in ids:
        state[k], why[k], costs[k] = _review(field, q[k], m, host_budget)
    return Batch(
        field,
        Threshold(
            first.raw,
            _freeze(raw),
            _freeze(state),
            first.cells,
            _freeze(work),
            _freeze(levels),
            _freeze(ids),
            _freeze(costs),
            _freeze(why),
        ),
    )
