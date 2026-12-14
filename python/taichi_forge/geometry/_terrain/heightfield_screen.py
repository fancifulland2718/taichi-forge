"""Private, one-sided threshold decisions on a finite bilinear height graph."""

from dataclasses import dataclass
from operator import index

import numpy as np

import taichi_forge as ti

from .._collision.compound import CLEAR, HIT, UNKNOWN
from .heightfield import Batch
from .._core.host import _budget, _freeze

DECIDED, OUTSIDE, BELOW, SIDE, DEPTH, WORK, INPUT, RANGE = range(8)
SKIPPED, RESOLVED, STRADDLE, EXHAUSTED, INELIGIBLE = range(5)
_PAD = 2.0**-40


@dataclass(frozen=True)
class Decisions:
    raw: np.ndarray
    reason: np.ndarray
    cells: np.ndarray
    patches: np.ndarray
    reviewed_ids: np.ndarray
    review: np.ndarray
    state: np.ndarray


@ti.func
def _range(field: ti.template(), axis: ti.template(), p, r, n, stride):
    # First and last knots in the closed slab, including their incident cells.
    lo, hi = 0, n - 1
    while hi - lo > 1:
        k = (lo + hi) // 2
        if p - ti.cast(field.mesh.positions[k * stride][axis], ti.f64) > r:
            lo = k
        else:
            hi = k
    first = lo
    lo, hi = 0, n - 1
    while hi - lo > 1:
        k = (lo + hi) // 2
        if ti.cast(field.mesh.positions[k * stride][axis], ti.f64) - p > r:
            hi = k
        else:
            lo = k
    return first, hi


@ti.func
def _corners(field: ti.template(), i, j, p):
    k = j * field.cols + i
    return (
        ti.cast(field.mesh.positions[k], ti.f64) - p,
        ti.cast(field.mesh.positions[k + 1], ti.f64) - p,
        ti.cast(field.mesh.positions[k + field.cols], ti.f64) - p,
        ti.cast(field.mesh.positions[k + field.cols + 1], ti.f64) - p,
    )


@ti.func
def _side(a, b, c, d):
    # Signed graph height relative to p, multiplied by positive cell area.
    z = a.z * d.x * d.y - b.z * a.x * d.y - c.z * d.x * a.y + d.z * a.x * a.y
    scale = ti.max(ti.abs(a.z), ti.abs(b.z), ti.abs(c.z), ti.abs(d.z))
    pad = ti.f64(_PAD) * scale * ti.max(-a.x, d.x) * ti.max(-a.y, d.y)
    why = SIDE
    if z > pad:
        why = BELOW
    if z < -pad or scale == 0:
        why = DECIDED
    return why


@ti.func
def _eval(a, b, c, d, u, v):
    return (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v


@ti.func
def _patch(a, b, c, d, r2, pad, x, y, width):
    # Dyadic points are reconstructed from the original cell, never recursively rounded.
    u, v = x * width, y * width
    s = _eval(a, b, c, d, u, v)
    t = _eval(a, b, c, d, u + width, v)
    w = _eval(a, b, c, d, u, v + width)
    z = _eval(a, b, c, d, u + width, v + width)
    best = ti.min(s.dot(s), t.dot(t), w.dot(w), z.dot(z))
    # ||sum wi vi||^2 is a convex combination of all sixteen dot products.
    lower = ti.min(best, s.dot(t), s.dot(w), s.dot(z), t.dot(w), t.dot(z), w.dot(z))
    result = UNKNOWN
    if lower - r2 > pad:
        result = CLEAR
    if best - r2 < -pad:
        result = HIT
    return result


@ti.func
def _cell(a, b, c, d, r2, limit, depth):
    pad = ti.f64(_PAD) * ti.max(a.dot(a), b.dot(b), c.dot(c), d.dot(d), r2)
    x, y, level, used = 0, 0, 0, 0
    width = ti.f64(1.0)
    reason = DECIDED
    hit = False
    # Stackless Morton DFS. Stop an unresolved cell early, but a later cell may hit.
    while True:
        if used >= limit:
            reason = WORK
            break
        state = _patch(a, b, c, d, r2, pad, x, y, width)
        used += 1
        if state == HIT:
            hit = True
            break
        if state == UNKNOWN:
            if level >= depth:
                reason = DEPTH
                break
            x, y, level, width = x * 2, y * 2, level + 1, width * 0.5
        else:
            while (x & 1) != 0 and (y & 1) != 0:
                x, y, level, width = x >> 1, y >> 1, level - 1, width * 2
            if level == 0:
                break
            if (x & 1) != 0:
                x, y = x - 1, y + 1
            else:
                x += 1
    return hit, reason, used


@ti.kernel
def _screen(
    field: ti.template(),
    q: ti.types.ndarray(ti.f32, 2),
    budgets: ti.types.ndarray(ti.i32, 1),
    margin: ti.f64,
    depth: ti.i32,
    out: ti.types.ndarray(ti.i32, 2),
):
    for k in range(q.shape[0]):
        state, reason, cells, used = UNKNOWN, OUTSIDE, 0, 0
        limit = budgets[k]
        if limit < 0:
            reason = -limit
        else:
            p = ti.Vector([ti.cast(q[k, j], ti.f64) for j in ti.static(range(3))])
            r = ti.cast(q[k, 3], ti.f64) + margin
            i, _, _, inside_x = field._locate(q[k, 0], 0, field.cols, 1)
            j, _, _, inside_y = field._locate(q[k, 1], 1, field.rows, field.cols)
            if inside_x and inside_y:
                a, b, c, d = _corners(field, i, j, p)
                reason = _side(a, b, c, d)
                if reason == DECIDED:
                    wide = r + ti.f64(_PAD) * r
                    x0, x1 = _range(field, 0, p.x, wide, field.cols, 1)
                    y0, y1 = _range(field, 1, p.y, wide, field.rows, field.cols)
                    ix, iy = x0, y0
                    while iy < y1:
                        if used >= limit:
                            reason = WORK
                            break
                        a, b, c, d = _corners(field, ix, iy, p)
                        hit, why, count = _cell(a, b, c, d, r * r, limit - used, depth)
                        cells += 1
                        used += count
                        if hit:
                            state, reason = HIT, DECIDED
                            break
                        if why != DECIDED:
                            reason = why
                        ix += 1
                        if ix == x1:
                            ix = x0
                            iy += 1
                    if state != HIT and reason == DECIDED:
                        state = CLEAR
        out[k, 0], out[k, 1], out[k, 2], out[k, 3] = state, reason, cells, used


def _tiny(a):
    bits = a.view(np.uint32) & 0x7FFFFFFF
    return (bits > 0) & (bits < 0x800000)


class Screen:
    """One immutable terrain. Per-row work limits count all tested subpatches."""

    def __init__(self, field):
        field.check()
        self.field = field
        self._supported = not _tiny(field.vertices).any()

    def _prepare(self, rows, margin, budget, depth):
        self.field.check()
        q = np.asarray(rows)
        if (
            q.dtype != np.float32
            or q.ndim != 2
            or q.shape[1] != 4
            or not 0 < len(q) < 2**31
        ):
            raise ValueError("expected nonempty f32 sphere rows")
        q = np.ascontiguousarray(q)
        margin = float(margin)
        if not np.isfinite(margin) or margin < 0 or not 0 <= index(depth) <= 20:
            raise ValueError("invalid margin or depth")
        limits = np.broadcast_to(np.asarray(budget), (len(q),))
        if (
            limits.dtype.kind not in "iu"
            or np.any(limits < 0)
            or np.any(limits > 2147483647)
        ):
            raise ValueError("expected nonnegative i32 work budgets")
        limits = limits.astype(np.int32)
        if not self._supported or (margin and not 2.0**-126 <= margin <= 2.0**127):
            limits.fill(-RANGE)
        limits[_tiny(q).any(axis=1)] = -RANGE
        limits[(q[:, 3] < 0) | ~np.isfinite(q).all(axis=1)] = -INPUT
        return q, limits, margin

    def classify(
        self,
        rows,
        margin=0.0,
        *,
        budget=512,
        depth=15,
        review_budget=None,
        reference_budget=4096,
        tolerance=1e-9,
    ):
        q, limits, margin = self._prepare(rows, margin, budget, depth)
        n = len(q)
        limit = n if review_budget is None else _budget(review_budget)
        _budget(reference_budget)
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("invalid tolerance")
        out = np.empty((n, 4), np.int32)
        _screen(self.field, q, limits, margin, depth, out)
        return self._finish(q, margin, out, limit, reference_budget, tolerance)

    def _finish(self, q, margin, out, limit, reference_budget, tolerance):
        n = len(q)
        raw, reason, cells, patches = out.T
        # Same stable compact/review/scatter convention as _solid_screen.
        final = raw.copy()
        review = np.full(n, SKIPPED, np.int32)
        pending = (
            (raw == UNKNOWN)
            & (reason != OUTSIDE)
            & (reason != BELOW)
            & (reason != INPUT)
            & (reason != RANGE)
        )
        review[(raw == UNKNOWN) & ~pending] = INELIGIBLE
        ids = np.flatnonzero(pending)[:limit]
        if len(ids):
            gaps = self.field.gaps(
                q[ids], tolerance=tolerance, budget=reference_budget
            ).check()
            for k, gap in zip(ids, gaps):
                decision = gap.active(margin)
                if decision is not None:
                    final[k] = HIT if decision else CLEAR
                    review[k] = RESOLVED
                elif gap.side not in ("above", "on"):
                    review[k] = INELIGIBLE
                else:
                    review[k] = STRADDLE if gap.state == "bounded" else EXHAUSTED
        return Batch(
            self.field,
            Decisions(*map(_freeze, (raw, reason, cells, patches, ids, review, final))),
        )
