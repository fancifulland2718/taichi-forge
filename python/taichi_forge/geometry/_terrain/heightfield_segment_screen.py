"""Optional classification for repeated closed-axis batches. No witnesses."""

from dataclasses import dataclass

import numpy as np

import taichi_forge as ti

from .._collision.compound import CLEAR, HIT, UNKNOWN
from .heightfield import Batch, _rows
from .heightfield_screen import _PAD, DECIDED, _corners, _eval, _range, _side, _tiny
from .heightfield_segment import segments
from .heightfield_witness import _clamp, _project
from .._core.host import _budget, _freeze


@dataclass(frozen=True)
class Decisions:
    raw: np.ndarray
    state: np.ndarray
    cells: np.ndarray
    reviewed_ids: np.ndarray


@ti.func
def _proposal(a, b, c, d, v):
    # The optimizer proposes parameters only. Recheck the residuals below.
    best = ti.f64(ti.math.inf)
    residual = ti.Vector.zero(ti.f64, 3)
    for k in range(2):
        x = v * k
        u, w = _project(a - x, b - x, c - x, d - x)
        r = _eval(a, b, c, d, u, w) - x
        if r.dot(r) < best:
            best = r.dot(r)
            residual = r
    vv = v.dot(v)
    if vv > 0:
        for k in ti.static(range(4)):
            p, e = a, b - a
            if ti.static(k == 1):
                p, e = b, d - b
            elif ti.static(k == 2):
                p, e = d, c - d
            elif ti.static(k == 3):
                p, e = c, a - c
            ee, ve = e.dot(e), v.dot(e)
            det = vv * ee - ve * ve
            u = ti.f64(0.0)
            if det > ti.f64(_PAD) * vv * ee:
                u = _clamp((ve * v.dot(p) - vv * e.dot(p)) / det)
            # Include the start corner for parallel overlaps.
            for j in ti.static(range(2)):
                point = p + e * (u * j)
                t = _clamp(v.dot(point) / vv)
                r = point - t * v
                if r.dot(r) < best:
                    best = r.dot(r)
                    residual = r
    return residual


@ti.func
def _bounds(a, b, c, d, v, r):
    n = _proposal(a, b, c, d, v)
    # Every difference S-C lies in the convex hull of eight differences.
    # n is an arbitrary stored direction for the lower test.
    m2 = ti.max(a.dot(a), b.dot(b), c.dot(c), d.dot(d), v.dot(v), r * r)
    pad = ti.f64(2.0**-38) * m2
    h = ti.min(n.dot(a), n.dot(b), n.dot(c), n.dot(d)) - ti.max(ti.f64(0.0), n.dot(v))
    return h > pad, h > r * n.norm() + pad, n.dot(n) + pad < r * r


@ti.kernel
def _screen(
    field: ti.template(),
    q: ti.types.ndarray(ti.f32, 2),
    margin: ti.f64,
    limit: ti.i32,
    out: ti.types.ndarray(ti.i32, 2),
):
    for k in range(q.shape[0]):
        p = ti.Vector([ti.cast(q[k, h], ti.f64) for h in ti.static(range(3))])
        b = ti.Vector([ti.cast(q[k, h + 3], ti.f64) for h in ti.static(range(3))])
        r = ti.cast(q[k, 6], ti.f64) + margin
        i, _, _, ix = field._locate(q[k, 0], 0, field.cols, 1)
        j, _, _, iy = field._locate(q[k, 1], 1, field.rows, field.cols)
        _, _, _, jx = field._locate(q[k, 3], 0, field.cols, 1)
        _, _, _, jy = field._locate(q[k, 4], 1, field.rows, field.cols)
        a0, a1, a2, a3 = _corners(field, i, j, p)
        state, work = UNKNOWN, 0
        if (
            ix
            and iy
            and jx
            and jy
            and _side(a0, a1, a2, a3) == DECIDED
            and ti.max(ti.abs(a0.z), ti.abs(a1.z), ti.abs(a2.z), ti.abs(a3.z)) > 0
        ):
            wide = r + ti.f64(_PAD) * r
            x0, _ = _range(field, 0, ti.min(p.x, b.x), wide, field.cols, 1)
            _, x1 = _range(field, 0, ti.max(p.x, b.x), wide, field.cols, 1)
            y0, _ = _range(field, 1, ti.min(p.y, b.y), wide, field.rows, field.cols)
            _, y1 = _range(field, 1, ti.max(p.y, b.y), wide, field.rows, field.cols)
            i, j = x0, y0
            clear, hit = True, False
            while j < y1 and work < limit:
                a0, a1, a2, a3 = _corners(field, i, j, p)
                safe, far, near = _bounds(a0, a1, a2, a3, b - p, r)
                work += 1
                if not safe:
                    break
                clear = clear and far
                hit = hit or near
                i += 1
                if i == x1:
                    i = x0
                    j += 1
            # Above at A plus strict nonintersection on the entire segment.
            if j == y1:
                if clear:
                    state = CLEAR
                if hit:
                    state = HIT
        out[k, 0], out[k, 1] = state, work


def screen(
    field,
    rows,
    margin=0.0,
    *,
    cell_budget=256,
    review_budget=None,
    patch_budget=4096,
    tolerance=1.0e-10,
):
    field.check()
    q = _rows(rows, 7)
    m = float(margin)
    if (
        np.any(q[:, 6] < 0)
        or not np.isfinite(m)
        or m < 0
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("invalid radius, margin or tolerance")
    if _budget(cell_budget) >= 2**31:
        raise ValueError("expected an i32 cell budget")
    _budget(patch_budget)
    n = len(q)
    limit = n if review_budget is None else _budget(review_budget)
    raw = np.full(n, UNKNOWN, "i")
    cells = np.zeros(n, "i")
    if not _tiny(field.vertices).any() and (m == 0 or 2.0**-126 <= m <= 2.0**127):
        valid = np.flatnonzero(~_tiny(q).any(axis=1))
        if len(valid):
            out = np.empty((len(valid), 2), "i")
            _screen(field, q[valid], m, cell_budget, out)
            raw[valid], cells[valid] = out.T
    state = raw.copy()
    ids = np.flatnonzero(raw == UNKNOWN)[:limit]
    if len(ids):
        answers = segments(
            field, q[ids], budget=patch_budget, tolerance=tolerance
        ).check()
        for i, answer in zip(ids, answers):
            value = answer.active(m)
            if value is not None:
                state[i] = HIT if value else CLEAR
    return Batch(field, Decisions(*map(_freeze, (raw, state, cells, ids))))
