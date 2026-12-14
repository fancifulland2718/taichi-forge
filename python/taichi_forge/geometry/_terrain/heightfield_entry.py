"""Opt-in finite height graph entry with a bounded device prefix test."""

from dataclasses import dataclass
from fractions import Fraction as F

import numpy as np

import taichi_forge as ti

from .heightfield import Batch, _rows
from .heightfield_screen import DECIDED, _corners, _eval, _range, _side, _tiny
from .heightfield_sweep import Point, Sweep, _one
from .._queries.triangle import _double_rays
from .._core.host import _budget, _freeze
from .._collision.sweep import CLEAR, CONTACT, INITIAL, UNKNOWN


@ti.func
def _support(x, y, v, vv, stop):
    # Tangent to the convex quadratic at ANY clamped proposal is a
    # lower bound. A poor division can only make this test weaker.
    t = ti.f64(0.0)
    if vv > 0:
        t = ti.math.clamp((x + y).dot(v) * 0.5 / vv, ti.f64(0.0), stop)
    a, b = x - t * v, y - t * v
    slope = -(a + b).dot(v)
    return a.dot(b) + ti.min(-t * slope, (stop - t) * slope)


@ti.func
def _lower(a, b, c, d, v, vv, stop):
    return ti.min(
        _support(a, a, v, vv, stop),
        _support(b, b, v, vv, stop),
        _support(c, c, v, vv, stop),
        _support(d, d, v, vv, stop),
        _support(a, b, v, vv, stop),
        _support(a, c, v, vv, stop),
        _support(a, d, v, vv, stop),
        _support(b, c, v, vv, stop),
        _support(b, d, v, vv, stop),
        _support(c, d, v, vv, stop),
    )


@ti.func
def _proposal(x, v, vv, r2, pad):
    # Only the final distance at the chosen time can establish a hit.
    t = ti.f64(0.0)
    if vv > 0 and x.dot(x) >= r2 - pad:
        s = x.dot(v) / vv
        delta = r2 - 4 * pad - (x - s * v).norm_sqr()
        t = ti.math.clamp(
            s - ti.sqrt(ti.max(delta, ti.f64(0.0)) / vv), ti.f64(0.0), ti.f64(1.0)
        )
    if (x - t * v).norm_sqr() >= r2 - pad:
        t = ti.f64(2.0)
    return t


@ti.func
def _prefix(best, eps):
    return ti.select(best > 1, ti.f64(1.0), ti.max(best * 0.5, best - eps))


@ti.func
def _cell(a, b, c, d, v, vv, r2, best, eps, check, depth, limit):
    # With contraction allowed but fast math disabled, bound absolute
    # error against the original relative scale, even after cancellation.
    # See benchmarks/geometry_heightfield_entry.md for the error budget.
    pad = ti.f64(2.0**-38) * ti.max(a.dot(a), b.dot(b), c.dot(c), d.dot(d), vv, r2)
    x, y, level, work, peak = 0, 0, 0, 0, 0
    w = ti.f64(1.0)
    u0, v0 = ti.f64(0.0), ti.f64(0.0)
    done = False
    pending = False
    while work < limit:
        work += 1
        peak = ti.max(peak, level)
        u = ti.select(v.x < 0, 1 - (x + 1) * w, x * w)
        s = ti.select(v.y < 0, 1 - (y + 1) * w, y * w)
        g = _eval(a, b, c, d, u, s)
        h = _eval(a, b, c, d, u + w, s)
        i = _eval(a, b, c, d, u, s + w)
        j = _eval(a, b, c, d, u + w, s + w)
        if check == 0:
            center = _eval(a, b, c, d, u + 0.5 * w, s + 0.5 * w)
            t = _proposal(center, v, vv, r2, pad)
            if t < best:
                best, u0, v0 = t, u + 0.5 * w, s + 0.5 * w
            # Include perimeter minima. Centers alone approach a boundary
            # only linearly in patch width.
            for du, dv in ti.static(((0, 0), (1, 0), (0, 1), (1, 1))):
                t = _proposal(_eval(a, b, c, d, u + du * w, s + dv * w), v, vv, r2, pad)
                if t < best:
                    best, u0, v0 = t, u + du * w, s + dv * w
            if best == 0:
                done = True
                break
        # Every discarded patch is strictly separated through this
        # prefix. Its end can only move earlier as feasible times improve.
        separated = _lower(g, h, i, j, v, vv, _prefix(best, eps)) > r2 + pad
        if not separated and level >= depth:
            pending = True
        if separated or level >= depth:
            while (x & 1) != 0 and (y & 1) != 0:
                x, y, level, w = x >> 1, y >> 1, level - 1, w * 2
            if level == 0:
                done = True
                break
            if (x & 1) != 0:
                x, y = x - 1, y + 1
            else:
                x += 1
        else:
            x, y, level, w = x * 2, y * 2, level + 1, w * 0.5
    return done, pending, best, u0, v0, work, peak


@ti.kernel
def _batch(
    field: ti.template(),
    q: ti.types.ndarray(ti.f32, 2),
    m: ti.f64,
    depth: ti.i32,
    limit: ti.i32,
    check: ti.i32,
    out: ti.types.ndarray(ti.f64, 2),
):
    for k in range(q.shape[0]):
        a = ti.Vector([ti.cast(q[k, h], ti.f64) for h in ti.static(range(3))])
        b = ti.Vector([ti.cast(q[k, h + 3], ti.f64) for h in ti.static(range(3))])
        v = b - a
        r = ti.cast(q[k, 6], ti.f64) + m
        wide = r * (1 + ti.f64(2.0**-40))
        eps = ti.f64(2.5e-7) / ti.max(
            ti.f64(1.0), ti.abs(v.x) + ti.abs(v.y) + ti.abs(v.z)
        )
        x0, _ = _range(field, 0, ti.min(a.x, b.x), wide, field.cols, 1)
        _, x1 = _range(field, 0, ti.max(a.x, b.x), wide, field.cols, 1)
        y0, _ = _range(field, 1, ti.min(a.y, b.y), wide, field.rows, field.cols)
        _, y1 = _range(field, 1, ti.max(a.y, b.y), wide, field.rows, field.cols)
        i, _ = _range(field, 0, a.x, ti.f64(0.0), field.cols, 1)
        j, _ = _range(field, 1, a.y, ti.f64(0.0), field.rows, field.cols)
        g, h, z, n = _corners(field, i, j, a)
        ok = _side(g, h, z, n) == DECIDED
        best, work, peak = ti.f64(2.0), 0, 0
        ci, cj, u, s = 0, 0, ti.f64(0.0), ti.f64(0.0)
        if ok:
            # Revisit at greater depth only if the previous pass left
            # competitors. Keep the best feasible time across passes.
            cut = ti.select(check == 1, depth, ti.min(2, depth))
            while True:
                pending = False
                for cell in range((x1 - x0) * (y1 - y0)):
                    if work >= limit:
                        ok = False
                        break
                    x, y = cell % (x1 - x0), cell // (x1 - x0)
                    i = ti.select(v.x < 0, x1 - 1 - x, x0 + x)
                    j = ti.select(v.y < 0, y1 - 1 - y, y0 + y)
                    g, h, z, n = _corners(field, i, j, a)
                    done, uncertain, t, tu, ts, count, level = _cell(
                        g,
                        h,
                        z,
                        n,
                        v,
                        v.dot(v),
                        r * r,
                        best,
                        eps,
                        check,
                        cut,
                        limit - work,
                    )
                    pending = pending or uncertain
                    work += count
                    peak = ti.max(peak, level)
                    if t < best:
                        best, ci, cj, u, s = t, i, j, tu, ts
                    if not done:
                        ok = False
                        break
                    if best == 0:
                        break
                if not ok or not pending or best == 0:
                    break
                if cut >= depth:
                    ok = False
                    break
                cut = ti.min(cut + 2, depth)
        out[k, 0], out[k, 1] = _prefix(best, eps), best
        out[k, 2], out[k, 3], out[k, 4], out[k, 5] = ci, cj, u, s
        out[k, 6], out[k, 7], out[k, 8] = work, peak, ti.cast(ok, ti.i32)


@dataclass(frozen=True)
class Results:
    hits: tuple
    reviewed_ids: np.ndarray
    depth: np.ndarray
    bytes_used: int
    work: np.ndarray


def _unsupported(values):
    mag = np.abs(values)
    small = _tiny(values) if isinstance(values, np.ndarray) else 0 < mag < 2.0**-126
    return small | (mag > 2.0**50)


def entries(
    field,
    rows,
    offset=0.0,
    *,
    depth=18,
    patch_budget=4096,
    review_budget=None,
    host_budget=4096,
):
    """First sphere entry, bilinear only, normalized time and L1 tolerances 1e-6.

    Device budgets apply per row per pass (one search, up to two checks).
    At most review_budget rows in input order use the host limit, which
    includes stored-position validation.
    Only positive safe32 permits advancing to position32. As in sweep(),
    an upper witness need not be a first feature. Check the batch after
    replacing the terrain. bytes_used counts packed row and result traffic.
    """
    field.check()
    q = _rows(rows, 7)
    n = len(q)
    m = float(offset)
    if not np.isfinite(m) or (q[:, 6] < 0).any() or (q[:, 6].astype(float) < -m).any():
        raise ValueError("invalid radius or offset")
    if _budget(depth) > 20 or _budget(patch_budget) >= 2**31 or n >= 2**31:
        raise ValueError("invalid device limits")
    reviews = n if review_budget is None else _budget(review_budget)
    limit = _budget(host_budget)
    zero = np.float32(0)
    flat = bool(np.all(field.heights == field.heights.flat[0]))
    xy = field.vertices[[0, -1], :2]

    def inside(a):
        return ((a >= xy[0]) & (a <= xy[1])).all(axis=1)

    eligible = inside(q[:, :2]) & inside(q[:, 3:5])
    hits = [None] * n
    work = np.zeros((n, 2), "int64")
    levels = np.zeros(n, "i")
    traffic = 0

    def dispatch(ids, pack, check):
        nonlocal traffic
        raw = np.empty((len(ids), 9), "d")
        _batch(field, pack, m, depth, patch_budget, check, raw)
        traffic += pack.nbytes + raw.nbytes
        work[ids, check] += raw[:, 6].astype("i")
        levels[ids] = np.maximum(levels[ids], raw[:, 7].astype("i"))
        return raw

    usable = (
        patch_budget
        and _double_rays()
        and not ti.cfg.fast_math
        and field.rows * field.cols < 2**31
        and not _unsupported(m)
        and not _unsupported(field.vertices).any()
    )
    ids = np.flatnonzero(eligible & ~_unsupported(q).any(axis=1)) if usable else []
    if len(ids):
        raw = dispatch(ids, q[ids], 0)
        ok = raw[:, 8] == 1
        for k in np.flatnonzero(ok & (raw[:, 1] > 1)):
            i = ids[k]
            hits[i] = Sweep(
                CLEAR,
                1.0,
                1.0,
                None,
                (),
                np.float32(1),
                tuple(q[i, 3:6]),
                int(work[i, 0]),
                0,
            )

        def event(k, t, end):
            i = ids[k]
            lo, hi, x, y, u, v = raw[k, :6]
            proof = Point((int(x), int(y)), (u, v), hi)
            normal = (0.0, 0.0, 1.0) if flat and q[i, 2] > field.heights.flat[0] else ()
            hits[i] = Sweep(
                INITIAL if hi == 0 else CONTACT,
                lo,
                hi,
                proof,
                normal,
                t,
                tuple(end),
                *map(int, work[i]),
            )

        for k in np.flatnonzero(ok & (raw[:, 1] == 0)):
            event(k, zero, q[ids[k], :3])
        sel = np.flatnonzero(ok & (raw[:, 1] > 0) & (raw[:, 1] <= 1))
        if len(sel):
            # Do not reuse the original chord certificate after rounding.
            pack = q[ids[sel]]
            start = pack[:, :3].astype(float)
            delta = pack[:, 3:6] - start
            left = raw[sel, 0]
            # Allow one f32 rounding error in travel before testing the
            # stored chord. This estimate never certifies separation.
            retreat = (
                2.0**-24
                * np.linalg.norm(start + left[:, None] * delta, axis=1)
                / np.linalg.norm(delta, axis=1)
            )
            pending = np.arange(len(sel))
            for factor in (1, 4):
                if not len(pending):
                    break
                times = np.nextafter((left - factor * retreat).astype("f"), zero)
                end = pack[:, 3:6]
                end[:] = start + times[:, None] * delta
                valid = (
                    (times > 0)
                    & (times < left)
                    & inside(end[:, :2])
                    & ~_unsupported(end).any(axis=1)
                    & (end != start).any(axis=1)
                )
                chosen = pending[valid[pending]]
                if not len(chosen):
                    break
                checks = dispatch(ids[sel[chosen]], pack[chosen], 1)
                for j in chosen[checks[:, 8] == 1]:
                    event(sel[j], times[j], end[j])
                pending = chosen[checks[:, 8] == 0]
    reviewed = []
    for i, h in enumerate(hits):
        if h is not None:
            continue
        if eligible[i] and len(reviewed) < reviews:
            reviewed.append(i)
            hits[i] = _one(
                field, q[i], F(m), False, F(1e-6), F(1e-6), limit, flat, edges=True
            )
        else:
            reason = "deferred" if eligible[i] else "outside"
            hits[i] = Sweep(
                UNKNOWN, 0.0, np.inf, None, (), zero, tuple(q[i, :3]), 0, 0, reason
            )
    return Batch(
        field,
        Results(
            tuple(hits),
            _freeze(np.asarray(reviewed, "i")),
            _freeze(levels),
            traffic,
            _freeze(work),
        ),
    )
