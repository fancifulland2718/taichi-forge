"""Experimental distances between convex sets.

Compound clearance compares A+[0,v] with B, using stored f32 inputs.
Device queries can instead read local points at two explicit transforms.
Neither query computes time of first contact.
"""

from dataclasses import dataclass

import numpy as np

import taichi_forge as ti

from .._core.host import _budget
from .._core.storage import _bounded_f32
from .._queries.triangle import _project64
from .common import _D3, UNKNOWN, _feasible

_I4 = ti.types.vector(4, ti.i32)


@ti.func
def _vertex(x: ti.template(), instance, span, i, local: ti.template()):
    if ti.static(local):
        return ti.cast(x[span[0] + i * span[2]], ti.f64)
    else:
        return x[instance, i]


@ti.func
def _extreme(x: ti.template(), instance, span, d, local: ti.template()):
    # Placed spans use [begin, end), local spans use (begin, count, stride).
    start = span[0]
    if ti.static(local):
        start = 0
    i = start
    value = _vertex(x, instance, span, i, local).dot(d)
    for j in range(start + 1, span[1]):
        candidate = _vertex(x, instance, span, j, local).dot(d)
        if candidate > value:
            i, value = j, candidate
    return i


@ti.func
def _support(x: ti.template(), y: ti.template(), ia, ib, sa, sb, shift, v, d, local: ti.template()):
    if ti.static(local):
        # Here ia and ib are forward linear maps. Only transform the two
        # selected points; scan each local cloud in its own dual direction.
        i = _extreme(x, ia, sa, ia.transpose() @ d, True)
        j = _extreme(y, ib, sb, ib.transpose() @ -d, True)
        a = ia @ _vertex(x, ia, sa, i, True)
        b = ib @ _vertex(y, ib, sb, j, True)
        return a - b + shift, ti.Vector([i, j, 0])
    else:
        i = _extreme(x, ia, sa, d, False)
        j = _extreme(y, ib, sb, -d, False)
        end = ti.cast(v.dot(d) > 0.0, ti.i32)
        return x[ia, i] - y[ib, j] + shift + end * v, ti.Vector([i, j, end])


@ti.func
def _row(z, i):
    return ti.Vector([z[i, k] for k in ti.static(range(3))])


@ti.func
def _simplex(z, n, m):
    # Strictly positive oriented sub-volumes prove enclosure. Near-zero
    # determinants are never an intersection certificate.
    enclosed = 0
    w = ti.Vector.zero(ti.f64, 4)
    if n == 4:
        a, b, c, d = _row(z, 0), _row(z, 1), _row(z, 2), _row(z, 3)
        s = ti.Vector([b.dot(c.cross(d)), -a.dot(c.cross(d)), a.dot(b.cross(d)), -a.dot(b.cross(c))])
        guard = (2.0**-38) * m * m * m
        if s.min() > guard or s.max() < -guard:
            w = s / s.sum()
            enclosed = 1
    if enclosed == 0:
        if n == 1:
            w[0] = 1.0
        elif n == 2:
            a, b = _row(z, 0), _row(z, 1)
            e = b - a
            t = ti.cast(0.0, ti.f64)
            if e.dot(e) > 0.0:
                t = ti.max(0.0, ti.min(1.0, -a.dot(e) / e.dot(e)))
            t = ti.floor(t * 2.0**44) * (2.0**-44)
            w[0], w[1] = 1.0 - t, t
        else:
            # Project onto each boundary triangle, including its closed edges.
            # Snap to feasible dyadic weights before evaluating a proposal.
            best = ti.cast(ti.math.inf, ti.f64)
            for i in range(ti.select(n == 3, 1, 4)):
                j, k = (i + 1) % 4, (i + 2) % 4
                a, b, c = _row(z, i), _row(z, j), _row(z, k)
                weights, gap, dist = _project64(ti.Vector.zero(ti.f64, 3), a, b, c)
                bary = _feasible(weights)
                p = bary[0] * a + bary[1] * b + bary[2] * c
                if p.dot(p) < best:
                    best = p.dot(p)
                    w = ti.Vector.zero(ti.f64, 4)
                    w[i], w[j], w[k] = bary[0], bary[1], bary[2]
    return w, enclosed


@ti.func
def _distance(
    x: ti.template(), y: ti.template(), ia, ib, sa, sb, shift, v, m, lower, margin, tolerance, steps, decision,
    local: ti.template() = False,
):
    pad = (2.0**-40) * m
    z = ti.Matrix.zero(ti.f64, 4, 3)
    keys = ti.Matrix.zero(ti.i32, 4, 3)
    seed = shift + 0.5 * v
    point, key = _support(x, y, ia, ib, sa, sb, shift, v, -seed, local)
    separating_axis = ti.Vector.zero(ti.f64, 3)
    for k in ti.static(range(3)):
        z[0, k], keys[0, k] = point[k], key[k]
    n, calls, reason = 1, 1, 0
    upper = ti.cast(ti.math.inf, ti.f64)
    best_keys = keys
    best_weights = ti.Vector.zero(ti.f64, 4)
    while True:
        weights, enclosed = _simplex(z, n, m)
        if ti.static(local):
            if enclosed:
                # Keep the tetrahedron witness feasible in the same dyadic
                # grid as edges and triangles, even for thin tetrahedra.
                weights = ti.floor(weights * 2.0**44) * (2.0**-44)
                weights[0] = 1.0 - (weights[1] + weights[2] + weights[3])
        u = ti.Vector.zero(ti.f64, 3)
        for i in ti.static(range(4)):
            u += weights[i] * _row(z, i)
        length = ti.sqrt(u.dot(u))
        if length + pad < upper or enclosed:
            upper, best_keys, best_weights = length + pad, keys, weights
        if enclosed:
            if ti.static(local):
                if length > pad:
                    # Determinant signs alone do not guarantee that the
                    # computed barycentrics reconstruct a common point.
                    reason = 7
                    break
            lower, upper = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
            reason = 1
            break
        if length <= pad:
            reason = 2
            break
        if ti.static(local):
            if calls > steps:
                reason = 4
                break
        axis = u / length
        point, key = _support(x, y, ia, ib, sa, sb, shift, v, -axis, local)
        calls += 1
        # Any direction supplies a global lower bound, even if the
        # preceding reduction was ill-conditioned or stopped improving.
        bound = point.dot(axis) - pad
        if ti.static(local):
            if bound > lower:
                separating_axis = -axis
        lower = ti.max(lower, bound)
        if lower > upper:
            lower = ti.cast(0.0, ti.f64)
            reason = 2
            if ti.static(local):
                reason = 7
            break
        if decision and (lower > margin or upper <= margin):
            reason = 3
            break
        if upper - lower <= tolerance:
            break
        if calls - 1 >= steps:
            reason = 4
            break
        active, repeat = 0, 0
        compact = ti.Matrix.zero(ti.f64, 4, 3)
        selected = ti.Matrix.zero(ti.i32, 4, 3)
        for i in ti.static(range(4)):
            if weights[i] > 0.0:
                if (_row(keys, i) == key).all():
                    repeat = 1
                for k in ti.static(range(3)):
                    compact[active, k], selected[active, k] = z[i, k], keys[i, k]
                active += 1
            elif ti.static(local and i > 0):
                # Replacing only the discarded last point by itself would
                # rebuild the same ordered simplex on the next iteration.
                if n == i + 1 and active == i and (_row(keys, i) == key).all():
                    repeat = 1
        if repeat or active >= 4 or active == 0:
            reason = 5
            break
        for k in ti.static(range(3)):
            compact[active, k], selected[active, k] = point[k], key[k]
        z, keys, n = compact, selected, active + 1
    if ti.static(local):
        return lower, upper, best_keys, best_weights, calls, reason, separating_axis
    else:
        return lower, upper, best_keys, best_weights, calls, reason


@ti.kernel
def _batch(
    x: ti.types.ndarray(_D3, 2),
    ra: ti.types.ndarray(_I4, 1),
    ba: ti.types.ndarray(_D3, 2),
    ta: ti.types.ndarray(_D3, 1),
    y: ti.types.ndarray(_D3, 2),
    rb: ti.types.ndarray(_I4, 1),
    bb: ti.types.ndarray(_D3, 2),
    tb: ti.types.ndarray(_D3, 1),
    pairs: ti.types.ndarray(ti.i32, 2),
    motions: ti.types.ndarray(ti.f32, 2),
    out: ti.types.ndarray(ti.f64, 2),
    extent: ti.f64,
    rtol: ti.f64,
    steps: ti.i32,
    decision: ti.i32,
    scan: ti.i32,
):
    for row in range(pairs.shape[0]):
        ia, ib = pairs[row, 0], pairs[row, 1]
        v = ti.Vector([ti.cast(motions[row, k], ti.f64) for k in ti.static(range(3))])
        margin = ti.cast(motions[row, 3], ti.f64)
        shift = ta[ia] - tb[ib]
        m = ti.max(extent, ti.abs(shift).max(), ti.abs(v).max())
        tolerance = rtol * m
        pad = (2.0**-40) * m
        inf = ti.cast(ti.math.inf, ti.f64)
        low, high, runner = inf, inf, inf
        chosen, reason = -1, -1
        total = ra.shape[0] * rb.shape[0]
        visited, calls, peak, unresolved, checked = 0, 0, 0, 0, 0
        pending = inf
        for j in range(total):
            checked += 1
            a, b = j // rb.shape[0], j % rb.shape[0]
            ka, kb = ia * ra.shape[0] + a, ib * rb.shape[0] + b
            lo = ba[ka, 0] + shift + ti.min(0.0, v)
            hi = ba[ka, 1] + shift + ti.max(0.0, v)
            gap = ti.max(0.0, lo - bb[kb, 1], bb[kb, 0] - hi)
            box = ti.max(0.0, ti.sqrt(gap.dot(gap)) - pad)
            cutoff = high
            if decision:
                cutoff = margin
            if not scan and box > cutoff:
                low = ti.min(low, box)
                runner = ti.min(runner, box)
                continue
            visited += 1
            l, h, keys, weights, work, why = _distance(
                x, y, ia, ib, ra[a], rb[b], shift, v, m, box, margin, tolerance, steps, decision
            )
            calls += work
            peak = ti.max(peak, work)
            if (l <= margin and h > margin) or (not decision and h - l > tolerance):
                unresolved += 1
                pending = ti.min(pending, l)
            if h < high:
                runner = low
                high, chosen, reason = h, j, why
                for i in ti.static(range(4)):
                    out[row, 12 + 4 * i] = weights[i]
                    for k in ti.static(range(3)):
                        out[row, 13 + 4 * i + k] = keys[i, k]
            else:
                runner = ti.min(runner, l)
            low = ti.min(low, l)
            if decision and not scan and high <= margin:
                break
        state = -1
        if high <= margin:
            state = 1
        elif low > margin:
            state = 0
        if checked < total:
            low = ti.cast(0.0, ti.f64)
        out[row, 0], out[row, 1], out[row, 2] = state, low, high
        out[row, 3], out[row, 4], out[row, 5] = chosen, runner <= high, reason
        out[row, 6], out[row, 7], out[row, 8] = checked, visited, calls
        out[row, 9], out[row, 10], out[row, 11] = peak, unresolved, pending


@dataclass(frozen=True)
class Clearance:
    """One row per instance pair. The axis points from B towards A.

    intersect is a positive certificate only. Check state for the margin.
    pending is the smallest unresolved lower bound, even when it cannot win.
    work counts checked boxes, visited pairs, support calls, peak calls per
    pair and unresolved pairs on the device pass. Reason codes denote the
    representative's stop (0 width, 1 enclosure, 2 near zero, 3 threshold,
    4 exhausted, 5 stalled, 6 exact retry, -1 no witness).
    The support IDs are local to the returned pieces. The third integer
    in each key selects the displaced endpoint. Point A is at fraction.
    Decision-only queries can omit witnesses for box-only rejections.
    """

    state: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    converged: np.ndarray
    intersect: np.ndarray
    instances: np.ndarray
    blocks: np.ndarray
    ambiguous: np.ndarray
    pending: np.ndarray
    keys: np.ndarray
    weights: np.ndarray
    fraction: np.ndarray
    point_a: np.ndarray
    point_b: np.ndarray
    axis: np.ndarray
    reason: np.ndarray
    work: np.ndarray
    refined: np.ndarray


def _buffers(c):
    return c._vertices, c._ranges, c._boxes, c._offsets


def _witness(c, rows, ids, weights):
    idx = ids
    points = np.einsum("ij,ijk->ik", weights, c._x[idx].astype(float))
    return np.einsum("ijk,ik->ij", c._poses[rows, :, :3].astype(float), points)


def clearance(a, b, instances, motions, *, decision=False, scan=False, steps=32, rtol=2.0**-32, exact_budget=0):
    """Compare selected pairs of Compound poses over a fixed-orientation stroke.

    instances contains (A row, B row), motions holds f32 (dx,dy,dz,closed margin).
    Use zero displacement for static distance. decision permits early success
    and rejection. A row budget enables integer support-plane rechecks on CPU.
    """
    pairs = np.asarray(instances)
    q = np.ascontiguousarray(_bounded_f32(motions))
    n = len(q) if q.ndim else 0
    if (
        not 0 < n < 2**25
        or q.shape != (n, 4)
        or (q[:, 3] < 0).any()
        or pairs.shape != (n, 2)
        or pairs.dtype.kind not in "iu"
        or pairs.min() < 0
        or (pairs[:, 0] >= a._count).any()
        or (pairs[:, 1] >= b._count).any()
    ):
        raise ValueError("expected valid (n,2) instance rows and (n,4) sweeps with nonnegative margin")
    steps, budget = _budget(steps), _budget(exact_budget)
    total = len(a._spans) * len(b._spans)
    if not 1 <= steps <= 128 or total * (steps + 1) >= 2**31 or not 0 <= rtol < 1:
        raise ValueError("invalid tolerance, iteration budget or pair count")
    pairs = pairs.astype(np.int32, order="C")
    ia, ib = pairs.T
    out = np.zeros((n, 28))
    extent = max(a._extent, b._extent)
    _batch(*_buffers(a), *_buffers(b), pairs, q, out, extent, rtol, steps, int(decision), int(scan))
    shift = a._poses[ia, :, 3].astype(float) - b._poses[ib, :, 3].astype(float)
    motion = q[:, :3].astype(float)
    scale = np.maximum(extent, np.maximum(abs(shift), abs(motion)).max(1))
    need = out[:, 0] == UNKNOWN
    if not decision:
        need |= (out[:, 2] - out[:, 1] > rtol * scale) | (out[:, 11] <= out[:, 2])
    refined = np.zeros(n, bool)
    if budget:
        from .convex_pairs_exact import retry

        for i in np.flatnonzero(need)[:budget]:
            refined[i] = retry(a, b, pairs[i], q[i], out[i])

    state = out[:, 0].astype("i")
    valid = out[:, 3] >= 0
    j = np.maximum(0, out[:, 3].astype("i"))
    blocks = np.column_stack(divmod(j, len(b._spans)))
    support = out[:, 12:].reshape(n, 4, 4)
    w, keys = support[:, :, 0], support[:, :, 1:].astype("i")
    time = np.einsum("ij,ij->i", w, keys[:, :, 2])
    av = _witness(a, ia, keys[:, :, 0], w) + motion * time[:, None]
    bv = _witness(b, ib, keys[:, :, 1], w)
    delta = av - bv + shift
    pa, pb = av + a._poses[ia, :, 3], bv + b._poses[ib, :, 3]
    for k, c in enumerate((a, b)):
        keys[:, :, k] -= c._spans[blocks[:, k], 0, None]
    keys[w == 0] = -1
    blocks[~valid] = -1
    pa[~valid], pb[~valid] = np.nan, np.nan
    lower, upper = out[:, 1], out[:, 2]
    converged = (upper - lower <= rtol * scale) | refined
    axis = np.zeros_like(delta)
    length = np.linalg.norm(delta, axis=1)
    have = valid & (lower > 0.0) & converged & (length > 0.0)
    axis[have] = delta[have] / length[have, None]
    return Clearance(
        state,
        lower,
        upper,
        converged,
        upper == 0.0,
        pairs,
        blocks,
        valid & ((out[:, 4] != 0) | (out[:, 6] < total)),
        out[:, 11],
        keys,
        w,
        time,
        pa,
        pb,
        axis,
        out[:, 5].astype("i"),
        out[:, 6:11].astype("i"),
        refined,
    )
