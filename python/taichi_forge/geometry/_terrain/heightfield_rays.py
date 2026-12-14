"""Internal closed rays over a Heightfield. Filter first, review original rows."""

import numpy as np

import taichi_forge as ti

from .heightfield import Batch, _rows
from .._core.host import _budget

# Raw device status. Negative codes must never be interpreted as empty space.
UNCERTAIN, LIMIT, RANGE = -1, -2, -3
MISS, CROSS = 0, 1
_G = 2.0**-42


@ti.func
def _near(a, b):
    return abs(a - b) <= _G * ti.max(abs(a), abs(b))


@ti.func
def _locate(nodes: ti.template(), axis: ti.template(), stride, n, o, d, t):
    p = o + t * d
    lo, hi = 0, n - 1
    while hi - lo > 1:
        k = (lo + hi) // 2
        if ti.cast(nodes[k * stride][axis], ti.f64) <= p:
            lo = k
        else:
            hi = k
    a, b = ti.cast(nodes[lo * stride][axis], ti.f64), ti.cast(
        nodes[hi * stride][axis], ti.f64
    )
    err = _G * ti.max(abs(o), abs(d * t), abs(a), abs(b))
    return lo, (lo > 0 and p - a <= err) or (hi < n - 1 and b - p <= err)


@ti.func
def _cut(nodes: ti.template(), axis: ti.template(), stride, n, i, o, d):
    # Recompute from the knot. Never accumulate a nominal cell spacing.
    t = ti.f64(1e30)
    if (d > 0 and i + 2 < n) or (d < 0 and i > 0):
        t = (
            ti.cast(nodes[(i + ti.cast(d > 0, ti.i32)) * stride][axis], ti.f64) - o
        ) / d
    return t


@ti.func
def _uv(o, d, t, base, size):
    return ti.math.clamp((o.xy + t * d.xy - base) / size, 0.0, 1.0)


@ti.func
def _value(o, d, t, base, size, h):
    u, v = _uv(o, d, t, base, size)
    return (
        o.z
        + t * d.z
        - ((1 - v) * ((1 - u) * h[0] + u * h[1]) + v * ((1 - u) * h[2] + u * h[3]))
    )


@ti.func
def _bernstein(a, b, c, x):
    return (1 - x) * ((1 - x) * a + x * b) + x * ((1 - x) * b + x * c)


@ti.func
def _segment(o, d, left, right, base, size, h):
    # Bernstein coefficients for the residual on the closed chord.
    a = _value(o, d, left, base, size, h)
    c = _value(o, d, right, base, size, h)
    b = 2 * _value(o, d, (left + right) * 0.5, base, size, h) - 0.5 * (a + c)
    scale = ti.max(abs(left), abs(right))
    extent = ti.max(abs(o), abs(d) * scale)
    du = _G * (extent.xy + abs(base) + size) / size
    height = abs(h).max()
    pad = _G * (extent.z + height) + 4 * height * du.sum()
    side = ti.select(a < 0, -1, 1)
    a, b, c = side * a, side * b, side * c
    state, t = UNCERTAIN, left
    if a > pad and abs(c) > pad:
        # Positive endpoints and positive lower envelope everywhere:
        # complete the square in the homogeneous Bernstein variables.
        if c > pad and (b > pad or (a - pad) * (c - pad) > (b - pad) * (b - pad)):
            state = MISS
        else:
            disc = b * b - a * c
            if disc > 0:
                # Proposal only. Opposite reliable signs strictly inside
                # imply a first crossing here, even on a two-root chord.
                s = a / (a - b + ti.sqrt(disc))
                span = right - left
                dt = ti.f64(2.0**-28) / ti.max(1.0, abs(d).max())
                # A short clipped chord can occupy a tiny fraction of a
                # patch. Limit displacement in t, xyz and local uv, not
                # just in the parameter of the clipped chord.
                travel = ti.max(ti.f64(2.0**-12), (span * abs(d.xy) / size).max())
                delta = ti.min(ti.f64(2.0**-26) / travel, dt / span)
                lo, hi = s - delta, s + delta
                if (
                    lo > 0
                    and hi < 1
                    and _G * scale < dt
                    and du.max() < 2.0**-24
                    and _bernstein(a, b, c, lo) > pad
                    and _bernstein(a, b, c, hi) < -pad
                ):
                    t = left + span * s
                    uv = _uv(o, d, t, base, size)
                    margin = du + delta * span * abs(d.xy) / size
                    if (uv > margin).all() and (uv < 1 - margin).all():
                        state = CROSS
    return state, t, side


@ti.kernel
def _trace(
    nodes: ti.template(),
    cols: ti.i32,
    rows: ti.i32,
    q: ti.types.ndarray(ti.f32, 2),
    budget: ti.i32,
    out: ti.types.ndarray(ti.f64, 2),
):
    for k in range(q.shape[0]):
        o = ti.Vector([ti.cast(q[k, m], ti.f64) for m in ti.static(range(3))])
        d = ti.Vector([ti.cast(q[k, m + 3], ti.f64) for m in ti.static(range(3))])
        left, end = ti.cast(q[k, 6], ti.f64), ti.cast(q[k, 7], ti.f64)
        outside = False
        for m in ti.static(range(2)):
            a = ti.cast(nodes[0][m], ti.f64)
            b = ti.cast(nodes[rows * cols - 1][m], ti.f64)
            if d[m] != 0:
                t0, t1 = (a - o[m]) / d[m], (b - o[m]) / d[m]
                left, end = ti.max(left, ti.min(t0, t1)), ti.min(end, ti.max(t0, t1))
            elif o[m] < a or o[m] > b:
                outside = True
        state, visits, side = MISS, 0, 0
        if not outside:
            if _near(left, end):
                state = UNCERTAIN
            elif left < end:
                i, ex = _locate(nodes, 0, 1, cols, o.x, d.x, left)
                j, ey = _locate(nodes, 1, cols, rows, o.y, d.y, left)
                state = ti.select(ex or ey, UNCERTAIN, LIMIT)
                while state == LIMIT and visits < budget:
                    x = _cut(nodes, 0, 1, cols, i, o.x, d.x)
                    y = _cut(nodes, 1, cols, rows, j, o.y, d.y)
                    right = ti.min(end, x, y)
                    if (
                        right <= left
                        or _near(left, right)
                        or (_near(right, x) and _near(right, y))
                        or _near(ti.min(x, y), end)
                    ):
                        state = UNCERTAIN
                        break
                    idx = j * cols + i
                    p = ti.cast(nodes[idx], ti.f64)
                    z = ti.cast(nodes[idx + cols + 1], ti.f64)
                    size = z.xy - p.xy
                    h = ti.Vector(
                        [
                            p.z,
                            ti.cast(nodes[idx + 1].z, ti.f64),
                            ti.cast(nodes[idx + cols].z, ti.f64),
                            z.z,
                        ]
                    )
                    state, t, sgn = _segment(o, d, left, right, p.xy, size, h)
                    if visits == 0:
                        side = sgn
                    visits += 1
                    if state == CROSS:
                        u, v = _uv(o, d, t, p.xy, size)
                        out[k, 3], out[k, 4], out[k, 5], out[k, 6], out[k, 7] = (
                            t,
                            j,
                            i,
                            u,
                            v,
                        )
                    if state != MISS or right == end:
                        break
                    if x < y:
                        i += ti.select(d.x > 0, 1, -1)
                    else:
                        j += ti.select(d.y > 0, 1, -1)
                    left, state = right, LIMIT
        out[k, 0], out[k, 1], out[k, 2] = state, visits, side


def _normals(field, cell, uv):
    j, i = cell.T
    p = field.vertices.reshape(field.rows, field.cols, 3)
    dx = p[j, i + 1, 0].astype(float) - p[j, i, 0]
    dy = p[j + 1, i, 1].astype(float) - p[j, i, 1]
    u, v = uv.T
    a, b, c, d = [
        p[j + y, i + x, 2].astype(float) for y, x in ((0, 0), (0, 1), (1, 0), (1, 1))
    ]
    n = np.column_stack(
        (
            ((a - b) * (1 - v) + (c - d) * v) / dx,
            ((a - c) * (1 - u) + (b - d) * u) / dy,
            np.ones(len(i)),
        )
    )
    return n / np.linalg.norm(n, axis=1)[:, None]


def _geometry(field, cell, w):
    hit = np.flatnonzero(cell[:, 0] >= 0)
    point = np.full((len(w), 3), np.nan)
    normal = np.full_like(point, np.nan)
    j, i = cell[hit].T
    idx = (j * field.cols + i)[:, None] + [0, 1, field.cols, field.cols + 1]
    point[hit] = np.einsum("ij,ijk->ik", w[hit], field.vertices[idx])
    uv = w[hit, 1:3] + w[hit, 3:]
    normal[hit] = _normals(field, cell[hit], uv)
    # Preserve all incident patches at a grid line. Test pairs of zero
    # weights, since adding weights can round an interior coordinate to 1.
    incident = {}
    for k in hit[(w[hit] == 0).sum(axis=1) >= 2]:
        j, i = cell[k]
        a, b, c, d = w[k]
        xs = [(i, b + d)]
        ys = [(j, c + d)]
        if b == d == 0 and i > 0:
            xs.append((i - 1, 1))
        if a == c == 0 and i + 2 < field.cols:
            xs.append((i + 1, 0))
        if c == d == 0 and j > 0:
            ys.append((j - 1, 1))
        if a == b == 0 and j + 2 < field.rows:
            ys.append((j + 1, 0))
        if len(xs) * len(ys) > 1:
            cells, local = zip(*[((y, x), (u, v)) for y, v in ys for x, u in xs])
            incident[k] = dict(
                zip(cells, _normals(field, np.array(cells), np.array(local)))
            )
            normal[k] = np.nan
    return point, normal, incident


def _outside(a):
    # Classify f32 bits before transfer, including subnormals on FTZ devices.
    x = a.view(np.uint32) & 0x7FFFFFFF
    return ((x > ((127 + 12) << 23)) | ((x != 0) & (x < ((127 - 60) << 23)))).any(
        axis=1
    )


def first(field, rows, *, budget=4096, review=None, host_budget=4096, verify_all=False):
    """Closed rays. Only reviewed & resolved rows have the host guarantee.

    review caps the number of host retries in input order. kind 'unknown'
    has no usable hit or side. raw and visits always describe the filter.
    """
    field.check()
    q = _rows(rows, 8)
    if (q[:, 6] > q[:, 7]).any() or not q[:, 3:6].any(axis=1).all():
        raise ValueError("invalid finite rays")
    budget = min(_budget(budget), field.cols + field.rows)
    host_budget = _budget(host_budget)
    cap = len(q) if review is None else _budget(review)
    out = np.zeros((len(q), 8))
    out[:, 0] = RANGE
    # One range check per immutable snapshot, including its stored axes.
    if not hasattr(field, "_ray_filter_range"):
        field._ray_filter_range = not _outside(field.vertices).any()
    if field._ray_filter_range:
        ok = ~_outside(q)
        if ok.all():
            _trace(field.mesh.positions, field.cols, field.rows, q, budget, out)
        elif ok.any():
            part = out[ok]
            _trace(field.mesh.positions, field.cols, field.rows, q[ok], budget, part)
            out[ok] = part
    raw, visits, side = out[:, :3].astype("i").T
    kind = np.full(len(q), "unknown", dtype="U8")
    t = np.full(len(q), np.inf)
    cell = np.full((len(q), 2), -1, "i")
    w = np.full((len(q), 4), np.nan)
    host = np.zeros(len(q), "i")
    if not verify_all:
        kind[raw == MISS] = "miss"
        hit = raw == CROSS
        kind[hit] = "cross"
        t[hit], cell[hit] = out[hit, 3], out[hit, 4:6]
        u, v = out[hit, 6:].T
        w[hit] = np.column_stack(((1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v))
    ids = np.flatnonzero(kind == "unknown")[:cap]
    if len(ids):
        for k, r in zip(ids, field.first(q[ids], budget=host_budget).check()):
            host[k], kind[k], side[k] = r.visited, r.kind, r.start_side
            if r.cell:
                t[k], cell[k], w[k] = r.t, r.cell, r.weights
    side[kind == "unknown"] = 0
    point, normal, incident = _geometry(field, cell, w)
    return Batch(
        field,
        dict(
            kind=kind,
            t=t,
            cell=cell,
            weights=w,
            point=point,
            normal=normal,
            incident=incident,
            start_side=side,
            raw=raw,
            visits=visits,
            reviewed=ids,
            host_visits=host,
        ),
    )
