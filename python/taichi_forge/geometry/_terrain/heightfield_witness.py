"""Additional work on selected, already classified sphere hits. Private API."""

from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction as F
from math import sqrt

import numpy as np

import taichi_forge as ti

from .._collision.compound import HIT
from .._core.integer import _triangle
from .heightfield import Batch, _sphere, _weights
from .heightfield_screen import _PAD, _corners, _eval, _range
from .._core.host import _budget, _freeze

UNTRIED, WORK, COMPETING, PRECISION, REPRESENTATIVE, MULTIPLE, ZERO, CLUSTER, UNIQUE = (
    range(9)
)
# Position (including support), gap width in meters, angle in radians.
STANDARD = (5e-4, 5e-5, np.deg2rad(0.25))
FINE = (5e-5, 5e-6, np.deg2rad(0.025))
_GUARD = 2.0**-39


@ti.func
def _clamp(t):
    return ti.math.clamp(t, ti.f64(0.0), ti.f64(1.0))


@ti.func
def _project(a, b, c, d):
    # Solve successive tangent planes, then compare all four closed edges.
    dx, dy = b.x - a.x, c.y - a.y
    u, v = _clamp(-a.x / dx), _clamp(-a.y / dy)
    twist = a.z - b.z - c.z + d.z
    for _ in range(3):
        sx = (b.z - a.z + twist * v) / dx
        sy = (c.z - a.z + twist * u) / dy
        t = _eval(a, b, c, d, u, v)
        h = (t.z - t.x * sx - t.y * sy) / (1 + sx * sx + sy * sy)
        u, v = _clamp((-a.x - h * sx) / dx), _clamp((-a.y - h * sy) / dy)
    # Polish interior proposals. A singular Hessian is harmless to the verifier.
    for _ in range(4):
        t = _eval(a, b, c, d, u, v)
        zx, zy = b.z - a.z + twist * v, c.z - a.z + twist * u
        gx, gy = t.x * dx + t.z * zx, t.y * dy + t.z * zy
        xx, yy, xy = dx * dx + zx * zx, dy * dy + zy * zy, zx * zy + t.z * twist
        det = xx * yy - xy * xy
        if det > ti.f64(_PAD) * xx * yy:
            u, v = _clamp(u - (yy * gx - xy * gy) / det), _clamp(
                v - (xx * gy - xy * gx) / det
            )
    best = _eval(a, b, c, d, u, v).norm_sqr()
    for k in ti.static(range(4)):
        x = ti.static((0, 0, 1, 0)[k])
        y = ti.static((0, 0, 0, 1)[k])
        start, edge = a, b - a
        if ti.static(k == 1):
            start, edge = a, c - a
        elif ti.static(k == 2):
            start, edge = b, d - b
        elif ti.static(k == 3):
            start, edge = c, d - c
        t = _clamp(-start.dot(edge) / edge.norm_sqr())
        dist = (start + t * edge).norm_sqr()
        if dist < best:
            best = dist
            if ti.static(k == 0 or k == 3):
                u, v = t, ti.cast(y, ti.f64)
            else:
                u, v = ti.cast(x, ti.f64), t
    return u, v


@ti.func
def _loss(g, t):
    return ti.max(g * t, g * (t - 1))


@ti.func
def _bound_cell(a, b, c, d):
    # Only these re-evaluated quantities participate in the certificate.
    u, v = _project(a, b, c, d)
    s = _eval(a, b, c, d, u, v)
    m2 = ti.max(a.dot(a), b.dot(b), c.dot(c), d.dot(d))
    pad = ti.f64(_GUARD) * m2
    box = ti.max(ti.min(a, b, c, d), -ti.max(a, b, c, d), ti.f64(0.0))
    lower = box.dot(box) - pad
    upper = s.dot(s) + pad
    twist = ti.abs(a.z - b.z - c.z + d.z)
    area = (b.x - a.x) * (c.y - a.y)
    stable = 2 * ti.abs(s.z) * twist + pad < area
    convex = (
        ti.max(ti.abs(a.z), ti.abs(b.z), ti.abs(c.z), ti.abs(d.z)) * twist + pad < area
    )
    if stable:
        gu = s.dot((1 - v) * (b - a) + v * (d - c))
        gv = s.dot((1 - u) * (c - a) + u * (d - b))
        # Leave half the squared Euclidean displacement in the lower model.
        lower = s.dot(s) - 2 * (_loss(gu, u) + _loss(gv, v)) - pad
    return lower, upper, stable, convex, u, v, s, m2


@ti.kernel
def _witness(
    field: ti.template(),
    q: ti.types.ndarray(ti.f32, 2),
    margin: ti.f64,
    budget: ti.i32,
    pos_tol: ti.f64,
    gap_tol: ti.f64,
    angle_tol: ti.f64,
    out: ti.types.ndarray(ti.f64, 2),
):
    for k in range(q.shape[0]):
        p = ti.Vector([ti.cast(q[k, j], ti.f64) for j in ti.static(range(3))])
        radius = ti.cast(q[k, 3], ti.f64)
        wide = (radius + margin) * (1 + ti.f64(_PAD))
        x0, x1 = _range(field, 0, p.x, wide, field.cols, 1)
        y0, y1 = _range(field, 1, p.y, wide, field.rows, field.cols)
        i, j = x0, y0
        best, other, lower = ti.f64(ti.math.inf), ti.f64(ti.math.inf), ti.f64(0.0)
        n = 0
        bi, bj = -1, -1
        u, v, m2 = ti.f64(0.0), ti.f64(0.0), ti.f64(0.0)
        offset = ti.Vector.zero(ti.f64, 3)
        stable, convex = False, False
        # Only overlapping intervals need the second pass. Bound every
        # surviving cell relative to one fixed feasible representative.
        retry = False
        spread = ti.f64(0.0)
        while j < y1 and n < budget:
            a, b, c, d = _corners(field, i, j, p)
            lo, hi, strong, unique, s, t, r, scale = _bound_cell(a, b, c, d)
            if retry:
                if lo <= best:
                    if not strong:
                        stable = False
                    lower = ti.min(lower, lo)
                    extra = ti.f64(_GUARD) * (ti.sqrt(scale) + ti.sqrt(m2))
                    spread = ti.max(
                        spread, (offset - r).norm() + ti.sqrt(2 * (best - lo)) + extra
                    )
            elif hi < best:
                if bi >= 0:
                    other = ti.min(other, lower)
                lower, best, stable, convex = lo, hi, strong, unique
                bi, bj, u, v, offset, m2 = i, j, s, t, r, scale
            else:
                other = ti.min(other, lo)
            n += 1
            i += 1
            if i == x1:
                i = x0
                j += 1
                if j == y1 and not retry and stable and other <= best:
                    retry = True
                    convex = False
                    j = y0
        status = WORK
        if j == y1:
            status = COMPETING
            if stable and lower > 0 and (other > best or retry):
                scale = ti.sqrt(m2)
                rounding = ti.f64(_GUARD) * (scale + p.norm() + radius)
                e = ti.max(spread, ti.sqrt(2 * (best - lower))) + rounding
                dist = offset.norm()
                low = ti.sqrt(lower) - radius - rounding
                high = ti.sqrt(best) - radius + rounding
                status = PRECISION
                if dist > 2 * e:
                    theta = 2 * e / dist + ti.f64(_GUARD)
                    arm = radius * theta + rounding
                    if (
                        e <= pos_tol
                        and arm <= pos_tol
                        and theta <= angle_tol
                        and high - low <= gap_tol
                    ):
                        status = ti.select(convex, UNIQUE, CLUSTER)
                        axis = -offset / dist
                        for axis_id in ti.static(range(3)):
                            out[k, 2 + axis_id] = p[axis_id] + offset[axis_id]
                            out[k, 5 + axis_id] = axis[axis_id]
                            out[k, 8 + axis_id] = p[axis_id] - radius * axis[axis_id]
                        out[k, 11], out[k, 12] = low, high
                        out[k, 13], out[k, 14], out[k, 15] = e, theta, arm
                        out[k, 16], out[k, 17] = bj, bi
                        out[k, 18], out[k, 19], out[k, 20], out[k, 21] = (
                            (1 - u) * (1 - v),
                            u * (1 - v),
                            (1 - u) * v,
                            u * v,
                        )
        out[k, 0], out[k, 1] = status, n


def _enclose(cert, target):
    # Nearest points of a subpatch project vertically to one of these
    # closed triangles. Projecting p there gives a ball containing them.
    radius = 0.0
    for (a, b, c, d), factor in cert["regions"]:
        delta = F(abs(a[2] - b[2] - c[2] + d[2]), 4)
        center = tuple(factor * x for x in cert["center"])
        for tri in ((a, b, c), (d, c, b)):
            _, num, den, w, _ = _triangle(center, *tri)
            slack = (cert["upper"] * factor + delta) ** 2 - F(num, den)
            if slack < 0:
                continue
            diff = sum(
                (F(sum(i * j for i, j in zip(w, axis)), den) - x * factor) ** 2
                for x, axis in zip(target, zip(*tri))
            )
            radius = max(
                radius,
                (sqrt(slack) + float(delta) + sqrt(diff)) / (factor * cert["unit"]),
            )
    return radius * (1 + _GUARD)


def _symmetry(field, cert):
    # On a centrosymmetric single patch a minimizer away from the
    # only fixed point has a distinct partner.
    if field.rows != 2 or field.cols != 2:
        return False
    a, b, c, d = field.nodes
    p = cert["center"]
    ratio = cert["unit"] // field.unit
    return (
        a[2] == d[2]
        and b[2] == c[2]
        and all(2 * p[k] == (a[k] + d[k]) * ratio for k in (0, 1))
        and (2 * p[2] - ratio * (a[2] + b[2])) ** 2 > 4 * cert["best"]
    )


def _host(field, row, limits, budget, out):
    cert = {}
    gap = _sphere(field, row, False, 1.0e-12, budget, certificate=cert)
    if gap.state != "bounded" or gap.side not in ("above", "on"):
        out[0] = WORK
        return gap.patches
    site = gap.sites[0]
    j, i = site.cell
    point = np.array(site.point)
    p = row[:3].astype(float)
    r = float(row[3])
    out[0] = REPRESENTATIVE
    out[2:5] = point
    out[11:13] = gap.lower, gap.upper
    out[16:18] = j, i
    out[18:] = site.weights
    if gap.side == "on":
        x, y = field.axes
        # Use the center itself even if the best finite subdivision never landed on it.
        i = bisect_right(x, F(p[0])) - 1
        j = bisect_right(y, F(p[1])) - 1
        i, j = min(i, field.cols - 2), min(j, field.rows - 2)
        out[16:18] = j, i
        out[18:] = _weights(
            (F(p[0]) - x[i]) / (x[i + 1] - x[i]),
            (F(p[1]) - y[j]) / (y[j + 1] - y[j]),
            False,
        )
        out[0], out[2:5], out[13] = ZERO, p, 0.0
        return gap.patches
    flat = all(a[2] - b[2] - c[2] + d[2] == 0 for (a, b, c, d), _ in cert["regions"])
    if (flat and len(cert["tied_points"]) > 1) or _symmetry(field, cert):
        out[0] = MULTIPLE
        return gap.patches
    unique = flat
    if not flat and len(gap.possible_cells) == 1:
        k = j * field.cols + i
        a, b, c, d = [
            field.nodes[t] for t in (k, k + 1, k + field.cols, k + field.cols + 1)
        ]
        z = F(cert["center"][2] * field.unit, cert["unit"])
        unique = abs(a[2] - b[2] - c[2] + d[2]) * max(
            abs(v[2] - z) for v in (a, b, c, d)
        ) < (b[0] - a[0]) * (c[1] - a[1])
    target = next(
        v
        for v in cert["tied_points"]
        if tuple(float(x / cert["unit"]) for x in v) == site.point
    )
    rounding = _GUARD * (np.linalg.norm(point) + np.linalg.norm(p) + r)
    e = (0.0 if flat else _enclose(cert, target)) + rounding
    dist = np.linalg.norm(p - point)
    if dist > 2 * e:
        theta = 2 * e / dist + _GUARD
        arm = r * theta + rounding
        if (
            max(e, arm) <= limits[0]
            and gap.upper - gap.lower <= limits[1]
            and theta <= limits[2]
        ):
            out[0] = UNIQUE if unique else CLUSTER
            out[5:8] = (p - point) / dist
            out[8:11] = p - r * out[5:8]
            out[13:16] = e, theta, arm
    return gap.patches


@dataclass(frozen=True)
class Contacts:
    decisions: object
    ids: np.ndarray
    raw: np.ndarray
    status: np.ndarray
    cells: np.ndarray
    reviewed: np.ndarray
    patches: np.ndarray
    point: np.ndarray
    axis: np.ndarray
    support: np.ndarray
    gap: np.ndarray
    position_error: np.ndarray
    angle_error: np.ndarray
    support_error: np.ndarray
    cell: np.ndarray
    weights: np.ndarray

    @property
    def usable(self):
        return self.status >= CLUSTER


def contacts(
    screen,
    rows,
    margin=0.0,
    *,
    request=True,
    limits=STANDARD,
    cell_budget=256,
    review_budget=None,
    patch_budget=4096,
    host_only=False,
):
    """Compact records for requested HIT rows only. Error angles in radians."""
    q = np.asarray(rows)
    limits = tuple(map(float, limits))
    if len(limits) != 3 or not all(np.isfinite(x) and x > 0 for x in limits):
        raise ValueError("expected positive position, gap width and angle tolerances")
    if _budget(cell_budget) > 2**31 - 1:
        raise ValueError("cell budget out of range")
    _budget(patch_budget)
    mask = np.asarray(request)
    if mask.dtype != np.bool_:
        raise ValueError("expected a boolean request mask")
    decision = screen.classify(q, margin).check()
    ids = np.flatnonzero(
        (decision.state == HIT) & np.broadcast_to(mask, decision.state.shape)
    )
    n = len(ids)
    limit = n if review_budget is None else _budget(review_budget)
    out = np.full((n, 22), np.nan)
    out[:, :2] = 0
    out[:, 16:18] = -1
    selected = q[ids]
    if n and not host_only:
        _witness(screen.field, selected, float(margin), cell_budget, *limits, out)
    raw = out[:, 0].astype("i")
    reviewed = np.zeros(n, bool)
    patches = np.zeros(n, "i")
    for k in np.flatnonzero(raw < CLUSTER)[:limit]:
        reviewed[k] = True
        patches[k] = _host(screen.field, selected[k], limits, patch_budget, out[k])
    return Batch(
        screen.field,
        Contacts(
            decision,
            *map(
                _freeze,
                (
                    ids,
                    raw,
                    out[:, 0].astype("i"),
                    out[:, 1].astype("i"),
                    reviewed,
                    patches,
                    out[:, 2:5],
                    out[:, 5:8],
                    out[:, 8:11],
                    out[:, 11:13],
                    out[:, 13],
                    out[:, 14],
                    out[:, 15],
                    out[:, 16:18].astype("i"),
                    out[:, 18:],
                ),
            ),
        ),
    )
