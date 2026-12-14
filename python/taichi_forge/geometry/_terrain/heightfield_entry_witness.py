"""Optional host enclosure of all first sites of a bilinear sphere entry."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from fractions import Fraction as F
from math import hypot, isqrt, lcm

import numpy as np

from .._core.homogeneous import _dot
from .._core.integer import _ints, _sub, _units
from .heightfield import Batch, _rows, _split, _weights
from .heightfield_entry import entries
from .heightfield_segment import _scale
from .heightfield_witness import STANDARD
from .._core.host import _budget
from .._collision.sweep import CONTACT
from .._collision.sweep_exact import _features


@dataclass(frozen=True)
class Witness:
    row: int
    status: str
    visits: int
    cell: tuple = ()
    weights: tuple = ()
    point: tuple = ()
    axis: tuple = ()
    support: tuple = ()
    position_error: float = np.inf
    angle_error: float = np.inf
    support_error: float = np.inf
    gap: tuple = ()
    normal_speed: tuple = ()
    motion: str = "unknown"


@dataclass(frozen=True)
class Contacts:
    decisions: object
    witnesses: tuple


def _up(x):
    y = float(x)
    return np.nextafter(y, np.inf) if y < x else y


def _root(x):
    # Directed absolute enclosure in a dyadic grid. Used only on nonnegative values.
    k = 1 << 160
    n = isqrt((x.numerator * k * k) // x.denominator)
    return F(n + (n * n * x.denominator < x.numerator * k * k), k)


def _norm(a):
    return _root(_dot(a, a))


def _at(a, v, t):
    return tuple(x + t * y for x, y in zip(a, v))


def _twist(c):
    return c[0][2] - c[1][2] - c[2][2] + c[3][2]


def _guess(points, scale):
    # Closed edge projections plus a local Newton proposal. No optimality
    # assumptions are made about this floating point minimization.
    a, b, c, d = points
    x, y, z = a
    w, h = b[0] - x, c[1] - y
    e, f, g = b[2] - z, c[2] - z, _twist(points)
    x, y, z, w, h, e, f, g = (i / scale for i in (x, y, z, w, h, e, f, g))

    def clamp(t):
        return max(0.0, min(1.0, t))

    def dist(pair):
        u, v = pair
        return (
            (x + w * u) ** 2 + (y + h * v) ** 2 + (z + e * u + f * v + g * u * v) ** 2
        )

    trials = []
    for t in (0.0, 1.0):
        s = e + g * t
        trials.append((clamp(-(w * x + s * (z + f * t)) / (w * w + s * s)), t))
        s = f + g * t
        trials.append((t, clamp(-(h * y + s * (z + e * t)) / (h * h + s * s))))
    u, v = clamp(-x / w), clamp(-y / h)
    for _ in range(7):
        r = z + e * u + f * v + g * u * v
        sx, sy = e + g * v, f + g * u
        gu, gv = (x + w * u) * w + sx * r, (y + h * v) * h + sy * r
        xx, yy, xy = w * w + sx * sx, h * h + sy * sy, sx * sy + g * r
        det = xx * yy - xy * xy
        if det <= 0:
            break
        u, v = clamp(u - (yy * gu - xy * gv) / det), clamp(
            v - (xx * gv - xy * gu) / det
        )
        trials.append((u, v))
    return min(trials, key=dist)


def _local(points, scale, reach, eta, step, radius):
    """Return False for exclusion, None to split, or an enclosing ball."""
    a, b, c, d = points
    dx, dy = b[0] - a[0], c[1] - a[1]
    twist = _twist(points)
    area = dx * dy
    n = 1 << 44
    u, v = (round(n * t) for t in _guess(points, scale))
    # All coordinates relative to the *exact* midpoint center.
    weights = ((n - u) * (n - v), u * (n - v), (n - u) * v, u * v)
    s = tuple(_dot(weights, z) for z in zip(*points))
    alpha = 1 - F(abs(s[2] * twist), area * n * n)
    if alpha < F(1, 8):
        return None
    gu = s[0] * dx * n + s[2] * ((b[2] - a[2]) * n + twist * v)
    gv = s[1] * dy * n + s[2] * ((c[2] - a[2]) * n + twist * u)
    loss = max(gu * u, gu * (u - n)) + max(gv * v, gv * (v - n))
    den = scale * n * n
    if _dot(s, s) - 2 * loss > (reach * den) ** 2:
        return False
    # Relative to the same feasible point, a true minimizer at the
    # unknown time satisfies alpha*E^2 <= 2*loss + 2*eta*E.
    error = (eta + _root(eta**2 + 2 * alpha * F(loss, den * den))) / alpha

    # At the true time, compare with this feasible point in the same
    # patch. Bound the linear loss by the projected gradient times E.
    # A constrained edge derivative pointing out of the patch costs zero.
    def residual(t, g):
        return 0 if (t == 0 and g >= 0) or (t == n and g <= 0) else abs(g)

    slope = (F(residual(u, gu), dx) + F(residual(v, gv), dy)) / (scale * n**3)
    error = min(error, 2 * (eta + slope) / alpha)
    # The unknown displacement in time is parallel to step. Dropping
    # its squared length is conservative even on a near-tangent pass.
    lower = F(_dot(s, s), den**2) - 2 * abs(_dot(s, step)) / den
    if lower > radius**2 + 2 * (eta + slope) * error:
        return False
    unique = (max(abs(p[2]) for p in points) + eta * scale) * abs(twist) < area
    return tuple(F(t, den) for t in s), error, unique


def _planar(cells, field, coords, radius):
    row = np.array(coords, dtype=float)
    # Resolve close competitions without testing equality of rounded times.
    unit = max(field.unit, _units(row), radius.denominator)
    p, q = _ints(row[:6].reshape(2, 3), unit)
    events = []
    for cell, corners in cells:
        a, b, c, d = (_scale(pt, unit // field.unit) for pt in corners)
        for tri in ((a, b, c), (d, c, b)):
            for span, w in _features(p, _sub(q, p), int(radius * unit), tri):
                events.append(
                    (span, cell, tuple(F(_dot(w, x), unit) for x in zip(*tri)))
                )
    if not events:
        return None
    hi = min(e[0][1] for e in events)
    possible = [e for e in events if e[0][0] <= hi]
    lo = min(e[0][0] for e in possible)
    exact = {}
    if lo == hi and all(t == (hi, hi) for t, _, _ in possible):
        for _, cell, pt in possible:
            exact[pt] = cell
    return lo, hi, exact


def _tangent(points, p0, v, r):
    # Sufficient certificate for a vertical radius and horizontal motion.
    # Minimize horizontal distance over the infinite line and drop the
    # nonnegative square of the height change. On a closed patch a
    # nonnegative linear boundary term dominates its quadratic counterpart.
    vv = _dot(v, v)
    if v[2] or not vv:
        return None
    a, b, c, d = points
    dx, dy = b[0] - a[0], c[1] - a[1]
    u, w = (p0[0] - a[0]) / dx, (p0[1] - a[1]) / dy
    if not (0 <= u <= 1 and 0 <= w <= 1):
        return None
    twist = _twist(points)
    h = a[2] + (b[2] - a[2]) * u + (c[2] - a[2]) * w + twist * u * w
    z = h - p0[2]
    if abs(z) != r:
        return None
    gu = z * (b[2] - a[2] + twist * w)
    gw = z * (c[2] - a[2] + twist * u)
    if any(g * (-t) < 0 or g * (1 - t) < 0 for g, t in ((gu, u), (gw, w))):
        return None
    xx = dx**2 * v[1] ** 2 + 2 * abs(gu) * vv
    yy = dy**2 * v[0] ** 2 + 2 * abs(gw) * vv
    xy = z * twist * vv - dx * dy * v[0] * v[1]
    if xx * yy > xy * xy:
        return p0[0], p0[1], h
    return None


def _cover(field, a, v, r, low, high, hit, budget):
    t = (low + high) / 2
    p = _at(a, v, t)
    eta = sum(map(abs, v)) * (high - low) / 2
    reach = r + eta
    ranges = [
        range(
            max(0, bisect_left(axis, z - reach) - 1),
            min(len(axis) - 1, bisect_right(axis, z + reach)),
        )
        for axis, z in zip(field.axes, p)
    ]
    if len(ranges[0]) * len(ranges[1]) > budget:
        return None, 0
    cells = []
    for j in ranges[1]:
        for i in ranges[0]:
            k = j * field.cols + i
            cells.append(
                (
                    (j, i),
                    tuple(
                        field.nodes[n]
                        for n in (k, k + 1, k + field.cols, k + field.cols + 1)
                    ),
                )
            )
    count = len(cells)
    if not any(_twist(pts) for _, pts in cells):
        events = _planar(cells, field, (*a, *_at(a, v, 1)), r)
        if events is None:
            return None, count
        lo, hi, exact = events
        low, high = max(low, lo), min(high, hi)
        if low > high:
            return None, count
        t = (low + high) / 2
        p = _at(a, v, t)
        eta = sum(map(abs, v)) * (high - low) / 2
        reach = r + eta
        if exact:
            return (
                p,
                eta,
                [(cell, pt, F(0), True) for pt, cell in exact.items()],
                True,
            ), count

    instant = getattr(hit.proof, "interval", None)
    pivot = None
    if instant and instant[0] == instant[1] and low <= instant[0] <= high:
        pivot = _at(a, v, instant[0])
    # Planar root isolation can introduce non-dyadic denominators.
    unit = lcm(field.unit, *(z.denominator for z in p))
    origin = tuple(int(z * unit) for z in p)
    balls = []
    stack = [
        (cell, tuple(_sub(_scale(z, unit // field.unit), origin) for z in pts), 0)
        for cell, pts in cells
    ]
    while stack:
        cell, pts, depth = stack.pop()
        scale = unit * 4**depth
        if any(
            min(axis) > reach * scale or max(axis) < -reach * scale
            for axis in zip(*pts)
        ):
            continue
        if pivot is not None:
            corner = _tangent(pts, _scale(_sub(pivot, p), scale), v, r * scale)
            if corner is not None:
                balls.append((cell, _at(p, corner, F(1, scale)), F(0), True))
                continue
        bound = _local(pts, scale, reach, eta, _scale(v, (high - low) / 2), r)
        if bound is False:
            continue
        if bound is None:
            if count + 4 > budget or depth >= 24:
                return None, count
            count += 4
            stack.extend((cell, part, depth + 1) for part in _split(pts))
            continue
        delta, error, unique = bound
        balls.append((cell, _at(p, delta, 1), error, unique))
    if not balls:
        return None, count
    if (
        pivot is not None
        and all(err == 0 and pt == balls[0][1] for _, pt, err, _ in balls)
        and _dot(_sub(pivot, balls[0][1]), v) == 0
    ):
        return (pivot, F(0), balls[:1], True), count
    return (p, eta, balls, False), count


def _row(field, k, row, hit, m, limits, budget):
    radius = F(float(row[6]))
    r = radius + m
    if r <= 0:
        return Witness(k, "zero", 0)
    a, b = (tuple(map(F, map(float, x))) for x in (row[:3], row[3:6]))
    v = _sub(b, a)
    cover, work = _cover(field, a, v, r, F(hit.lower), F(hit.upper), hit, budget)
    if cover is None:
        return Witness(k, "unresolved", work)
    p, eta, balls, exact = cover
    speeds = [_dot(_sub(p, pt), v) / r for _, pt, _, _ in balls]
    speed_error = max(err for _, _, err, _ in balls) + eta
    pad = speed_error * _norm(v) / r
    lo, hi = min(speeds) - pad, max(speeds) + pad
    speed = (-_up(-lo), _up(hi))
    motion = "approach" if hi < 0 else "grazing" if lo == hi == 0 else "unknown"
    if exact and len(balls) > 1:
        return Witness(k, "multiple", work, normal_speed=speed, motion=motion)

    cell, pt, _, strict = min(balls, key=lambda z: (z[2], z[1], z[0]))
    pos, gap, angle = limits
    status = "unique" if len(balls) == 1 and strict else "cluster"
    point = tuple(map(float, pt))
    exposed = tuple(map(F, point))
    error = max(_norm(_sub(exposed, h)) + e for _, h, e, _ in balls)
    if error > pos or 2 * eta > gap:
        return Witness(k, "unresolved", work, normal_speed=speed, motion=motion)
    j, i = cell
    coords = []
    for x, axis, index in zip(pt, field.axes, (i, j)):
        coords.append((x - axis[index]) / (axis[index + 1] - axis[index]))
    weights = tuple(map(float, _weights(*coords, False)))
    base = Witness(
        k,
        status,
        work,
        cell,
        weights,
        point,
        position_error=_up(error),
        gap=(-_up(eta - m), _up(eta + m)),
        normal_speed=speed,
        motion=motion,
    )
    d = _sub(p, exposed)
    length = hypot(*map(float, d))
    if not length:
        return base
    axis = tuple(float(x) / length for x in d)
    # Bound vector error without assuming exact normalization on return.
    displayed = tuple(map(F, axis))
    drift = (error + eta + _norm(_sub(d, _scale(displayed, r)))) / r
    if drift >= 1:
        return base
    # The angle to a unit target is at most asin(drift).
    angular = drift / (1 - drift**2)
    if angular > angle:
        return base
    arm = _at(p, displayed, -radius)
    support = tuple(map(float, arm))
    arm_error = eta + radius * drift + _norm(_sub(arm, tuple(map(F, support))))
    if arm_error > pos:
        return replace(base, axis=axis, angle_error=_up(angular))
    return replace(
        base,
        axis=axis,
        angle_error=_up(angular),
        support=support,
        support_error=_up(arm_error),
    )


def contacts(
    field, rows, offset=0.0, *, request=True, limits=STANDARD, budget=512, **options
):
    """Compact witnesses for requested CONTACT rows, using normalized time.

    The wrapped entry decision and its safe advance are unchanged. A cell
    (row,column) and 00/10/01/11 weights locate the representative only.
    Empty tuples withhold individual quantities. Check the owning batch
    after table replacement. budget counts candidate cells and children per row.
    """
    q = _rows(rows, 7)
    mask = np.asarray(request)
    if mask.dtype != np.bool_:
        raise ValueError("expected boolean request mask")
    mask = np.broadcast_to(mask, (len(q),))
    limits = tuple(map(float, limits))
    if len(limits) != 3 or not all(np.isfinite(t) and t > 0 for t in limits):
        raise ValueError("invalid tolerances")
    limit = _budget(budget)
    m = F(float(offset))
    decision = entries(field, q, offset, **options).check()
    out = tuple(
        _row(field, k, q[k], hit, m, limits, limit)
        for k, hit in enumerate(decision.hits)
        if mask[k] and hit.state == CONTACT
    )
    return Batch(field, Contacts(decision, out))
