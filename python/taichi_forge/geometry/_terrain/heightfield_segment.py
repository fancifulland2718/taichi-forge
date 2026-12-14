"""Host reference for one closed capsule axis and an open bilinear height graph."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction as F
from heapq import heappop, heappush
from math import isqrt, sqrt

import numpy as np

from .._core.homogeneous import _dot
from .._core.integer import _ints, _sub, _triangle, _units
from .heightfield import Batch, _ceil_root, _rows, _sphere, _split, _weights
from .heightfield_witness import CLUSTER, UNIQUE, _host
from .._core.polynomial import _partition
from .._core.host import _budget
from .._collision.sweep_exact import _features, _outward


@dataclass(frozen=True)
class Witness:
    t: float
    t_range: tuple
    cell: tuple
    weights: tuple
    center: tuple
    terrain: tuple
    location: str
    point_error: float
    axis: tuple = ()
    angle_error: float = np.inf
    support: tuple = ()
    support_error: float = np.inf


@dataclass(frozen=True)
class Result:
    side: str
    lower: float
    upper: float
    cells: int
    patches: int
    survivors: int = 0
    witness: object = None
    exact_squared: object = None
    radius: float = 0.0

    def active(self, margin=0.0):
        if not np.isfinite(margin) or margin < 0:
            raise ValueError("invalid margin")
        if self.side != "above":
            return None
        if self.exact_squared is not None:
            return self.exact_squared <= (F(self.radius) + F(float(margin))) ** 2
        if self.upper <= margin:
            return True
        if self.lower > margin:
            return False
        return None


def _side(field, a, b, linear):
    # Clip in XY, then bound the signed vertical residual on every piece.
    x, y = field.axes
    outside = any(
        not axis[0] <= p[k] <= axis[-1] for p in (a, b) for k, axis in enumerate((x, y))
    )
    v = _sub(b, a)
    low, high = np.inf, -np.inf
    for left, right, (i, j) in _partition(field.axes, a[:2], v[:2], F(0), F(1)):
        h = field.corners(i, j)

        def local(t):
            return (
                (a[0] + v[0] * t - x[i]) / (x[i + 1] - x[i]),
                (a[1] + v[1] * t - y[j]) / (y[j + 1] - y[j]),
            )

        def value(t):
            return (
                a[2]
                + v[2] * t
                - sum(z * w for z, w in zip(h, _weights(*local(t), linear)))
            )

        first_value, r = value(left), value(right)
        values = [first_value, r]
        if linear:
            u, w = sum(local(left)) - 1, sum(local(right)) - 1
            if u * w < 0:
                values.append(value(left + (right - left) * u / (u - w)))
        else:
            c = 2 * (first_value + r - 2 * value((left + right) / 2))
            slope = r - first_value - c
            if c and 0 < -slope / (2 * c) < 1:
                values.append(first_value - slope * slope / (4 * c))
        low = min(low, *values)
        high = max(high, *values)
    zero = low <= 0 <= high
    if outside:
        return "outside", zero
    if zero:
        return ("crossing" if low < 0 < high else "touching"), True
    return ("above" if low > 0 else "below"), False


def _nearest(p, q, tri):
    """Exact minimum and extreme minimizing t on one closed triangle."""
    v = _sub(q, p)
    vv = _dot(v, v)
    candidates = []
    for end, t in ((p, 0), (q, 1)):
        h, n, d, _, normal = _triangle(end, *tri)
        candidates.append((n, d, t, 1))
    # Interior piercing. Parallel face minima reach an edge or a segment end.
    slope = _dot(v, normal)
    if h * slope > 0 and abs(h) < abs(slope):
        t = 1 - F(h, slope)
        point = tuple(x * t.denominator + y * t.numerator for x, y in zip(p, v))
        scaled = [tuple(x * t.denominator for x in corner) for corner in tri]
        if not _triangle(point, *scaled)[1]:
            return F(0), t, t, t
    for a, b in zip(tri, tri[1:] + tri[:1]):
        w, e = _sub(a, p), _sub(b, a)
        vw, ww = _dot(v, w), _dot(w, w)
        if 0 < vw < vv:
            candidates.append((ww * vv - vw * vw, vv, vw, vv))
        ve, ee, ew = _dot(v, e), _dot(e, e), _dot(e, w)
        det = vv * ee - ve * ve
        s, t = ee * vw - ve * ew, ve * vw - vv * ew
        if 0 < s < det and 0 < t < det:
            candidates.append((ww * det - s * vw + t * ew, det, s, det))
    num, den = 1, 0
    for n, d, s, t in candidates:
        if n * den < num * d:
            num, den = n, d
            left = right = F(s, t)
        elif n * den == num * d:
            left = min(left, F(s, t))
            right = max(right, F(s, t))
    return F(num, den), (left + right) / 2, left, right


def _scale(p, k):
    return tuple(x * k for x in p)


def _projection(p, q, tri, t, delta):
    den = t.denominator
    center = tuple(x * den + (y - x) * t.numerator for x, y in zip(p, q))
    _, _, weight, w, _ = _triangle(center, *[_scale(c, den) for c in tri])
    surface = tuple(
        F(sum(x * y for x, y in zip(w, axis)), weight) for axis in zip(*tri)
    )
    residual = tuple(F(c, den) - s for c, s in zip(center, surface))
    lift = F(delta * w[1] * w[2], weight**2)
    point = surface[:2] + (surface[2] + lift,)
    return point, residual, (residual[0], residual[1], residual[2] - lift)


@dataclass(frozen=True)
class _Piece:
    lower: int
    d2: F
    delta: int
    scale: int
    tri: tuple
    span: tuple
    residual: tuple


def _span(piece, p, q, upper):
    # The vertical lift can change the reach of the segment by at most |delta|/4.
    # Reuse the exact closed feature domains in both parameter directions.
    f = piece.scale
    a, b = _scale(p, f), _scale(q, f)
    radius = upper * f + (abs(piece.delta) + 3) // 4

    def first(x, y):
        return min(
            (
                interval[0]
                for interval, _ in _features(x, _sub(y, x), radius, piece.tri)
            ),
            default=None,
        )

    start, stop = first(a, b), first(b, a)
    if start is None or stop is None:
        return None
    return start, 1 - stop


def _norm(v):
    return sqrt(sum(x * x for x in v))


def _witness(
    field,
    p,
    q,
    unit,
    reverse,
    winner,
    pieces,
    upper,
    exact,
    radius,
    pos_tol,
    angle_tol,
    linear,
):
    t, i, j, point, residual = winner
    start = stop = t
    continuous = False
    error = 0.0
    for piece in pieces:
        if exact is not None:
            if piece.d2 != exact:
                continue
            lo, hi = piece.span
            continuous |= lo < hi
            slack = 0.0
        else:
            span = _span(piece, p, q, upper)
            if span is None:
                continue
            lo, hi = span
            delta = F(abs(piece.delta), 4 * piece.scale)
            slack = sqrt(max(0, (upper + delta) ** 2 - piece.d2)) + float(delta)
        start, stop = min(start, lo), max(stop, hi)
        error = max(error, _norm(_sub(residual, piece.residual)) + slack)
    center = tuple(F(a + (b - a) * t, unit) for a, b in zip(p, q))
    terrain = tuple(v / unit for v in point)
    x, y = field.axes
    u, v = (terrain[0] - x[i]) / (x[i + 1] - x[i]), (terrain[1] - y[j]) / (
        y[j + 1] - y[j]
    )
    scale = max(_norm(p) / unit, _norm(q) / unit, _norm(terrain), radius)
    pad = 2.0**-40 * scale
    error = error / unit * (1 + 2.0**-40) + pad
    drift = float(max(t - start, stop - t)) * _norm(_sub(q, p)) / unit
    bound = drift * (1 + 2.0**-40) + error + pad
    dist = _norm(residual) / unit
    axis = support = ()
    theta = support_bound = np.inf
    if dist > 2 * error and 2 * error / dist + 2.0**-40 <= angle_tol:
        theta = 2 * error / dist + 2.0**-40
        axis = tuple(float(s / unit) / dist for s in residual)
        support = tuple(float(z) - radius * n for z, n in zip(center, axis))
        support_bound = drift * (1 + 2.0**-40) + radius * theta + pad
    location = "bounded" if bound <= pos_tol else "unresolved"
    if exact is not None:
        location = (
            "continuous" if continuous else ("multiple" if start != stop else "unique")
        )
    if reverse:
        start, stop, t = 1 - stop, 1 - start, 1 - t
    return Witness(
        float(t),
        (_outward(start, False), _outward(stop, True)),
        (j, i),
        tuple(map(float, _weights(u, v, linear))),
        tuple(map(float, center)),
        tuple(map(float, terrain)),
        location,
        bound,
        axis,
        theta,
        support,
        support_bound,
    )


def _ball(field, row, linear, tol, budget, want, pos_tol, angle_tol):
    sphere = row[[0, 1, 2, 6]]
    gap = _sphere(field, sphere, linear, tol, budget)
    r = float(row[6])
    side = "touching" if gap.side == "on" else gap.side
    w = None
    if want and gap.state == "bounded" and side == "above":
        if linear:
            if gap.normal_valid:
                site = gap.sites[0]
                pad = 2.0**-40 * max(
                    np.linalg.norm(sphere[:3].astype(float)), _norm(site.point), r
                )
                d = gap.lower + r
                if d > 2 * pad and 2 * pad / d <= angle_tol:
                    n = np.asarray(gap.normal)
                    w = Witness(
                        0.0,
                        (0.0, 0.0),
                        site.cell,
                        site.weights,
                        tuple(sphere[:3]),
                        site.point,
                        "unique",
                        pad,
                        gap.normal,
                        2 * pad / d,
                        tuple(sphere[:3] - r * n),
                        pad + r * 2 * pad / d,
                    )
        else:
            out = np.full(22, np.nan)
            _host(field, sphere, (pos_tol, tol, angle_tol), budget, out)
            if out[0] in (CLUSTER, UNIQUE):
                w = Witness(
                    0.0,
                    (0.0, 0.0),
                    tuple(map(int, out[16:18])),
                    tuple(out[18:]),
                    tuple(sphere[:3]),
                    tuple(out[2:5]),
                    "unique" if out[0] == UNIQUE else "bounded",
                    out[13],
                    tuple(out[5:8]),
                    out[14],
                    tuple(out[8:11]),
                    out[15],
                )
    return Result(
        side,
        gap.lower,
        gap.upper,
        gap.visited,
        gap.patches,
        len(gap.possible_cells),
        w,
        radius=r,
    )


def _query(field, row, linear, tol, budget, want, pos_tol, angle_tol):
    unit = max(field.unit, _units(row))
    ratio = unit // field.unit
    p, q = _ints(row[:6].reshape(2, 3), unit)
    radius = float(row[6])
    if p == q:
        return _ball(field, row, linear, tol, budget, want, pos_tol, angle_tol)
    reverse = p > q
    if reverse:
        p, q = q, p
    side, zero = _side(
        field, tuple(F(x, unit) for x in p), tuple(F(x, unit) for x in q), linear
    )
    if zero:
        return Result(side, -radius, -radius, 0, 0, exact_squared=F(0), radius=radius)

    def patch(i, j):
        k = j * field.cols + i
        return tuple(
            _scale(field.nodes[m], ratio)
            for m in (k, k + 1, k + field.cols, k + field.cols + 1)
        )

    # A corner near one endpoint gives a valid search radius even outside XY.
    i, j = [
        min(len(axis) - 2, max(0, bisect_right(axis, c // ratio) - 1))
        for axis, c in zip(field.xy, p)
    ]
    upper = min(isqrt(_dot(_sub(z, p), _sub(z, p))) + 1 for z in patch(i, j))
    queue = []
    best = winner = None
    work = visited = 0

    def visit(i, j, points, factor):
        nonlocal work, best, upper, winner
        if work >= budget:
            raise OverflowError
        work += 1
        a, b, c, d = points
        twist = 0 if linear else a[2] - b[2] - c[2] + d[2]
        first, last = _scale(p, factor), _scale(q, factor)
        pieces = []
        for tri in ((a, b, c), (d, c, b)):
            d2, t, left, right = _nearest(first, last, tri)
            lower = max(
                0,
                (4 * isqrt(d2.numerator // d2.denominator) - abs(twist))
                // (4 * factor),
            )
            if lower > upper:
                continue
            point, residual, lifted = _projection(first, last, tri, t, twist)
            value = _dot(lifted, lifted) / (factor * factor)
            if best is None or value < best:
                best = value
                upper = _ceil_root(value)
                winner = (
                    t,
                    i,
                    j,
                    tuple(z / factor for z in point),
                    tuple(z / factor for z in lifted),
                )
            pieces.append(
                _Piece(
                    lower,
                    d2 / (factor * factor),
                    twist,
                    factor,
                    tri,
                    (left, right),
                    tuple(z / factor for z in residual),
                )
            )
        if pieces:
            heappush(
                queue,
                (min(s.lower for s in pieces), work, i, j, points, factor, pieces),
            )

    def reach(axis, k):
        first = bisect_left(axis, (min(p[k], q[k]) - upper) // ratio) - 1
        stop = bisect_right(axis, (max(p[k], q[k]) + upper) // ratio)
        return range(max(0, first), min(stop, len(axis) - 1))

    x, y = field.xy
    bounds = [(min(a, b), max(a, b)) for a, b in zip(p, q)]
    try:
        for j in reach(y, 1):
            for i in reach(x, 0):
                visited += 1
                corners = patch(i, j)
                if (
                    sum(
                        max(0, min(axis) - hi, lo - max(axis)) ** 2
                        for (lo, hi), axis in zip(bounds, zip(*corners))
                    )
                    > upper**2
                ):
                    continue
                visit(i, j, corners, 1)
        limit = max(1, int(F(float(tol)) * unit))
        while upper - queue[0][0] > limit:
            _, _, i, j, corners, factor, _ = heappop(queue)
            for child in _split(corners):
                visit(i, j, child, 4 * factor)
    except OverflowError:
        return Result(side, -radius, np.inf, visited, work, radius=radius)
    alive = [s for entry in queue for s in entry[-1] if s.lower <= upper]
    exact = best if all(s.delta == 0 for s in alive) else None
    witness = None
    if want and side == "above":
        witness = _witness(
            field,
            p,
            q,
            unit,
            reverse,
            winner,
            alive,
            upper,
            exact,
            radius,
            pos_tol,
            angle_tol,
            linear,
        )
    lower = np.nextafter(float(F(queue[0][0], unit) - F(radius)), -np.inf)
    high = np.nextafter(float(F(upper, unit) - F(radius)), np.inf)
    return Result(
        side,
        lower,
        high,
        visited,
        work,
        len(alive),
        witness,
        None if exact is None else exact / unit**2,
        radius,
    )


def segments(
    field,
    rows,
    *,
    linear=False,
    tolerance=1.0e-8,
    budget=4096,
    witness=False,
    position_tolerance=5.0e-4,
    angle_tolerance=np.deg2rad(0.25),
):
    """Closed axis Axyz, Bxyz and radius as f32 rows. No time or sweep semantics."""
    field.check()
    q = _rows(rows, 7)
    if (q[:, 6] < 0).any() or not all(
        np.isfinite(v) and v > 0
        for v in (tolerance, position_tolerance, angle_tolerance)
    ):
        raise ValueError("invalid radius or tolerance")
    _budget(budget)
    return Batch(
        field,
        tuple(
            _query(
                field,
                r,
                linear,
                tolerance,
                budget,
                witness,
                position_tolerance,
                angle_tolerance,
            )
            for r in q
        ),
    )
