"""Offline exact support checks for small, explicitly published moving surfaces."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import comb
from operator import index

import numpy as np

import taichi_forge as ti

from .sliding import OK, TRANSITION, contact_frame, contact_jvp, contact_vjp
from .._core.topology import SurfaceTopology


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _blend(vertices, weights):
    return tuple(_dot(col, weights) for col in zip(*vertices))


def _project(y, ids):
    # Closest point to zero on an affine hull. All numerators share D.
    a = y[ids[0]]
    if len(ids) == 1:
        return (1,), 1, a
    e = _sub(y[ids[1]], a)
    ee, ae = _dot(e, e), _dot(a, e)
    if len(ids) == 2:
        weights, d = (ee + ae, -ae), ee
    else:
        f = _sub(y[ids[2]], a)
        ff, ef, af = _dot(f, f), _dot(e, f), _dot(a, f)
        d = ee * ff - ef * ef
        u, v = ef * af - ff * ae, ef * ae - ee * af
        weights = (d - u - v, u, v)
    return weights, d, _blend([y[i] for i in ids], weights)


def _slack(y, tri, ids, r):
    return [_dot(r, _sub(y[i], y[ids[0]])) for i in tri if i not in ids]


def _nearest(y, tri):
    for n in (3, 2, 1):
        for ids in combinations(tri, n):
            w, d, r = _project(y, ids)
            if d > 0 and min(w) > 0 and all(v >= 0 for v in _slack(y, tri, ids, r)):
                return ids, w, d, r
    raise ArithmeticError("no finite simplex")


def _integers(*arrays):
    # A common power-of-two denominator for the actual binary inputs.
    rows = [[float(v).as_integer_ratio() for v in a.flat] for a in arrays]
    scale = max(d for row in rows for _, d in row)
    return [
        np.array([n * (scale // d) for n, d in row], object).reshape(a.shape)
        for row, a in zip(rows, arrays)
    ], scale


def _array(a, shape):
    a = np.asarray(a)
    if (
        a.shape != shape
        or a.dtype.kind != "f"
        or a.itemsize > 8
        or not np.isfinite(a).all()
    ):
        raise ValueError("expected finite floating point positions or rates")
    return a


@dataclass(frozen=True)
class Support:
    token: object
    triangle: tuple
    stamp: tuple
    rows: tuple
    sources: tuple
    corners: tuple
    nodes: tuple
    weights: tuple
    residual: tuple
    gap_ok: bool
    sliding_ok: bool
    corner_ok: bool
    reason: str

    def check(self, stamp):
        if self.stamp != tuple(stamp):
            raise ValueError("stale world, geometry, query or attribute snapshot")


@dataclass(frozen=True)
class Interval:
    status: str
    prefix: Fraction
    witness: object
    visited: int
    candidates: int
    rows: tuple = ()


class _Poly:
    """Integer power coefficients on a single normalized subinterval."""

    def __init__(self, *coeff):
        self.c = coeff

    def __add__(self, other):
        if isinstance(other, int):
            return _Poly(self.c[0] + other, *self.c[1:])
        a, b = sorted((self.c, other.c), key=len)
        return _Poly(*(x + y for x, y in zip(a, b)), *b[len(a) :])

    __radd__ = __add__

    def __neg__(self):
        return _Poly(*(-x for x in self.c))

    def __sub__(self, other):
        return self + -other

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        if isinstance(other, int):
            return _Poly(*(x * other for x in self.c))
        c = [0] * (len(self.c) + len(other.c) - 1)
        for i, x in enumerate(self.c):
            for j, y in enumerate(other.c):
                c[i + j] += x * y
        return _Poly(*c)

    __rmul__ = __mul__


def _positive(p, strict=True):
    # Bernstein coefficient i multiplied by binomial(n,i).
    c = (p,) if isinstance(p, int) else p.c
    n = len(c) - 1
    return all(
        sum(c[j] * comb(n - j, i - j) for j in range(i + 1)) >= int(strict)
        for i in range(n + 1)
    )


def _linear(y, z):
    return [tuple(_Poly(a, b - a) for a, b in zip(u, v)) for u, v in zip(y, z)]


def _sum_rows(a, b):
    return [tuple(x + y for x, y in zip(u, v)) for u, v in zip(a, b)]


class SupportMotion:
    """One world, physical rows, all candidate triangles. No broad-phase omissions.

    Corner IDs may index a shared attribute buffer. By default every corner is
    independent. A four-integer stamp identifies the immutable inputs.
    """

    def __init__(self, n, faces, *, sources=None, rows=None, corners=None):
        self.token = None
        self.topology = SurfaceTopology(n, faces)
        self.tri = tuple(tuple(map(int, t)) for t in self.topology.triangles)
        count = len(self.tri)

        def labels(a):
            if a is None:
                return tuple(range(count))
            a = tuple(map(index, a))
            if len(a) != count or len(set(a)) != count or min(a) < 0:
                raise ValueError("expected unique nonnegative face identifiers")
            return a

        self.sources = labels(sources)
        self.rows = labels(rows)
        if corners is None:
            corners = np.arange(3 * count).reshape(count, 3)
        corners = np.asarray(corners)
        if (
            corners.shape != (count, 3)
            or corners.dtype.kind not in "iu"
            or corners.min() < 0
        ):
            raise ValueError("invalid attribute indices")
        self.corners = tuple(tuple(map(int, row)) for row in corners)

    @classmethod
    def from_world(cls, view, corners=None):
        """Snapshot connectivity only. Supply corners in original source order."""
        s = view.surface
        rows = view.rows.to_numpy() if view.subset else np.arange(s.count)
        ids = s.vertices.to_numpy()[rows]
        if s._mapped:
            ids = s._map.to_numpy()[ids]
        sources = s.source_face.to_numpy()[rows]
        if corners is not None:
            corners = np.asarray(corners)[sources]
        motion = cls(view.n, ids, sources=sources, rows=rows, corners=corners)
        motion.token = view.token
        return motion

    def _winners(self, y):
        best = None
        winners = []
        for i, tri in enumerate(self.tri):
            ids, w, d, r = _nearest(y, tri)
            n = _dot(r, r)
            if best is None or n * best[1] < best[0] * d * d:
                winners = []
                best = n, d * d
            if n * best[1] == best[0] * d * d:
                winners.append((i, ids, w, d, r))
        return sorted(winners, key=lambda z: self.sources[z[0]])

    def _resolve(self, y, scale, stamp):
        wins = self._winners(y)
        i, ids, w, d, r = wins[0]
        nodes = tuple(sorted(ids))
        weights = tuple(Fraction(w[ids.index(j)], d) for j in nodes)
        same = all(tuple(sorted(t)) == nodes for _, t, *_ in wins)
        coincident = all(
            all(x * den == z * d for x, z in zip(r, q)) for _, _, _, den, q in wins
        )
        singular = any(_project(y, self.tri[k])[1] == 0 for k, *_ in wins)
        strict = all(
            all(v > 0 for v in _slack(y, self.tri[k], t, q)) for k, t, _, _, q in wins
        )
        slots = (
            [
                tuple(self.corners[k][self.tri[k].index(j)] for j in nodes)
                for k, *_ in wins
            ]
            if same
            else []
        )
        reason = "ok"
        if singular:
            reason = "degenerate"
        elif not any(r):
            reason = "zero distance"
        elif not same:
            reason = "different dofs" if coincident else "different points"
        elif not strict:
            reason = "feature boundary"
        elif len(set(slots)) > 1:
            reason = "independent corners"
        gap = same and not singular and any(r)
        slide = gap and strict
        return Support(
            self.token,
            self.tri[i],
            stamp,
            tuple(self.rows[k] for k, *_ in wins),
            tuple(self.sources[k] for k, *_ in wins),
            tuple(self.corners[k] for k, *_ in wins),
            nodes,
            weights,
            tuple(Fraction(v, d * scale) for v in r),
            gap,
            slide,
            slide and len(set(slots)) == 1,
            reason,
        )

    def resolve(self, x, p, stamp):
        stamp = tuple(map(index, stamp))
        if len(stamp) != 4:
            raise ValueError("expected world, geometry, query and attribute versions")
        (a, b), scale = _integers(
            _array(x, (self.topology.vertex_count, 3)), _array(p, (3,))
        )
        return self._resolve((a - b).tolist(), scale, stamp)

    def _subset(self, rows):
        # Only for samples of the *same exact trajectory* after a stable
        # proof. Keep original identifiers and corner slots through filtering.
        by_row = {row: i for i, row in enumerate(self.rows)}
        indices = [by_row[r] for r in rows]
        local = SupportMotion(
            self.topology.vertex_count,
            self.topology.triangles[indices],
            sources=[self.sources[i] for i in indices],
            rows=rows,
            corners=[self.corners[i] for i in indices],
        )
        local.token = self.token
        return local

    def _prove(self, a, b, nodes):
        y = _linear(a, b)
        w, d, r = _project(y, nodes)
        if not _positive(d) or not all(_positive(u) for u in w):
            return False, 0
        count = 0
        rr = _dot(r, r)
        mid = _sum_rows(a, b)
        offsets, corner = self.topology.incidence.vertex_corners
        base = nodes[0]
        incident = set(corner[offsets[base] : offsets[base + 1]] // 3)
        upper = max(_dot(a[base], a[base]), _dot(b[base], b[base]))
        for k, tri in enumerate(self.tri):
            if k in incident and all(i in tri for i in nodes):
                if not _positive(_project(y, tri)[1]) or not all(
                    _positive(u, False) for u in _slack(y, tri, nodes, r)
                ):
                    return False, count
                continue
            # A moving vertex gives a convex upper bound. Reject a swept
            # box only with a strict integer separation on one axis.
            if any(
                min(col) > 0
                and min(col) ** 2 > upper
                or max(col) < 0
                and max(col) ** 2 > upper
                for col in zip(*(z[i] for i in tri for z in (a, b)))
            ):
                continue
            count += 1
            # A fixed separating plane from the midpoint. Every vertex must
            # stay strictly beyond the moving support's distance.
            feature, _, _, axis = _nearest(mid, tri)
            norm2 = _dot(axis, axis)
            lower = min(_dot(axis, z[i]) for z in (a, b) for i in tri)
            if lower <= 0 or not _positive((lower * lower) * d * d - rr * norm2):
                # The affine projection of a rival moves with it. Its plane
                # still bounds that triangle from below when all excluded
                # corners are beyond it, even if a weight changes sign.
                _, den, q = _project(y, feature)
                if not (
                    _positive(den)
                    and all(_positive(v, False) for v in _slack(y, tri, feature, q))
                    and _positive(_dot(q, q) * d * d - rr * den * den)
                ):
                    return False, count
        return True, count

    def trace(self, x, p, v, dp, duration, *, budget=31):
        """Certify the initial positive support over signed time [0,duration].

        Prefix and change witness are fractions of the signed duration.
        Unknown includes tangencies, unresolved ties and exhausted budgets.
        """
        shape = (self.topology.vertex_count, 3)
        (a, b, c, e), scale = _integers(
            _array(x, shape), _array(p, (3,)), _array(v, shape), _array(dp, (3,))
        )
        h = (
            Fraction(float(duration))
            if isinstance(duration, np.floating)
            else Fraction(duration)
        )
        a = (a - b) * h.denominator
        b = a + (c - e) * h.numerator
        a, b = a.tolist(), b.tolist()
        start = self._resolve(a, scale * h.denominator, (0, 0, 0, 0))
        zero, one = Fraction(0), Fraction(1)
        if not start.gap_ok:
            return Interval("unknown", zero, None, 0, 0)
        stack = [(a, b, zero, one)]
        prefix = zero
        count = visited = 0
        while stack and visited < index(budget):
            left, right, lo, hi = stack.pop()
            visited += 1
            ok, candidates = self._prove(left, right, start.nodes)
            count += candidates
            if ok:
                prefix = hi
                continue
            mid = _sum_rows(left, right)
            half = (lo + hi) / 2
            for y, t in ((right, hi), (mid, half)):
                wins = self._winners(y)
                if all(
                    tuple(sorted(ids)) != start.nodes
                    and _project(y, self.tri[i])[1] > 0
                    for i, ids, *_ in wins
                ):
                    return Interval("changed", prefix, t, visited, count)
            stack.append((mid, _sum_rows(right, right), half, hi))
            stack.append((_sum_rows(left, left), mid, lo, half))
        return Interval(
            "unknown" if stack else "stable",
            prefix,
            None,
            visited,
            count,
            () if stack else start.rows,
        )


# Optional bridge from exact host selection to the existing f32 linearization.
# Use a WorldSurface snapshot. The exact result is never a replacement value.
Packet = ti.types.struct(
    token=ti.i32,
    stamp=ti.math.ivec4,
    row=ti.i32,
    source=ti.i32,
    ids=ti.math.ivec3,
    slots=ti.math.ivec3,
    weights=ti.math.vec3,
    residual=ti.math.vec3,
    degree=ti.i32,
    gap=ti.i32,
    sliding=ti.i32,
    corner=ti.i32,
)


def packet(hit):
    """Pack one representative of the already reconciled physical rows."""
    if hit.token is None:
        raise ValueError("construct with SupportMotion.from_world")
    if any(
        not -(2**31) <= i < 2**31
        for i in (*hit.stamp, hit.sources[0], hit.rows[0], *hit.corners[0])
    ):
        raise ValueError("packet identifiers must fit i32")
    weights = dict(zip(hit.nodes, hit.weights))
    return Packet(
        token=hit.token,
        stamp=hit.stamp,
        row=hit.rows[0],
        source=hit.sources[0],
        ids=hit.triangle,
        slots=hit.corners[0],
        weights=[float(weights.get(i, 0)) for i in hit.triangle],
        residual=list(map(float, hit.residual)),
        degree=len(hit.nodes),
        gap=int(hit.gap_ok),
        sliding=int(hit.sliding_ok),
        corner=int(hit.corner_ok),
    )


@ti.func
def linearize(view: ti.template(), rec, stamp):
    """Use only with the publishing view. Check component flags before scatter."""
    world = stamp[0]
    fresh = False
    a, b, c = ti.math.vec3(0.0), ti.math.vec3(0.0), ti.math.vec3(0.0)
    if rec.token == view.token and (rec.stamp == stamp).all() and view.active(world):
        if view.version[world] == stamp[1]:
            a, b, c = view._triangle(world, rec.row)
            fresh = True
    h = contact_frame(
        a, b, c, rec.weights, rec.residual, stamp, fresh and rec.sliding != 0
    )
    length = rec.residual.norm()
    gap = fresh and rec.gap != 0 and 0.0 < length < ti.math.inf
    # The exact test certifies strict inactive slack even if the f32
    # exclusion band cannot resolve its sign. Only reuse the edge/point
    # basis when every positive weight survived the original guard.
    if (
        gap
        and rec.sliding
        and h.status == TRANSITION
        and h.feature == rec.degree
        and rec.degree < 3
    ):
        h.status = OK
    sliding = gap and h.status == OK
    n = ti.math.vec3(0.0)
    if gap:
        n = rec.residual / length
    return ti.Struct(
        frame=h,
        normal=n,
        gap_ok=gap,
        sliding_ok=sliding,
        corner_ok=sliding and rec.corner != 0,
    )


@ti.func
def support_jvp(m, stamp, dx, dp, dr):
    j = contact_jvp(m.frame, stamp, dx, dp, dr)
    gap = 0.0
    if m.gap_ok and (stamp == m.frame.stamp).all():
        gap = m.normal.dot(dx.transpose() @ m.frame.w - dp) - dr
    # Ignore all but gap if sliding_ok is false.
    current = (stamp == m.frame.stamp).all()
    return ti.Struct(
        gap=gap,
        point=j.point,
        normal=j.normal,
        weights=j.weights,
        gap_ok=m.gap_ok and current,
        sliding_ok=m.sliding_ok and current,
        corner_ok=m.corner_ok and current,
    )


@ti.func
def support_vjp(m, stamp, weights, point, normal, gap):
    g = contact_vjp(m.frame, stamp, weights, point, normal, 0.0)
    if m.gap_ok and (stamp == m.frame.stamp).all():
        g.x += m.frame.w.outer_product(gap * m.normal)
        g.center -= gap * m.normal
        g.radius = -gap
    current = (stamp == m.frame.stamp).all()
    return ti.Struct(
        x=g.x,
        center=g.center,
        radius=g.radius,
        gap_ok=m.gap_ok and current,
        sliding_ok=m.sliding_ok and current,
        corner_ok=m.corner_ok and current,
    )
