"""Private finite, open XY height graphs over a single f32 node snapshot."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction as F
from heapq import heappop, heappush
from math import isqrt, lcm
from operator import index
from threading import Lock

import numpy as np

import taichi_forge as ti
from taichi_forge.lang._ndarray import ScalarNdarray

from .._core.capabilities import has_f64
from .._core.host import _freeze
from .._core.integer import _ints, _triangle, _units
from .._core.polynomial import _partition, _roots
from .._queries.triangle import _empty_hit, _ray_hit


def _rows(q, n):
    a = np.asarray(q)
    if (
        a.dtype != np.float32
        or a.ndim != 2
        or a.shape[1] != n
        or not len(a)
        or not np.isfinite(a).all()
    ):
        raise ValueError("expected finite f32 rows")
    return np.ascontiguousarray(a)


@dataclass(frozen=True)
class Batch:
    owner: object
    data: object

    def check(self):
        self.owner.check()
        return self.data


@dataclass(frozen=True)
class Ray:
    kind: str
    t: float = np.inf
    cell: tuple = ()
    weights: tuple = ()
    face: int = -1
    visited: int = 0
    start_side: int = 0


@dataclass(frozen=True)
class Site:
    cell: tuple
    weights: tuple
    point: tuple
    face: int


@dataclass(frozen=True)
class Gap:
    state: str
    lower: float
    upper: float
    side: str
    sites: tuple
    normal: tuple
    normal_valid: bool
    visited: int
    patches: int
    possible_cells: tuple = ()

    def active(self, margin=0.0):
        """One-sided decision, None outside the contract or across the threshold."""
        if not np.isfinite(margin) or margin < 0:
            raise ValueError("invalid margin")
        if self.state != "bounded" or self.side not in ("above", "on"):
            return None
        if self.upper <= margin:
            return True
        if self.lower > margin:
            return False
        return None


def _weights(u, v, linear):
    if linear:
        if u + v <= 1:
            return 1 - u - v, u, v, 0
        return 0, 1 - v, 1 - u, u + v - 1
    return (1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v


def _split(points):
    # Scale by four instead of rounding any subpatch corner.
    a, b, c, d = points

    def add(x, y):
        return tuple(2 * (i + j) for i, j in zip(x, y))

    m = tuple(map(sum, zip(*points)))
    e, f, g, h = add(a, b), add(a, c), add(b, d), add(c, d)
    return (
        (add(a, a), e, f, m),
        (e, add(b, b), m, g),
        (f, m, add(c, c), h),
        (m, g, h, add(d, d)),
    )


def _bound(p, points, factor, linear):
    # On each half, the vertical discrepancy is Delta times the two
    # non-anchor barycentrics. Project exactly onto both triangles, then
    # lift each witness to a feasible point of the requested graph.
    a, b, c, d = points
    delta = 0 if linear else a[2] - b[2] - c[2] + d[2]
    center = tuple(factor * x for x in p)
    candidates = []
    for half, tri in enumerate(((a, b, c), (d, c, b))):
        _, num, den, w, _ = _triangle(center, *tri)
        lower = max(0, (4 * isqrt(num // den) - abs(delta)) // (4 * factor))
        xyz = [sum(i * j for i, j in zip(w, axis)) * den for axis in zip(*tri)]
        xyz[2] += delta * w[1] * w[2]
        scale = den * den * factor
        dist2 = F(sum((x - y * scale) ** 2 for x, y in zip(xyz, p)), scale**2)
        candidates.append((lower, dist2, tuple(xyz), scale, half))
    return candidates


def _ceil_root(n):
    k = isqrt(n.numerator // n.denominator)
    return k + int(k * k < n)


def _interval(ticks, unit, radius):
    return float(F(ticks, unit) - F(radius))


def _sphere(field, row, linear, tol, budget, *, certificate=None):
    # Integer ticks exactly represent both input and terrain. The radius
    # never limits the search. A real corner supplies the first upper bound.
    unit = max(field.unit, _units(row))
    ratio = unit // field.unit
    p = _ints(row[None], unit)[0][:3]
    radius = float(row[3])
    x, y = field.xy
    ix, iy = [
        min(len(axis) - 2, max(0, bisect_right(axis, v) - 1))
        for axis, v in zip(field.axes, map(F, map(float, row[:2])))
    ]

    def patch(i, j):
        k = j * field.cols + i
        return tuple(
            tuple(v * ratio for v in field.nodes[n])
            for n in (k, k + 1, k + field.cols, k + field.cols + 1)
        )

    seed = patch(ix, iy)
    inside = (
        x[0] * ratio <= p[0] <= x[-1] * ratio and y[0] * ratio <= p[1] <= y[-1] * ratio
    )
    side = "outside"
    if inside:
        u = F(p[0] - seed[0][0], seed[1][0] - seed[0][0])
        v = F(p[1] - seed[0][1], seed[2][1] - seed[0][1])
        z = sum(pt[2] * w for pt, w in zip(seed, _weights(u, v, linear)))
        side = "below" if p[2] < z else ("above" if p[2] > z else "on")
    upper = min(isqrt(sum((a - b) ** 2 for a, b in zip(p, q))) + 1 for q in seed)
    queue = []
    visited = work = 0
    best = None
    witnesses = {}

    def visit(i, j, points, factor):
        nonlocal work, best, upper
        if work >= budget:
            raise OverflowError
        work += 1
        candidates = _bound(p, points, factor, linear)
        for _, d2, xyz, scale, half in candidates:
            if best is None or d2 < best:
                best = d2
                upper = _ceil_root(best)
                witnesses.clear()
            if d2 == best:
                point = tuple(F(z, scale) for z in xyz)
                u = (point[0] - x[i] * ratio) / ((x[i + 1] - x[i]) * ratio)
                v = (point[1] - y[j] * ratio) / ((y[j + 1] - y[j]) * ratio)
                face = 2 * (j * (field.cols - 1) + i) + half if linear else -1
                witnesses[j, i, face, point] = Site(
                    (j, i),
                    tuple(map(float, _weights(u, v, linear))),
                    tuple(float(z / unit) for z in point),
                    face,
                )
        lower = min(c[0] for c in candidates)
        if lower <= upper:
            heappush(queue, (lower, work, i, j, points, factor))

    def reach(axis, q):
        first = bisect_left(axis, (q - upper) // ratio) - 1
        last = bisect_right(axis, (q + upper) // ratio)
        return range(max(0, first), min(len(axis) - 1, last))

    try:
        for j in reach(y, p[1]):
            for i in reach(x, p[0]):
                visited += 1
                points = patch(i, j)
                if (
                    sum(
                        max(0, min(axis) - q, q - max(axis)) ** 2
                        for axis, q in zip(zip(*points), p)
                    )
                    > upper * upper
                ):
                    continue
                visit(i, j, points, 1)
        limit = max(1, int(F(float(tol)) * unit))
        while upper - queue[0][0] > limit:
            _, _, i, j, points, factor = heappop(queue)
            for child in _split(points):
                visit(i, j, child, 4 * factor)
    except OverflowError:
        return Gap("unknown", -radius, np.inf, side, (), (), False, visited, work)
    # Optional exact state for bounding locations, including every surviving patch.
    if certificate is not None:
        certificate.update(
            center=p,
            unit=unit,
            upper=upper,
            best=best,
            regions=[
                (points, factor)
                for lower, _, _, _, points, factor in queue
                if lower <= upper
            ],
            tied_points={k[-1] for k in witnesses},
        )
    low = queue[0][0]
    sites = tuple(witnesses[k] for k in sorted(witnesses))
    # Multiple incident faces at the same point share a separation axis.
    # For curved patches require a single surviving cell and strict convexity
    # of squared distance on it before publishing a unique normal.
    unique = len({k[-1] for k in witnesses}) == 1
    possible = {(j, i) for lower, _, i, j, _, _ in queue if lower <= upper}
    if not linear:
        if len(possible) > 1:
            unique &= all(
                a[2] - b[2] - c[2] + d[2] == 0
                for j, i in possible
                for a, b, c, d in [patch(i, j)]
            )
        else:
            j, i = next(iter(possible))
            a, b, c, d = patch(i, j)
            unique &= abs(a[2] - b[2] - c[2] + d[2]) * max(
                abs(z[2] - p[2]) for z in (a, b, c, d)
            ) < (b[0] - a[0]) * (c[1] - a[1])
    axis = row[:3].astype(float) - sites[0].point
    valid = bool(unique and low > 0 and np.linalg.norm(axis) > 0)
    normal = tuple(axis / np.linalg.norm(axis)) if valid else ()
    lo = np.nextafter(_interval(low, unit, radius), -np.inf)
    hi = np.nextafter(_interval(upper, unit, radius), np.inf)
    return Gap(
        "bounded",
        lo,
        hi,
        side,
        sites,
        normal,
        valid,
        visited,
        work,
        tuple(sorted(possible)),
    )


def _cast(field, row, linear, budget):
    x, y = field.axes
    o, p, z, dx, dy, dz, start, stop = map(F, map(float, row))
    visited = side = 0
    for a, b, (i, j) in _partition((x, y), (o, p), (dx, dy), start, stop):
        if visited == budget:
            return Ray("unknown", visited=visited, start_side=side)
        visited += 1

        def local(t):
            return (o + t * dx - x[i]) / (x[i + 1] - x[i]), (p + t * dy - y[j]) / (
                y[j + 1] - y[j]
            )

        heights = field.corners(i, j)

        def residual(t):
            return (
                z
                + t * dz
                - sum(h * w for h, w in zip(heights, _weights(*local(t), linear)))
            )

        if visited == 1:
            v = residual(a)
            side = (v > 0) - (v < 0)
        times = [a, b]
        if linear:
            l0, l1 = sum(local(a)) - 1, sum(local(b)) - 1
            if l0 * l1 < 0:
                times.insert(1, a + (b - a) * l0 / (l0 - l1))
        for left, right in zip(times, times[1:]):
            r0, r1, mid = residual(left), residual(right), residual((left + right) / 2)
            c = 2 * (r0 + r1 - 2 * mid)
            coeff = (r0, r1 - r0 - c, c)
            scale = lcm(*(v.denominator for v in coeff))
            poly = tuple(int(s * scale) for s in coeff) + (0,)
            if not any(poly):
                root = F(0)
                kind = "level" if right > left else "endpoint"
            else:
                try:
                    bracket = next(_roots(poly), None)
                except ArithmeticError:
                    return Ray("unknown", visited=visited, start_side=side)
                if bracket is None:
                    continue
                root = sum(bracket) / 2
                kind = "cross"
                if root == 0 or root == 1:
                    kind = "boundary"
                elif poly[1] + 2 * root * poly[2] == 0:
                    kind = "touch"
            t = left + root * (right - left)
            u, v = local(t)
            face = 2 * (j * (field.cols - 1) + i) + int(u + v > 1) if linear else -1
            return Ray(
                kind,
                float(t),
                (j, i),
                tuple(map(float, _weights(u, v, linear))),
                face,
                visited,
                side,
            )
    return Ray("miss", visited=visited, start_side=side)


@ti.func
def _ordered(x):
    # Compare the stored f32 values, including neighbors of zero on FTZ devices.
    bits = ti.bit_cast(x, ti.i32)
    if bits < 0:
        bits = -1 - (bits + 2147483647)
    return bits


@ti.data_oriented
class Heightfield:
    """Rows increase with y. Mesh and patches share the stored f32 knots."""

    def __init__(self, heights, x_range, y_range, *, base=0.0):
        if not has_f64() or ti.cfg.fast_math:
            raise RuntimeError("requires native f64 with fast_math=False")
        h = np.asarray(heights)
        if h.ndim != 2 or min(h.shape) < 2 or h.dtype != np.float32 or h.size >= 2**29:
            raise ValueError("expected a rectangular f32 node grid")
        self.rows, self.cols = h.shape
        if (
            np.shape(base) != ()
            or np.shape(x_range) != (2,)
            or np.shape(y_range) != (2,)
        ):
            raise ValueError("expected scalar base and two axis intervals")
        x = np.linspace(*x_range, self.cols, dtype="f")
        y = np.linspace(*y_range, self.rows, dtype="f")
        h = h + np.float32(base)
        if not np.isfinite(h).all() or any(
            not np.isfinite(a).all() or not (np.diff(a) > 0).all() for a in (x, y)
        ):
            raise ValueError("expected finite heights and increasing stored knots")
        self.axes = tuple(tuple(map(F, map(float, a))) for a in (x, y))
        self.heights = _freeze(h)
        self.vertices = _freeze(
            np.column_stack([a.ravel() for a in (*np.meshgrid(x, y), h)])
        )
        self.unit = max(2**50, _units(self.vertices))
        self.nodes = _ints(self.vertices, self.unit)
        self.xy = tuple(tuple(int(v * self.unit) for v in axis) for axis in self.axes)
        # Signed twist. For any cell the maximum height discrepancy is |twist|/4.
        d = h.astype(float)
        self.delta = _freeze(d[:-1, :-1] - d[:-1, 1:] - d[1:, :-1] + d[1:, 1:])
        a = np.arange(h.size, dtype="i").reshape(h.shape)[:-1, :-1].ravel()
        b, c = a + 1, a + self.cols
        self.triangles = _freeze(
            np.stack([a, b, c, b, c + 1, c], axis=1).reshape(-1, 3)
        )
        self.mesh = ti.Mesh(self.vertices, self.triangles)
        self.surface = self.mesh.faces._with_ray_precision(
            "mixed"
        )._with_contact_precision()
        self.tree = self.surface.build_bvh(self.mesh.positions)
        self._live = True
        self._sample_lock = Lock()
        self._sample_count = 0
        self._sample_buffers = None

    def corners(self, i, j):
        return tuple(
            F(float(self.heights[j + b, i + a]))
            for a, b in ((0, 0), (1, 0), (0, 1), (1, 1))
        )

    def check(self):
        if not self._live:
            raise ValueError("stale terrain")

    def replace(self, *args, **kwargs):
        self.check()
        newer = Heightfield(*args, **kwargs)
        with self._sample_lock:
            self._live = False
            self._sample_buffers = None
        return newer

    def gaps(self, rows, *, linear=False, tolerance=1e-6, budget=4096):
        """Host distance enclosure. Linear selects the tr-bl triangulation."""
        self.check()
        q = _rows(rows, 4)
        if (
            (q[:, 3] < 0).any()
            or not np.isfinite(tolerance)
            or tolerance <= 0
            or index(budget) < 0
        ):
            raise ValueError("invalid radius, tolerance or budget")
        return Batch(
            self, tuple(_sphere(self, r, linear, tolerance, budget) for r in q)
        )

    def first(self, rows, *, linear=False, budget=4096):
        """Host closed segment, including a first coincident level."""
        self.check()
        q = _rows(rows, 8)
        if (
            (q[:, 6] > q[:, 7]).any()
            or not q[:, 3:6].any(axis=1).all()
            or index(budget) < 0
        ):
            raise ValueError("invalid finite rays")
        return Batch(self, tuple(_cast(self, r, linear, budget) for r in q))

    @ti.func
    def _locate(self, x, axis: ti.template(), n, stride):
        lo, hi = 0, n - 1
        while hi - lo > 1:
            k = (lo + hi) // 2
            if _ordered(self.mesh.positions[k * stride][axis]) <= _ordered(x):
                lo = k
            else:
                hi = k
        a = ti.cast(self.mesh.positions[lo * stride][axis], ti.f64)
        b = ti.cast(self.mesh.positions[hi * stride][axis], ti.f64)
        u = (ti.cast(x, ti.f64) - a) / (b - a)
        return (
            lo,
            ti.math.clamp(u, 0.0, 1.0),
            b - a,
            _ordered(self.mesh.positions[lo * stride][axis]) <= _ordered(x)
            and _ordered(x) <= _ordered(self.mesh.positions[hi * stride][axis]),
        )

    @ti.kernel
    def _sample(
        self,
        q: ti.types.ndarray(ti.f32, 2),
        out: ti.types.ndarray(ti.f64, 2),
        linear: ti.template(),
    ):
        for k in range(q.shape[0]):
            i, u, dx, okx = self._locate(q[k, 0], 0, self.cols, 1)
            j, v, dy, oky = self._locate(q[k, 1], 1, self.rows, self.cols)
            a = j * self.cols + i
            z = ti.Vector(
                [
                    ti.cast(self.mesh.positions[a + offset][2], ti.f64)
                    for offset in ti.static((0, 1, self.cols, self.cols + 1))
                ]
            )
            w = ti.Vector([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v])
            du = (z[1] - z[0]) * (1 - v) + (z[3] - z[2]) * v
            dv = (z[2] - z[0]) * (1 - u) + (z[3] - z[1]) * u
            face = -1
            if ti.static(linear):
                face = 2 * (j * (self.cols - 1) + i)
                if u + v <= 1:
                    w = ti.Vector([1 - u - v, u, v, ti.f64(0.0)])
                    du, dv = z[1] - z[0], z[2] - z[0]
                else:
                    face += 1
                    w = ti.Vector([ti.f64(0.0), 1 - v, 1 - u, u + v - 1])
                    du, dv = z[3] - z[2], z[3] - z[1]
            out[0, k], out[1, k], out[2, k] = w.dot(z), du / dx, dv / dy
            out[3, k], out[4, k], out[5, k], out[6, k] = (
                j,
                i,
                face,
                ti.cast(okx and oky, ti.i32),
            )
            for m in ti.static(range(4)):
                out[m + 7, k] = w[m]

    def _sample_host(self, q, linear):
        # Adjacent GPU threads write adjacent values for each component.
        shape = (11, len(q))
        if ti.cfg.arch == ti.cuda:
            # Use the same device argument types for one-off and recurring
            # batches. Only retain storage once the same size recurs.
            with self._sample_lock:
                self.check()
                repeated = self._sample_count == len(q)
                if not repeated:
                    self._sample_buffers = None
                buffers = self._sample_buffers
                if buffers is None:
                    # The full upload and the eleven stores per point in
                    # _sample initialize both arrays before their first read.
                    buffers = (
                        ScalarNdarray._private_scratch_storage(ti.f32, q.shape),
                        ScalarNdarray._private_scratch_storage(ti.f64, shape),
                    )
                points, values = buffers
                points.from_numpy(q)
                self._sample(points, values, linear)
                out = values.to_numpy()
                self._sample_count = len(q)
                if repeated:
                    self._sample_buffers = buffers
                return out
        out = np.empty(shape)
        self._sample(q, out, linear)
        return out

    def sample(self, rows, *, linear=False, clamp=False):
        self.check()
        q = _rows(rows, 2)
        out = self._sample_host(q, linear).T
        covered = out[:, 6] != 0
        if not clamp:
            out[~covered, :3] = np.nan
            out[~covered, 7:] = np.nan
            out[~covered, 3:6] = -1
        return Batch(
            self,
            dict(
                height=out[:, 0],
                gradient=out[:, 1:3],
                cell=out[:, 3:5].astype("i", order="C"),
                face=out[:, 5].astype("i"),
                covered=covered,
                weights=out[:, 7:],
            ),
        )

    @ti.kernel
    def _query(
        self,
        q: ti.types.ndarray(ti.f32, 2),
        out: ti.types.ndarray(ti.f64, 2),
        ray: ti.template(),
        scan: ti.template(),
    ):
        for k in range(q.shape[0]):
            p = ti.Vector([q[k, j] for j in ti.static(range(3))])
            pos = ti.Vector.zero(ti.f64, 3)
            face = -1
            weights = ti.math.vec3(0.0)
            value = ti.f64(ti.math.inf)
            leaves = 0
            if ti.static(ray):
                d = ti.Vector([q[k, j + 3] for j in ti.static(range(3))])
                hit, _, leaves = self.tree._walk(
                    p,
                    self.mesh.positions,
                    _ray_hit(q[k, 7]),
                    True,
                    d,
                    q[k, 6],
                    False,
                    True,
                )
                face, weights = hit.face, hit.weights
                if face >= 0:
                    value = ti.cast(hit.t, ti.f64)
                    pos = ti.cast(p, ti.f64) + value * ti.cast(d, ti.f64)
            else:
                if ti.static(scan):
                    hit = self.surface.closest_point(p, self.mesh.positions)
                    leaves = self.surface.count
                    face, weights = hit.face, hit.weights
                    pos = ti.cast(hit.point, ti.f64)
                    value = ti.sqrt(ti.cast(hit.distance_squared, ti.f64)) - ti.cast(
                        q[k, 3], ti.f64
                    )
                else:
                    hit, _, leaves = self.tree._walk(
                        p,
                        self.mesh.positions,
                        _empty_hit(-1.0, True),
                        False,
                        p,
                        0.0,
                        False,
                        True,
                    )
                    face, weights = hit.face, hit.weights
                    pos = ti.cast(hit.point, ti.f64)
                    value = ti.sqrt(ti.cast(hit.distance_squared, ti.f64)) - ti.cast(
                        q[k, 3], ti.f64
                    )
            out[k, 0], out[k, 1], out[k, 2] = face, value, leaves
            for j in ti.static(range(3)):
                out[k, j + 3], out[k, j + 6] = pos[j], weights[j]

    def triangles_on_device(self, rows, *, ray=False, scan=False):
        """Accelerated triangle estimates. Use first/gaps for strict decisions."""
        self.check()
        q = _rows(rows, 8 if ray else 4)
        if ray:
            if scan or (q[:, 6] > q[:, 7]).any() or not q[:, 3:6].any(axis=1).all():
                raise ValueError("invalid ray or unsupported scan")
        elif (q[:, 3] < 0).any():
            raise ValueError("negative radius")
        out = np.empty((len(q), 9))
        self._query(q, out, ray, scan)
        face = out[:, 0].astype("i")
        j, i = np.divmod(face // 2, self.cols - 1)
        cell = np.column_stack((j, i))
        cell[face < 0] = -1
        return Batch(
            self,
            dict(
                face=face,
                cell=cell,
                value=out[:, 1],
                leaves=out[:, 2].astype("i"),
                point=out[:, 3:6],
                weights=out[:, 6:],
            ),
        )
