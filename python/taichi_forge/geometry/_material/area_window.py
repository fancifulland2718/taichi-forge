"""Private, fixed reference P1 surface integrals on a rectangular window."""

from fractions import Fraction as F
from math import ceil, floor
from operator import index

import numpy as np

import taichi_forge as ti

from .._core.capabilities import has_f64
from .._core.host import _freeze
from .._core.storage import _field, _vector_table
from .._core.support import interpolate, scatter_add


def _vec(x):
    return tuple(F(float(z)) for z in x)


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _clip(poly, k, bound, side):
    if not poly:
        return []
    out = []
    a = poly[-1]
    da = side * (a[k] - bound)
    for b in poly:
        db = side * (b[k] - bound)
        if da * db < 0:
            t = da / (da - db)
            out.append(tuple(x + t * (y - x) for x, y in zip(a, b)))
        if db >= 0:
            out.append(b)
        a, da = b, db
    return out


def _overlap(p, q):
    # Both polygons are convex and CCW. A shared edge or point is legal.
    for a, b in ((p, q), (q, p)):
        for i, x in enumerate(a):
            if all(_cross(a[i - 1], x, y) <= 0 for y in b):
                return False
    return True


def _project(x, origin, axes, size, shape):
    center = _vec(origin)
    u, v = map(_vec, axes)
    sx, sy = _vec(size)
    h, w = shape
    points = []
    for row in x:
        delta = [a - b for a, b in zip(_vec(row), center)]
        col = (sum(r * s for r, s in zip(u, delta)) / sx + F(1, 2)) * w
        line = (F(1, 2) - sum(r * s for r, s in zip(v, delta)) / sy) * h
        points.append((col, line))
    return points, sx * sy / (w * h)


def _build(points, ids, h, w, cell_area, budget):
    # Clip in cell units, carrying barycentrics along every new vertex.
    occupied = {}
    for f, tri in enumerate(ids):
        base = [
            (*points[node], int(j == 0), int(j == 1), int(j == 2))
            for j, node in enumerate(tri)
        ]
        sign = _cross(*base)
        if not sign:
            raise ValueError("degenerate projection")
        if sign < 0:
            base.reverse()
        _, y = zip(*(p[:2] for p in base))
        for i in range(max(0, floor(min(y))), min(h, ceil(max(y)))):
            strip = _clip(_clip(base, 1, i, 1), 1, i + 1, -1)
            if not strip:
                continue
            xs = [v[0] for v in strip]
            for j in range(max(0, floor(min(xs))), min(w, ceil(max(xs)))):
                budget -= 1
                if budget < 0:
                    raise OverflowError("unresolved clipping budget")
                poly = _clip(_clip(strip, 0, j, 1), 0, j + 1, -1)
                parts = []
                weights = [F(0)] * 3
                for k in range(2, len(poly)):
                    t = (poly[0], poly[k - 1], poly[k])
                    area = _cross(*t) * cell_area / 2
                    if area:
                        for m in range(3):
                            weights[m] += area * sum(p[m + 2] for p in t) / 3
                        parts.append((area, [p[2:] for p in t]))
                if parts:
                    bucket = occupied.setdefault(i * w + j, [])
                    budget -= len(bucket)
                    if budget < 0:
                        raise OverflowError("unresolved single-layer check")
                    if any(_overlap(poly, prev[1]) for prev in bucket):
                        raise ValueError("overlapping projected layers")
                    bucket.append((f, poly, weights, parts))
    return occupied


def _float(values):
    a = np.asarray(values, float)
    b = a.astype("f")
    if not np.isfinite(b).all() or ((a != 0) & (abs(b) < np.finfo("f").tiny)).any():
        raise OverflowError("unresolved f32 coefficient")
    return b


def _upload(data, n, kind=ti.f32):
    x = np.asarray(data, "d" if kind == ti.f64 else "f").reshape(-1, n)
    field = ti.Vector.field(n, kind, shape=max(len(x), 1))
    if len(x):
        field.from_numpy(x)
    return field


@ti.func
def _positive_mean(d):
    # Integrate the positive part on one fan triangle. Sort the heights
    # and use ratios on the two crossing edges. Avoid subtracting a
    # nearly equal negative contribution from the signed integral.
    a, b, c = d[0], d[1], d[2]
    a, b = ti.max(a, b), ti.min(a, b)
    b, c = ti.max(b, c), ti.min(b, c)
    a, b = ti.max(a, b), ti.min(a, b)
    result = ti.f64(0.0)
    if c >= 0:
        result = (a + b + c) / 3
    elif a > 0:
        if b <= 0:
            result = a / 3 * (a / (a - b)) * (a / (a - c))
        else:
            result = ((a + b) * (b / (b - c)) + a * (-c / (b - c)) * (a / (a - c))) / 3
    return result


@ti.data_oriented
class AreaWindow:
    """One static reference chart over the selected WorldSurface faces.

    Reference positions are indexed by physical storage row. Optional
    stitch maps physical rows to their physical owner. v holds the vector
    field to integrate. out receives additive loads. No mesh is welded.
    """

    def __init__(
        self,
        view,
        reference,
        size,
        shape,
        *,
        center=(0, 0, 0),
        axes=((1, 0, 0), (0, 1, 0)),
        stitch=None,
        budget=1000000,
    ):
        if not has_f64() or ti.cfg.fast_math:
            raise RuntimeError("requires native f64 with fast_math=False")
        h, w = map(index, shape)
        budget = index(budget)
        if min(h, w) <= 0:
            raise ValueError("expected positive height and width")
        if h * w > budget or h * w * view.worlds >= 2**31 or budget >= 2**28:
            raise OverflowError("unresolved window capacity")
        x, center, axes, size = [
            np.asarray(a, float) for a in (reference, center, axes, size)
        ]
        if (
            x.shape != (view.n, 3)
            or center.shape != (3,)
            or axes.shape != (2, 3)
            or size.shape != (2,)
            or not all(np.isfinite(a).all() for a in (x, center, axes, size))
            or min(size) <= 0
            or not np.allclose(axes @ axes.T, np.eye(2), atol=1e-12, rtol=0)
        ):
            raise ValueError(
                "expected finite physical points, orthonormal axes and positive size"
            )
        surface = view.surface
        rows = (
            view.rows.to_numpy() if view.subset else np.arange(surface.count, dtype="i")
        )
        ids = surface.vertices.to_numpy()[rows]
        if surface._mapped:
            ids = surface._map.to_numpy()[ids]
        if stitch is not None:
            s = np.asarray(stitch)
            if (
                s.shape != (view.n,)
                or s.dtype.kind not in "iu"
                or s.min() < 0
                or s.max() >= view.n
                or not np.array_equal(s[s], s)
                or not np.array_equal(x[s], x)
            ):
                raise ValueError("stitch requires coincident nodes and direct owners")
            ids = s[ids]
        source = surface.source_face.to_numpy()[rows]
        points, cell = _project(x, center, axes, size, (h, w))
        buckets = _build(points, ids, h, w, cell, budget)
        offsets = [0]
        part_offsets = [0]
        faces, support, weights, parts, areas = [], [], [], [], []
        coverage = []
        for c in range(h * w):
            covered = F(0)
            for f, _, weight, fan in buckets.get(c, ()):
                faces.append(source[f])
                support.append(ids[f])
                weights.append(weight)
                covered += sum(weight)
                for area, bary in fan:
                    parts.extend(bary)
                    areas.append(area)
                part_offsets.append(len(areas))
            offsets.append(len(faces))
            coverage.append(covered)
        self.view = view
        self.shape = (h, w)
        self.cell_area = float(cell)
        self.covered = _freeze(np.asarray(coverage, float).reshape(h, w))
        self.face = _freeze(np.array(faces, "i"))
        self.offsets = _freeze(np.array(offsets, "i"))
        self.nodes = _freeze(np.asarray(support, "i").reshape(-1, 3))
        self.weights = _freeze(np.asarray(weights, float).reshape(-1, 3))
        self.area = _freeze(self.weights.sum(1))
        self.count = len(faces)
        self.parts = len(areas)
        # Tiny corner overlaps can be far below f32 even for ordinary
        # metric windows. Keep area separate from dimensionless P1 rows.
        scales = np.array([self.cell_area, *areas], float)
        if not np.isfinite(scales).all() or (scales < np.finfo(float).tiny).any():
            raise OverflowError("unresolved overlap area")
        coeff = _float(self.weights / self.area[:, None])
        self._scale = ti.field(ti.f64, shape=max(1, self.count))
        if faces:
            self._scale.from_numpy(self.area)
        self._offset = _field(self.offsets)
        self._part = _field(part_offsets)
        self._ids = _field(self.nodes if faces else np.zeros((1, 3), "i"))
        self._weight = _upload(coeff, 3)
        self._corners = _upload(parts, 3, ti.f64)
        self._area = ti.field(ti.f64, shape=max(1, len(areas)))
        if areas:
            self._area.from_numpy(np.array(areas, "d"))
        dims = (view.worlds, h, w)
        self.integral = ti.Vector.field(3, ti.f64, shape=dims)
        self.positive = ti.field(ti.f64, shape=dims)
        self._live = True
        self._ready = False

    def replace(self, *args, **kwargs):
        """Explicit reference or window change. Failed replacement also retires this table."""
        self._live = False
        return AreaWindow(self.view, *args, **kwargs)

    @ti.kernel
    def _invalid(self, seed: ti.template()) -> ti.i32:
        invalid = 0
        for w in range(self.view.worlds):
            if not self.view.active(w):
                ti.atomic_or(invalid, 1)
        for i in ti.grouped(seed):
            if not (ti.abs(seed[i]) < ti.math.inf).all():
                ti.atomic_or(invalid, 1)
        return invalid

    def _check(self, field):
        if not self._live:
            raise ValueError("stale area table")
        if self._invalid(field):
            raise ValueError("inactive world or nonfinite input")

    @ti.kernel
    def _forward(self, direction: ti.math.vec3):
        for w, i, j in self.integral:
            cell = i * self.shape[1] + j
            value = ti.Vector.zero(ti.f64, 3)
            pos = ti.f64(0.0)
            for k in range(self._offset[cell], self._offset[cell + 1]):
                ids = self._ids[k]
                value += self._scale[k] * ti.cast(
                    interpolate(ids, self._weight[k], self.view.v, self.view, w), ti.f64
                )
                d = ti.Vector.zero(ti.f64, 3)
                for a in ti.static(range(3)):
                    d[a] = ti.cast(self.view.v[self.view.row(w, ids[a])], ti.f64).dot(
                        ti.cast(direction, ti.f64)
                    )
                if d.min() >= 0:
                    pos += self._scale[k] * d.dot(ti.cast(self._weight[k], ti.f64))
                elif d.max() > 0:
                    for s in range(self._part[k], self._part[k + 1]):
                        heights = ti.Vector(
                            [
                                self._corners[3 * s + a].dot(d)
                                for a in ti.static(range(3))
                            ]
                        )
                        pos += self._area[s] * _positive_mean(heights)
            self.integral[w, i, j] = value
            self.positive[w, i, j] = pos

    def forward(self, direction=(0, 0, 1)):
        """Overwrite vector integral and integral of max(direction dot v, 0)."""
        self._ready = False
        n = np.asarray(direction, "f")
        if n.shape != (3,) or not np.isfinite(n).all():
            raise ValueError("expected a finite direction")
        self._check(self.view.v)
        self._forward(n)
        self._ready = True

    def averages(self, *, positive=False):
        """Host readback. Return full cell and covered means, NaN on empty support."""
        if not self._live or not self._ready:
            raise ValueError("missing or stale window result")
        a = (
            self.positive.to_numpy()
            if positive
            else self.integral.to_numpy().astype(float)
        )
        area = self.covered if positive else self.covered[..., None]
        return a / self.cell_area, np.divide(
            a, area, out=np.full_like(a, np.nan), where=area > 0
        )

    @ti.kernel
    def _transpose(self, pressure: ti.template()):
        for w, i, j in self.integral:
            c = i * self.shape[1] + j
            for k in range(self._offset[c], self._offset[c + 1]):
                force = ti.cast(
                    self._scale[k] * ti.cast(pressure[w, i, j], ti.f64), ti.f32
                )
                scatter_add(self._ids[k], self._weight[k], force, self.view.out, self.view, w)

    def transpose_add(self, pressure):
        """Add W^T times a piecewise constant vector density to physical rows."""
        _vector_table(pressure)
        if not isinstance(pressure, ti.Field) or pressure.shape != self.integral.shape:
            raise ValueError("expected a vec3f field with world, row and column axes")
        self._check(pressure)
        self._transpose(pressure)
