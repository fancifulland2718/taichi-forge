"""Private, bounded display tessellation of one finite height snapshot."""

from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd
from operator import index

import numpy as np

from .._core.integer import _ints, _units
from .heightfield import _weights
from .._core.host import _budget, _freeze


@dataclass(frozen=True)
class Mapping:
    cell: tuple
    uv: tuple
    weights: tuple
    interpolated: tuple
    height: float


@dataclass(frozen=True)
class Display:
    owner: object
    vertices: np.ndarray
    triangles: np.ndarray
    normals: np.ndarray
    cells: np.ndarray
    divisions: np.ndarray
    error: float
    transitions: int
    nbytes: int

    def check(self):
        self.owner.check()
        return self

    def source(self, face, barycentric):
        """Source coordinates at the displayed XY, plus linearly blended weights."""
        self.check()
        k = index(face)
        w = np.asarray(barycentric, float)
        if (
            not 0 <= k < len(self.triangles)
            or w.shape != (3,)
            or not np.isfinite(w).all()
            or w.min() < 0
            or abs(w.sum() - 1) > 1.0e-6
        ):
            raise ValueError("invalid triangle sample")
        w = w / w.sum()
        j, i = self.cells[k]
        x, y = self.owner.axes
        local = (
            self.vertices[self.triangles[k], :2].astype(float)
            - [float(x[i]), float(y[j])]
        ) / [float(x[i + 1] - x[i]), float(y[j + 1] - y[j])]
        uv = tuple(w @ local)
        weights = _weights(*uv, False)
        mixed = w @ np.array([_weights(u, v, False) for u, v in local])
        height = np.dot(
            weights, self.owner.heights[j : j + 2, i : i + 2].astype(float).ravel()
        )
        return Mapping((j, i), uv, weights, tuple(mixed), float(height))


def _counts(n):
    core = 2 * sum(int(v) ** 2 for v in n.flat)
    boundary = sum(int(x) for edge in (n[0], n[-1], n[:, 0], n[:, -1]) for x in edge)
    extra = 0
    for a, b in ((n[:, 1:], n[:, :-1]), (n[1:], n[:-1])):
        # Union of two rational partitions. Each inserted boundary
        # point replaces one incident triangle by two.
        extra += int((a + b - 2 * np.gcd(a, b)).sum(dtype=np.int64))
    faces = core + extra
    return (faces + boundary) // 2 + 1, faces, extra


def _grid(field, n, nv, nf, flip):
    knots = [list(map(float, axis)) for axis in field.axes]
    ids = {}
    vertices = np.empty((nv, 3), "f")
    triangles = np.empty((nf, 3), "i")
    cells = np.empty((nf, 2), "i")
    cursor = 0

    def knot(a, b, k, d):
        g = gcd(k, d)
        k, d = k // g, d // g
        return float(np.float32(((d - k) * a + k * b) / d))

    def vertex(x, y):
        key = (x, y)
        if key not in ids:
            u, v = (x - x0) / (x1 - x0), (y - y0) / (y1 - y0)
            z = (1 - v) * ((1 - u) * a + u * b) + v * ((1 - u) * c + u * d)
            ids[key] = len(ids)
            vertices[ids[key]] = x, y, z
        return ids[key]

    def emit(p, q, r):
        nonlocal cursor
        if splits:
            for first, last, opposite in ((p, q, r), (q, r, p), (r, p, q)):
                parts = splits.get((first, last))
                if parts:
                    start = first
                    for stop in parts:
                        emit(start, stop, opposite)
                        start = stop
                    emit(start, last, opposite)
                    return
        triangles[cursor] = p, q, r
        cells[cursor] = j, i
        cursor += 1

    for j, i in np.ndindex(n.shape):
        x0, x1 = knots[0][i : i + 2]
        y0, y1 = knots[1][j : j + 2]
        a, b, c, d = map(float, field.heights[j : j + 2, i : i + 2].ravel())
        count = int(n[j, i])
        xs = [knot(x0, x1, k, count) for k in range(count + 1)]
        ys = [knot(y0, y1, k, count) for k in range(count + 1)]
        if any(a0 >= a1 for seq in (xs, ys) for a0, a1 in zip(seq, seq[1:])):
            raise ValueError("collapsed display coordinates")
        grid = [[vertex(x, y) for x in xs] for y in ys]
        splits = {}
        for di, dj in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            if not (0 <= i + di < n.shape[1] and 0 <= j + dj < n.shape[0]):
                continue
            other = int(n[j + dj, i + di])
            if count % other == 0:
                continue
            # Parameterize each edge counterclockwise. Insert exactly
            # the neighboring knots absent from this cell's partition.
            if dj < 0:
                side = grid[0]
            elif di > 0:
                side = [line[-1] for line in grid]
            elif dj > 0:
                side = grid[-1][::-1]
            else:
                side = [line[0] for line in reversed(grid)]
            for k in range(1, other):
                left, rem = divmod(k * count, other)
                if not rem:
                    continue
                x = (
                    knot(x0, x1, k if dj < 0 else other - k, other)
                    if dj
                    else (x1 if di > 0 else x0)
                )
                y = (
                    knot(y0, y1, k if di > 0 else other - k, other)
                    if di
                    else (y1 if dj > 0 else y0)
                )
                mid = vertex(x, y)
                edge = (side[left], side[left + 1])
                if mid in edge or (edge in splits and splits[edge][-1] == mid):
                    raise ValueError("collapsed transition")
                splits.setdefault(edge, []).append(mid)
        for lower, upper in zip(grid, grid[1:]):
            for p, q, r, s in zip(lower, lower[1:], upper, upper[1:]):
                if flip:
                    emit(p, q, s)
                    emit(p, s, r)
                else:
                    emit(p, q, r)
                    emit(q, s, r)
    if len(ids) != nv or cursor != nf:
        raise ValueError("incomplete display topology")
    return vertices, triangles, cells


def _certify(field, vertices, triangles, cells):
    # Each triangle is inside one source cell. A bilinear function
    # minus an affine one has no strict interior extremum.
    unit = max(field.unit, _units(vertices))
    scale = unit // field.unit
    pts = _ints(vertices, unit)
    best, den = 0, 1
    last = None
    for ids, cell in zip(triangles, cells):
        j, i = map(int, cell)
        if last != (j, i):
            last = j, i
            k = j * field.cols + i
            x0, y0, z0 = (q * scale for q in field.nodes[k])
            dx = field.nodes[k + 1][0] * scale - x0
            dy = field.nodes[k + field.cols][1] * scale - y0
            b, c, d = (
                field.nodes[k + t][2] * scale - z0
                for t in (1, field.cols, field.cols + 1)
            )
            twist = d - b - c
            area = dx * dy
        edges = []
        for idx in ids:
            x, y, z = pts[idx]
            u, v = x - x0, y - y0
            if not (0 <= u <= dx and 0 <= v <= dy):
                raise ValueError("face outside source cell")
            residual = (z - z0) * area - b * u * dy - c * v * dx - twist * u * v
            edges.append((u, v, residual))
        (u, v, _), (s, t, _), (a, h, _) = edges
        if (s - u) * (h - v) <= (t - v) * (a - u):
            raise ValueError("collapsed or reversed display face")
        for (u, v, r), (s, t, z) in zip(edges, edges[1:] + edges[:1]):
            if abs(r) * den > best * area:
                best, den = abs(r), area
            # Oriented edge residual r + (z-r+k)t - k*t^2.
            k = twist * (s - u) * (t - v)
            g = z - r + k
            if k * g > 0 and abs(g) < 2 * abs(k):
                num = abs(4 * k * r + g * g)
                div = 4 * abs(k) * area
                if num * den > best * div:
                    best, den = num, div
    return F(best, den * unit)


def display(
    field,
    *,
    tolerance=None,
    local=False,
    divisions=1,
    flip=False,
    max_faces=1_000_000,
    max_bytes=64 << 20,
):
    """Build a display mesh. Explicit divisions or a metric target, never a new collider.

    divisions is a positive integer or one integer per source cell.
    max_bytes bounds retained array payload. Temporary builders, external
    render buffers and any downstream BVH are separate costs.
    """
    field.check()
    cap = min(_budget(max_faces), 2**31 - 2)
    memory = _budget(max_bytes)
    # Reject even the coarsest plan before allocating per-cell scratch.
    if (
        2 * field.delta.size > cap
        or 24 * field.heights.size + 44 * field.delta.size > memory
    ):
        raise ValueError("display budget exceeded")
    if tolerance is None:
        requested = np.asarray(divisions)
        if (
            local
            or requested.dtype.kind not in "iu"
            or requested.shape not in ((), field.delta.shape)
            or np.any(requested < 1)
            or np.any(requested > cap)
        ):
            raise ValueError("invalid divisions")
        counts = np.broadcast_to(requested, field.delta.shape).astype(np.int64)
    else:
        if (
            np.ndim(divisions) != 0
            or index(divisions) != 1
            or not np.isfinite(tolerance)
            or tolerance <= 0
        ):
            raise ValueError("invalid display tolerance")
        with np.errstate(over="ignore"):
            levels = np.maximum(
                1, np.ceil(np.sqrt(np.abs(field.delta) / 4 / float(tolerance)))
            )
        if levels.max() > cap:
            raise ValueError("face budget exceeded")
        counts = levels.astype(np.int64)
        if not local:
            counts.fill(counts.max())
    nv, nf, extra = _counts(counts)
    size = 24 * nv + 20 * nf + 4 * counts.size
    if nf > cap or nv > 2**31 - 1 or size > memory:
        raise ValueError("display budget exceeded")
    x, t, cells = _grid(field, counts, nv, nf, flip)
    error = _certify(field, x, t, cells)
    if tolerance is not None and error > F(float(tolerance)):
        raise ValueError("stored mesh misses display tolerance")
    bound = float(error)
    if bound < error:
        bound = np.nextafter(bound, np.inf)
    a, b, c = x[t].astype(float).transpose(1, 0, 2)
    normals = np.zeros_like(x, dtype=float)
    cross = np.cross(b - a, c - a)
    for side in t.T:
        np.add.at(normals, side, cross)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    return Display(
        field,
        *map(_freeze, (x, t, normals.astype("f"), cells, counts.astype("i"))),
        bound,
        extra,
        size,
    )
