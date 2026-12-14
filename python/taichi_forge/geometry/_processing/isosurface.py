"""Internal piecewise-linear contours of XYZ node samples. No implicit exterior."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import permutations
from operator import index

import numpy as np

import taichi_forge as ti

from .._core.topology import SurfaceTopology

_CORNERS = np.indices((2, 2, 2)).reshape(3, -1).T
_TETS = np.array([[0, i, i + j, 7] for i, j, k in permutations((4, 2, 1))])


def _shape(shape):
    shape = tuple(map(index, shape))
    if (
        len(shape) != 3
        or min(shape) < 2
        or max(shape) > 2**24
        or np.prod(shape, dtype=object) >= 2**31
    ):
        raise ValueError("expected an XYZ node grid addressable by i32")
    return shape


def _xyz(x):
    return np.column_stack(x).astype(np.int32)


def _axes(shape, first, spacing):
    first = np.broadcast_to(np.asarray(first, "f"), 3)
    spacing = np.broadcast_to(np.asarray(spacing, "f"), 3)
    axes = tuple(
        a + np.arange(n, dtype="f") * h for n, a, h in zip(shape, first, spacing)
    )
    if any(not np.isfinite(x).all() or not (np.diff(x) > 0).all() for x in axes):
        raise ValueError("expected finite, strictly increasing f32 samples")
    return axes


def _points(axes, ijk):
    return np.column_stack([a[ijk[:, i]] for i, a in enumerate(axes)]).astype(float)


@lru_cache(maxsize=1)
def _cases():
    # Oriented section polygons for a positively oriented reference simplex.
    vertices = np.vstack([np.zeros(3), np.eye(3)])
    counts = np.zeros(16, "i")
    table = np.zeros((16, 2, 3, 2), "i")
    for mask in range(1, 15):
        hi = [k for k in range(4) if mask & (1 << k)]
        lo = [k for k in range(4) if k not in hi]
        edges = [(u, v) for u in hi for v in lo]
        if len(edges) == 4:
            edges[2], edges[3] = edges[3], edges[2]
        for j in range(len(edges) - 2):
            tri = np.array([edges[0], edges[j + 1], edges[j + 2]])
            a, b, c = vertices[tri].mean(1)
            if np.cross(b - a, c - a) @ (vertices[lo[0]] - vertices[hi[0]]) < 0:
                tri = tri[::-1]
            table[mask, j] = tri
            counts[mask] += 1
    return counts, table


@dataclass(frozen=True)
class Contour:
    positions: np.ndarray
    faces: np.ndarray
    cells: np.ndarray
    tetrahedra: np.ndarray
    nodes: np.ndarray
    fraction: np.ndarray
    unresolved: np.ndarray
    invalid_count: int
    visited: int
    shape: tuple

    def interpolate(self, values):
        """Interpolate scalar or vector node attributes in the same snapshot."""
        a = np.asarray(values)
        if a.shape[:3] != self.shape:
            raise ValueError("node shape mismatch")
        v = a.reshape((-1,) + a.shape[3:])[self.nodes]
        t = self.fraction.reshape((-1,) + (1,) * (a.ndim - 3))
        return (1 - t) * v[:, 0] + t * v[:, 1]

    def mesh(self):
        """Fresh device storage. Do not reuse connectivity from a previous frame."""
        if len(self.unresolved):
            raise ValueError("unresolved threshold cells; inspect the partial snapshot")
        return ti.Mesh(self.positions, self.faces) if len(self.faces) else None

    def topology(self):
        return (
            SurfaceTopology(len(self.positions), self.faces)
            if len(self.faces)
            else None
        )


def _candidates(grid, level, valid, block_size, reverse):
    # Blocks own lower cell corners. Adjacent blocks read a common node halo.
    extent = np.array(grid.shape) - 1
    size = max(extent) if block_size is None else index(block_size)
    if size < 1:
        raise ValueError("positive block size required")
    blocks = list(np.ndindex(tuple((extent + size - 1) // size)))
    chunks = []
    invalid = visited = 0
    for block in reversed(blocks) if reverse else blocks:
        start = np.array(block) * size
        stop = np.minimum(start + size, extent)
        region = tuple(slice(i, j + 1) for i, j in zip(start, stop))
        g = grid[region]
        ok = valid[region]
        if ok.all() and (g.min() > level or g.max() < level):
            continue
        visited += int(np.prod(stop - start))
        good = np.ones(tuple(stop - start), bool)
        low = np.zeros_like(good)
        high = np.zeros_like(good)
        for delta in _CORNERS:
            s = tuple(slice(i, None if i else -1) for i in delta)
            good &= ok[s]
            low |= g[s] <= level
            high |= g[s] >= level
        invalid += good.size - int(good.sum())
        cells = np.nonzero(good & low & high)
        if len(cells[0]):
            chunks.append(
                np.ravel_multi_index(tuple(i + j for i, j in zip(cells, start)), extent)
            )
    return (
        np.sort(np.concatenate(chunks)) if chunks else np.empty(0, "i"),
        invalid,
        visited,
    )


def _emit(grid, axes, level, inside_high, capacity, ids, invalid, visited):
    shape = grid.shape
    size = np.array(shape) - 1
    xyz = _xyz(np.unravel_index(ids, size))
    flat = grid.ravel()
    strides = np.array([shape[1] * shape[2], shape[2], 1])
    corners = (xyz @ strides)[:, None] + (_CORNERS @ strides)
    # One exact knot has a unique global key. Do not triangulate threshold
    # edges, faces or plateaus by an arbitrary side convention.
    equal = flat[corners] == level
    uncertain = equal.sum(1) > 1
    unresolved = xyz[uncertain]
    xyz, corners = xyz[~uncertain], corners[~uncertain]
    tets = corners[:, _TETS].reshape(-1, 4)
    code = (flat[tets] >= level) @ np.array([1, 2, 4, 8])
    counts, table = _cases()
    count = counts[code]
    row = np.repeat(np.arange(len(code)), count)
    second = np.arange(len(row)) - (np.cumsum(count) - count)[row]
    local = table[code[row], second]
    edges = tets[row[:, None, None], local]
    # The high endpoint is always first before canonicalization.
    edges[:, :, 1] = np.where(
        flat[edges[:, :, 0]] == level, edges[:, :, 0], edges[:, :, 1]
    )
    edges.sort(axis=2)
    # Packed endpoint pairs need up to 62 bits even with i32 node IDs.
    keys = edges[:, :, 0].astype(np.int64) * grid.size + edges[:, :, 1]
    keep = (keys != np.roll(keys, 1, axis=1)).all(1)
    row = row[keep]
    unique, inverse = np.unique(keys[keep].ravel(), return_inverse=True)
    if capacity is not None:
        nv, nf = map(index, capacity)
        if len(unique) > nv or len(row) > nf:
            raise OverflowError(f"need {len(unique)} vertices and {len(row)} triangles")
    nodes = np.column_stack(divmod(unique, np.int64(grid.size))).astype("i")
    values = flat[nodes].astype(float)
    denom = values[:, 1] - values[:, 0]
    t = np.divide(
        float(level) - values[:, 0], denom, out=np.zeros_like(denom), where=denom != 0
    )
    pos = _points(axes, _xyz(np.unravel_index(nodes.ravel(), shape))).reshape(-1, 2, 3)
    points = ((1 - t[:, None]) * pos[:, 0] + t[:, None] * pos[:, 1]).astype("f")
    faces = inverse.reshape(-1, 3).astype("i")
    tet = row % 6
    negative = np.linalg.det(_CORNERS[_TETS[:, 1:]]) < 0
    flip = negative[tet] ^ (not inside_high)
    faces[flip] = faces[flip, ::-1]
    a, b, c = points[faces].astype(float).transpose(1, 0, 2)
    if len(np.unique(points, axis=0)) != len(points):
        raise ArithmeticError(
            "distinct intersections coincide in f32; no approximate weld"
        )
    if (np.cross(b - a, c - a) == 0).all(1).any():
        raise ArithmeticError("f32 collapsed a triangle; rescale or recenter")
    return Contour(
        points,
        faces,
        xyz[row // 6],
        tet.astype("i"),
        nodes,
        t,
        unresolved,
        invalid,
        visited,
        shape,
    )


def extract(
    values,
    first,
    spacing,
    level=0.0,
    *,
    inside_high=True,
    mask=None,
    block_size=None,
    reverse=False,
    capacity=None,
    scan=None,
):
    """Count, then publish one host snapshot. A nonzero mask marks valid nodes.

    inside_high orients normals towards decreasing values. A count overflow
    or loss of representability raises before constructing a device Mesh.
    """
    grid = np.asarray(values, dtype="f", order="C")
    axes = _axes(_shape(grid.shape), first, spacing)
    level = np.float32(level)
    if not np.isfinite(level):
        raise ValueError("expected a finite f32 level")
    valid = np.isfinite(grid)
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != grid.shape or mask.dtype.kind not in "biu":
            raise ValueError("expected an integer or boolean node mask")
        valid &= mask != 0
    if scan is None:
        ids, invalid, visited = _candidates(grid, level, valid, block_size, reverse)
    else:
        if block_size is not None or reverse:
            raise ValueError("choose either host blocks or dense device scan")
        ids, invalid = scan.collect(grid, level, valid)
        visited = scan.count
    return _emit(grid, axes, level, inside_high, capacity, ids, invalid, visited)


@ti.data_oriented
class CellScan:
    """Optional dense device classification. Copy compact cell IDs back for host assembly."""

    def __init__(self, shape):
        self.shape = _shape(shape)
        self.count = int(np.prod(np.array(shape) - 1))
        self.offset = ti.field(ti.i32, self.count + 1)
        self.scan = ti.algorithms.PrefixSumExecutor(self.count + 1)
        self.invalid = ti.field(ti.i32, ())

    @ti.kernel
    def _classify(
        self,
        x: ti.types.ndarray(ti.f32, 3),
        valid: ti.types.ndarray(ti.i32, 3),
        level: ti.f32,
    ):
        self.invalid[None] = 0
        self.offset[0] = 0
        for i in range(self.count):
            ny, nz = self.shape[1] - 1, self.shape[2] - 1
            a, b, c = i // (ny * nz), i // nz % ny, i % nz
            good, low, high = 1, 0, 0
            for u, v, w in ti.static(ti.ndrange(2, 2, 2)):
                value = x[a + u, b + v, c + w]
                good &= valid[a + u, b + v, c + w]
                low |= ti.cast(value <= level, ti.i32)
                high |= ti.cast(value >= level, ti.i32)
            self.invalid[None] += 1 - good
            self.offset[i + 1] = good & low & high

    @ti.kernel
    def _compact(self, out: ti.types.ndarray(ti.i32, 1)):
        for i in range(self.count):
            if self.offset[i + 1] > self.offset[i]:
                out[self.offset[i]] = i

    def collect(self, grid, level, valid):
        if grid.shape != self.shape:
            raise ValueError("scan shape mismatch")
        self._classify(grid, valid.astype("i"), level)
        self.scan.run(self.offset)
        out = np.empty(self.offset[self.count], "i")
        if len(out):
            self._compact(out)
        return out, int(self.invalid[None])


def face_segments(values, level=0.0):
    """Independent bilinear contour on one cyclically ordered face.

    Segment endpoints are edge numbers (i joins corner i to i+1).
    None denotes a threshold corner or exact saddle. This decides only
    the face trace, never the connection through the volume.
    """
    a = np.asarray(values, "f")
    level = np.float32(level)
    if a.shape != (4,) or not np.isfinite(a).all() or not np.isfinite(level):
        raise ValueError("expected four finite values")
    u = [Fraction(float(x)) - Fraction(float(level)) for x in a]
    if not all(u):
        return None
    edges = [i for i in range(4) if u[i] * u[(i + 1) % 4] < 0]
    if len(edges) < 4:
        return (tuple(edges),) if edges else ()
    det = u[0] * u[2] - u[1] * u[3]
    if not det:
        return None
    return ((0, 1), (2, 3)) if det > 0 else ((3, 0), (1, 2))
