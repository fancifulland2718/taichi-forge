"""Portable geometry. Topology preparation happens in Python scope."""

from functools import cached_property as _cached_property

import numpy as _np

import taichi_forge as _ti
from taichi_forge.lang.mesh import Mesh

__all__ = ["Mesh", "closest_point_triangle"]


def _field(values):
    """Upload one dense scalar/vector table. Connectivity is always i32."""
    if _ti.lang.impl.inside_kernel():
        raise _ti.TaichiSyntaxError("Prepare the requested mesh table in Python scope before launching the kernel")
    array = _np.ascontiguousarray(values, dtype=_np.int32)
    if array.ndim == 1:
        result = _ti.field(_ti.i32, shape=len(array))
    else:
        result = _ti.Vector.field(array.shape[1], _ti.i32, shape=len(array))
    result.from_numpy(array)
    return result


def _positions(values, count=None):
    if isinstance(values, (_ti.Field, _ti.Ndarray)):
        vector = isinstance(values, _ti.VectorNdarray) or (isinstance(values, _ti.MatrixField) and values.ndim == 1)
        if not vector or values.n != 3 or values.dtype != _ti.f32 or len(values.shape) != 1:
            raise TypeError("expected a rank-one Field or Ndarray of vec3f")
        values._check_runtime()
        if isinstance(values, _ti.Field) and any(values.snode.ptr.offset):
            raise ValueError("position Fields must be zero-based")
        if values.shape[0] == 0 or (count is not None and values.shape[0] != count):
            raise ValueError("vertex count does not match topology")
        return values

    array = _np.asarray(values, dtype=_np.float32)
    if array.ndim != 2 or array.shape[1] != 3 or not len(array):
        raise ValueError("expected nonempty positions with shape (n, 3)")
    if count is not None and len(array) != count:
        raise ValueError("vertex count does not match topology")
    result = _ti.Vector.field(3, _ti.f32, shape=len(array))
    result.from_numpy(_np.ascontiguousarray(array))
    return result


@_ti.data_oriented
class _Topology:
    def __init__(self, count, elements, vertex_map):
        indices = _np.asarray(elements)
        if indices.ndim != 2 or indices.shape[1] not in (3, 4) or not len(indices):
            raise ValueError("expected nonempty triangles (m, 3) or tetrahedra (m, 4)")
        if indices.dtype.kind not in "iu" or indices.min() < 0 or indices.max() >= count:
            raise ValueError("connectivity must contain integer vertex IDs in [0, n)")
        self.count = count
        self.elements = _np.array(indices, dtype=_np.int32, copy=True)
        if vertex_map is None:
            self.mapping = None
        else:
            mapping = _np.asarray(vertex_map)
            if mapping.dtype.kind not in "iu" or not _np.array_equal(_np.sort(mapping), _np.arange(count)):
                raise ValueError("vertex_map must be a permutation of [0, n)")
            self.mapping = _np.array(mapping, dtype=_np.int32, copy=True)

        # Primary connectivity is immediately usable as mesh.cells[i] in a
        # kernel. Only derived tables require explicit Python preparation.
        self._cells = _field(self.elements) if self.elements.shape[1] == 4 else None
        self._mapped = self.mapping is not None
        if self._mapped and self._cells is not None:
            self._map = self.vertex_map

    @_ti.func
    def cell_indices(self, i):
        ids = self.cells[i]
        if _ti.static(self._mapped):
            for k in _ti.static(range(4)):
                ids[k] = self._map[ids[k]]
        return ids

    @property
    def cells(self):
        if self._cells is None:
            raise ValueError("a triangle mesh has no tetrahedra")
        return self._cells

    @_cached_property
    def vertex_map(self):
        return _field(_np.arange(self.count) if self.mapping is None else self.mapping)

    @_cached_property
    def vertex_cells(self):
        # Stable counting order within each vertex row, including isolated vertices.
        corners = self.elements.ravel()
        counts = _np.bincount(corners, minlength=self.count)
        offsets = _np.r_[0, counts.cumsum()]
        incident = _np.argsort(corners, kind="stable") // self.elements.shape[1]
        return _field(offsets), _field(incident)

    @_cached_property
    def _tet_faces(self):
        # Induced boundary of an oriented simplex. Group by unordered logical
        # triples, never by storage rows or (possibly coincident) coordinates.
        if self.elements.shape[1] != 4:
            raise ValueError("boundary triangles require tetrahedra")
        local = [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]
        oriented = self.elements[:, local].reshape(-1, 3)
        _, first, counts = _np.unique(_np.sort(oriented, axis=1), axis=0, return_index=True, return_counts=True)
        if _np.any(counts > 2):
            raise ValueError("non-manifold face with more than two incident cells")
        return oriented[first], first // 4, counts

    @_cached_property
    def faces(self):
        if self.elements.shape[1] == 3:
            n = len(self.elements)
            return _Surface(self, self.elements, _np.arange(n), _np.full(n, -1))
        vertices, cells, _ = self._tet_faces
        return _Surface(self, vertices, _np.arange(len(vertices)), cells)

    @_cached_property
    def boundary(self):
        vertices, cells, counts = self._tet_faces
        ids = _np.flatnonzero(counts == 1)
        if not len(ids):
            raise ValueError("tetrahedra have no boundary triangles")
        return _Surface(self, vertices[ids], ids, cells[ids])


@_ti.func
def _segment_parameter(p, a, b):
    ab = b - a
    length2 = ab.dot(ab)
    t = 0.0
    if length2 > 0.0:
        t = _ti.max(0.0, _ti.min(1.0, (p - a).dot(ab) / length2))
    return t


@_ti.func
def _edges(p, a, b, c):
    # Original winding fixes the result for non-unique degenerate weights.
    t = _segment_parameter(p, a, b)
    point = a + t * (b - a)
    weights = _ti.Vector([1.0 - t, t, 0.0])
    best = (p - point).norm_sqr()
    t = _segment_parameter(p, b, c)
    q = b + t * (c - b)
    d2 = (p - q).norm_sqr()
    if d2 < best:
        best, point = d2, q
        weights = _ti.Vector([0.0, 1.0 - t, t])
    t = _segment_parameter(p, c, a)
    q = c + t * (a - c)
    if (p - q).norm_sqr() < best:
        point = q
        weights = _ti.Vector([t, 0.0, 1.0 - t])
    return point, weights


@_ti.func
def closest_point_triangle(p, a, b, c):
    """Closest point, weights in input order and squared distance (vec3f).

    Rotate the origin opposite a longest edge to minimize the product
    of incident edge lengths in the cross product. Project directly in
    the interior so tangential reconstruction error cannot inflate a gap.
    Zero computed area falls back to AB, BC, CA (first wins exact ties).
    """
    x, y, z = (b - c).norm_sqr(), (a - c).norm_sqr(), (a - b).norm_sqr()
    origin, left, right = a, b, c
    pivot = 0
    if y > x and y >= z:
        origin, left, right = b, c, a
        pivot = 1
    elif z > x and z > y:
        origin, left, right = c, a, b
        pivot = 2
    e, f, r = left - origin, right - origin, p - origin
    n = e.cross(f)
    area2 = n.dot(n)
    weights = _ti.Vector([0.0, 0.0, 0.0])
    point = origin
    inside = False
    if area2 > 0.0:
        v, w = 0.0, 0.0
        # Remove the component along the longer basis vector before
        # resolving the coefficient of the shorter one.
        if e.norm_sqr() < f.norm_sqr():
            w = e.cross(r).dot(n) / area2
            v = (r - w * f).cross(f).dot(n) / area2
        else:
            v = r.cross(f).dot(n) / area2
            w = e.cross(r - v * e).dot(n) / area2
        u = 1.0 - v - w
        if u >= 0.0 and v >= 0.0 and w >= 0.0:
            weights = _ti.Vector([u, v, w])
            if pivot == 1:
                weights = weights.zxy
            elif pivot == 2:
                weights = weights.yzx
            point = p - n * (r.dot(n) / area2)
            inside = True
    if not inside:
        point, weights = _edges(p, a, b, c)
    # Keep the rounded point inside its exact vertex bounds, including
    # projections on a coordinate plane and rounded segment endpoints.
    lo, hi = _ti.min(a, b, c), _ti.max(a, b, c)
    point = _ti.min(hi, _ti.max(lo, point))
    return _ti.Struct(point=point, weights=weights, distance_squared=(p - point).norm_sqr())


@_ti.data_oriented
class _Surface:
    """Compact face table. Query indices are local, face IDs refer to all faces."""

    def __init__(self, topology, vertices, source_face, source_cell):
        self.count = len(vertices)
        self.vertices = _field(vertices)
        self.source_face = _field(source_face)
        self.source_cell = _field(source_cell)
        self._mapped = topology.mapping is not None
        self._map = topology.vertex_map if self._mapped else None

    @_ti.func
    def indices(self, i):
        """Return the three physical storage rows in winding order."""
        ids = self.vertices[i]
        if _ti.static(self._mapped):
            for k in _ti.static(range(3)):
                ids[k] = self._map[ids[k]]
        return ids

    @_ti.func
    def closest_point(self, p, positions: _ti.template()):
        """Sequential scan per query. Parallelize over points in the caller."""
        index, face = -1, -1
        point = _ti.Vector([0.0, 0.0, 0.0])
        weights = _ti.Vector([0.0, 0.0, 0.0])
        best = 0.0
        i = 0
        while i < self.count:
            ids = self.indices(i)
            q = closest_point_triangle(p, positions[ids[0]], positions[ids[1]], positions[ids[2]])
            d2 = q.distance_squared
            source = self.source_face[i]
            if index < 0 or d2 < best or (d2 == best and source < face):
                best, index, face = d2, i, source
                point, weights = q.point, q.weights
            i += 1
        return _ti.Struct(index=index, face=face, point=point, weights=weights, distance_squared=best)

    @_ti.func
    def interpolate(self, hit, values: _ti.template()):
        """Gather a scalar or vector vertex attribute using the hit's weights."""
        ids = self.indices(hit.index)
        w = hit.weights
        return w[0] * values[ids[0]] + w[1] * values[ids[1]] + w[2] * values[ids[2]]

    @_ti.func
    def scatter_add(self, hit, value, output: _ti.template()):
        """Accumulate the transpose of interpolation into caller-owned storage."""
        ids = self.indices(hit.index)
        for k in _ti.static(range(3)):
            output[ids[k]] += hit.weights[k] * value


@_ti.kernel
def _copy_connectivity(model: _ti.template(), order: _ti.template(), out: _ti.types.ndarray(_ti.i32, 2)):
    # MeshTaichi owns patch offsets, ghosts and l2g. Never reshape patch-local
    # relation buffers as a global table, even for fixed-arity relations.
    if _ti.static(order == 3):
        for cell in model.cells:
            for j in _ti.static(range(4)):
                out[cell.id, j] = cell.verts[j].id
    else:
        for face in model.faces:
            for j in _ti.static(range(3)):
                out[face.id, j] = face.verts[j].id
