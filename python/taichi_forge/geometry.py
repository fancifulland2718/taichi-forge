"""Portable geometry. Topology preparation happens in Python scope."""

from functools import cached_property as _cached_property

import numpy as _np

import taichi_forge as _ti
from taichi_forge.lang.mesh import Mesh


def _field(values):
    """Upload one dense scalar/vector table. Connectivity is always i32."""
    array = _np.ascontiguousarray(values, dtype=_np.int32)
    if array.ndim == 1:
        result = _ti.field(_ti.i32, shape=len(array))
    else:
        result = _ti.Vector.field(array.shape[1], _ti.i32, shape=len(array))
    result.from_numpy(array)
    return result


def _positions(values, count=None):
    if isinstance(values, (_ti.Field, _ti.Ndarray)):
        vector = isinstance(values, _ti.VectorNdarray) or (
            isinstance(values, _ti.MatrixField) and values.ndim == 1
        )
        if not vector or values.n != 3 or values.dtype != _ti.f32 or len(values.shape) != 1:
            raise TypeError("expected a rank-one Field or Ndarray of vec3f")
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

    @_cached_property
    def cells(self):
        if self.elements.shape[1] != 4:
            raise ValueError("a triangle mesh has no tetrahedra")
        return _field(self.elements)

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
