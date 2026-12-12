"""Optional source-indexed corner attributes. The original Mesh stores none of these."""

from functools import cached_property

import taichi_forge as ti
from ._storage import _field, _positions


@ti.func
def interpolate_corners(ids, weights, values: ti.template()):
    """Gather from an independent three-slot row in the hit's winding order."""
    return weights[0] * values[ids[0]] + weights[1] * values[ids[1]] + weights[2] * values[ids[2]]


@ti.func
def _unit(v):
    scale = ti.abs(v).max()
    result = v * 0.0
    if scale > 0.0:
        u = v / scale
        result = u / u.norm()
    return result


def _vec(n, width=3):
    return ti.Vector.field(width, ti.f32, shape=n)


@ti.data_oriented
class _Corners:
    def __init__(self, data, surface, features, expanded):
        self.surface = surface
        self.features = features
        self.expanded = expanded
        self.uv = _vec(len(data.uv), 2)
        self.uv.from_numpy(data.uv)
        self.uv_indices = _field(data.uv_indices)
        self.normal_indices = _field(data.normal_indices)
        self.shading = _vec(data.normal_count)
        self.face = _vec(surface.count)
        if features:
            self.opposite = _field(data.incidence.opposite)
            self.edge = _vec(len(data.incidence.edges))
            self.vertex = _vec(len(data.positions))
        if expanded:
            self.rows = _field(data.render.rows)
            self.indices = _field(data.render.indices)
            n = len(data.render.rows)
            self.positions = _vec(n)
            self.texcoords = _vec(n, 2)
            self.normals = _vec(n)

    @ti.func
    def texcoord(self, hit):
        return interpolate_corners(self.uv_indices[hit.face], hit.weights, self.uv)

    @ti.func
    def normal(self, hit):
        return _unit(interpolate_corners(self.normal_indices[hit.face], hit.weights, self.shading))

    @ti.func
    def _update(self, x: ti.template()):
        for i in self.shading:
            self.shading[i] = ti.math.vec3(0)
        if ti.static(self.features):
            for i in self.edge:
                self.edge[i] = ti.math.vec3(0)
            for i in self.vertex:
                self.vertex[i] = ti.math.vec3(0)
        for row in range(self.surface.count):
            f = self.surface.source_face[row]
            ids = self.surface.indices(row)
            a, b, c = x[ids[0]], x[ids[1]], x[ids[2]]
            n = _unit((b - a).cross(c - a))
            self.face[f] = n
            slots = self.normal_indices[f]
            for k in ti.static(range(3)):
                u = x[ids[(k + 1) % 3]] - x[ids[k]]
                v = x[ids[(k + 2) % 3]] - x[ids[k]]
                angle = 0.0
                if n.dot(n) > 0.0:
                    angle = ti.atan2(u.cross(v).norm(), u.dot(v))
                self.shading[slots[k]] += angle * n
                if ti.static(self.features):
                    self.edge[self.opposite[f][k]] += n
                    self.vertex[self.surface.vertices[row][k]] += angle * n
        for i in self.shading:
            self.shading[i] = _unit(self.shading[i])
        if ti.static(self.features):
            for i in self.edge:
                self.edge[i] = _unit(self.edge[i])
            for i in self.vertex:
                self.vertex[i] = _unit(self.vertex[i])
        if ti.static(self.expanded):
            for i in self.rows:
                row = self.rows[i]
                j = row[0]
                if ti.static(self.surface._mapped):
                    j = self.surface._map[j]
                self.positions[i] = x[j]
                self.texcoords[i] = self.uv[row[1]]
                self.normals[i] = self.shading[row[2]]

    @cached_property
    def _array(self):
        @ti.kernel
        def update(x: ti.types.ndarray(ti.types.vector(3, ti.f32), 1)):
            self._update(x)

        return update

    @ti.kernel
    def _fixed(self, x: ti.template()):
        self._update(x)

    def refresh(self, positions):
        """Refresh derived attributes only. BVH refit is a separate submission."""
        _positions_checked(positions, self.surface._vertex_count)
        if isinstance(positions, ti.Field):
            self._fixed(positions)
        else:
            self._array(positions)

    def append_refresh(self, builder, positions):
        """Dispatch on the same fixed Field or vec3f Graph argument as refit."""
        if isinstance(positions, ti.Field):
            _positions_checked(positions, self.surface._vertex_count)

            @ti.kernel
            def fixed():
                self._update(positions)

            builder.dispatch(fixed)
        else:
            builder.dispatch(self._array, positions)


def _positions_checked(x, n):
    if not isinstance(x, (ti.Field, ti.Ndarray)):
        raise TypeError("pass the bound vec3f Field or Ndarray")
    _positions(x, n)
