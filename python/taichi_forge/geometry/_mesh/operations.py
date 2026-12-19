"""Assemble device topology, query kernels and optional indexes for lang.Mesh."""

from copy import copy as _copy
from functools import cached_property as _cached_property

import numpy as _np

import taichi_forge as _ti

from .._core.capabilities import has_f64
from .._core.numbering import permutation as _permutation
from .._core.storage import _field
from .._core.support import interpolate as _interpolate
from .._core.support import scatter_add as _scatter_add
from .._index.bvh import _BVH
from .._queries.triangle import (
    _empty_hit,
    _finish_hit,
    _finish_ray,
    _project64,
    _project_triangle,
    _ray_dispatch,
    _ray_hit,
    _ray_policy,
    closest_point_triangle,
)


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
            mapping = _permutation(vertex_map, count, message="vertex_map must be a permutation of [0, n)")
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


@_ti.data_oriented
class _Surface:
    """Compact face table. Query indices are local, face IDs refer to all faces."""

    def __init__(self, topology, vertices, source_face, source_cell):
        self.count = len(vertices)
        self._vertex_count = topology.count
        self.vertices = _field(vertices)
        self.source_face = _field(source_face)
        self._policy = _ray_policy()
        self._contact64 = False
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

    def _with_ray_precision(self, mode, *, i64=True, f64=True):
        """Experimental static specialization sharing connectivity, maps and attributes."""
        view = _copy(self)
        view._policy = _ray_policy(mode, i64=i64, f64=f64)
        return view

    def _with_contact_precision(self, *, f64=True):
        """Opt in to filtered closest-point decisions without changing the result type."""
        view = _copy(self)
        view._contact64 = bool(f64 and has_f64())
        return view

    def build_bvh(self, positions):
        """Build and fit one mutable index. Refit after changing positions."""
        return _BVH(self, positions)

    @_ti.func
    def _support(self, ids, w):
        # Canonical ID pair for a segment or a repeated ID for a vertex.
        return _ti.Vector([_ti.select(w > 0, ids, self._vertex_count).min(), _ti.select(w > 0, ids, -1).max()])

    @_ti.func
    def _consider_mixed(
        self, p, positions: _ti.template(), i, hit, count: _ti.template() = False, with_delta: _ti.template() = False
    ):
        ids = self.indices(i)
        q, risk = _project_triangle(p, positions[ids[0]], positions[ids[1]], positions[ids[2]], True)
        d2 = q.distance_squared
        best = _ti.cast(hit.distance_squared, _ti.f32)
        # Local f32 gap uncertainty includes rounding the point in world
        # coordinates. This only schedules work, never relaxes the radius.
        # First-order sensitivity of squared distance is componentwise.
        # Tangential coordinates should not dominate an almost normal gap.
        gap32 = p - q.point
        scale = _ti.abs(gap32).dot(_ti.abs(p))
        close = _ti.abs(d2 - best) <= 1e-6 * (d2 + scale + 1e-6 * p.norm_sqr())
        shared = False
        if close and not risk and not hit.resolved and q.weights.min() == 0.0 and hit.weights.min() == 0.0:
            # Both candidates projected onto the same closed feature.
            # Canonical segment arithmetic already gives the same point.
            if (hit.point == q.point).all():
                shared = (self._support(ids, q.weights) == self._support(self.indices(hit.index), hit.weights)).all()
        wide = risk or (close and not shared)
        dist = hit.distance_squared
        source = self.source_face[i]
        wins = d2 < best or (shared and source < hit.face)
        # Resolve a provisional incumbent too, using one copy of the slow
        # path. Retain the unrounded squared gap until the query returns.
        if wide:
            incumbent = not hit.resolved
            while True:
                j = _ti.select(incumbent, hit.index, i)
                rows = self.indices(j)
                w, gap, value = _project64(p, positions[rows[0]], positions[rows[1]], positions[rows[2]])
                point = _ti.cast(_ti.cast(p, _ti.f64) - gap, _ti.f32)
                weights = _ti.cast(w, _ti.f32)
                if _ti.static(count):
                    hit.wide += 1
                if incumbent:
                    hit.point, hit.weights, hit.distance_squared = point, weights, value
                    if _ti.static(with_delta):
                        hit.delta = _ti.cast(gap, _ti.f32)
                    hit.resolved = True
                    incumbent = False
                else:
                    if _ti.static(with_delta):
                        gap32 = _ti.cast(gap, _ti.f32)
                    q.point, q.weights, dist = point, weights, value
                    break
            wins = dist < hit.distance_squared or (
                dist == hit.distance_squared and (hit.index < 0 or source < hit.face)
            )
        elif wins:
            dist = _ti.cast(d2, _ti.f64)
        if wins:
            if _ti.static(with_delta):
                hit.delta = gap32
            hit.index, hit.face, hit.resolved = i, source, wide
            hit.point, hit.weights, hit.distance_squared = q.point, q.weights, dist
        return hit

    @_ti.func
    def _consider(self, p, positions: _ti.template(), i, hit, with_delta: _ti.template() = False):
        if _ti.static(self._contact64):
            return self._consider_mixed(p, positions, i, hit, with_delta=with_delta)
        ids = self.indices(i)
        q = closest_point_triangle(p, positions[ids[0]], positions[ids[1]], positions[ids[2]])
        d2, source = q.distance_squared, self.source_face[i]
        if d2 < hit.distance_squared or (d2 == hit.distance_squared and (hit.index < 0 or source < hit.face)):
            hit.index, hit.face = i, source
            hit.point, hit.weights = q.point, q.weights
            hit.distance_squared = d2
            if _ti.static(with_delta):
                # The rounded world-space point can lose a sub-ulp normal gap.
                hit.delta = q.delta
        return hit

    @_ti.func
    def closest_point(self, p, positions: _ti.template(), max_distance=-1.0, with_delta: _ti.template() = False):
        """Scan sequentially per query. A nonnegative radius is inclusive.

        Set with_delta=True at compile time to retain the winning projection
        residual (query minus projection). A miss has a zero residual.
        """
        hit = _empty_hit(max_distance, _ti.static(self._contact64), with_delta)
        i = 0
        while i < self.count:
            hit = self._consider(p, positions, i, hit, with_delta)
            i += 1
        return _finish_hit(hit, with_delta)

    @_ti.func
    def _tie_depth(self, o, d, positions: _ti.template(), i, fallback, lo, hi):
        ids = self.indices(i)
        a, b, c = (
            _ti.cast(positions[ids[0]], _ti.f64),
            _ti.cast(positions[ids[1]], _ti.f64),
            _ti.cast(positions[ids[2]], _ti.f64),
        )
        n = (b - a).cross(c - a)
        den = n.dot(_ti.cast(d, _ti.f64))
        depth = fallback
        if den != 0.0:
            refined = _ti.cast(n.dot(a - _ti.cast(o, _ti.f64)) / den, _ti.f32)
            if lo <= refined and refined <= hi:
                depth = refined
        return depth

    @_ti.func
    def _ray_candidate(self, o, d, positions: _ti.template(), i, lo, hi, hit):
        ids = self.indices(i)
        valid, t, w, front, resolved, _integer = _ray_dispatch(
            o,
            d,
            positions[ids[0]],
            positions[ids[1]],
            positions[ids[2]],
            lo,
            hi,
            _ti.static(self._policy),
        )
        source = self.source_face[i]
        if _ti.static(self._policy & 2):
            # Opposite winding can perturb a fast depth by a few ulps.
            # Compare the same rounded f32 representation for both finalists.
            if valid and hit.index >= 0 and _ti.abs(t - hit.t) <= 8.0e-6 * _ti.max(_ti.abs(t), _ti.abs(hit.t)):
                # A plain plane quotient can undo an exact endpoint or an
                # integer decision. Only provisional depths need refinement.
                if not resolved:
                    t = self._tie_depth(o, d, positions, i, t, lo, hi)
                    resolved = True
                if not hit.resolved:
                    hit.t = self._tie_depth(o, d, positions, hit.index, hit.t, lo, hi)
                    hit.resolved = True
        if valid and (hit.index < 0 or t < hit.t or (t == hit.t and source < hit.face)):
            hit.index, hit.face, hit.t = i, source, t
            hit.weights, hit.front_facing = w, front
            if _ti.static(self._policy & 2):
                hit.resolved = resolved
        return hit

    @_ti.func
    def ray_cast(self, origin, direction, positions: _ti.template(), t_min, t_max):
        """Nearest double-sided hit on origin + t * direction in [t_min,t_max]."""
        hit = _ray_hit(t_max)
        i = 0
        while i < self.count:
            hit = self._ray_candidate(origin, direction, positions, i, t_min, t_max, hit)
            i += 1
        return _finish_ray(hit)

    @_ti.func
    def occluded(self, origin, direction, positions: _ti.template(), t_min, t_max):
        """Whether any opaque face intersects the closed segment, either winding."""
        i = 0
        hit = _ray_hit(t_max)
        while i < self.count and hit.index < 0:
            hit = self._ray_candidate(origin, direction, positions, i, t_min, t_max, hit)
            i += 1
        return hit.index >= 0

    @_ti.func
    def interpolate(self, hit, values: _ti.template()):
        """Gather a scalar or vector vertex attribute using the hit's weights."""
        ids = self.indices(hit.index)
        return _interpolate(ids, hit.weights, values)

    @_ti.func
    def scatter_add(self, hit, value, output: _ti.template()):
        """Accumulate the transpose of interpolation into caller-owned storage."""
        ids = self.indices(hit.index)
        _scatter_add(ids, hit.weights, value, output)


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
