"""Experimental borrowed, fixed-layout views of independent surface poses."""

from operator import index

import numpy as np

import taichi_forge as ti

from .._core.capabilities import has_f64
from .._core.numbering import permutation
from .._core.storage import _field, _vector_table
from .._queries.features import triangle_sphere
from .._queries.triangle import _finish_ray, _project64, _ray_dispatch, _ray_hit
from .._core.support import interpolate, scatter_add

# Only the data needed to reduce a set of triangles. Keep the source row
# through both passes, including ties on a shared feature.
_Part = ti.types.struct(
    index=ti.i32, face=ti.i32, d2=ti.f32, weights=ti.math.vec3, delta=ti.math.vec3, shared=ti.i32, ambiguous=ti.i32
)


@ti.func
def _empty():
    return _Part(
        index=-1, face=-1, d2=ti.math.inf, weights=ti.math.vec3(0), delta=ti.math.vec3(0), shared=0, ambiguous=0
    )


@ti.data_oriented
class WorldSurface:
    """One topology, independent poses. Borrow zero-based vec3f Fields.

    Publish a pose with update after the owner has committed it. A single
    writer per world and ordered launches are required. No version inference
    from an address. Output is additive, distinct from both input fields.
    """

    def __init__(self, surface, worlds, positions, velocities, output, *, layout="flat", rows=None, precise=False, physical_to_row=None):
        if precise and not has_f64():
            raise RuntimeError("precise scans require device f64")
        if surface._policy & 2:
            raise ValueError("expected the ordinary surface ray policy")
        self.precise = bool(precise)
        self.surface = surface
        self.worlds = index(worlds)
        self.n = surface._vertex_count
        if self.worlds <= 0 or self.worlds * self.n >= 2**31 or layout not in ("flat", "columns"):
            raise ValueError("invalid world count or layout")
        self.mapped = physical_to_row is not None
        if self.mapped:
            lookup = permutation(physical_to_row, self.n, batch=(self.worlds,),
                                 message="expected a physical-to-row permutation per world")
            self._lookup = _field(lookup.ravel())
        self.flat = layout == "flat"
        shape = (self.worlds * self.n,) if self.flat else (self.n, self.worlds)
        for field in (positions, velocities, output):
            if not isinstance(field, ti.Field):
                raise TypeError("expected vec3f Fields")
            _vector_table(field)
            if field.shape != shape:
                raise ValueError("world layout mismatch")
        if output is positions or output is velocities:
            raise ValueError("aliased scatter destination")
        self.x, self.v, self.out = positions, velocities, output
        self.count = surface.count
        self.subset = rows is not None
        if self.subset:
            rows = np.asarray(rows)
            if (
                rows.ndim != 1
                or not len(rows)
                or rows.dtype.kind not in "iu"
                or rows.min() < 0
                or rows.max() >= self.count
                or len(np.unique(rows)) != len(rows)
            ):
                raise ValueError("expected unique compact surface rows")
            self.rows = _field(rows)
            self.count = len(rows)
        self.version = ti.field(ti.i32, shape=self.worlds)
        self.enabled = ti.field(ti.i32, shape=self.worlds)
        self.lo = ti.Vector.field(3, ti.f32, shape=self.worlds)
        self.hi = ti.Vector.field(3, ti.f32, shape=self.worlds)
        # Runtime-local identity, independent of the caller-owned storage.
        self.token = self.version.snode.ptr.id

    @ti.func
    def row(self, w, i):
        # i is already a physical ID, including the mesh's vertex_map.
        if ti.static(self.mapped):
            i = self._lookup[w * self.n + i]
        if ti.static(self.flat):
            return w * self.n + i
        else:
            return ti.Vector([i, w])

    @ti.func
    def _face(self, k):
        if ti.static(self.subset):
            return self.rows[k]
        else:
            return k

    @ti.func
    def update(self, w, enabled):
        """Refresh a conservative world bound and retire earlier witnesses."""
        ok = 0
        if 0 <= w < self.worlds:
            self.enabled[w] = 0
            if self.version[w] < 2147483647:
                self.version[w] += 1
                if enabled:
                    lo = ti.math.vec3(ti.math.inf)
                    hi = -lo
                    ok = 1
                    for i in range(self.n):
                        p = self.x[self.row(w, i)]
                        if not (ti.abs(p) < ti.math.inf).all():
                            ok = 0
                        lo, hi = ti.min(lo, p), ti.max(hi, p)
                    self.lo[w], self.hi[w] = lo, hi
                    self.enabled[w] = ok
        return ok

    @ti.kernel
    def update_all(self):
        for w in range(self.worlds):
            self.update(w, 1)

    @ti.func
    def active(self, w):
        valid = 0
        if 0 <= w < self.worlds:
            valid = self.enabled[w]
        return valid

    @ti.func
    def _triangle(self, w, i):
        ids = self.surface.indices(i)
        return self.x[self.row(w, ids[0])], self.x[self.row(w, ids[1])], self.x[self.row(w, ids[2])]

    @ti.func
    def _merge(self, h, q):
        if q.index >= 0:
            if q.d2 < h.d2:
                h = q
            elif q.d2 == h.d2 and h.index >= 0:
                a = self.surface.indices(h.index)
                b = self.surface.indices(q.index)
                same = (q.delta == h.delta).all()
                for k in ti.static(range(3)):
                    # Sparse interpolation rows, independent of triangle winding.
                    match = 0.0
                    for j in ti.static(range(3)):
                        if a[k] == b[j]:
                            match += q.weights[j]
                    if match != h.weights[k]:
                        same = False
                ambiguous = h.ambiguous | q.ambiguous | ti.cast(not same, ti.i32)
                if q.face < h.face:
                    h = q
                # Shared means all minimizers map to one weighted support.
                # A mixed tie stays ambiguous under any partition of the scan.
                h.shared, h.ambiguous = 1 - ambiguous, ambiguous
        return h

    @ti.func
    def _initial(self):
        if ti.static(self.precise):
            return ti.Struct(
                index=-1,
                face=-1,
                d2=ti.cast(ti.math.inf, ti.f64),
                weights=ti.math.vec3(0),
                delta=ti.math.vec3(0),
                shared=0,
                ambiguous=0,
            )
        else:
            return _empty()

    @ti.func
    def _candidate(self, w, i, center, radius):
        a, b, c = self._triangle(w, i)
        if ti.static(self.precise):
            weights, gap, d2 = _project64(center, a, b, c)
            return ti.Struct(
                index=i,
                face=self.surface.source_face[i],
                d2=d2,
                weights=ti.cast(weights, ti.f32),
                delta=-ti.cast(gap, ti.f32),
                shared=0,
                ambiguous=0,
            )
        else:
            q = triangle_sphere(a - center, b - center, c - center, radius)
            return _Part(
                index=i,
                face=self.surface.source_face[i],
                d2=q.first.norm_sqr(),
                weights=q.weights,
                delta=q.first,
                shared=0,
                ambiguous=0,
            )

    @ti.func
    def _range(self, w, center, radius, first, last):
        h = self._initial()
        if self.active(w) and radius > 0 and radius < ti.math.inf and (ti.abs(center) < ti.math.inf).all():
            for k in range(first, last):
                h = self._merge(h, self._candidate(w, self._face(k), center, radius))
        return h

    @ti.func
    def _finish(self, w, center, radius, h):
        epoch = 0
        cell = -1
        n = ti.math.vec3(0)
        length = ti.cast(ti.sqrt(h.d2), ti.f32)
        point = ti.math.vec3(0)
        valid = ti.cast(h.index >= 0, ti.i32)
        directed = 0
        if valid:
            epoch = self.version[w]
            cell = self.surface.source_cell[h.index]
            point = center + h.delta
            if length > 0 and h.ambiguous == 0:
                n = h.delta / length
                directed = 1
        return ti.Struct(
            world=w,
            token=self.token,
            epoch=epoch,
            valid=valid,
            index=h.index,
            face=h.face,
            cell=cell,
            point=point,
            distance=length,
            gap=length - radius,
            weights=h.weights,
            normal=n,
            normal_valid=directed,
            shared=h.shared,
            ambiguous=h.ambiguous,
        )

    @ti.func
    def sphere(self, w, center, radius):
        h = self._range(w, center, radius, 0, self.count)
        return self._finish(w, center, radius, h)

    @ti.func
    def current(self, h):
        ok = 0
        if h.valid and h.token == self.token and self.active(h.world):
            ok = ti.cast(h.epoch == self.version[h.world], ti.i32)
        return ok

    @ti.func
    def pick_material(self, w, o, d, lower, upper):
        """Pick and stamp immediately, before the next update of this world."""
        h = self.pick(w, o, d, lower, upper)
        epoch = 0
        if self.active(w):
            epoch = self.version[w]
        return ti.Struct(world=w, token=self.token, epoch=epoch, valid=ti.cast(h.index >= 0, ti.i32),
                         index=h.index, face=h.face, weights=h.weights, t=h.t, front_facing=h.front_facing)

    @ti.func
    def track(self, h, previous: ti.template(), previous_epoch):
        """Evaluate a live sphere/pick_material support in both published poses."""
        ti.static_assert(self.surface is previous.surface and self.worlds == previous.worlds)
        now, old = ti.math.vec3(0), ti.math.vec3(0)
        ok = 0
        if self.current(h) and previous.active(h.world):
            if previous.version[h.world] == previous_epoch:
                ids = self.surface.indices(h.index)
                now = interpolate(ids, h.weights, self.x, self, h.world)
                old = interpolate(ids, h.weights, previous.x, previous, h.world)
                ok = 1
        return ti.Struct(valid=ok, position=now, previous=old)

    @ti.func
    def material_point(self, h, reference: ti.template()):
        """Interpolate a single shared reference pose in physical vertex order."""
        point = ti.math.vec3(0.0)
        if self.current(h):
            point = self.surface.interpolate(h, reference)
        return point

    @ti.func
    def sample_hit(self, h, request):
        """Sample a current sphere or pick_material hit with a caller-owned request ID."""
        x, v = ti.math.vec3(0.0), ti.math.vec3(0.0)
        valid = self.current(h)
        cell = -1
        if valid:
            ids = self.surface.indices(h.index)
            cell = self.surface.source_cell[h.index]
            x = interpolate(ids, h.weights, self.x, self, h.world)
            v = interpolate(ids, h.weights, self.v, self, h.world)
        return ti.Struct(
            valid=valid,
            world=h.world,
            epoch=h.epoch,
            token=h.token,
            request=request,
            face=h.face,
            cell=cell,
            position=x,
            velocity=v,
        )

    @ti.func
    def velocity(self, h):
        v = ti.math.vec3(0)
        if self.current(h):
            ids = self.surface.indices(h.index)
            v = interpolate(ids, h.weights, self.v, self, h.world)
        return v

    @ti.func
    def scatter_add(self, h, impulse):
        ok = self.current(h)
        if ok:
            ids = self.surface.indices(h.index)
            scatter_add(ids, h.weights, impulse, self.out, self, h.world)
        return ok

    @ti.func
    def pick(self, w, o, d, lower, upper):
        h = _ray_hit(upper)
        if self.active(w):
            for k in range(self.count):
                i = self._face(k)
                a, b, c = self._triangle(w, i)
                ok, t, weights, front, _, _ = _ray_dispatch(
                    o, d, a, b, c, lower, upper, ti.static(self.surface._policy)
                )
                face = self.surface.source_face[i]
                if ok and (h.index < 0 or t < h.t or (t == h.t and face < h.face)):
                    h.index, h.face, h.t, h.weights, h.front_facing = i, face, t, weights, front
        return _finish_ray(h)


@ti.data_oriented
class SphereBlocks:
    """Optional f32 reduction for many faces per query, fixed query slots per world.

    Call prepare after updating poses or centers. Each stored partial is
    read only by its own query. No cross-world or cross-contact reduction.
    """

    def __init__(self, view, centers, radius, *, block=32, capacity):
        if not isinstance(centers, ti.Field):
            raise TypeError("expected a center Field")
        _vector_table(centers)
        if len(centers.shape) != 2 or centers.shape[0] != view.worlds or not 0 < radius < np.inf or view.precise:
            raise ValueError("expected f32 view, positive radius and [world, query] centers")
        self.block = index(block)
        if self.block <= 0:
            raise ValueError("nonpositive block")
        self.blocks = (view.count + self.block - 1) // self.block
        self.queries = centers.shape[1]
        self.size = self.blocks * view.worlds * self.queries
        if self.size > index(capacity) or self.size >= 2**31:
            raise ValueError("partial capacity exceeded")
        self.view, self.centers, self.radius = view, centers, float(radius)
        self.parts = _Part.field(shape=self.size)
        self.epochs = ti.field(ti.i32, shape=view.worlds)
        self.points = ti.Vector.field(3, ti.f32, shape=centers.shape)

    @ti.kernel
    def prepare(self):
        for w, q in self.centers:
            if q == 0:
                self.epochs[w] = self.view.version[w]
            self.points[w, q] = self.centers[w, q]
        for i in range(self.size):
            r = i // self.blocks
            w, q = r // self.queries, r % self.queries
            start = (i % self.blocks) * self.block
            self.parts[i] = self.view._range(
                w, self.points[w, q], self.radius, start, ti.min(start + self.block, self.view.count)
            )

    @ti.func
    def sphere(self, w, q):
        h = _empty()
        center = ti.math.vec3(0)
        if self.view.active(w) and 0 <= q < self.queries:
            center = self.points[w, q]
            if self.epochs[w] == self.view.version[w] and (self.centers[w, q] == center).all():
                start = (w * self.queries + q) * self.blocks
                for i in range(start, start + self.blocks):
                    h = self.view._merge(h, self.parts[i])
        return self.view._finish(w, center, self.radius, h)
