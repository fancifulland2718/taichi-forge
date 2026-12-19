"""Material samples on live fields or versioned world poses."""

from operator import index

import numpy as np

import taichi_forge as ti

from .._core.storage import _positions
from .._core.support import interpolate, scatter_add
from .triangle_binding import TriangleBinding


@ti.func
def _merge_weights(ids, weights):
    # Same ID within one interpolation row, never across requests.
    merged = weights
    for k in ti.static(range(ids.n)):
        for j in ti.static(range(k)):
            if ids[j] == ids[k]:
                merged[j] += merged[k]
                merged[k] = 0.0
    return merged


@ti.data_oriented
class _PhysicalFields:
    """Live single-pose storage. The caller owns ordering and zeroing."""

    def __init__(self, positions, velocities, output):
        n = None
        for field in (positions, velocities, output):
            if not isinstance(field, ti.Field):
                raise TypeError("expected vec3f Fields")
            _positions(field, n)
            n = field.shape[0]
        if output is positions or output is velocities:
            raise ValueError("aliased scatter destination")
        self.worlds, self.n = 1, positions.shape[0]
        self.x, self.v, self.out = positions, velocities, output

    @ti.func
    def row(self, world, i):
        return i


@ti.data_oriented
class MaterialRows:
    """Shared physical support, world-specific f32 weights and XYZ impulses.

    Use from_fields for a single pose. Apply reads live values and adds to
    output in physical order. For a versioned world view, refresh after
    moving a world. Stale selections reject the call before any writes.
    All launches and changes to borrowed fields must be ordered by the caller.
    """

    def __init__(self, view, indices, faces, cells, *, capacity):
        ids = np.asarray(indices)
        if ids.ndim != 2 or ids.shape[1] not in (3, 4) or not len(ids):
            raise ValueError("expected nonempty triangle or Tet4 rows")
        self.view = view
        self._versioned = not isinstance(view, _PhysicalFields)
        self.worlds = view.worlds
        self.count, self.width = ids.shape
        self.entries = self.worlds * self.count * self.width
        if self.worlds * self.count > index(capacity) or self.entries >= 2**31:
            raise ValueError("request capacity exceeded")
        self.ids = ti.Vector.field(self.width, ti.i32, shape=self.count)
        self.face = ti.field(ti.i32, shape=self.count)
        self.cell = ti.field(ti.i32, shape=self.count)
        shape = (self.worlds, self.count)
        self.weights = ti.Vector.field(self.width, ti.f32, shape=shape)
        self.impulse = ti.Vector.field(3, ti.f32, shape=shape)
        self.position = ti.Vector.field(3, ti.f32, shape=shape)
        self.velocity = ti.Vector.field(3, ti.f32, shape=shape)
        self.epoch = ti.field(ti.i32, shape=self.worlds) if self._versioned else None
        self.selected = ti.field(ti.i32, shape=self.worlds)
        self.error = ti.field(ti.i32, shape=()) if self._versioned else None
        self.replace(indices, faces, cells)

    @classmethod
    def from_fields(cls, binding, positions, velocities, output, *, capacity=None):
        """Borrow live vec3f Fields in physical order for one fixed triangle binding."""
        if not isinstance(binding, TriangleBinding) or not binding.covered.all():
            raise ValueError("expected a fully covered triangle binding")
        view = _PhysicalFields(positions, velocities, output)
        if binding.vertex_index.max() >= view.n:
            raise ValueError("physical ID outside borrowed fields")
        count = len(binding.face)
        result = cls(view, binding.indices, binding.face, np.full(count, -1, "i"),
                     capacity=count if capacity is None else capacity)
        result._reference_weights = binding.weights.astype("f")
        return result

    @classmethod
    def from_binding(cls, view, binding, *, capacity):
        """Validate a triangle or split tetrahedral embedding against a world view."""
        if isinstance(binding, TriangleBinding):
            cells = binding._source_cells(view.surface)
            result = cls(view, binding.indices, binding.face, cells, capacity=capacity)
            result._reference_weights = binding.weights.astype("f")
            return result
        from .tet_embedding import Binding as TetBinding

        if not isinstance(binding, TetBinding) or not binding.triangles or binding._topology.boundary is not view.surface:
            raise ValueError("expected the binding's original boundary view")
        return cls(view, binding.indices, binding.source, binding.cells, capacity=capacity)

    def replace(self, indices, faces, cells):
        """Install a new support of the same shape. Retire previous permutations."""
        ids = np.asarray(indices)
        if (
            ids.dtype.kind not in "iu"
            or ids.shape != (self.count, self.width)
            or ids.min() < 0
            or ids.max() >= self.view.n
        ):
            raise ValueError("invalid physical support")
        for a in (np.asarray(faces), np.asarray(cells)):
            if a.dtype.kind not in "iu" or a.shape != (self.count,) or a.min() < -1 or a.max() >= 2**31:
                raise ValueError("invalid provenance")
        self._ready = False
        self._reference_weights = None
        self._binding = None
        self._shared = None
        self._indices = ids.astype("i", copy=True)
        self._duplicates = np.flatnonzero(np.any(np.diff(np.sort(self._indices, axis=1), axis=1) == 0, axis=1))
        self.ids.from_numpy(self._indices)
        self.face.from_numpy(np.asarray(faces, "i"))
        self.cell.from_numpy(np.asarray(cells, "i"))

    def refresh(self, impulses, *, weights=None, worlds=None):
        """Upload f32 impulses (worlds, requests, 3) and optional weights.

        Single-pose fields also accept (requests, components). Omitted weights
        use the original triangle binding. None reuses the last impulses for
        the same selection. Coefficients are never normalized.
        """
        w = np.arange(self.worlds, dtype="i") if worlds is None else np.asarray(worlds)
        if worlds is not None and (
            w.dtype.kind not in "iu"
            or w.ndim != 1
            or not len(w)
            or w.min() < 0
            or w.max() >= self.worlds
            or len(np.unique(w)) != len(w)
        ):
            raise ValueError("expected valid, unique world IDs")
        if weights is None:
            if self._reference_weights is None:
                raise ValueError("supply weights for this support")
            weights = np.broadcast_to(self._reference_weights, (len(w), self.count, self.width))
        a = np.asarray(weights)
        if not self._versioned and a.ndim == 2:
            a = a[None]
        if a.shape != (len(w), self.count, self.width) or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError("expected finite f32 inputs")
        if impulses is None:
            if not self._ready or not np.array_equal(w, self._world_ids):
                raise ValueError("supply impulses for new support or selection")
            b = np.empty((1, 1, 3), "f")
        else:
            b = np.asarray(impulses)
            if not self._versioned and b.ndim == 2:
                b = b[None]
            if b.shape != (len(w), self.count, 3) or b.dtype != np.float32 or not np.isfinite(b).all():
                raise ValueError("expected finite f32 inputs")
        # Signed load coefficients may cancel after coalescing a repeated
        # node. Reject empty effective rows before publishing new inputs.
        if self._duplicates.size:
            d = self._duplicates
            temp = a[:, d].copy()
            nodes = self._indices[d]
            for k in range(self.width):
                for j in range(k):
                    same = nodes[:, k] == nodes[:, j]
                    temp[:, same, j] += temp[:, same, k]
                    temp[:, same, k] = 0
            if not np.isfinite(temp).all() or np.any(np.all(temp == 0, axis=2)):
                raise ValueError("empty or nonfinite merged row")
        # A nonzero coefficient in every first lane already rules out
        # empty rows. Check the remaining lanes only if needed.
        empty = a[..., 0] == 0
        if empty.any():
            for k in range(1, self.width):
                empty &= a[..., k] == 0
            if empty.any():
                raise ValueError("empty interpolation row")
        self._ready = False
        self._world_ids = w if worlds is None else w.astype("i", copy=True)
        # Reading a host ndarray as a CUDA kernel argument would copy
        # it back too. A complete, ordered selection with distinct nodes
        # in each row already has the layout of the destination fields.
        # Keep the kernel launcher's alias checks for overlapping spans.
        if (
            worlds is None
            and not self._duplicates.size
            and ti.cfg.arch == ti.cuda
            and (impulses is None or not np.may_share_memory(a, b))
        ):
            self.weights.from_numpy(np.ascontiguousarray(a))
            if impulses is not None:
                self.impulse.from_numpy(np.ascontiguousarray(b))
            self._select_all()
        else:
            self._upload(self._world_ids, np.ascontiguousarray(a), np.ascontiguousarray(b), impulses is not None)
        self._ready = True

    @ti.kernel
    def _select_all(self):
        for w in range(self.worlds):
            self.selected[w] = 1
            if ti.static(self._versioned):
                self.epoch[w] = self.view.version[w]

    @ti.kernel
    def _upload(
        self,
        worlds: ti.types.ndarray(ti.i32, 1),
        weights: ti.types.ndarray(ti.f32, 3),
        impulses: ti.types.ndarray(ti.f32, 3),
        write_loads: ti.template(),
    ):
        for w in range(self.worlds):
            self.selected[w] = 0
        for lane, q in ti.ndrange(worlds.shape[0], self.count):
            w = worlds[lane]
            if q == 0:
                self.selected[w] = 1
                if ti.static(self._versioned):
                    self.epoch[w] = self.view.version[w]
            a = ti.Vector([weights[lane, q, k] for k in ti.static(range(self.width))])
            self.weights[w, q] = _merge_weights(self.ids[q], a)
            if ti.static(write_loads):
                self.impulse[w, q] = ti.Vector([impulses[lane, q, k] for k in ti.static(range(3))])

    @ti.kernel
    def _validate(self):
        self.error[None] = 0
        for w in range(self.worlds):
            if self.selected[w] and (not self.view.active(w) or self.view.version[w] != self.epoch[w]):
                ti.atomic_max(self.error[None], 1)

    def check(self):
        if not self._ready:
            raise ValueError("refresh required after support change")
        if not self._versioned:
            return
        self._validate()
        if self.error[None]:
            raise ValueError("stale or disabled world")

    @ti.func
    def _sample(self, w, q):
        ids = self.ids[q]
        weights = self.weights[w, q]
        self.position[w, q] = interpolate(ids, weights, self.view.x, self.view, w)
        self.velocity[w, q] = interpolate(ids, weights, self.view.v, self.view, w)

    @ti.kernel
    def _atomic(self):
        for w, q in self.weights:
            if self.selected[w]:
                self._sample(w, q)
                scatter_add(self.ids[q], self.weights[w, q], self.impulse[w, q], self.view.out, self.view, w)

    def prepare_stable(self):
        """Optional ordered route. The native plan binds flat ordinal buffers."""
        if self._binding is None:
            n = self.view.n
            keys = (np.arange(self.worlds, dtype="i")[:, None] * n + self._indices.reshape(1, -1)).ravel()
            plan = ti.algorithms.DeterministicScatterReducePlan(keys, self.worlds * n)
            if plan.ignored_count:
                raise ValueError("invalid physical support")
            if not hasattr(self, "_terms"):
                self._terms = ti.Vector.ndarray(3, ti.f32, shape=self.entries)
                self._sums = ti.Vector.ndarray(3, ti.f32, shape=self.worlds * n)
            self._binding = plan.bind(self._terms, self._sums)
        return self._binding.report()

    @ti.kernel
    def _expand(self, terms: ti.types.ndarray(ti.math.vec3, 1)):
        for w, q in self.weights:
            if self.selected[w]:
                self._sample(w, q)
            for k in ti.static(range(self.width)):
                val = ti.math.vec3(0.0)
                if self.selected[w]:
                    val = self.weights[w, q][k] * self.impulse[w, q]
                terms[(w * self.count + q) * self.width + k] = val

    @ti.kernel
    def _accumulate(self, sums: ti.types.ndarray(ti.math.vec3, 1)):
        for w, i in ti.ndrange(self.worlds, self.view.n):
            if self.selected[w]:
                self.view.out[self.view.row(w, i)] += sums[w * self.view.n + i]

    def prepare_shared(self):
        """One permutation of local lanes, independent of world count or layout."""
        if self._shared is None:
            self._shared = ti.algorithms.DeterministicScatterReducePlan(self._indices.ravel(), self.view.n)
        return self._shared.report()

    @ti.kernel
    def _grouped(self, perm: ti.types.ndarray(ti.i32, 1), offset: ti.types.ndarray(ti.i32, 1)):
        for w, q in self.weights:
            if self.selected[w]:
                self._sample(w, q)
        for w, i in ti.ndrange(self.worlds, self.view.n):
            if self.selected[w]:
                value = ti.math.vec3(0.0)
                for j in range(offset[i], offset[i + 1]):
                    lane = perm[j]
                    q, k = lane // self.width, lane % self.width
                    value += self.weights[w, q][k] * self.impulse[w, q]
                self.view.out[self.view.row(w, i)] += value

    def apply(self, *, method="atomic"):
        """Gather position and velocity, then add to the caller's destination."""
        self.check()
        if method == "shared":
            if self._shared is None:
                self.prepare_shared()
            # SegmentedLayout owns the immutable device offsets.
            self._grouped(self._shared.permutation, self._shared.group_offsets)
        elif method == "stable":
            if self._binding is None:
                self.prepare_stable()
            self._expand(self._terms)
            self._binding.run()
            self._accumulate(self._sums)
        elif method == "atomic":
            self._atomic()
        else:
            raise ValueError("expected atomic, stable or shared")
