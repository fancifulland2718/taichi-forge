"""Internal three- and four-node material rows on a WorldSurface pose."""

from operator import index

import numpy as np

import taichi_forge as ti


@ti.func
def gather(view: ti.template(), w, ids, weights, values: ti.template()):
    y = ti.math.vec3(0.0)
    for k in ti.static(range(ids.n)):
        y += weights[k] * values[view.row(w, ids[k])]
    return y


@ti.func
def transpose_add(view: ti.template(), w, ids, weights, value):
    for k in ti.static(range(ids.n)):
        view.out[view.row(w, ids[k])] += weights[k] * value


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


@ti.func
def sample_hit(view: ti.template(), h, request):
    """Dynamic three-node path. The caller supplies one independent request ID."""
    x, v = ti.math.vec3(0.0), ti.math.vec3(0.0)
    valid = view.current(h)
    if valid:
        ids = view.surface.indices(h.index)
        x = gather(view, h.world, ids, h.weights, view.x)
        v = gather(view, h.world, ids, h.weights, view.v)
    return ti.Struct(
        valid=valid,
        world=h.world,
        epoch=h.epoch,
        token=h.token,
        request=request,
        face=h.face,
        cell=h.cell,
        position=x,
        velocity=v,
    )


@ti.data_oriented
class MaterialRows:
    """Shared physical support, world-specific f32 weights and XYZ impulses.

    Request IDs are stable local slots. Refresh after moving a world. A stale
    selected world rejects the entire call before either output is touched.
    All launches and changes to borrowed fields must be ordered by the caller.
    """

    def __init__(self, view, indices, faces, cells, *, capacity):
        ids = np.asarray(indices)
        if ids.ndim != 2 or ids.shape[1] not in (3, 4) or not len(ids):
            raise ValueError("expected nonempty triangle or Tet4 rows")
        self.view = view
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
        self.epoch = ti.field(ti.i32, shape=self.worlds)
        self.selected = ti.field(ti.i32, shape=self.worlds)
        self.error = ti.field(ti.i32, shape=())
        self.replace(indices, faces, cells)

    @classmethod
    def from_binding(cls, view, binding, *, capacity):
        """Bind the original cell rows of an embedding, including split corners."""
        if not binding.triangles or binding._topology.boundary is not view.surface:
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
        self._binding = None
        self._shared = None
        self._indices = ids.astype("i", copy=True)
        self._duplicates = np.flatnonzero(np.any(np.diff(np.sort(self._indices, axis=1), axis=1) == 0, axis=1))
        self.ids.from_numpy(self._indices)
        self.face.from_numpy(np.asarray(faces, "i"))
        self.cell.from_numpy(np.asarray(cells, "i"))

    def refresh(self, weights, impulses, *, worlds=None):
        """Replace the selected batch in supplied world order. Never normalize."""
        w = np.arange(self.worlds, dtype="i") if worlds is None else np.asarray(worlds)
        if (
            w.dtype.kind not in "iu"
            or w.ndim != 1
            or not len(w)
            or w.min() < 0
            or w.max() >= self.worlds
            or len(np.unique(w)) != len(w)
        ):
            raise ValueError("expected valid, unique world IDs")
        a = np.asarray(weights)
        if a.shape != (len(w), self.count, self.width) or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError("expected finite f32 inputs")
        if impulses is None:
            if not self._ready or not np.array_equal(w, self._world_ids):
                raise ValueError("supply impulses for new support or selection")
            b = np.empty((1, 1, 3), "f")
        else:
            b = np.asarray(impulses)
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
        if np.any(np.all(a == 0, axis=2)):
            raise ValueError("empty interpolation row")
        self._ready = False
        self._world_ids = w.astype("i", copy=True)
        self._upload(self._world_ids, np.ascontiguousarray(a), np.ascontiguousarray(b), impulses is not None)
        self._ready = True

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
        self._validate()
        if self.error[None]:
            raise ValueError("stale or disabled world")

    @ti.func
    def _sample(self, w, q):
        ids = self.ids[q]
        weights = self.weights[w, q]
        self.position[w, q] = gather(self.view, w, ids, weights, self.view.x)
        self.velocity[w, q] = gather(self.view, w, ids, weights, self.view.v)

    @ti.kernel
    def _atomic(self):
        for w, q in self.weights:
            if self.selected[w]:
                self._sample(w, q)
                transpose_add(self.view, w, self.ids[q], self.weights[w, q], self.impulse[w, q])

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
            self._grouped(self._shared.permutation, self._shared.layout._offsets)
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
