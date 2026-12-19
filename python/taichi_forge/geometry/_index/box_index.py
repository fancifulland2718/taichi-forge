"""Spatial index over caller-owned boxes. No mesh or scene ownership."""

import numpy as np
import taichi_forge as ti

from .._queries.analytic_rays import ray_aabb_interval
from .bvh import _Heap
from .._core.numbering import permutation
from .._core.storage import _field, _positions


@ti.func
def _active(lo, hi):
    # Inspect exponent bits even when fast math assumes finite operands.
    finite = True
    for j in ti.static(range(3)):
        finite = finite and (ti.bit_cast(lo[j], ti.i32) & 0x7F800000) != 0x7F800000
        finite = finite and (ti.bit_cast(hi[j], ti.i32) & 0x7F800000) != 0x7F800000
    return finite and (lo <= hi).all()


@ti.data_oriented
class BoxIndex(_Heap):
    """One leaf per compact row. Input is a rank-one vec3f array of alternating low/high.

    A reversed axis or nonfinite corner disables a row. Zero extents are valid.
    Source IDs default to storage rows and stay fixed across reorders. Refit after any change of binding or
    contents. Reorder explicitly outside the graph. A refit overwrites the snapshot.

    Start each cursor at 1. Consume each nonnegative row including the last one,
    then continue at the returned cursor until zero. Traversal order is unspecified.
    """

    def __init__(self, boxes, sources=None, *, order=None):
        if sources is None:
            if not isinstance(boxes, (ti.Field, ti.Ndarray)):
                raise TypeError("expected device boxes")
            _positions(boxes)
            if boxes.shape[0] % 2:
                raise ValueError("expected low/high pairs")
            sources = np.arange(boxes.shape[0] // 2, dtype=np.int32)
        ids = np.asarray(sources)
        if ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu":
            raise ValueError("expected a nonempty integer ID vector")
        n = len(ids)
        if ids.min() < 0 or ids.max() > np.iinfo(np.int32).max or len(np.unique(ids)) != n:
            raise ValueError("expected distinct nonnegative i32 source IDs")
        order = np.arange(n) if order is None else permutation(order, n, message="expected a permutation of storage rows")
        self._allocate(n, boxes)
        self._ids = _field(ids)
        self._order.from_numpy(np.roll(order.astype(np.int32), (1 << self.depth) - n))
        self.refit(boxes)

    def _validate(self, boxes):
        if not isinstance(boxes, (ti.Field, ti.Ndarray)):
            raise TypeError("expected device boxes")
        _positions(boxes, self._n * 2)

    def refit(self, boxes):
        """Snapshot one generation. The caller orders this after the box writer."""
        self._validate(boxes)
        if isinstance(boxes, ti.Field):
            self._fixed(boxes)
        else:
            self._bound_array(boxes)

    def append_refit(self, builder, boxes):
        """Bind a graph vec3f array or capture a fixed field. Keep this index alive."""
        if isinstance(boxes, ti.Field):
            self._validate(boxes)
            builder.dispatch(type(self)._fixed, template_args={"self": self, "boxes": boxes})
        else:
            builder.dispatch(type(self)._bound_array, boxes, template_args={"self": self})

    @ti.kernel
    def _bound_array(self, boxes: ti.types.ndarray(ti.math.vec3, 1)):
        self._fit(boxes)

    @ti.kernel
    def _fixed(self, boxes: ti.template()):
        self._fit(boxes)

    def reorder(self, boxes):
        """Native Morton sort and refit in the same storage, without a host readback."""
        self._validate(boxes)
        self._rebuild_device(boxes)

    @ti.func
    def _center(self, boxes: ti.template(), i):
        lo, hi = boxes[2 * i], boxes[2 * i + 1]
        center = ti.math.vec3(0)
        if _active(lo, hi):
            center = 0.5 * lo + 0.5 * hi
        return center

    @ti.func
    def _fit(self, boxes: ti.template()):
        for i in range(self._n):
            j = 2 * self._order[i]
            lo, hi = boxes[j], boxes[j + 1]
            if not _active(lo, hi):
                lo, hi = ti.math.vec3(ti.math.inf), ti.math.vec3(-ti.math.inf)
            self._lo[self._n + i], self._hi[self._n + i] = lo, hi

        # Keep the mesh leaf kernel independent. One device-wide barrier per
        # level, skipping the incomplete suffix at the deepest branch level.
        for level in ti.static(range(self.depth - 1, -1, -1)):
            for j in range(1 << level, ti.static(min(self._n, 2 << level))):
                self._lo[j] = ti.min(self._lo[2 * j], self._lo[2 * j + 1])
                self._hi[j] = ti.max(self._hi[2 * j], self._hi[2 * j + 1])

    @ti.func
    def next_overlap(self, cursor, low, high):
        return self._next(cursor, low, high, 0.0, 0.0, False)

    @ti.func
    def next_ray(self, cursor, origin, direction, start, stop):
        return self._next(cursor, origin, direction, start, stop, True)

    @ti.func
    def _next(self, cursor, a, b, start, stop, ray: ti.template()):
        node, row, source, visited = cursor, -1, -1, 0
        if node < 0 or node >= 2 * self._n:
            node = 0
        near = start
        while node > 0 and row < 0:
            visited += 1
            lo, hi = self._lo[node], self._hi[node]
            accepted = False
            if ti.static(ray):
                segment = ray_aabb_interval(a, b, lo, hi, start, stop)
                accepted, near = segment.valid, segment.t_min
            else:
                accepted = (a <= b).all() and (a <= hi).all() and (lo <= b).all()
            if accepted and node < self._n:
                node *= 2
            else:
                if accepted:
                    row = self._order[node - self._n]
                    source = self._ids[row]
                # All matches are needed. Always visit the left subtree first,
                # so the heap path itself records all pending right siblings.
                if ti.static(ti.cfg.arch in (ti.cuda, ti.vulkan)):
                    # Trailing right edges lead to completed subtrees. Skip
                    # all of them before moving to the next right sibling.
                    path = ti.cast(node, ti.u32)
                    ones = ti.math.popcnt(path & ~(path + ti.u32(1)))
                    node >>= ti.cast(ones, ti.i32)
                else:
                    while node & 1:
                        node >>= 1
                if node:
                    node += 1
        return ti.Struct(cursor=node, row=row, source=source, near=near, visited=visited)
