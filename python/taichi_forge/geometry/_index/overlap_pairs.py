"""Private closed-AABB join with generation-checked, caller-sized CSR storage."""

from operator import index

import numpy as np

import taichi_forge as ti

from .box_index import _active, _BoxIndex
from .._core.storage import _field, _vector_table


class BoxRows:
    """Borrow alternating lo/hi and a publication counter per world.

    Each world repeats one table of unique (object, source) labels. Serialize
    writes and advance the counter after each change, including local resets.
    Reversed or nonfinite boxes are disabled. Counters must not wrap.
    """

    def __init__(self, boxes, labels, version):
        keys = np.asarray(labels)
        if (
            keys.ndim != 2
            or keys.shape[1] != 2
            or not len(keys)
            or keys.dtype.kind not in "iu"
            or keys.min() < 0
            or keys.max() >= 2**31
            or len(np.unique(keys, axis=0)) != len(keys)
        ):
            raise ValueError("expected unique nonnegative object/source keys")
        if not isinstance(version, ti.Field) or len(version.shape) != 1 or version.dtype != ti.i32:
            raise ValueError("expected one i32 counter per world")
        self.worlds = version.shape[0]
        self.n = len(keys)
        self.size = self.n * self.worlds
        _vector_table(boxes)
        if not isinstance(boxes, ti.Field) or boxes.shape != (2 * self.size,) or self.size >= 2**30:
            raise ValueError("expected two vec3f rows per box")
        self.boxes, self.version = boxes, version
        self.key = _field(keys)


@ti.data_oriented
class OverlapPairs:
    """Set right=None for unordered self pairs. Output order is unspecified.

    Status is -1 before publication, 0 on success, 1 on overflow and 2
    on stale input or inconsistent counts. Read ranges only on success.
    """

    def __init__(self, left, right=None, *, capacity, indexed=False, order=None):
        self.left, self.right = left, right if right is not None else left
        self.unordered = self.left is self.right
        self.capacity = index(capacity)
        if (
            self.capacity < 0
            or self.capacity >= 2**31
            or left.worlds != self.right.worlds
            or left.size * self.right.n >= 2**31
        ):
            raise ValueError("invalid capacity, worlds or worst-case prefix")
        self.indexed = bool(indexed)
        if indexed:
            self.tree = _BoxIndex(self.right.boxes, np.arange(self.right.size), order=order)
        self.stamp = ti.Vector.field(2, ti.i32, shape=left.worlds)
        self.offset = ti.field(ti.i32, shape=left.size + 1)
        self.scan = ti.algorithms.PrefixSumExecutor(left.size + 1)
        self.rows = ti.Vector.field(2, ti.i32, shape=max(self.capacity, 1))
        self.status = ti.field(ti.i32, shape=())
        self.status[None] = -1
        self._counted = False

    @ti.func
    def _version(self, w):
        return ti.Vector([self.left.version[w], self.right.version[w]])

    @ti.func
    def _accept(self, i, j):
        ok = i // self.left.n == j // self.right.n
        if ti.static(self.unordered):
            a, b = self.left.key[i % self.left.n], self.right.key[j % self.right.n]
            ok = ok and (a.x < b.x or (a.x == b.x and a.y < b.y))
        return ok

    @ti.func
    def _append(self, i, j, k, write: ti.template()):
        if ti.static(write):
            if self.offset[i] + k < self.offset[i + 1]:
                self.rows[self.offset[i] + k] = ti.Vector([i, j])

    @ti.kernel
    def _visit(self, write: ti.template()):
        if ti.static(not write):
            self.status[None] = -1
            self.offset[0] = 0
            for w in self.stamp:
                self.stamp[w] = self._version(w)
        for i in range(self.left.size):
            if not ti.static(write) or self.status[None] == 0:
                lo, hi = self.left.boxes[2 * i], self.left.boxes[2 * i + 1]
                k = 0
                if _active(lo, hi):
                    first = (i // self.left.n) * self.right.n
                    if ti.static(self.indexed):
                        cursor = 1
                        while cursor:
                            leaf = self.tree.next_overlap(cursor, lo, hi)
                            cursor = leaf.cursor
                            if leaf.row >= 0:
                                if self._accept(i, leaf.row):
                                    self._append(i, leaf.row, k, write)
                                    k += 1
                    else:
                        for j in range(first, first + self.right.n):
                            a, b = self.right.boxes[2 * j], self.right.boxes[2 * j + 1]
                            if self._accept(i, j) and _active(a, b) and (lo <= b).all() and (a <= hi).all():
                                self._append(i, j, k, write)
                                k += 1
                if ti.static(write):
                    if self.offset[i] + k != self.offset[i + 1]:
                        ti.atomic_max(self.status[None], 2)
                else:
                    self.offset[i + 1] = k

    @ti.kernel
    def validate(self, publish: ti.i32):
        if publish:
            self.status[None] = ti.cast(self.offset[self.left.size] > self.capacity, ti.i32)
        for w in self.stamp:
            if (self.stamp[w] != self._version(w)).any():
                ti.atomic_max(self.status[None], 2)

    def count(self):
        if self.indexed:
            self.tree.refit(self.right.boxes)
        self._visit(False)
        self.scan.run(self.offset)
        self._counted = True

    def emit(self):
        if not self._counted:
            raise ValueError("count required")
        self.validate(1)
        self._visit(True)

    def run(self):
        self.count()
        self.emit()

    @ti.kernel
    def report(self) -> ti.math.ivec2:
        return ti.Vector([self.status[None], self.offset[self.left.size]])

    def require(self):
        self.validate(0)
        status, total = self.report()
        if status == 1:
            raise OverflowError(f"need {total} raw pairs")
        if status != 0:
            raise ValueError("missing or stale pairs")
        return int(total)

    @ti.func
    def key(self, k):
        ij = self.rows[k]
        a, b = self.left.key[ij.x % self.left.n], self.right.key[ij.y % self.right.n]
        return ti.Vector([ij.x // self.left.n, a.x, a.y, b.x, b.y])
