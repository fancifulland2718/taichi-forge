"""Ordered device neighborhoods in one caller-owned buffer."""

import argparse
from operator import index
from time import perf_counter

import numpy as np
import taichi_forge as ti

from benchmarks.geometry_radius_direct import PairCapacityError, open_ball


@ti.data_oriented
class OrderedRows:
    """Borrow input-row ranges during a synchronous consumer callback.

    Pass a directory-only RadiusIndex and a pure device predicate (m, i, j).
    Keep points, labels, predicate inputs and the buffer fixed throughout
    run(). The callback can enqueue multiple kernels reading the same rows.
    Publish its scratch outputs only after run() succeeds.
    """

    def __init__(self, directory, predicate):
        if directory.capacity:
            raise ValueError("use a directory without CSR storage")
        self.m = directory
        self.predicate = predicate
        self._ranges = ti.Vector.field(2, ti.i32, shape=directory.n)
        self._size = ti.field(ti.u32, shape=2)
        self._live = ti.field(ti.i32, shape=())
        self._busy = False

    @ti.func
    def span(self, i):
        lo, hi = 0, 0
        if self._live[None] == 1 and self.m.status[None] == 0:
            lo, hi = self._ranges[i][0], self._ranges[i][1]
        return lo, hi

    @ti.func
    def _reserve(self, count, limit):
        # A single reservation per row. Count every carry before deciding
        # whether any row can be written, without requiring i64 atomics.
        size = ti.cast(count, ti.u32)
        begin = ti.atomic_add(self._size[0], size)
        end = begin + size
        if end < begin:
            ti.atomic_add(self._size[1], ti.u32(1))
        bounds = ti.Vector([0, 0])
        if end >= begin and end <= ti.cast(limit, ti.u32):
            bounds = ti.Vector([ti.cast(begin, ti.i32), ti.cast(end, ti.i32)])
        return bounds

    @ti.func
    def _total(self):
        return ti.cast(self._size[0], ti.i64) + (ti.cast(self._size[1], ti.i64) << 32)

    @ti.func
    def _visit(self, i, ids: ti.template(), keep: ti.template(), write: ti.template(), exhaustive: ti.template()):
        lo, hi, count = 0, 0, 0
        if ti.static(write):
            lo, hi = self._ranges[i][0], self._ranges[i][1]
        for slot in range(ti.static(1 if exhaustive else self.m.stencil)):
            begin, end = 0, self.m.n
            cell = ti.Vector.zero(ti.i32, self.m.dim)
            if ti.static(not exhaustive):
                bucket = self.m.bucket(i, slot)
                begin, end, cell = bucket.begin, bucket.end, bucket.cell
            for z in range(begin, end):
                j = z
                member = False
                if ti.static(exhaustive):
                    member = self.m.group[i] == self.m.group[j]
                else:
                    j = self.m.order[z]
                    member = self.m.member(i, j, cell)
                if member and i != j:
                    if keep(self.m, i, j):
                        if ti.static(write):
                            pos = lo + count
                            if pos < hi:
                                # Insert directly into this row's final segment.
                                # Exhaustive traversal already visits j in order.
                                if ti.static(not exhaustive):
                                    while pos > lo:
                                        prev = ids[pos - 1]
                                        if prev < j:
                                            break
                                        ids[pos] = prev
                                        pos -= 1
                                ids[pos] = j
                        count += 1
        return count

    @ti.kernel
    def _build(self, ids: ti.types.ndarray(ti.i32, 1), limit: ti.i32, keep: ti.template(), exhaustive: ti.template()):
        self._live[None] = 0
        self._size[0], self._size[1] = ti.u32(0), ti.u32(0)
        ready = self.m.status[None] == 0
        for i in range(self.m.n):
            if ready:
                count = self._visit(i, ids, keep, False, exhaustive)
                self._ranges[i] = self._reserve(count, limit)
        fits = self.m.status[None] == 0 and self._total() <= limit
        mismatch = 0
        for i in range(self.m.n):
            if fits:
                count = self._visit(i, ids, keep, True, exhaustive)
                if count != self._ranges[i][1] - self._ranges[i][0]:
                    ti.atomic_max(mismatch, 1)
        if fits and not mismatch and self.m.status[None] == 0:
            self._live[None] = 1

    @ti.kernel
    def _finish(self, limit: ti.i32) -> ti.i64:
        total = self._total()
        if self.m.status[None] != 0:
            total = -1
        elif not self._live[None] and total <= limit:
            total = -2
        self._live[None] = 0
        return total

    def run(self, ids, consume, *, capacity=None, exhaustive=False):
        """Call consume() with borrowed rows and return the confirmed total.

        Invalid input or overflow can give the callback empty ranges.
        Use exhaustive=True for the small all-pairs control.
        """
        if self._busy:
            raise RuntimeError("ordered rows already in use")
        if not isinstance(ids, ti.ScalarNdarray) or ids.dtype != ti.i32 or len(ids.shape) != 1:
            raise ValueError("expected a flat i32 ndarray")
        limit = ids.shape[0] if capacity is None else index(capacity)
        if not 0 <= limit <= ids.shape[0] or limit >= 2**30:
            raise ValueError("invalid row capacity")
        self._busy = True
        try:
            self._build(ids, limit, self.predicate, exhaustive)
            consume()
            total = self._finish(limit)
        except Exception:
            self._live[None] = 0
            raise
        finally:
            self._busy = False
        if total == -1:
            self.m.check()
            raise RuntimeError("snapshot changed during consumption")
        if total == -2:
            raise ValueError("predicate changed between count and fill")
        if total > limit:
            raise PairCapacityError(total)
        return total


@ti.kernel
def sum_values(
    rows: ti.template(),
    ids: ti.types.ndarray(ti.i32, 1),
    values: ti.types.ndarray(ti.f32, 1),
    sums: ti.types.ndarray(ti.f32, 1),
):
    for i in range(rows.m.n):
        lo, hi = rows.span(i)
        value = ti.f32(0.0)
        for k in range(lo, hi):
            value += values[ids[k]]
        sums[i] = value


@ti.kernel
def sum_differences(
    rows: ti.template(),
    ids: ti.types.ndarray(ti.i32, 1),
    sums: ti.types.ndarray(ti.f32, 1),
    differences: ti.types.ndarray(ti.f32, 1),
):
    for i in range(rows.m.n):
        lo, hi = rows.span(i)
        value = ti.f32(0.0)
        for k in range(lo, hi):
            value += sums[ids[k]] - sums[i]
        differences[i] = value


def reference(x, groups, radius, values):
    """All pairs in input order. The f32 accumulation order matters."""
    neighbors = []
    r = np.float32(radius)
    for i, center in enumerate(x):
        d = center - x
        keep = (groups == groups[i]) & ((d * d).sum(axis=1) < r * r)
        keep[i] = False
        neighbors.append(np.flatnonzero(keep))
    sums, differences = np.zeros((2, len(x)), dtype="f")
    for i, row in enumerate(neighbors):
        for j in row:
            sums[i] += values[j]
    for i, row in enumerate(neighbors):
        for j in row:
            differences[i] += sums[j] - sums[i]
    return neighbors, sums, differences


def measure(shape, reps):
    from benchmarks.geometry_radius_motion import motion

    frames, _ = motion(shape, same_cell=True)
    n = len(frames[0])
    rng = np.random.default_rng(613)
    order = rng.permutation(n)
    frames = [x[order] for x in frames]
    groups = np.zeros(n, "i")
    sources = rng.permutation(n).astype("i") - n // 2
    weight = rng.standard_normal(n).astype("f")
    weight[::7] *= 2**20
    expected = [reference(x, groups, 1, weight) for x in frames]
    totals = [sum(map(len, rows)) for rows, _, _ in expected]
    capacity = max(totals)
    m = ti.geometry.RadiusIndex(n, 3, 1)
    m.rebuild(frames[-1], groups, sources)
    current = ti.Vector.field(3, ti.f32, shape=n)
    rows = OrderedRows(m, open_ball)
    ids = ti.ndarray(ti.i32, shape=capacity)
    values, sums, differences = [ti.ndarray(ti.f32, shape=n) for _ in range(3)]
    values.from_numpy(weight)

    def consume():
        sum_values(rows, ids, values, sums)
        sum_differences(rows, ids, sums, differences)

    def step(x, exhaustive):
        current.from_numpy(x)
        m.move(current)
        return rows.run(ids, consume, exhaustive=exhaustive)

    # Inspect one frame at a time before timing. No host neighbor lists
    # participate in construction or in either device computation.
    for exhaustive in (True, False):
        for t, x in enumerate(frames):
            assert step(x, exhaustive) == totals[t]
            want, first, second = expected[t]
            spans, data = rows._ranges.to_numpy(), ids.to_numpy()
            for i, (lo, hi) in enumerate(spans):
                np.testing.assert_array_equal(data[lo:hi], want[i], err_msg=f"frame {t}, row {i}")
            np.testing.assert_array_equal(sums.to_numpy(), first)
            np.testing.assert_array_equal(differences.to_numpy(), second)

    def sequence(exhaustive):
        ti.sync()
        start = perf_counter()
        counts = [step(x, exhaustive) for x in frames]
        ti.sync()
        ms = (perf_counter() - start) * 1000 / len(frames)
        assert counts == totals
        np.testing.assert_array_equal(sums.to_numpy(), expected[-1][1])
        np.testing.assert_array_equal(differences.to_numpy(), expected[-1][2])
        return ms

    samples = np.empty((reps, 2))
    for trial in range(reps):
        for exhaustive in ((True, False) if trial % 2 else (False, True)):
            samples[trial, int(exhaustive)] = sequence(exhaustive)
    print(n, "frames", len(frames), "edges", min(totals), capacity)
    print("bytes for IDs, ranges and counters", 4 * capacity, 8 * n, 12)
    for name, times in zip(("directory", "all pairs"), samples.T):
        print(name, "ms/frame p50 p90", np.percentile(times, [50, 90]).round(4))
    print("directory wins", np.sum(samples[:, 0] < samples[:, 1]), reps)


if __name__ == "__main__":
    from benchmarks.geometry_ray_precision import identity

    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    parser.add_argument("--reps", type=int, default=12)
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, fast_math=False, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    for size in ((4, 4, 4), (8, 8, 16)):
        measure(size, args.reps)
