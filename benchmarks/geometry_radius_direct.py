"""Bounded single-pass f32 consumers of a grouped RadiusIndex directory."""

import argparse
from operator import index
from time import perf_counter

import numpy as np
import taichi_forge as ti


@ti.func
def open_ball(m: ti.template(), i, j):
    radius = ti.cast(m.radius, ti.f32)
    return i != j and (m.x[i] - m.x[j]).norm_sqr() < radius * radius


@ti.func
def overlap(m: ti.template(), i, j, radii: ti.template()):
    distance = ti.sqrt((m.x[i] - m.x[j]).norm_sqr())
    return m.source[i] < m.source[j] and distance < radii[i] + radii[j]


@ti.func
def _add_missing(counter: ti.template(), count):
    # Account for rejected hits with u32 atomics even on devices without
    # i64 atomics. Each addition can carry at most once.
    extra = ti.cast(count, ti.u32)
    old = ti.atomic_add(counter[1], extra)
    if old + extra < old:
        ti.atomic_add(counter[2], ti.u32(1))


@ti.func
def _pair_count(counter: ti.template(), limit):
    written = ti.min(ti.cast(counter[0], ti.i64), ti.cast(limit, ti.i64))
    return written + ti.cast(counter[1], ti.i64) + (ti.cast(counter[2], ti.i64) << 32)


@ti.kernel
def _collect(
    m: ti.template(),
    radii: ti.template(),
    limit: ti.i32,
    counter: ti.types.ndarray(ti.u32, 1),
    scratch: ti.types.ndarray(ti.i32, 2),
) -> ti.i64:
    for k in ti.static(range(3)):
        counter[k] = ti.u32(0)
    invalid = 0
    if ti.static(radii is not None):
        # Validate isolated rows too. Pairwise checks cannot see a radius
        # that reaches beyond the stencil of an otherwise empty cell.
        for i in range(m.n):
            r = radii[i]
            bits = ti.bit_cast(r, ti.u32) & ti.u32(0x7FFFFFFF)
            bad_bits = bits >= ti.u32(0x7F800000) or (bits != 0 and bits < ti.u32(0x00800000))
            if bad_bits or r < 0 or r > m.radius * 0.5:
                ti.atomic_max(invalid, 1)
    ready = m.status[None] == 0 and invalid == 0
    for i in range(m.n):
        if ready:
            missed = 0
            for slot in range(m.stencil):
                b = m.bucket(i, slot)
                for z in range(b.begin, b.end):
                    j = m.order[z]
                    if m.member(i, j, b.cell):
                        hit = False
                        if ti.static(radii is None):
                            hit = open_ball(m, i, j)
                        else:
                            hit = overlap(m, i, j, radii)
                        if hit:
                            # After the first rejection this row counts
                            # locally. At most limit + n tickets are issued.
                            if missed:
                                missed += 1
                            else:
                                ticket = ti.atomic_add(counter[0], ti.u32(1))
                                if ticket < ti.cast(limit, ti.u32):
                                    dst = ti.cast(ticket, ti.i32)
                                    scratch[dst, 0] = m.group[i]
                                    scratch[dst, 1] = m.source[i]
                                    scratch[dst, 2] = m.source[j]
                                else:
                                    missed = 1
            if missed:
                _add_missing(counter, missed)
    # Report after the last consumer. Only a healthy snapshot can publish.
    total = _pair_count(counter, limit)
    if invalid:
        total = -2
    if m.status[None] != 0:
        total = -1
    return total


class PairCapacityError(ValueError):
    def __init__(self, required):
        self.required = required
        super().__init__(f"pair capacity exceeded, need {required} rows")


class DirectPairs:
    """Reusable scratch. Return independent (group, source, target) i32 rows.

    With no radii, use directed strict f32 balls excluding self. With a
    same-order scalar f32 Field, use strict sphere overlap, smaller ID first.
    These policies use only the directory, independent of CSR settings.
    Serialize with updates. Use fast_math=False and the current snapshot.
    """

    def __init__(self, capacity):
        self._capacity = index(capacity)
        if self._capacity < 0 or 12 * self._capacity >= 2**31:
            raise ValueError("expected a nonnegative pair capacity below the i32 byte limit")
        self._counter = ti.ndarray(ti.u32, shape=3)
        self._scratch = ti.ndarray(ti.i32, shape=(max(1, self._capacity), 3))

    def query(self, m, *, radii=None):
        if radii is not None and (
            not isinstance(radii, ti.Field)
            or radii.shape != (m.n,)
            or radii.dtype != ti.f32
            or hasattr(radii, "n")
        ):
            raise ValueError("expected one f32 radius per row")
        total = _collect(m, radii, self._capacity, self._counter, self._scratch)
        if total == -1:
            m.check()
            raise RuntimeError("snapshot changed during traversal")
        if total == -2:
            raise ValueError("expected normal f32 radii or zero in [0, radius/2]")
        if total > self._capacity:
            raise PairCapacityError(total)
        # Do not expose the unused tail or an earlier attempt's output.
        return self._scratch.to_numpy()[:total].copy()


def reference(x, groups, sources, radius, radii=None):
    """Exhaustive f32 reference with one source row in memory at a time."""
    rows = []
    for i, center in enumerate(x):
        delta = center - x
        d2 = (delta * delta).sum(axis=1, dtype=np.float32)
        keep = groups == groups[i]
        if radii is None:
            r = np.float32(radius)
            keep &= (sources != sources[i]) & (d2 < r * r)
        else:
            keep &= (sources > sources[i]) & (np.sqrt(d2) < radii[i] + radii)
        rows.extend((groups[i], sources[i], sources[j]) for j in np.flatnonzero(keep))
    return np.asarray(sorted(rows), dtype=np.int32).reshape(-1, 3)


def ordered(rows):
    # Atomic reservations have no inter-row order. Preserve multiplicities.
    return rows[np.lexsort(rows.T[::-1])]


def measure(shape, reps):
    from benchmarks.geometry_radius_motion import motion

    frames, _ = motion(shape, same_cell=True)
    n = len(frames[0])
    groups = np.zeros(n, "i")
    sources = np.random.default_rng(64).permutation(n).astype("i") - n // 2
    m = ti.geometry.RadiusIndex(n, 3, 1)
    current = ti.Vector.field(3, ti.f32, shape=n)
    radii = ti.field(ti.f32, shape=n)
    sizes = [(24 + (sources + t) % 9).astype("f") / 64 for t in range(len(frames))]
    m.rebuild(frames[-1], groups, sources)

    def sequence(output, spheres, expected):
        snapshots = []
        ti.sync()
        start = perf_counter()
        for t, x in enumerate(frames):
            current.from_numpy(x)
            m.move(current)
            if spheres:
                radii.from_numpy(sizes[t])
            snapshots.append(output.query(m, radii=radii if spheres else None))
        ti.sync()
        ms = 1000 * (perf_counter() - start) / len(frames)
        for rows, want in zip(snapshots, expected):
            np.testing.assert_array_equal(ordered(rows), want)
        return ms

    for spheres in (False, True):
        expected = [
            reference(x, groups, sources, m.radius, sizes[t] if spheres else None) for t, x in enumerate(frames)
        ]
        totals = list(map(len, expected))
        output = DirectPairs(max(totals))
        sequence(output, spheres, expected)
        samples = [sequence(output, spheres, expected) for _ in range(reps)]
        print(n, "overlaps" if spheres else "directed", "frames", len(frames), "pairs", min(totals), max(totals))
        print("ms/frame p50 p90", np.percentile(samples, [50, 90]).round(4))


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
    for shape in ((4, 4, 4), (8, 8, 16)):
        measure(shape, args.reps)
