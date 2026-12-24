"""Compare complete open-ball queries over the same synthetic motion."""

import argparse
from itertools import product
from time import perf_counter

import numpy as np
import taichi_forge as ti

from benchmarks.geometry_ray_precision import identity


def motion(shape):
    # Unit = 1/64. Spacing 54, maximum excursion 12 along x. Rows two
    # sites apart stay at least 84 units apart, outside even the 80-unit
    # candidate radius. Hence each site has at most 26 possible neighbors.
    grid = np.indices(shape, dtype=np.int32).reshape(3, -1).T.copy()
    rows = np.arange(len(grid), dtype=np.int32)
    wave = np.array([0, 4, 8, 12, 12, 8, 4, 0, 0, -4, -8, -12, -12, -8, -4, 0], "i")
    frames, truth = [], []
    for t in range(len(wave)):
        ticks = 54 * grid
        ticks[:, 0] += wave[(grid @ [5, 3, 7] + t) % len(wave)]
        frames.append(ticks.astype("f") / 64)
        expected = np.full((len(rows), 26), -1, "i")
        for k, step in enumerate(s for s in product((-1, 0, 1), repeat=3) if any(s)):
            other = grid + step
            i = rows[((other >= 0) & (other < shape)).all(axis=1)]
            j = np.ravel_multi_index(other[i].T, shape)
            hit = ((ticks[i] - ticks[j]) ** 2).sum(axis=1) < 64**2
            expected[i[hit], k] = j[hit]
        truth.append(np.sort(expected, axis=1))
    return frames, truth


def query(index, current, cached, candidates):
    @ti.kernel
    def consume(out: ti.types.ndarray(ti.i32, 2)):
        for i in range(index.n):
            count = 0
            if ti.static(cached):
                lo, hi = index.neighbors(i)
                for z in range(lo, hi):
                    j = index.ids[z]
                    hit = True
                    if ti.static(candidates):
                        # These small dyadic differences and squares are exact.
                        delta = ti.cast(current[i], ti.f64) - ti.cast(current[j], ti.f64)
                        hit = delta.norm_sqr() < 1.0
                    if hit:
                        if count < 26:
                            out[i, count] = j
                        count += 1
            else:
                for slot in range(index.stencil):
                    bucket = index.bucket(i, slot)
                    for z in range(bucket.begin, bucket.end):
                        j = index.order[z]
                        if index.accepts(i, j, bucket.cell):
                            if count < 26:
                                out[i, count] = j
                            count += 1
            for k in range(count, 26):
                out[i, k] = -1
            out[i, 26] = count

    return consume


def compare(shape, reps):
    frames, truth = motion(shape)
    n = len(frames[0])
    groups, ids = np.zeros(n, "i"), np.arange(n, dtype="i")
    exact = ti.geometry.RadiusIndex(n, 3, 1, closed=False, capacity=26 * n)
    wide = ti.geometry.RadiusIndex(n, 3, 1.25, capacity=26 * n)
    current = ti.Vector.field(3, ti.f32, shape=n)
    out = ti.ndarray(ti.i32, shape=(n, 27))
    direct = query(exact, current, False, False)
    consumers = dict(
        rebuild=direct,
        move=direct,
        csr=query(exact, current, True, False),
        candidates=query(wide, current, True, True),
    )

    def sequence(mode):
        cached = mode in ("csr", "candidates")
        index = wide if mode == "candidates" else exact
        snapshots, anchor, builds = [], None, 0
        ti.sync()
        start = perf_counter()
        for t, x in enumerate(frames):
            if mode == "candidates":
                current.from_numpy(x)
                # Each endpoint has moved by at most half the extra radius
                # since the *build*, so the old CSR still covers every hit.
                if anchor is None or np.abs(x - anchor).sum(axis=1).max() > 0.125:
                    anchor = x.copy()
                    index.rebuild(x, groups, ids)
                    index.cache()
                    builds += 1
            else:
                if mode == "rebuild" or t == 0:
                    index.rebuild(x, groups, ids)
                else:
                    current.from_numpy(x)
                    index.move(current)
                if cached:
                    index.cache()
                    builds += 1
            consumers[mode](out)
            index.check(cached=cached)
            snapshots.append(out.to_numpy())
        ti.sync()
        ms = (perf_counter() - start) * 1000 / len(frames)
        for got, want in zip(snapshots, truth):
            np.testing.assert_array_equal(got[:, 26], (want >= 0).sum(axis=1))
            np.testing.assert_array_equal(np.sort(got[:, :26], axis=1), want)
        return ms, builds

    times = {mode: [] for mode in consumers}
    builds = {}
    modes = list(consumers)
    for mode in modes:
        _, builds[mode] = sequence(mode)
    for step in range(reps):
        for mode in modes:
            elapsed, count = sequence(mode)
            assert count == builds[mode]
            times[mode].append(elapsed)
        modes = modes[1:] + modes[:1]
    counts = [int((v >= 0).sum()) for v in truth]
    changed = [int(np.any(a != b, axis=1).sum()) for a, b in zip(truth, truth[1:])]
    assert min(changed) > 0
    print(n, "frames", len(frames), "edges", min(counts), max(counts), "changed rows", min(changed), max(changed))
    for mode, samples in times.items():
        print(mode, "CSR builds", builds[mode], "ms/frame p50 p90", np.percentile(samples, [50, 90]).round(4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    parser.add_argument("--reps", type=int, default=12)
    args = parser.parse_args()
    backend = getattr(ti, args.arch)
    ti.init(arch=backend, fast_math=False, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == backend
    print(identity(backend))
    for size in ((4, 4, 4), (8, 8, 16)):
        compare(size, args.reps)
