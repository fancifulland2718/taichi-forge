"""End-to-end grouped neighbor attribute sums on a fixed synthetic layout."""

import argparse
from time import perf_counter

import numpy as np
import taichi_forge as ti

from benchmarks.geometry_ray_precision import identity
from taichi_forge.geometry._core.topology import _inverse
from taichi_forge.geometry._index.knn import _search


K = 8
BATCHES = 8
SCALE = 2**14


def cloud(n):
    rng = np.random.default_rng(623)
    order = rng.permutation(n)
    ticks = rng.integers(-128, 129, size=(n, 3), dtype=np.int32) * 512
    groups = np.repeat(np.array([-9, 0, 4, 2**30], "i"), n // 4)[order]
    ids = np.tile(np.arange(n // 4, dtype="i") - n // 8, 4)[order]
    attributes = rng.integers(-500, 501, size=(n, 2), dtype=np.int32)
    # Front-load witnesses so the short batch also sees an f32 distance
    # tie, an empty row, coincident points and a tie across the kth slot.
    ticks[:16] = 0
    ticks[1:3, 0] = SCALE
    ticks[1, 2] = 1
    ticks[6:16, 0] = SCALE
    groups[:3], groups[3], groups[4:16] = -3, -2, -1
    ids[:3], ids[3], ids[4:16] = [0, -1, 1], 0, np.arange(5, -7, -1)
    return ticks, groups, ids, attributes


def reference(ticks, groups, ids):
    # Integer arithmetic and a complete sort, one row at a time.
    grouped = {g: np.flatnonzero(groups == g) for g in np.unique(groups)}
    rows = np.full((len(ticks), K), -1, "i")
    distance = np.full(rows.shape, np.inf)
    for i, g in enumerate(groups):
        others = grouped[g]
        others = others[others != i]
        diff = ticks[others].astype(np.int64) - ticks[i]
        d2 = np.einsum("ij,ij->i", diff, diff)
        best = np.lexsort((ids[others], d2))[:K]
        rows[i, : len(best)] = others[best]
        distance[i, : len(best)] = d2[best] / SCALE**2
    assert rows[0, :2].tolist() == [2, 1] and rows[3, 0] == -1
    assert rows[4].tolist() == [5, 15, 14, 13, 12, 11, 10, 9]
    return rows, distance


def upload(a):
    dtype = {np.dtype("i"): ti.i32, np.dtype("f"): ti.f32, np.dtype("d"): ti.f64}[a.dtype]
    result = ti.ndarray(dtype, shape=a.shape)
    result.from_numpy(np.ascontiguousarray(a))
    return result


def measure(fn, reps):
    fn()
    samples = []
    for _ in range(reps):
        ti.sync()
        start = perf_counter()
        fn()
        ti.sync()
        samples.append(1000 * (perf_counter() - start))
    return np.median(samples)


def diagnose(x, g, ids, batches, truth, reps):
    """Two separate controls with the same group order and search kernel."""
    labels, dense = np.unique(g, return_inverse=True)
    dense = dense.ravel().astype("i")
    offsets, members = _inverse(dense, len(labels))
    layout = (x, ids, dense, offsets.astype("i"), members)
    for resident in (False, True):
        prepare = upload if resident else np.ascontiguousarray
        inputs = tuple(map(prepare, layout))
        # One output per batch. The short groups must retain their padding.
        args = []
        for q in batches:
            rows = np.full((len(q), K), -1, "i")
            args.append((prepare(q), prepare(rows), prepare(np.full(rows.shape, np.inf))))

        def search():
            for batch in args:
                _search(*inputs, *batch, 3)

        elapsed = measure(search, reps)
        for q, (_, r, d) in zip(batches, args):
            np.testing.assert_array_equal(r.to_numpy() if resident else r, truth[0][q])
            np.testing.assert_array_equal(d.to_numpy() if resident else d, truth[1][q])
        print("diagnostic", "resident" if resident else "external", "ms/sequence", round(elapsed, 4))


def schedule(index, x, g, ids, size):
    index.rebuild(x, g, ids)
    voxels = index.voxel_groups()
    return voxels.members.reshape(BATCHES, -1)[:, :size]


def baseline(index, x, g, ids, attributes, size):
    start = perf_counter()
    batches = schedule(index, x, g, ids, size)
    prepared = perf_counter()
    output = np.zeros_like(attributes)
    query = 0.0
    for q in batches:
        before = perf_counter()
        result = ti.geometry.knn(x, g, ids, K, query_rows=q, method="device")
        assert result.method == "device"
        query += perf_counter() - before
        valid = np.arange(K) < result.counts[:, None]
        values = attributes[np.maximum(result.rows, 0)]
        output[q] = (values * valid[:, :, None]).sum(axis=1, dtype=np.int32)
    ti.sync()
    end = perf_counter()
    return output, np.array([end - start, prepared - start, query, end - prepared - query]) * 1000


def run(n, reps):
    ticks, g, ids, attributes = cloud(n)
    x = ticks.astype("f") / SCALE
    truth = reference(ticks, g, ids)
    index = ti.geometry.RadiusIndex(n, 3, 0.75)
    for size in (32, n // BATCHES):
        batches = schedule(index, x, g, ids, size)
        print("points", n, "queries/batch", size, "batches", BATCHES, "k", K)
        wanted = np.zeros_like(attributes)
        for i in batches.ravel():
            valid = truth[0][i]
            wanted[i] = attributes[valid[valid >= 0]].sum(axis=0)
        diagnose(x, g, ids, batches, truth, reps)
        samples = []
        for trial in range(reps + 1):
            ti.sync()
            output, elapsed = baseline(index, x, g, ids, attributes, size)
            np.testing.assert_array_equal(output, wanted)
            if trial:
                samples.append(elapsed)
        print("baseline ms/sequence p50 total layout query gather", np.median(samples, axis=0).round(4))
        print("baseline p90 total", round(np.percentile(np.array(samples)[:, 0], 90), 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    parser.add_argument("--points", type=int, choices=(1024, 16384), default=16384)
    parser.add_argument("--reps", type=int, default=9)
    args = parser.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, fast_math=False, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    run(args.points, args.reps)
