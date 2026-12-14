"""Synchronized particle neighborhood and local moment replay."""

import argparse
import tracemalloc
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._index.radius import RadiusIndex

from benchmarks.geometry_ray_precision import identity


def moments(m, mode):
    """Compile one fixed consumer. Center offsets keep the second moment local."""

    @ti.kernel
    def evaluate(out: ti.types.ndarray(ti.f32, 2)):
        for i in range(m.n):
            count, visits, occupied = 0, 0, 0
            mean = ti.Vector.zero(ti.f32, 3)
            covariance = ti.Matrix.zero(ti.f32, 3, 3)
            mass = 0.0
            for k in range(ti.static(m.stencil if mode == "index" else 1)):
                low, high = 0, m.n
                c = ti.Vector.zero(ti.i32, 3)
                if ti.static(mode == "index"):
                    b = m.bucket(i, k)
                    low, high, c = b.begin, b.end, b.cell
                elif ti.static(mode == "csr"):
                    low, high = m.neighbors(i)
                for z in range(low, high):
                    j = z
                    keep = 1
                    visits += 1
                    if ti.static(mode == "index"):
                        j = m.order[z]
                        keep = m.member(i, j, c)
                    elif ti.static(mode == "csr"):
                        j = m.ids[z]
                    if keep:
                        occupied += 1
                        if ti.static(mode != "csr"):
                            keep = m.within(i, j)
                        if keep:
                            u = (m.x[j] - m.x[i]) / m.radius
                            w = 1.0 / (1.0 + u.norm_sqr())
                            count += 1
                            mass += w
                            mean += w * u
                            covariance += w * u.outer_product(u)
            if mass > 0:
                mean /= mass
                covariance = covariance / mass - mean.outer_product(mean)
            out[i, 0] = count
            out[i, 1] = visits
            out[i, 2] = occupied
            for k in ti.static(range(3)):
                out[i, 3 + k] = mean[k]
                for j in ti.static(range(3)):
                    out[i, 6 + 3 * k + j] = covariance[k, j]

    return evaluate


def reference(x, g, radius, include_self=False):
    out = np.zeros((len(x), 15))
    for i, p in enumerate(x):
        d = x.astype(float) - p
        mask = (g == g[i]) & ((d * d).sum(1) <= float(np.float32(radius)) ** 2)
        mask[i] = include_self
        u = d[mask] / radius
        out[i, 0] = len(u)
        if len(u):
            w = 1 / (1 + (u * u).sum(1))
            mu = np.average(u, axis=0, weights=w)
            out[i, 3:6] = mu
            out[i, 6:] = (((u - mu).T * w) @ (u - mu) / w.sum()).ravel()
    return out


def timer(fn, reps):
    fn()
    fn()
    ti.sync()
    times = []
    for _ in range(reps):
        t = perf_counter()
        fn()
        ti.sync()
        times.append((perf_counter() - t) * 1.0e3)
    return np.round(np.percentile(times, [50, 99]), 5).tolist()


def run(n, reps):
    rng = np.random.default_rng(3101)
    x = (rng.random((n // 2, 3), dtype=np.float32) - 0.5) * np.float32(np.cbrt(n / 4))
    x = np.tile(x, (2, 1))
    g = np.repeat(np.arange(2, dtype="i"), n // 2)
    ids = np.tile(rng.permutation(n // 2).astype("i"), 2)
    moved = x.copy()
    moved[::2, 0] += 0.25
    t = perf_counter()
    m = RadiusIndex(n, 3, 1.0, capacity=32 * n)
    m.rebuild(x, g, ids)
    ti.sync()
    print("cold ms", n, round((perf_counter() - t) * 1.0e3, 3))
    out = ti.ndarray(ti.f32, shape=(n, 15))
    expected = reference(x, g, 1.0)
    flip = [False]

    def move():
        flip[0] = not flip[0]
        m.rebuild(moved if flip[0] else x, g, ids)

    print("moving", timer(move, reps))
    fields = [ti.Vector.field(3, ti.f32, shape=n) for _ in range(2)]
    for a, b in zip(fields, (x, moved)):
        a.from_numpy(b)

    def update():
        flip[0] = not flip[0]
        m.move(fields[int(flip[0])])

    print("device move", timer(update, reps))
    m.rebuild(x, g, ids)
    print("edges", m.cache(), "cache", timer(m.cache, reps))
    consumers = {}
    for mode in ("brute", "index", "csr"):
        kernel = moments(m, mode)
        consumers[mode] = kernel

        def consume():
            kernel(out)

        consume()
        m.check(cached=mode == "csr")
        y = out.to_numpy()
        np.testing.assert_array_equal(y[:, 0], expected[:, 0])
        np.testing.assert_allclose(y[:, 3:], expected[:, 3:], atol=1e-6, rtol=0)
        print(mode, y[:, :3].sum(0), timer(consume, reps), timer(lambda: [consume() for _ in range(8)], reps))

        def frame(repeats):
            update()
            if mode == "csr":
                m.cache()
            for _ in range(repeats):
                consume()
            m.check(cached=mode == "csr")

        if mode != "brute":
            print("update+1/8", timer(lambda: frame(1), reps), timer(lambda: frame(8), reps))
            if n == 2048:
                print("update+32", timer(lambda: frame(32), reps))
            m.rebuild(x, g, ids)
        if mode == "index":
            builder = ti.graph.GraphBuilder()
            builder.dispatch(kernel, ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "out", ti.f32, ndim=2))
            graph = builder.compile()

            def replay():
                graph.run({"out": out})

            for p in (moved, x):
                m.rebuild(p, g, ids)
                replay()
                m.check()
                np.testing.assert_array_equal(out.to_numpy()[:, 0], reference(p, g, 1.0)[:, 0])
            elapsed = timer(replay, reps)
            stats = graph.execution_stats()
            print("graph", elapsed, stats.execution_path, stats.fallback_reason)
            batch = ti.graph.GraphBuilder()
            for k in range(8):
                batch.dispatch(kernel, ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "out", ti.f32, ndim=2))
            graph = batch.compile()
            elapsed = timer(replay, reps)
            stats = graph.execution_stats()
            m.check()
            np.testing.assert_allclose(out.to_numpy(), y, atol=1e-6)
            print("graph8", elapsed, stats.execution_path, stats.fallback_reason)
            m.cache()
    # Pair both strategies on identical poses, alternating submission order.
    if n == 2048:
        for k in (1, 8, 32):
            costs = [[], []]
            for i in range(reps):
                for cache in (i % 2, 1 - i % 2):
                    ti.sync()
                    start = perf_counter()
                    m.move(fields[(i // 2) % 2])
                    if cache:
                        m.cache()
                    for _ in range(k):
                        consumers["csr" if cache else "index"](out)
                    m.check(cached=bool(cache))
                    ti.sync()
                    costs[cache].append((perf_counter() - start) * 1e3)
            print(
                "paired",
                k,
                np.percentile(costs, [50, 99], axis=1).T.round(5).tolist(),
                int(np.sum(np.array(costs[1]) < costs[0])),
            )
    tracemalloc.start()
    move()
    m.cache()
    ti.sync()
    print("host peak", tracemalloc.get_traced_memory()[1], "sort peak", m.sort.workspace_bytes_peak)
    tracemalloc.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    parser.add_argument("--reps", type=int, default=24)
    args = parser.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, fast_math=False, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    for size in (64, 2048):
        run(size, args.reps)
