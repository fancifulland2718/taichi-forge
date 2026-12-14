"""Finite capsule axis reference. Run with cpu, cuda or vulkan."""

import sys
import tracemalloc
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_segment import segments
from taichi_forge.geometry._terrain.heightfield_segment_screen import screen

from benchmarks.geometry_ray_precision import identity


def measure(field, rows, repeats=12, tolerance=1e-10):
    """Host inputs and outputs. Separate Python memory measurement."""

    def run():
        results = segments(field, rows, witness=True, tolerance=tolerance).check()
        flags = [(v.active(), v.active(0.01)) for v in results]
        ti.sync()
        return results, flags

    run()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        results, flags = run()
        times.append((perf_counter() - start) * 1000)
    tracemalloc.start()
    run()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    work = np.array([(v.cells, v.patches, v.survivors) for v in results])
    print(
        "batch",
        len(rows),
        repeats,
        "ms",
        np.round(np.percentile(times, [50, 99]), 4),
        "Python peak",
        peak,
        "work",
        np.percentile(work, [50, 99, 100], axis=0).round(2).tolist(),
        "unknown",
        sum(None in r for r in flags),
        flush=True,
    )


def compare(field, rows, margin=0.01, repeats=12):
    """One common threshold, with and without CPU review of uncertain rows."""

    def host():
        return np.array(
            [
                -1 if v is None else int(v)
                for v in (
                    s.active(margin)
                    for s in segments(field, rows, tolerance=1.0e-10).check()
                )
            ]
        )

    def device():
        return screen(field, rows, margin).check()

    truth = host()
    got = device()
    np.testing.assert_array_equal(got.state, truth)
    assert np.all((got.raw < 0) | (got.raw == truth))
    for name, fn in (("host", host), ("screen with review", device)):
        times = []
        for _ in range(repeats):
            start = perf_counter()
            fn()
            ti.sync()
            times.append(1000 * (perf_counter() - start))
        print(
            name,
            len(rows),
            margin,
            repeats,
            np.round(np.percentile(times, [50, 99]), 4),
            "reviews",
            len(got.reviewed_ids) if name != "host" else 0,
            "unresolved",
            sum(truth < 0),
            flush=True,
        )


def main(arch):
    ti.init(arch=arch, enable_fallback=False, fast_math=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    x = np.linspace(-1, 1, 17, dtype="f")
    f = Heightfield(
        np.tile(np.maximum(0, 0.125 - np.abs(x - 0.25)), (17, 1)), (-1, 1), (-1, 1)
    )
    row = np.array([[-0.5, 0, 0.1875, 0.5, 0, 0.1875, 5 / 64]], "f")
    print(segments(f, row, witness=True).check()[0])
    measure(f, row, 32)
    compare(f, row, 0.0, 32)
    measure(f, np.repeat(row, 32, axis=0))
    compare(f, np.repeat(row, 32, axis=0), 0.0)
    # Non-planar rectangular patches and different axis directions.
    yy, xx = np.mgrid[-1:1:19j, -1:1:17j]
    h = (0.04 * np.sin(3 * xx + yy) * np.cos(5 * yy)).astype("f")
    g = Heightfield(h, (-1, 1), (-1, 1))
    rng = np.random.default_rng(48)
    rows = rng.uniform(
        [-0.6, -0.6, 0.05, -0.6, -0.6, 0.05, 0.04],
        [0.6, 0.6, 0.12, 0.6, 0.6, 0.12, 0.09],
        (16, 7),
    ).astype("f")
    measure(g, rows)
    compare(g, rows)


if __name__ == "__main__":
    main(getattr(ti, sys.argv[1]))
