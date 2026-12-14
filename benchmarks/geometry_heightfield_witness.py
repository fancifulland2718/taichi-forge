"""Run python -m benchmarks.geometry_heightfield_witness cpu|cuda|vulkan."""

import sys
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_screen import Screen
from taichi_forge.geometry._terrain.heightfield_witness import CLUSTER, FINE, STANDARD, contacts

from benchmarks.geometry_ray_precision import identity


def synthetic():
    rng = np.random.default_rng(460)
    h = np.tile(rng.uniform(-0.025, 0.025, 49).astype("f"), (33, 1))
    h[14:16, ::3] += 0.0125
    return Screen(Heightfield(h, (-3, 3), (-1, 1))), rng.uniform(
        [-2.8, -0.8, 0.026, 0.02], [2.8, 0.8, 0.095, 0.085], (4096, 4)
    ).astype("f")


def timed(fn, repeats):
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        result = fn()
        ti.sync()
        samples.append(1000 * (perf_counter() - start))
    return result, np.round(np.percentile(samples, [50, 99]), 4).tolist()


def measure(screen, q, margin=0.01, limits=FINE, repeats=32, host_repeats=3):
    def run(host):
        return contacts(screen, q, margin, limits=limits, host_only=host).check()

    def classify():
        return screen.classify(q, margin).check()

    classify()
    _, first = timed(lambda: run(False), 1)
    _, decision = timed(classify, repeats)
    result, full = timed(lambda: run(False), repeats)
    ids = result.ids
    host, cpu = timed(lambda: run(True), host_repeats)
    np.testing.assert_array_equal(host.ids, ids)
    ok = host.usable & result.usable
    # Compare only delivered directions. Unavailability is reported separately.
    if ok.any():
        e = np.linalg.norm(host.point[ok] - result.point[ok], axis=1)
        assert np.all(e <= host.position_error[ok] + result.position_error[ok])
        assert np.all(
            np.linalg.norm(host.axis[ok] - result.axis[ok], axis=1)
            <= host.angle_error[ok] + result.angle_error[ok]
        )
        assert np.all(host.gap[ok, 0] <= result.gap[ok, 1]) and np.all(
            result.gap[ok, 0] <= host.gap[ok, 1]
        )
    print(
        "batch",
        len(q),
        margin,
        limits[0],
        "hits",
        len(ids),
        "raw/review/final/host",
        int(sum(result.raw >= CLUSTER)),
        int(sum(result.reviewed)),
        int(sum(result.usable)),
        int(sum(host.usable)),
        "same",
        np.array_equal(host.usable, result.usable),
        "first",
        first[0],
        "screen/host/device+review",
        decision,
        cpu,
        full,
        flush=True,
    )
    if len(ids):
        print(
            "p50/p99/max cells, review patches, host patches",
            np.percentile(
                [result.cells, result.patches, host.patches], [50, 99, 100], axis=1
            ).tolist(),
            "status",
            np.bincount(result.status),
            flush=True,
        )
    return result, host


def main(arch):
    ti.init(arch=arch, enable_fallback=False, fast_math=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    screen, q = synthetic()
    for limits in (STANDARD, FINE):
        measure(screen, q, limits=limits)


if __name__ == "__main__":
    main(getattr(ti, sys.argv[1]))
