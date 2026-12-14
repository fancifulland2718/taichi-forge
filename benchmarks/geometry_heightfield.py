"""Run python -m benchmarks.geometry_heightfield cpu|cuda|vulkan."""

import sys
import tracemalloc
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._terrain.heightfield import Heightfield

from benchmarks.geometry_ray_precision import identity


def timed(fn, repeats=32):
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        result = fn()
        ti.sync()
        samples.append(1000 * (perf_counter() - start))
    return result, np.round(np.percentile(samples, [50, 99]), 4)


def main(arch):
    ti.init(arch=arch, enable_fallback=False, fast_math=False, offline_cache=False)
    print(identity(arch))
    rng = np.random.default_rng(450)
    y, x = np.mgrid[-1:1:64j, -2:2:64j]
    h = (0.1 * x * y + 0.06 * np.cos(7 * y + 3 * x)).astype("f")
    ranges = ((-2, 2), (-1, 1))
    old, build = timed(lambda: Heightfield(h, *ranges), 1)
    f, replace = timed(lambda: old.replace(h, *ranges, base=0.015625), 1)
    payload = sum(a.nbytes for a in (f.heights, f.vertices, f.delta, f.triangles))
    print(
        "build/replace ms",
        build[0],
        replace[0],
        "host array bytes",
        payload,
        "BVH order and boxes bytes",
        52 * len(f.triangles),
    )
    xy = rng.uniform([-1.8, -0.8], [1.8, 0.8], (4096, 2)).astype("f")
    sample, cold = timed(lambda: f.sample(xy).check(), 1)
    print("first sample ms", cold[0])
    q = np.column_stack(
        (
            xy,
            sample["height"] + rng.uniform(0.04, 0.09, len(xy)),
            np.full(len(xy), 0.06),
        )
    ).astype("f")
    rays = np.column_stack(
        (xy, np.tile([0.6, 0.18, -0.12, -1, 0, 1], (len(xy), 1)))
    ).astype("f")
    for n in (1, 4096):
        for name, fn in [
            ("height", lambda: f.sample(xy[:n]).check()),
            ("tri_height", lambda: f.sample(xy[:n], linear=True).check()),
            ("distance", lambda: f.triangles_on_device(q[:n]).check()),
            ("ray", lambda: f.triangles_on_device(rays[:n], ray=True).check()),
        ]:
            _, cold = timed(fn, 1)
            a, ms = timed(fn)
            print(
                name,
                n,
                "first",
                cold[0],
                "ms",
                ms,
                "mean leaves",
                a["leaves"].mean() if "leaves" in a else "-",
            )
    fast = f.triangles_on_device(q[:128]).check()
    brute = f.triangles_on_device(q[:128], scan=True).check()
    print(
        "scan max gap delta",
        np.max(abs(fast["value"] - brute["value"])),
        "face mismatch",
        sum(fast["face"] != brute["face"]),
    )
    np.testing.assert_allclose(fast["value"], brute["value"], atol=3e-7)
    for linear in (False, True):
        for n in (1, 32):
            for name, fn in [
                ("gap", lambda: f.gaps(q[:n], linear=linear).check()),
                ("first", lambda: f.first(rays[:n], linear=linear).check()),
            ]:
                a, ms = timed(fn, 10)
                print(
                    "host",
                    linear,
                    name,
                    n,
                    "ms",
                    ms,
                    "cells",
                    np.mean([i.visited for i in a]),
                    "patches",
                    np.mean([i.patches for i in a]) if name == "gap" else "-",
                )
    # Stress the change of representation independently of the sampling policy.
    pair = [f.gaps(q[:128], linear=linear).check() for linear in (False, True)]
    for margin in (0.0, 0.01):
        flags = np.array(
            [[v.active(margin) for v in rows] for rows in pair], dtype=object
        )
        decided = np.array([None not in row for row in flags.T])
        print(
            "margin",
            margin,
            "flips",
            sum(flags[0, decided] != flags[1, decided]),
            "unresolved",
            sum(~decided),
        )
    print(
        "max width",
        max(g.upper - g.lower for g in pair[0]),
        "invalid axes",
        sum(not g.normal_valid for g in pair[0]),
    )
    tracemalloc.start()
    out = f.gaps(q[:32]).check()
    print(
        "32 gap Python peak bytes",
        tracemalloc.get_traced_memory()[1],
        "example",
        out[0],
    )
    tracemalloc.stop()


if __name__ == "__main__":
    main(getattr(ti, sys.argv[1]))
