"""Standalone mixed pointer example and equal-answer timings."""

import json
import sys
import tracemalloc
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._collision.layers import Rays
from taichi_forge.geometry._collision.mixed_pick import MixedPick
from taichi_forge.geometry._collision.scene import Assets, Instances, Solid
from taichi_forge.geometry._queries.grid_rays import GridRays

from benchmarks.geometry_grid_rays import batch
from benchmarks.geometry_ray_precision import identity


def build():
    # A closed box with only its two near triangles visible.
    x = np.array([[x, y, z] for x in (0, 1) for y in (-1, 1) for z in (-1, 1)], "f")
    faces = []
    for a, b, c, d in (
        (0, 1, 3, 2),
        (4, 6, 7, 5),
        (0, 4, 5, 1),
        (2, 3, 7, 6),
        (0, 2, 6, 4),
        (1, 5, 7, 3),
    ):
        faces.extend([[a, b, c], [a, c, d]])
    assets = Assets([Solid(x, np.array(faces, "i"))], [[1, 1] + [0] * 10])
    pose = np.eye(3, 4, dtype="f")[None]
    pose[0, 0, 3] = 0.75
    world = Instances(assets, [17], [0], pose)
    field = ti.field(ti.f32, (32,) * 3)
    x, y, z = np.indices(field.shape, dtype="f") / 32
    data = [x - 0.3125 + y / 8, x - 0.375 + z / 8]
    field.from_numpy(data[0])
    grid = GridRays(field, 0, 1 / 32)
    return MixedPick(world, grid, 99), pose, grid, data


def example():
    start = perf_counter()
    picker, pose, grid, data = build()
    rows = np.array([[0, 0.25, 0.125, 2, 0, 0, 0, 0.5]], "f")
    first = picker.first(rows)[0]
    second = picker.next(first)
    assert first.group[0].object_id == 99 and second.group[0].object_id == 17
    ti.sync()
    print("build and first two groups ms", 1000 * (perf_counter() - start))
    print(first.group, second.group)
    return picker, pose, grid, data


def measure(picker, pose, grid, data, n, reps=16):
    rows = np.tile(np.array([0, 0.25, 0.125, 2, 0, 0, 0, 0.5], "f"), (n, 1))
    rows[:, 1] = np.linspace(0.25, 0.75, n)
    out = np.empty((n, 15))

    def run(j, mode):
        pose[0, 0, 3] = 0.1875 if j % 2 else 0.75
        picker.world.update([17], pose)
        grid.x.from_numpy(data[j % 2])
        if mode == "device":
            m = Rays(picker.world, rows).nearest(exact_budget=n)
            batch(grid, rows, 0, out)
            assert (m.state == 1).all() and (out[:, 0] == 1).all()
            obj = np.where(m.depth[:, 0] < out[:, 1], 17, 99)
            t = np.minimum(m.depth[:, 0], out[:, 1])
            stats = [int(m.refined.sum()), int(out[:, 2].sum()), int(out[:, 3].sum())]
        else:
            picker.refresh(grid)
            hits = picker.first(rows, bounded=mode == "bound")
            obj = np.array([h.group[0].object_id for h in hits])
            t = np.array([h.group[0].t for h in hits])
            stats = [
                sum(h.refined for h in hits),
                sum(h.visited for h in hits),
                sum(h.polynomials for h in hits),
            ]
        ti.sync()
        return obj, t, stats

    def check(j, obj, t):
        assert (obj == (17 if j % 2 else 99)).all()
        np.testing.assert_allclose(
            t,
            0.09375 if j % 2 else (0.3125 - rows[:, 1].astype(float) / 8) / 2,
            atol=2e-14,
            rtol=0,
        )

    samples = {k: [] for k in ("device", "sort", "bound")}
    cost = {k: [] for k in samples}
    cold = {}
    peak = {}
    for mode in samples:
        start = perf_counter()
        obj, t, _ = run(0, mode)
        cold[mode] = 1000 * (perf_counter() - start)
        check(0, obj, t)
        tracemalloc.start()
        run(0, mode)
        peak[mode] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    for j in range(reps):
        order = list(samples)
        i = j % len(order)
        for mode in order[i:] + order[:i]:
            start = perf_counter()
            obj, t, stats = run(j, mode)
            samples[mode].append(1000 * (perf_counter() - start))
            cost[mode].append(stats)
            check(j, obj, t)
    print(
        json.dumps(
            dict(
                n=n,
                reps=reps,
                first_ms=cold,
                python_peak=peak,
                ms={k: np.percentile(v, [50, 99]).tolist() for k, v in samples.items()},
                totals={k: np.sum(v, axis=0).tolist() for k, v in cost.items()},
            )
        )
    )


if __name__ == "__main__":
    arch = getattr(ti, sys.argv[1])
    ti.init(arch=arch, fast_math=False, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    fixture = example()
    for n in (1, 32):
        measure(*fixture, n)
