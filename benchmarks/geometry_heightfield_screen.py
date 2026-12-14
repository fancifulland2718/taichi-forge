"""Internal height graph decision benchmark. Run with cpu, cuda or vulkan."""

import sys
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_screen import UNKNOWN, Screen, _screen

from benchmarks.geometry_ray_precision import identity


def timed(fn, n):
    samples = []
    for _ in range(n):
        start = perf_counter()
        result = fn()
        ti.sync()
        samples.append(1000 * (perf_counter() - start))
    return result, np.round(np.percentile(samples, [50, 99]), 4).tolist()


def measure(screen, q, margin, reps=40, host_reps=3, budget=512):
    """Time the same batch, including all outputs and any host review."""
    f = screen.field
    n = len(q)
    q, limits, margin = screen._prepare(q, margin, budget, 15)
    x = ti.ndarray(ti.f32, shape=q.shape)
    work = ti.ndarray(ti.i32, shape=n)
    out = ti.ndarray(ti.i32, shape=(n, 4))
    x.from_numpy(q)
    work.from_numpy(limits)
    ti.sync()

    def resident():
        _screen(f, x, work, margin, 15, out)

    def full():
        return screen.classify(q, margin, budget=budget).check()

    def mesh():
        return f.triangles_on_device(q).check()["value"] <= margin

    def host():
        return np.array(
            [
                UNKNOWN if v is None else int(v)
                for v in (g.active(margin) for g in f.gaps(q, tolerance=1.0e-9).check())
            ]
        )

    _, first = timed(resident, 1)
    result, start = timed(full, 1)
    mesh()
    ti.sync()
    _, device = timed(resident, reps)
    packed = out.to_numpy()
    np.testing.assert_array_equal(result.raw, packed[:, 0])
    result, total = timed(full, reps)
    _, finish = timed(lambda: screen._finish(q, margin, packed, n, 4096, 1e-9), reps)
    est, estimate = timed(mesh, reps)
    print(
        "batch",
        n,
        margin,
        "first resident/full",
        first[0],
        start[0],
        "ms resident/full/finish/mesh",
        device,
        total,
        finish,
        estimate,
        "reviews",
        len(result.reviewed_ids),
        "unresolved",
        sum(result.state == UNKNOWN),
        "cells,work p50/p99/max",
        np.percentile([result.cells, result.patches], [50, 99, 100], axis=1).tolist(),
        flush=True,
    )
    if host_reps:
        truth, cost = timed(host, host_reps)
        ok = truth != UNKNOWN
        np.testing.assert_array_equal(result.state[ok], truth[ok])
        print(
            "reference",
            n,
            margin,
            host_reps,
            cost,
            "unresolved",
            sum(~ok),
            "mesh fp/fn",
            sum(est & (truth == 0)),
            sum(~est & (truth == 1)),
            flush=True,
        )
    return result


def profile(screen, q, margin):
    q, limits, m = screen._prepare(q, margin, 512, 15)
    x = ti.ndarray(ti.f32, shape=q.shape)
    work = ti.ndarray(ti.i32, shape=len(q))
    out = ti.ndarray(ti.i32, shape=(len(q), 4))
    x.from_numpy(q)
    work.from_numpy(limits)
    for _ in range(4):
        _screen(screen.field, x, work, m, 15, out)
    ti.sync()
    ti.profiler.clear_kernel_profiler_info()
    for _ in range(40):
        _screen(screen.field, x, work, m, 15, out)
        ti.sync()
    prog = ti.lang.impl.get_runtime().prog
    prog.sync_kernel_profiler()
    prog.update_kernel_profiler()
    records = prog.get_kernel_profiler_records()
    names = sorted(set(str(r.name) for r in records))
    times = [float(r.kernel_time) for r in records]
    # On CPU a serial prologue can precede every range task.
    order = [str(r.name) for r in records]
    if (
        len(times) == 80
        and all(s.endswith("_serial") for s in order[::2])
        and all(s.endswith("_range_for") for s in order[1::2])
    ):
        times = np.array(times).reshape(40, 2).sum(1)
    elif len(names) != 1:
        raise RuntimeError(f"unexpected kernel sequence {names}")
    if len(times) == 40 and min(times) > 0:
        print("kernel ms", len(q), margin, names, np.percentile(times, [50, 99]))
    else:
        print("unavailable", len(q), margin, names[:5], len(times), times[:3])


def main(arch, profile_only=False):
    ti.init(
        arch=arch,
        enable_fallback=False,
        fast_math=False,
        offline_cache=False,
        kernel_profiler=profile_only,
    )
    assert ti.cfg.arch == arch
    print(identity(arch))
    rng = np.random.default_rng(460)
    h = np.tile(rng.uniform(-0.025, 0.025, 49).astype("f"), (33, 1))
    h[14:16, ::3] += 0.0125
    f, cold = timed(lambda: Heightfield(h, (-3, 3), (-1, 1)), 1)
    screen, setup = timed(lambda: Screen(f), 1)
    print("field and screen ms", cold[0], setup[0])
    q = rng.uniform(
        [-2.8, -0.8, 0.026, 0.02], [2.8, 0.8, 0.095, 0.085], (4096, 4)
    ).astype("f")
    if profile_only:
        for n in (1, 4096):
            for margin in (0.0, 0.01):
                profile(screen, q[:n], margin)
        return
    for n in (1, 4096):
        for margin in (0.0, 0.01):
            measure(screen, q[:n], margin, host_reps=10 if n == 1 else 3)
    # Exact equality on an open plane, mixed with separated rows.
    plane = Screen(Heightfield(np.zeros((2, 2), "f"), (-1, 1), (-1, 1)))
    mixed = np.tile(np.array([0.0, 0.0, 0.25, 0.125], "f"), (128, 1))
    for count in (0, 1, 13, 128):
        mixed[:count, 3] = 0.25
        result = measure(plane, mixed, 0.0, reps=10, host_reps=0)
        assert (
            len(result.reviewed_ids) == count and sum(result.state == UNKNOWN) == count
        )


if __name__ == "__main__":
    main(getattr(ti, sys.argv[1]), "--profile" in sys.argv[2:])
