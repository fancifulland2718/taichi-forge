"""Resident analytic queries. Use one adapter-free process per backend."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from runpy import run_path
from time import perf_counter_ns

import numpy as np
import taichi_forge as ti
from benchmarks.geometry_refit import snapshot, delta
from benchmarks.geometry_ray_precision import identity


def elapsed(fn):
    t = perf_counter_ns()
    fn()
    ti.sync()
    return (perf_counter_ns() - t) * 1e-3


def workload(n):
    rng = np.random.default_rng(7371)
    x = rng.uniform(-1, 1, (n, 4, 3)).astype("f")
    x[:, 2] = rng.uniform(0.25, 1.0, (n, 3))
    x[:, 3] = x[:, 1] - x[:, 0]
    pos = ti.Vector.ndarray(3, ti.f32, (n, 4))
    pos.from_numpy(x)
    out = ti.Vector.ndarray(4, ti.f32, n)
    return pos, out


@ti.kernel
def distance(x: ti.types.ndarray(ti.math.vec3, 2), y: ti.types.ndarray(ti.math.vec4, 1)):
    for i in y:
        p, h = x[i, 0], x[i, 2]
        y[i] = ti.math.vec4(
            ti.geometry.sdf_box(p, h),
            ti.geometry.sdf_sphere(p, h.x),
            ti.geometry.sdf_capsule(p, h.x, h.z),
            ti.geometry.sdf_cylinder(p, h.x, h.z),
        )


@ti.kernel
def witness(x: ti.types.ndarray(ti.math.vec3, 2), y: ti.types.ndarray(ti.math.vec4, 1)):
    for i in y:
        b = ti.geometry.surface_box(x[i, 0], x[i, 2])
        y[i] = ti.math.vec4(b.normal, b.distance)


@ti.kernel
def contact(x: ti.types.ndarray(ti.math.vec3, 2), y: ti.types.ndarray(ti.math.vec4, 1)):
    for i in y:
        a = ti.geometry.triangle_box(x[i, 0], x[i, 1], x[i, 3], x[i, 2])
        y[i] = ti.math.vec4(a.weights, ti.select(a.valid, a.gap, ti.math.inf))


@ti.kernel
def rays(x: ti.types.ndarray(ti.math.vec3, 2), y: ti.types.ndarray(ti.math.vec4, 1)):
    for i in y:
        p, d, h = x[i, 0], x[i, 3], x[i, 2]
        b = ti.geometry.ray_capsule(p, d, h.x, h.z, 1.0e-4, 100.0)
        y[i] = ti.math.vec4(b.normal, b.t)


def measure(calls, n, rounds, frames):
    cold = {}
    for label, call in calls.items():
        start = snapshot()
        cold[label] = dict(first_us=elapsed(call), first_delta=delta(start))
        for _ in range(20):
            elapsed(call)
        start = snapshot()
        mem = asdict(ti.runtime.stats().memory)
        for _ in range(10):
            elapsed(call)
        cold[label].update(hot10=delta(start), memory_before=mem, memory_after=asdict(ti.runtime.stats().memory))
    rng = np.random.default_rng(775)
    batches = []
    for _ in range(rounds):
        samples = {k: [] for k in calls}
        for _ in range(frames):
            for k in rng.permutation(list(calls)):
                samples[k].append(elapsed(calls[k]))
        batches.append(
            {
                k: dict(
                    p50=float(np.median(v)),
                    p99=float(np.percentile(v, 99)),
                    over_4ms=int(np.count_nonzero(np.array(v) > 4000)),
                    million_rows_per_s=n / float(np.median(v)),
                )
                for k, v in samples.items()
            }
        )
    return dict(cold=cold, rounds=batches)


def run(n, rounds, frames):
    x, y = workload(n)
    build = run_path(str(Path(ti.__file__).parent / "examples/features/analytic_contact.py"))["build"]
    ti.sync()
    t = perf_counter_ns()
    jit, _, clock, result = build(n)
    ti.sync()
    capture = (perf_counter_ns() - t) * 0.001
    calls = {fn.__name__: (lambda f=fn: f(x, y)) for fn in [distance, witness, contact, rays]}
    # Each route advances by the same number of ticks from the same initial state.
    # Keep separate resident state so neither route needs a reset or a readback.
    _, second, clock2, result2 = build(n)
    ti.sync()
    data = measure(dict(calls, jit=jit, graph=second), n, rounds, frames)
    np.testing.assert_array_equal(clock.to_numpy(), clock2.to_numpy())
    np.testing.assert_allclose(result.to_numpy(), result2.to_numpy(), atol=1e-6)
    data["build_us"] = capture
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=["cpu", "cuda", "vulkan"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    report = dict(device=identity(arch), frames=args.frames, rounds=args.rounds)
    for n in [8, 4096]:
        report[str(n)] = run(n, args.rounds, args.frames)
        args.output.write_text(json.dumps(report, indent=2))
        print(n, report[str(n)]["rounds"][-1], flush=True)
