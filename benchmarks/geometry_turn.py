"""Compare angle-vector JVP with the previous in-kernel normalization.

Run e.g. python -m benchmarks.geometry_turn cuda --method public
from an environment with the matching frontend and Runtime.
"""

import argparse
import json
import time

import numpy as np
import taichi_forge as ti


@ti.func
def _inline(h, da, dc):
    # Zero-rest vector convention used with the first turning_angle API.
    value = h.chord
    rate = h.d0 @ da + h.d2 @ dc
    if h.smooth:
        s = h.chord.norm()
        n = h.chord / s
        value = n * h.angle
        rate = n * (h.g0.dot(da) + h.g2.dot(dc)) + (rate - n * n.dot(rate)) * (h.angle / s)
    return value, rate


def run(arch, method, count, repeats, batch, strict):
    target = getattr(ti, arch)
    options = {"fast_math": False} if strict else {}
    ti.init(arch=target, enable_fallback=False, offline_cache=False, cpu_max_num_threads=4, **options)
    assert ti.cfg.arch == target
    x = ti.Vector.field(3, ti.f32, shape=count + 2)
    dx = ti.Vector.field(3, ti.f32, shape=count + 2)
    output = ti.Vector.field(8, ti.f32, shape=count)
    # Vary spacing and orientation without a world-sized translation.
    i = np.arange(count + 2)
    t = 0.24 * i + 0.06 * np.sin(i * 0.9)
    points = np.stack((np.cos(t), np.sin(t), 0.4 * np.sin(0.73 * t)), axis=1).astype("f")
    direction = np.stack((np.sin(t), np.sin(0.41 * t), np.cos(0.32 * t)), axis=1).astype("f")
    x.from_numpy(points)
    dx.from_numpy(direction)

    @ti.kernel
    def evaluate():
        for j in output:
            h = ti.geometry.turning_angle(x[j], x[j + 1], x[j + 2])
            r, dr, ok = ti.math.vec3(0), ti.math.vec3(0), False
            if ti.static(method == "inline"):
                r, dr = _inline(h, dx[j] - dx[j + 1], dx[j + 2] - dx[j + 1])
                ok = h.smooth
            else:
                q = ti.geometry.curve.turning_vector(h)
                r = q.value
                dr = ti.geometry.curve.turning_vector_jvp(q, dx[j], dx[j + 1], dx[j + 2])
                ok = q.smooth
            output[j] = ti.Vector([h.angle, r.x, r.y, r.z, dr.x, dr.y, dr.z, ti.cast(ok, ti.f32)])

    def once(call):
        ti.sync()
        start = time.perf_counter_ns()
        call()
        ti.sync()
        return (time.perf_counter_ns() - start) * 1e-6

    def hot(call):
        def group():
            for _ in range(batch):
                call()
        for _ in range(5):
            once(group)
        samples = [once(group) for _ in range(repeats)]
        return dict(zip(("p50_ms", "p99_ms"), np.percentile(samples, [50, 99]).tolist()))

    first = once(evaluate)
    direct = hot(evaluate)
    out = output.to_numpy()
    np.testing.assert_array_equal(out[:, 7], 1.)
    # Independent reference on the actual stored input, outside timing.
    def ref(p):
        t = np.diff(p, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        u, v = t[:-1], t[1:]
        turn = np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), (u * v).sum(axis=1))
        return turn, (u - v) * (turn / np.linalg.norm(u - v, axis=1))[:, None]

    p, d = points.astype(float), direction.astype(float)
    angle, value = ref(p)
    eps = 1e-6
    rate = (ref(p + eps * d)[1] - ref(p - eps * d)[1]) / (2 * eps)
    np.testing.assert_allclose(out[:, 0], angle, rtol=0, atol=4e-6)
    np.testing.assert_allclose(out[:, 1:4], value, rtol=0, atol=4e-6)
    np.testing.assert_allclose(out[:, 4:7], rate, rtol=2e-5, atol=2e-5)

    start = time.perf_counter_ns()
    builder = ti.graph.GraphBuilder()
    builder.dispatch(evaluate)
    graph = builder.compile()
    ti.sync()
    build = (time.perf_counter_ns() - start) * 1e-6
    args = {}
    replay = hot(lambda: graph.run(args))
    np.testing.assert_allclose(output.to_numpy(), out, rtol=2e-5, atol=2e-6)
    points[0, 2] += 0.25
    x.from_numpy(points)
    graph.run(args)
    changed = output.to_numpy()
    np.testing.assert_allclose(changed[0, 0], ref(points[:3].astype(float))[0][0], atol=2e-6)
    assert abs(changed[0, 0] - out[0, 0]) > 1e-3
    return dict(arch=str(ti.cfg.arch), fast_math=bool(ti.cfg.fast_math), method=method,
                count=count, repeats=repeats, batch=batch, first_ms=first, jit=direct,
                build_ms=build, graph=replay, angle_error=float(np.max(abs(out[:, 0]-angle))),
                vector_error=float(np.max(abs(out[:, 1:4]-value))),
                jvp_error=float(np.max(abs(out[:, 4:7]-rate))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    parser.add_argument("--method", choices=("inline", "public"), default="public")
    parser.add_argument("--count", type=int, default=32768)
    parser.add_argument("--repeats", type=int, default=121)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--strict", action="store_true")
    print(json.dumps(run(**vars(parser.parse_args()))))
