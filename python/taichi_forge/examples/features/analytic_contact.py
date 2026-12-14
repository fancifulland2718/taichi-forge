"""Run with python analytic_contact.py cuda. The host only reads the final frame."""

import argparse
import numpy as np
import taichi_forge as ti


def build(count):
    # center.xyz, radius and axis half-length persist across frames.
    state = ti.ndarray(ti.f32, (count, 5))
    result = ti.ndarray(ti.f32, (count, 4))
    tick = ti.ndarray(ti.i32, 1)
    tick.fill(0)

    @ti.kernel
    def update(x: ti.types.ndarray(ti.f32, 2), clock: ti.types.ndarray(ti.i32, 1)):
        for i in range(x.shape[0]):
            phase = 0.05 * clock[0] + 0.01 * i
            x[i, 0] = 0.875 + 0.25 * ti.cos(phase)
            x[i, 1] = 0.15 * ti.sin(phase)
            x[i, 2] = 0.125 * ti.cos(phase)
            x[i, 3] = 0.25 + 0.05 * ti.sin(phase)
            x[i, 4] = 0.625 + 0.1 * ti.cos(phase)
        clock[0] += 1

    @ti.kernel
    def query(x: ti.types.ndarray(ti.f32, 2), y: ti.types.ndarray(ti.f32, 2)):
        for i in range(x.shape[0]):
            center = ti.math.vec3(x[i, 0], x[i, 1], x[i, 2])
            r, h = x[i, 3], x[i, 4]
            e = ti.math.vec3(0.625, 0.5, 0.375)
            axis = ti.math.vec3(0.0, 0.0, h)
            a = ti.geometry.closest_segment_box(center - axis, center + axis, e)
            # Positive axis clearance here. If the spine enters the box this
            # becomes a candidate test only and cannot measure penetration.
            gap = ti.sqrt(a.distance_squared) - r
            o = ti.math.vec3(0.75, -3.0, 0.0)
            d = ti.math.vec3(0.0, 2.0, 0.0)
            ray = ti.geometry.ray_capsule(o - center, d, r, h, 0.0, 3.0)
            fixture = ti.geometry.ray_box(o, d, e, 0.0, 3.0)
            y[i, 0] = ti.geometry.sdf_capsule(a.second - center, r, h)
            y[i, 1] = gap
            y[i, 2] = ti.cast(gap <= 0, ti.f32)
            y[i, 3] = ti.min(ray.t, fixture.t)

    graph = ti.graph.GraphBuilder()
    x, y = [ti.graph.Arg(ti.graph.ArgKind.NDARRAY, key, ti.f32, ndim=2) for key in ("x", "y")]
    clock = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "clock", ti.i32, ndim=1)
    graph.dispatch(update, x, clock)
    graph.dispatch(query, x, y)
    plan = graph.compile()
    args = dict(x=state, y=result, clock=tick)

    def jit():
        update(state, tick)
        query(state, result)

    def replay():
        plan.run(args)

    return jit, replay, tick, result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arch", choices=["cpu", "cuda", "vulkan"], nargs="?", default="cpu")
    args = p.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False)
    jit, replay, tick, result = build(128)
    for _ in range(60):
        replay()
    frame = result.to_numpy()
    np.testing.assert_allclose(frame[:, 0], frame[:, 1], atol=1e-6)
    print("probe SDF, gap, candidate, first t", frame[0])
