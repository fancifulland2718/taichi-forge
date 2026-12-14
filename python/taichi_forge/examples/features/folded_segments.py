"""Resettable folded strip. Run with --arch cuda --frames 1000."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import taichi_forge as ti


def run(frames):
    assert ti.Mesh is ti.geometry.Mesh
    rest = np.array([[x, y, z] for x, z in ((0, 0), (1, 0), (1, 2), (0, 2)) for y in (0, 1)], np.float32)
    faces = [face for i in range(0, 6, 2) for face in ([i, i + 2, i + 1], [i + 1, i + 2, i + 3])]
    a, b = (ti.Vector.ndarray(3, ti.f32, shape=8) for _ in range(2))
    a.from_numpy(rest)
    mesh = ti.geometry.Mesh(a, faces)
    s = mesh.faces
    tree = s.build_bvh(a)
    forces = mesh.vertex_field(ti.math.vec3)
    color = mesh.vertex_field(ti.f32)
    color.from_numpy(np.arange(8, dtype=np.float32))
    tick = ti.field(ti.i32, shape=())
    sample = ti.Vector.field(4, ti.f32, shape=())
    # Keep phase references on device. No per-frame readback.
    reference = ti.Vector.field(4, ti.f32, shape=4)
    force_error = ti.field(ti.f32, shape=())
    drift = ti.field(ti.f32, shape=())
    vec = ti.types.ndarray(ti.math.vec3, 1)
    q = ti.math.vec3(0.25, 0.125, 0.25)

    @ti.kernel
    def set_height(x: vec, z: ti.f32):
        for i in range(4, 8):
            x[i][2] = z

    @ti.kernel
    def deform(x: vec):
        for i in range(8):
            forces[i] = ti.math.vec3(0.0)
            if i == 4 or i == 5:
                x[i][2] = x[6][2] + 0.015625 * (tick[None] % 4)

    @ti.kernel
    def contact(x: vec):
        for i in range(128):
            hit = tree.closest_point(q, x)
            s.scatter_add(hit, ti.math.vec3(1.0, -2.0, 0.5), forces)
            if i == 0:
                sample[None][0] = ti.cast(hit.face, ti.f32)
                sample[None][1] = ti.sqrt(hit.distance_squared)

    @ti.kernel
    def visibility(x: vec):
        ray = tree.ray_cast(ti.math.vec3(0.25, 0.125, 2.5), ti.math.vec3(0.0, 0.0, -3.0), x, 0.0, 1.0)
        sample[None][2] = -1.0
        if ray.index >= 0:
            sample[None][2] = s.interpolate(ray, color)
        sample[None][3] = ti.cast(tree.occluded(q, ti.math.vec3(0.0, 0.0, 1.0), x, 0.0, 1.0), ti.f32)

    @ti.kernel
    def verify():
        k = tick[None] % 4
        if tick[None] < 4:
            reference[k] = sample[None]
        else:
            drift[None] = ti.max(drift[None], ti.abs(sample[None] - reference[k]).max())
        net = ti.math.vec3(0.0)
        for j in ti.static(range(8)):
            net += forces[j]
        force_error[None] = ti.max(force_error[None], ti.abs(net - ti.math.vec3(128.0, -256.0, 64.0)).max() / 128.0)
        tick[None] += 1

    def reset():
        a.from_numpy(rest)
        b.from_numpy(rest)
        set_height(b, 0.375)
        tick[None] = 0
        drift[None] = 0.0
        force_error[None] = 0.0
        tree.refit(a)

    reset()
    contact(b)
    stale = int(sample[None][0])
    tree.refit(b)
    contact(b)
    fresh = int(sample[None][0])
    assert stale != fresh
    builder = ti.graph.GraphBuilder()
    pos = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "pos", ti.math.vec3, ndim=1)
    builder.dispatch(deform, pos)
    tree.append_refit(builder, pos)
    builder.dispatch(contact, pos)
    builder.dispatch(visibility, pos)
    builder.dispatch(verify)
    graph = builder.compile()

    def step(x):
        graph.run({"pos": x})

    def cycle():
        reset()
        samples = []
        for x in (a, b, a):
            step(x)
            samples.append(sample.to_numpy().tolist())
        set_height(a, 0.375)
        step(a)
        samples.append(sample.to_numpy().tolist())
        assert [row[0] for row in samples] == [stale, fresh, stale, fresh]
        assert [row[3] for row in samples] == [0.0, 1.0, 0.0, 1.0]
        np.testing.assert_allclose([row[2] for row in samples], 5.625, atol=2.0e-6)
        return samples

    samples = cycle()
    tree.rebuild(a, method="device")
    np.testing.assert_array_equal(cycle(), samples)
    reset()
    set_height(a, 0.375)
    for _ in range(12):
        step(a)
    ti.sync()

    def counters():
        runtime = ti.runtime.stats()
        return dict(
            compiled=ti.lang.impl.get_runtime().get_num_compiled_functions(),
            memory=asdict(runtime.memory),
            graph=asdict(runtime.graph),
        )

    start = counters()
    for _ in range(frames):
        step(a)
    ti.sync()
    end = counters()
    assert tick[None] == 12 + frames
    assert drift[None] == 0.0
    assert force_error[None] < 2.0e-5
    assert end["compiled"] == start["compiled"]
    for name in ("live_resources", "device_requested_live_bytes", "host_requested_live_bytes"):
        assert end["memory"][name] == start["memory"][name], name
    return dict(
        samples=samples,
        stale=stale,
        fresh=fresh,
        frames=frames,
        drift=drift[None],
        normalized_force_error=force_error[None],
        path=graph.execution_stats().execution_path,
        start=start,
        end=end,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["cuda", "cpu", "vulkan"], default="cpu")
    parser.add_argument("--frames", type=int, default=1000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    result = run(args.frames)
    print(args.arch, result["path"], result["samples"], result["drift"])
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
