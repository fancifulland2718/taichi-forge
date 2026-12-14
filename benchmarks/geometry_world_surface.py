"""Interleaved shared-surface timings. Run as python -m benchmarks.geometry_world_surface cpu."""

import argparse
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._material.world_surface import SphereBlocks, WorldSurface

from benchmarks.geometry_ray_precision import identity


def grid(n):
    x = np.array([[i / n, j / n, 0.0] for i in range(n + 1) for j in range(n + 1)], "f")
    faces = []
    for i in range(n):
        for j in range(n):
            a = i * (n + 1) + j
            faces.extend([[a, a + n + 1, a + 1], [a + 1, a + n + 1, a + n + 2]])
    return x, np.array(faces, "i")


def fixture(worlds, resolution, layout):
    x, faces = grid(resolution)
    mesh = ti.Mesh(x, faces)
    n = len(x)
    shape = (worlds * n,) if layout == "flat" else (n, worlds)
    p, v, f = [ti.Vector.field(3, ti.f32, shape=shape) for _ in range(3)]
    m = WorldSurface(mesh.faces, worlds, p, v, f, layout=layout)
    centers = ti.Vector.field(3, ti.f32, shape=(worlds, 4))
    return mesh, m, centers


def experiment(worlds, resolution, layout, reps):
    start = perf_counter()
    mesh, m, centers = fixture(worlds, resolution, layout)
    result = ti.Vector.field(4, ti.f32, shape=(worlds, 4))
    summary = ti.Vector.ndarray(4, ti.f32, shape=1)
    large = m.count >= 128
    if large:
        blocks = SphereBlocks(m, centers, 0.1, capacity=worlds * 4 * ((m.count + 31) // 32))

    phase = ti.field(ti.i32, shape=())

    @ti.kernel
    def deform():
        phase[None] = 1 - phase[None]
        for w, i in ti.ndrange(worlds, m.n):
            r = m.row(w, i)
            x = mesh.positions[i]
            u = (1 - 2 * (w % 2)) * (0.025 + 0.005 * phase[None]) * x.x * x.y
            m.x[r] = x + ti.Vector([0.0, 0.0, u])
            m.v[r] = ti.Vector([x.x, x.y, u])
            m.out[r] = ti.math.vec3(0.0)
        for w, j in centers:
            centers[w, j] = ti.Vector([0.13 + 0.2 * j, 0.31 + 0.07 * j, 0.07])

    @ti.kernel
    def publish():
        for w in range(worlds):
            m.update(w, 1)

    @ti.kernel
    def hand():
        # Same f32 primitive, source order, three-way interpolation and
        # transpose. This baseline assumes valid worlds and needs no tie flags.
        for w, j in centers:
            p = centers[w, j]
            best = ti.math.inf
            face = -1
            weights = ti.math.vec3(0.0)
            for i in range(m.count):
                ids = m.surface.indices(i)
                a = m.x[m.row(w, ids[0])]
                b = m.x[m.row(w, ids[1])]
                c = m.x[m.row(w, ids[2])]
                hit = ti.geometry.triangle_sphere(a - p, b - p, c - p, 0.1)
                if hit.first.norm_sqr() < best:
                    best = hit.first.norm_sqr()
                    weights = hit.weights
                    face = i
            v = ti.math.vec3(0.0)
            ids = m.surface.indices(face)
            for k in ti.static(range(3)):
                r = m.row(w, ids[k])
                v += weights[k] * m.v[r]
                m.out[r] += weights[k] * ti.Vector([1.0, 0.5, -0.25])
            result[w, j] = ti.Vector([ti.sqrt(best) - 0.1, v.x, v.y, v.z])

    @ti.kernel
    def single():
        for j in range(4):
            h = m.surface.closest_point(centers[0, j], m.x)
            v = m.surface.interpolate(h, m.v)
            m.surface.scatter_add(h, ti.Vector([1.0, 0.5, -0.25]), m.out)
            result[0, j] = ti.Vector([ti.sqrt(h.distance_squared) - 0.1, v.x, v.y, v.z])

    @ti.func
    def consume(w, j, h):
        v = m.velocity(h)
        m.scatter_add(h, ti.Vector([1.0, 0.5, -0.25]))
        result[w, j] = ti.Vector([h.gap, v.x, v.y, v.z])

    @ti.kernel
    def scan():
        for w, j in centers:
            consume(w, j, m.sphere(w, centers[w, j], 0.1))

    @ti.kernel
    def combine():
        for w, j in centers:
            consume(w, j, blocks.sphere(w, j))

    @ti.kernel
    def gather(out: ti.types.ndarray(ti.math.vec4, 1)):
        out[0] = result[worlds - 1, 3]

    def update():
        deform()
        publish()

    def direct():
        update()
        scan()
        gather(summary)

    update()
    ti.sync()
    cold_update = 1000 * (perf_counter() - start)
    start = perf_counter()
    scan()
    gather(summary)
    ti.sync()
    cold_query = 1000 * (perf_counter() - start)
    ref = result.to_numpy()
    loads = m.out.to_numpy()
    phase[None] = 0
    deform()
    hand()
    np.testing.assert_allclose(ref, result.to_numpy(), atol=2e-6, rtol=0)
    np.testing.assert_allclose(loads, m.out.to_numpy(), atol=2e-6, rtol=0)
    methods = {"update": update, "hand": hand, "scan": scan, "jit": direct}
    if worlds == 1 and m.flat:
        phase[None] = 0
        deform()
        single()
        np.testing.assert_allclose(ref, result.to_numpy(), atol=2e-6, rtol=0)
        np.testing.assert_allclose(loads, m.out.to_numpy(), atol=2e-6, rtol=0)
        methods["single"] = single
    if large:

        def grouped():
            blocks.prepare()
            combine()

        phase[None] = 0
        deform()
        publish()
        grouped()
        np.testing.assert_allclose(ref, result.to_numpy(), atol=2e-6, rtol=0)
        np.testing.assert_allclose(loads, m.out.to_numpy(), atol=2e-6, rtol=0)
        methods["group"] = grouped
    start = perf_counter()
    builder = ti.graph.GraphBuilder()
    builder.dispatch(deform)
    builder.dispatch(publish)
    builder.dispatch(scan)
    builder.dispatch(gather, ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "summary", ti.math.vec4, ndim=1))
    graph = builder.compile()

    def replay():
        graph.run({"summary": summary})

    phase[None] = 0
    replay()
    ti.sync()
    cold_graph = 1000 * (perf_counter() - start)
    np.testing.assert_allclose(summary.to_numpy()[0], ref[-1, 3], atol=2e-6)
    np.testing.assert_allclose(m.out.to_numpy(), loads, atol=2e-6)
    replay()
    assert not np.array_equal(summary.to_numpy()[0], ref[-1, 3])
    methods["graph"] = replay
    methods["jit_read"] = lambda: (direct(), summary.to_numpy())
    methods["graph_read"] = lambda: (replay(), summary.to_numpy())
    samples = {key: [] for key in methods}
    order = list(methods)
    for k in range(-3, reps):
        for key in order:
            ti.sync()
            begin = perf_counter()
            methods[key]()
            ti.sync()
            if k >= 0:
                samples[key].append(1000 * (perf_counter() - begin))
        order = order[1:] + order[:1]
    stats = graph.execution_stats()
    print(
        worlds,
        m.count,
        layout,
        stats.execution_path,
        stats.fallback_reason,
        "cold",
        np.round([cold_update, cold_query, cold_graph], 3),
        {key: np.percentile(vals, [50, 99]).round(5).tolist() for key, vals in samples.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=["cpu", "cuda", "vulkan"])
    parser.add_argument("--reps", type=int, default=32)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, enable_fallback=False, fast_math=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch), args.reps)
    for w in ([1] if args.quick else [1, 16, 128, 512, 1024]):
        experiment(w, 2, "flat", args.reps)
    experiment(128, 2, "columns", args.reps)
    experiment(16, 16, "flat", args.reps)
