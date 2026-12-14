"""Shared-vertex contact and visibility benchmark. Use the checkout on PYTHONPATH."""

import argparse
import importlib.util
import json
import time
from pathlib import Path
import sys

import numpy as np
import taichi_forge as ti

from benchmarks.geometry_refit import delta, snapshot


def sheet(nx, fold):
    ny = nx // 2
    y, x = np.mgrid[: ny + 1, : nx + 1].astype(np.float32) / nx
    i = np.arange(x.size, dtype=np.int32).reshape(x.shape)[:-1, :-1].ravel()
    j = i + nx + 1
    faces = np.stack((np.column_stack((i, i + 1, j)), np.column_stack((j, i + 1, j + 1))), axis=1).reshape(-1, 3)
    z = 0.01 * np.sin(6 * x) * np.sin(5 * y)
    if fold:
        z += 0.25 * np.maximum(x - 0.5, 0)
        x = np.minimum(x, 1.0 - x)
    return np.stack((x, y, z), axis=-1).reshape(-1, 3), faces


def once(fn):
    start = time.perf_counter_ns()
    fn()
    ti.sync()
    return (time.perf_counter_ns() - start) * 1e-6


def stats(values):
    return dict(
        n=len(values),
        p50=float(np.median(values)),
        p99=float(np.percentile(values, 99)) if len(values) >= 100 else None,
    )


def rebuild(tree, pos, method):
    def call():
        tree.rebuild(pos, method=method)

    cold = once(call)
    start = snapshot()
    call()
    counters = delta(start)
    ti.sync()
    times = [once(call) for _ in range(11)]
    np.testing.assert_array_equal(np.sort(tree._order.to_numpy()), np.arange(tree.surface.count))
    return dict(first=cold, warm=stats(times), delta=counters)


def run(arch, nx, frames, baseline):
    ti.init(arch=arch, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    runtime = ti.lang.impl.get_runtime()
    device = ti.runtime.stats().backend
    if arch == ti.cuda:
        device = runtime.prog._cuda_device_identity()
    if arch == ti.vulkan:
        device = json.loads(runtime.prog._vulkan_runtime_diagnostics()["device_json"])["device_name"]
    x, faces = sheet(nx, False)
    n = len(x)
    pos = ti.Vector.ndarray(3, ti.f32, shape=n)
    pos.from_numpy(x)
    s = ti.Mesh(pos, faces).faces
    ti.sync()
    start = time.perf_counter_ns()
    tree = s.build_bvh(pos)
    ti.sync()
    info = dict(
        device=device, vertices=n, faces=len(faces), first_build=(time.perf_counter_ns() - start) * 1e-6, rows=[]
    )
    info["device_rebuild"] = rebuild(tree, pos, "device")
    info["host_rebuild"] = rebuild(tree, pos, "host")
    if baseline:
        previous = baseline._Topology(n, faces, None).faces
        ti.sync()
        start = time.perf_counter_ns()
        old_tree = previous.build_bvh(pos)
        ti.sync()
        info["round2_build"] = (time.perf_counter_ns() - start) * 1e-6

    rest = ti.Vector.field(3, ti.f32, shape=n)
    force = ti.Vector.field(3, ti.f32, shape=n)
    color = ti.field(ti.f32, shape=n)
    color.from_numpy(x[:, 0].copy())
    tick = ti.field(ti.i32, shape=())
    vec = ti.types.ndarray(ti.math.vec3, 1)
    dst = ti.types.ndarray(ti.math.vec4, 1)

    @ti.kernel
    def deform(x: vec):
        tick[None] = 1 - tick[None]
        for i in range(n):
            v = rest[i]
            v.z += 0.002 * tick[None] * ti.sin(7 * v.x + 3 * v.y)
            x[i] = v
            force[i] = ti.math.vec3(0)

    def make_contact(s, tree):
        @ti.kernel
        def contact(x: vec, p: vec, out: dst):
            for i in range(p.shape[0]):
                hit = tree.closest_point(p[i], x)
                s.scatter_add(hit, ti.math.vec3(1, -2, 0.5), force)
                out[i] = ti.math.vec4(hit.face, s.interpolate(hit, color), -1.0, 0.0)

        return contact

    contact = make_contact(s, tree)
    if baseline:
        old_contact = make_contact(previous, old_tree)

    @ti.kernel
    def visible(x: vec, p: vec, out: dst):
        for i in range(p.shape[0]):
            o = ti.math.vec3(p[i].x, p[i].y, 1.0)
            hit = tree.ray_cast(o, ti.math.vec3(0, 0, -2), x, 0.0, 1.0)
            if hit.index >= 0:
                out[i][2] = hit.face
                out[i][3] = s.interpolate(hit, color)

    def build_graph(both):
        builder = ti.graph.GraphBuilder()

        def arg(name, dtype):
            return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, dtype, ndim=1)

        xa, pa, oa = arg("pos", ti.math.vec3), arg("pts", ti.math.vec3), arg("out", ti.math.vec4)
        builder.dispatch(deform, xa)
        tree.append_refit(builder, xa)
        builder.dispatch(contact, xa, pa, oa)
        if both:
            builder.dispatch(visible, xa, pa, oa)
        return builder.compile()

    rest.from_numpy(x)
    graphs = {both: build_graph(both) for both in (False, True)}
    for fold in (False, True):
        rest.from_numpy(sheet(nx, fold)[0])
        # Keep the original leaf order even after folding.
        for count in (8, 4096):
            rng = np.random.default_rng(802)
            pts = rng.uniform([0.02, 0.02, 0.013], [0.47 if fold else 0.98, 0.48, 0.018], (count, 3)).astype(np.float32)
            p = ti.Vector.ndarray(3, ti.f32, shape=count)
            p.from_numpy(pts)
            out = ti.Vector.ndarray(4, ti.f32, shape=count)
            args = dict(pos=pos, pts=p, out=out)

            def jit(both):
                deform(pos)
                tree.refit(pos)
                contact(pos, p, out)
                if both:
                    visible(pos, p, out)

            paths = {
                "jit_contact": lambda: jit(False),
                "graph_contact": lambda: graphs[False].run(args),
                "jit_both": lambda: jit(True),
                "graph_both": lambda: graphs[True].run(args),
            }
            if baseline:

                def old_step():
                    deform(pos)
                    old_tree.refit(pos)
                    old_contact(pos, p, out)

                paths["round2"] = old_step
            timers = {key: dict(device=[], read=[]) for key in paths}
            routes = {}
            expected = None
            for name, call in paths.items():
                tick[None] = 0
                for _ in range(6):
                    call()
                ti.sync()
                before = snapshot()
                call()
                routes[name] = dict(delta=delta(before))
                if name.startswith("graph"):
                    status = graphs[name.endswith("both")].execution_stats()
                    routes[name].update(path=status.execution_path, reason=status.fallback_reason)
                actual = out.to_numpy()
                if expected is None:
                    expected = actual.copy()
                if name == "round2":
                    routes[name]["changed_faces"] = int(np.count_nonzero(actual[:, 0] != expected[:, 0]))
                    routes[name]["max_attr_delta"] = float(abs(actual[:, 1] - expected[:, 1]).max())
                else:
                    np.testing.assert_array_equal(actual[:, :2], expected[:, :2])
                np.testing.assert_allclose(
                    force.to_numpy().astype(float).sum(0), np.array([1, -2, 0.5]) * count, rtol=1e-5
                )
                if name.endswith("both"):
                    assert (actual[:, 2] >= 0).all()
                    np.testing.assert_allclose(actual[:, 3], 1.0 - pts[:, 0] if fold else pts[:, 0], atol=2e-6)
                    if name == "jit_both":
                        ray_reference = actual[:, 2:].copy()
                    else:
                        np.testing.assert_array_equal(actual[:, 2:], ray_reference)
            # Interleave methods. Rotate which deformation phase gets downloaded.
            for i in range(frames):
                for name in rng.permutation(list(paths)):
                    call = paths[name]
                    for mode in (("device", "read") if i % 2 else ("read", "device")):
                        start = time.perf_counter_ns()
                        call()
                        if mode == "read":
                            out.to_numpy()
                        ti.sync()
                        timers[name][mode].append((time.perf_counter_ns() - start) * 1e-6)
            for name, t in timers.items():
                row = dict(
                    fold=fold,
                    count=count,
                    mode=name,
                    device=stats(t["device"]),
                    read=stats(t["read"]),
                    route=routes[name],
                )
                info["rows"].append(row)
                print(arch, nx, fold, count, name, *[round(row[k]["p50"], 3) for k in ("device", "read")], flush=True)
    # Final batch is the folded 4096-point case. Reorder only, preserving
    # bindings, positions, compiled graph and query distribution.
    tick[None] = 0
    graphs[True].run(args)
    before = out.to_numpy()
    info["folded_sort"] = rebuild(tree, pos, "device")
    tick[None] = 0
    start = snapshot()
    graphs[True].run(args)
    info["after_sort"] = dict(delta=delta(start), path=graphs[True].execution_stats().execution_path)
    np.testing.assert_array_equal(out.to_numpy(), before)
    info["after_sort"]["device"] = stats([once(lambda: graphs[True].run(args)) for _ in range(frames)])
    ti.reset()
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arch", choices=["cpu", "cuda", "vulkan"], required=True)
    parser.add_argument("--frames", type=int, default=101)
    parser.add_argument("--sizes", type=int, nargs="+", default=[32, 256])
    parser.add_argument("--baseline", type=Path, help="geometry.py exported from e2ee29518 for contact-only JIT")
    args = parser.parse_args()
    old = None
    if args.baseline:
        spec = importlib.util.spec_from_file_location("geometry_round2", args.baseline)
        old = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = old
        spec.loader.exec_module(old)
    data = {}
    for width in args.sizes:
        data[width] = run(getattr(ti, args.arch), width, args.frames, old)
        args.output.write_text(json.dumps(data, indent=2) + "\n")
