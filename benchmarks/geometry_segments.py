"""Interleaved frames. Baseline 69e70658d, edb8717b7 with --precision, 4ea58f2bb with --candidate."""

import argparse
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import taichi_forge as ti

from benchmarks.geometry_frame import once, sheet, stats
from benchmarks.geometry_refit import delta, snapshot


def timing(samples):
    return dict(**stats(samples), over_4ms=int(np.count_nonzero(np.asarray(samples) > 4)))


def verify_changed(expected, actual, points, positions, faces, color):
    """Re-solve changed contacts on the phase actually dispatched, outside timing."""
    from benchmarks.geometry_contact_precision import reference

    changed = np.flatnonzero(expected[:, 0] != actual[:, 0])
    if not len(changed):
        return []
    tri = positions.to_numpy()[faces]
    low, high = tri.min(1).astype(float), tri.max(1).astype(float)
    records = []
    for i in changed:
        p = points[i]
        a, b = int(expected[i, 0]), int(actual[i, 0])
        assert 0 <= a < len(tri) and 0 <= b < len(tri)
        base = reference(p, tri[a])[0]
        # Filter only by a conservative f64 box bound, then compare rational gaps.
        offset = np.maximum(np.maximum(low - p, p - high), 0.0)
        pool = np.flatnonzero((offset * offset).sum(1) <= np.nextafter(float(base) * (1 + 1e-12), np.inf))
        dist, winner, weights = min((d, j, w) for j in pool for d, w, _gap in [reference(p, tri[j])])
        record = dict(
            query=int(i), previous=a, selected=b, exact=int(winner), gap_gain=float(base) ** 0.5 - float(dist) ** 0.5
        )
        assert b == winner, record
        np.testing.assert_allclose(actual[i, 1], weights @ color[faces[winner]], atol=3e-6)
        records.append(record)
    return records


def run(arch, nx, old, options, info, save):
    ti.init(arch=arch, enable_fallback=False, offline_cache=False, fast_math=not options.strict)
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
    scenes = {}
    info.update(device=device, vertices=n, faces=len(faces))
    info.setdefault("rounds", {})
    variants = (("v3", old), ("v4", ti.geometry))
    if options.same_api:
        variants = (("baseline", old), ("package", ti.geometry))
        if options.package_first:
            variants = variants[::-1]
    elif options.compare_order:
        variants = (("flat", old), ("reordered", old))
    elif options.candidate:
        variants = (("default", old), ("mixed", old), ("candidate", ti.geometry))
    elif options.precision:
        variants = (("r4", old), ("mixed", ti.geometry), ("full", ti.geometry))
    payload = None
    if options.corners:
        # One cut through the grid. UV splits vertically, normals horizontally.
        variants = (("plain", ti.geometry), ("shared", ti.geometry), ("expanded", ti.geometry))
        if options.package_first:
            variants = variants[::-1]
        start = time.perf_counter()

        def cut(axis, threshold):
            side = (x[faces, axis].mean(1) > threshold).repeat(3)
            slots, inverse = np.unique(np.column_stack((faces.ravel(), side)), axis=0, return_inverse=True)
            return slots, inverse.reshape(faces.shape)

        keys, uv_ids = cut(0, 0.5)
        _, normal_ids = cut(1, 0.25)
        uv = x[keys[:, 0], :2].copy()
        uv[:, 0] -= keys[:, 1]
        data = ti.geometry.SurfaceData(x, faces, uv, uv_ids, normal_ids)
        info["generate_ms"] = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        info["render_rows"] = len(data.render.rows)
        info["expand_ms"] = (time.perf_counter() - start) * 1000
        payload = ti.Vector.field(8, ti.f32, shape=4096)
    for name, mod in variants:
        memory_before = asdict(ti.runtime.stats().memory)
        attrs = None
        first = time.perf_counter()
        if name in ("shared", "expanded"):
            mesh = data.mesh(pos)
            s = mesh.faces
            attrs = data.corners(mesh, expanded=name == "expanded")
        else:
            s = mod._Topology(n, faces, None).faces
        ti.sync()
        upload_ms = (time.perf_counter() - first) * 1000
        if options.candidate and name != "default":
            s = s._with_ray_precision("mixed")
            if name == "candidate":
                s = s._with_contact_precision()
                assert s._contact64 and s._policy & 2
        if options.precision and name != "r4":
            s = s._with_ray_precision(name)
        ti.sync()
        start = time.perf_counter_ns()
        tree = s.build_bvh(pos)
        ti.sync()
        info[name] = dict(build_ms=(time.perf_counter_ns() - start) * 1e-6)
        info[name]["upload_ms"] = upload_ms
        scenes[name] = (s, tree, attrs)
        info[name].update(memory_before=memory_before, memory_after=asdict(ti.runtime.stats().memory))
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

    def kernels(s, tree, attrs, current):
        render = attrs is not None

        @ti.kernel
        def contact(x: vec, p: vec, out: dst):
            for i in range(p.shape[0]):
                hit = tree.closest_point(p[i], x)
                s.scatter_add(hit, ti.math.vec3(1, -2, 0.5), force)
                out[i] = ti.math.vec4(hit.face, s.interpolate(hit, color), -1.0, 0.0)

        @ti.kernel
        def primary(x: vec, p: vec, out: dst):
            for i in range(p.shape[0]):
                ray = ti.math.vec3(p[i].x, p[i].y, 1.0)
                h = tree.ray_cast(ray, ti.math.vec3(0.0, 0.0, -2.0), x, 0.0, 1.0)
                if h.index >= 0:
                    out[i][2] = s.interpolate(h, color)
                    if ti.static(render):
                        z = ti.math.vec3(0)
                        uv = ti.math.vec2(0)
                        normal = ti.math.vec3(0)
                        if ti.static(attrs.expanded):
                            ids = attrs.indices[h.face]
                            z = ti.geometry.interpolate_corners(ids, h.weights, attrs.positions)
                            uv = ti.geometry.interpolate_corners(ids, h.weights, attrs.texcoords)
                            normal = ti.geometry.interpolate_corners(ids, h.weights, attrs.normals).normalized()
                        else:
                            z = s.interpolate(h, x)
                            uv = attrs.texcoord(h)
                            normal = attrs.normal(h)
                        payload[i] = ti.Vector([z.x, z.y, z.z, uv.x, uv.y, normal.x, normal.y, normal.z])

        @ti.kernel
        def shadow(x: vec, p: vec, out: dst):
            for i in range(p.shape[0]):
                d = ti.math.vec3(0.013, 0.009, 0.6)
                if ti.static(current):
                    out[i][3] = ti.cast(tree.occluded(p[i], d, x, 0.0, 1.0), ti.f32)
                else:
                    out[i][3] = ti.cast(tree.ray_cast(p[i], d, x, 0.0, 1.0).index >= 0, ti.f32)

        def jit(args):
            deform(args["pos"])
            if render:
                attrs.refresh(args["pos"])
            tree.refit(args["pos"])
            for fn in (contact, primary, shadow):
                fn(args["pos"], args["pts"], args["out"])

        def compile_graph():
            graph = ti.graph.GraphBuilder()
            xa, pa, oa = [
                ti.graph.Arg(ti.graph.ArgKind.NDARRAY, k, dtype, ndim=1)
                for k, dtype in zip(("pos", "pts", "out"), (ti.math.vec3, ti.math.vec3, ti.math.vec4))
            ]
            graph.dispatch(deform, xa)
            if render:
                attrs.append_refresh(graph, xa)
            tree.append_refit(graph, xa)
            for fn in (contact, primary, shadow):
                graph.dispatch(fn, xa, pa, oa)
            return graph.compile()

        return jit, compile_graph, primary, shadow

    functions = {k: kernels(*scene, k != "v3") for k, scene in scenes.items()}
    graphs = {}
    for fold in ((True,) if options.compare_order else (False, True)):
        rest.from_numpy(sheet(nx, fold)[0])
        for count in ((4096,) if options.candidate or options.precision or options.compare_order else (8, 4096)):
            rng = np.random.default_rng(802)
            pts = rng.uniform([0.02, 0.02, 0.013], [0.47 if fold else 0.98, 0.48, 0.018], (count, 3)).astype(np.float32)
            p = ti.Vector.ndarray(3, ti.f32, shape=count)
            p.from_numpy(pts)
            out = ti.Vector.ndarray(4, ti.f32, shape=count)
            args = dict(pos=pos, pts=p, out=out)
            calls = {}
            key = f"{int(fold)}-{count}"
            routes = info.setdefault("routes", {}).setdefault(key, {})
            reference_payload = None
            expected = None
            for name, (jit, build, primary, shadow) in functions.items():
                if options.compare_order and name == "reordered":
                    pos.from_numpy(sheet(nx, True)[0])
                    fitted = scenes[name][1]
                    info["first_sort_ms"] = once(lambda: fitted.rebuild(pos, method="device"))
                    info["warm_sort_ms"] = timing(
                        [once(lambda: fitted.rebuild(pos, method="device")) for _ in range(11)]
                    )
                tick[None] = 0
                cold_memory = asdict(ti.runtime.stats().memory)
                start = snapshot()
                cold = once(lambda: jit(args))
                if name not in graphs:
                    info[name].update(cold_jit=cold, jit_delta=delta(start))
                    begin = time.perf_counter_ns()
                    graphs[name] = build()
                    info[name]["graph_build"] = (time.perf_counter_ns() - begin) * 1e-6
                for kind, call in (("jit", lambda fn=jit: fn(args)), ("graph", lambda gr=graphs[name]: gr.run(args))):
                    method = name + "_" + kind
                    calls[method] = call
                    tick[None] = 0
                    before = snapshot()
                    first = once(call)
                    route = dict(first=first, first_delta=delta(before))
                    for _ in range(5):
                        call()
                    ti.sync()
                    before = snapshot()
                    call()
                    route["warm_delta"] = delta(before)
                    if kind == "graph":
                        trace = graphs[name].execution_stats()
                        route.update(path=trace.execution_path, reason=trace.fallback_reason)
                    actual = out.to_numpy()
                    if name in ("shared", "expanded"):
                        corners = payload.to_numpy()[:count]
                        if reference_payload is None:
                            reference_payload = corners.copy()
                        np.testing.assert_allclose(corners, reference_payload, atol=2e-6)
                        np.testing.assert_allclose(corners[:, :2], pts[:, :2], atol=2e-6)
                        np.testing.assert_allclose(np.linalg.norm(corners[:, 5:], axis=1), 1.0, atol=2e-6)
                    if expected is None:
                        expected = actual
                    np.testing.assert_array_equal(actual[:, 3], expected[:, 3])
                    if name == "candidate":
                        route["changed"] = verify_changed(expected, actual, pts, pos, faces, x[:, 0])
                    else:
                        np.testing.assert_array_equal(actual[:, 0], expected[:, 0])
                    same = actual[:, 0] == expected[:, 0]
                    np.testing.assert_allclose(actual[same, 1], expected[same, 1], atol=3e-6)
                    np.testing.assert_allclose(actual[:, 2], expected[:, 2], atol=3e-6)
                    np.testing.assert_allclose(actual[:, 2], 1 - pts[:, 0] if fold else pts[:, 0], atol=3e-6)
                    np.testing.assert_allclose(
                        force.to_numpy().astype(float).sum(0), np.array([1, -2, 0.5]) * count, rtol=1e-5
                    )
                    routes[method] = route
                routes[name + "_memory"] = [cold_memory, asdict(ti.runtime.stats().memory)]
                for operation, fn in (("primary", primary), ("shadow", shadow)):
                    routes[name + "_" + operation] = timing([once(lambda: fn(pos, p, out)) for _ in range(51)])
            for rep in range(options.rounds):
                row = f"{key}-{rep}"
                if row in info["rounds"]:
                    continue
                start = snapshot()
                tick[None] = 0
                ti.sync()
                samples = {m: dict(device=[], read=[]) for m in calls}
                phases = {m: [[], []] for m in calls}
                for i in range(options.frames):
                    for method in rng.permutation(list(calls)):
                        call = calls[method]
                        for mode in (("device", "read") if i % 2 else ("read", "device")):
                            t = time.perf_counter_ns()
                            call()
                            submitted = time.perf_counter_ns()
                            if mode == "read":
                                out.to_numpy()
                            ti.sync()
                            end = time.perf_counter_ns()
                            samples[method][mode].append((end - t) * 1e-6)
                            if mode == "device":
                                phases[method][i % 2].append(((submitted - t) * 1.0e-6, (end - submitted) * 1.0e-6))
                info.setdefault("deltas", {})[row] = delta(start)
                info.setdefault("phases", {})[row] = phases
                info["rounds"][row] = {m: {k: timing(v) for k, v in r.items()} for m, r in samples.items()}
                print(nx, row, [round(s["device"]["p50"], 3) for s in info["rounds"][row].values()], flush=True)
                save()
    tick[None] = 0
    graphs[variants[-1][0]].run(args)
    before = out.to_numpy()
    info["reorder_ms"] = once(lambda: tree.rebuild(pos, method="device"))
    info["sort_peak"] = tree._sort_plan.report()["workspace_bytes_last_observed"]
    tick[None] = 0
    graphs[variants[-1][0]].run(args)
    np.testing.assert_array_equal(out.to_numpy(), before)
    info["memory"] = asdict(ti.runtime.stats().memory)
    info["complete"] = True
    save()
    ti.reset()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arch", choices=["cpu", "cuda", "vulkan"], required=True)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--sizes", type=int, nargs="+", default=[32, 256])
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--package-first", action="store_true", help="Swap creation order with --same-api")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--same-api", action="store_true", help="Use occluded on both sides of a module/package comparison"
    )
    group.add_argument("--corners", action="store_true", help="Compare plain and indexed or expanded rendering")
    group.add_argument("--candidate", action="store_true")
    group.add_argument("--precision", action="store_true")
    group.add_argument("--compare-order", action="store_true")
    args = parser.parse_args()
    if args.package_first and not (args.same_api or args.corners):
        parser.error("--package-first needs --same-api or --corners")
    spec = importlib.util.spec_from_file_location("geometry_round3", args.baseline)
    old = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = old
    spec.loader.exec_module(old)
    data = json.loads(args.output.read_text()) if args.output.exists() else {}

    def save():
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(args.output)

    for width in args.sizes:
        info = data.setdefault(str(width), {})
        config = dict(arch=args.arch, precision=args.precision, frames=args.frames, rounds=args.rounds)
        if args.same_api or args.corners:
            config["same_api" if args.same_api else "corners"] = True
            if args.package_first:
                config["package_first"] = True
        if args.candidate or args.strict:
            config.update(candidate=args.candidate, fast_math=not args.strict)
        if args.compare_order:
            config["compare_order"] = True
        if info.setdefault("config", config) != config:
            raise ValueError("output file belongs to a different run")
        if not info.get("complete"):
            run(getattr(ti, args.arch), width, old, args, info, save)
