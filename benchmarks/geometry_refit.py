"""Exercise device writers, BVH update, nearest hit, interpolation and reaction in order."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import taichi_forge as ti


def snapshot():
    stats = ti.runtime.stats()
    values = {"compiled": ti.lang.impl.get_runtime().get_num_compiled_functions()}
    for name in ("graph", "transfer", "synchronization", "submission"):
        for key, value in asdict(getattr(stats, name)).items():
            if value is not None and not key.endswith("_ns"):
                values[name + "." + key] = value
    return values


def delta(start):
    return {k: v - start[k] for k, v in snapshot().items() if start[k] != v}


def scene(tet):
    if tet:
        x = [[0, 0, -1], [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 2], [1, 0, 2], [0, 1, 2], [0, 0, 3]]
        cells = [[0, 1, 2, 3], [0, 2, 1, 4], [5, 6, 7, 8]]
        return np.array(x, np.float32), cells, 5
    x = [[x, y, z] for x, z in ((0, 0), (1, 0), (1, 2), (0, 2)) for y in (0, 1)]
    cells = [face for i in range(0, 6, 2) for face in ([i, i + 2, i + 1], [i + 1, i + 2, i + 3])]
    return np.array(x, np.float32), cells, 4


def inspect(tet):
    x, cells, top = scene(tet)
    moved = x.copy()
    moved[top:, 2] -= 1.625
    n = len(x)
    a, b = (ti.Vector.ndarray(3, ti.f32, shape=n) for _ in range(2))
    a.from_numpy(x)
    b.from_numpy(moved)
    mesh = ti.Mesh(a, cells)
    s = mesh.boundary if tet else mesh.faces
    tree = s.build_bvh(a)
    other = s.build_bvh(b)
    ids, source = s.vertices.to_numpy(), s.source_face.to_numpy()
    vel = mesh.vertex_field(ti.f32)
    attr = np.arange(n, dtype=np.float32) ** 2
    vel.from_numpy(attr)
    force = mesh.vertex_field(ti.math.vec3)
    history = ti.Vector.field(3, ti.f32, shape=(3, n))
    log = ti.Vector.field(4, ti.f32, shape=3)
    step = ti.field(ti.i32, shape=())
    offsets = ti.field(ti.f32, shape=3)
    vec = ti.types.ndarray(ti.math.vec3, 1)
    p = ti.math.vec3(0.25, 0.125, 0.25)
    count = 4096

    @ti.kernel
    def move(pos: vec):
        for i in range(n):
            force[i] = ti.math.vec3(0)
            if i >= top:
                pos[i][2] += offsets[step[None]]

    @ti.kernel
    def contact(pos: vec):
        for i in range(count):
            q = tree.closest_point(p, pos)
            s.scatter_add(q, ti.math.vec3(1, -2, 0.5), force)
            if i == 0:
                log[step[None]] = ti.math.vec4(q.index, q.face, ti.sqrt(q.distance_squared), s.interpolate(q, vel))

    @ti.kernel
    def finish():
        for i in range(n):
            history[step[None], i] = force[i]
        step[None] += 1

    @ti.kernel
    def face(accel: ti.template(), pos: vec) -> ti.i32:
        return accel.closest_point(p, pos).face

    near, far = face(s, b), face(s, a)
    assert near != far
    stale = face(tree, b)
    assert stale != near
    assert face(tree, a) == far and face(other, b) == near
    report = dict(stale=stale, expected=near, original=far)

    def run(label, graph=None):
        for case, bindings, offset in (
            ("first", "ABA", [0, 0, 0]),
            ("swap", "ABA", [0, 0, 0]),
            ("fixed", "AAA", [0, 0, 0]),
            ("deform", "AAA", [0, -1.625, 1.625]),
        ):
            step[None] = 0
            offsets.from_numpy(np.array(offset, np.float32))
            ti.sync()
            rows = []
            for name in bindings:
                pos = a if name == "A" else b
                before = snapshot()
                if graph is None:
                    move(pos)
                    tree.refit(pos)
                    contact(pos)
                    finish()
                else:
                    graph.run({"pos": pos})
                row = dict(binding=name, delta=delta(before))
                if graph is not None:
                    stats = graph.execution_stats()
                    row.update(path=stats.execution_path, reason=stats.fallback_reason)
                rows.append(row)
            outputs = log.to_numpy()
            forces = history.to_numpy()
            assert step[None] == 3
            for i, (idx, f, d, value) in enumerate(outputs):
                upper = case != "fixed" and i == 1
                assert f == (near if upper else far) and source[int(idx)] == f
                if tet:
                    assert idx != f
                assert d == (0.125 if upper else 0.25)
                vertices = ids[int(idx)]
                tri = x[vertices, :2].astype(float)
                weights = np.linalg.solve(np.vstack([tri.T, np.ones(3)]), [0.25, 0.125, 1])
                assert value == weights @ attr[vertices]
                expected = np.zeros((n, 3))
                expected[vertices] = np.outer(weights, [1, -2, 0.5]) * count
                np.testing.assert_array_equal(forces[i], expected)
                rows[i].update(index=int(idx), face=int(f), distance=float(d), attr=float(value))
            report[label + "_" + case] = rows

    run("jit")
    start = snapshot()
    builder = ti.graph.GraphBuilder()
    arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "pos", ti.math.vec3, ndim=1)
    builder.dispatch(move, arg)
    tree.append_refit(builder, arg)
    builder.dispatch(contact, arg)
    builder.dispatch(finish)
    graph = builder.compile()
    report["compile"] = delta(start)
    run("graph", graph)
    for method in ("host", "device"):
        before = snapshot()
        tree.rebuild(b, method=method)
        report[method + "_rebuild"] = delta(before)
        assert face(tree, b) == near
        np.testing.assert_array_equal(np.sort(tree._order.to_numpy()), np.arange(s.count))
        if method == "device":
            assert np.all(np.diff(tree._keys.to_numpy().astype(np.int64)) >= 0)
        # Reuse the already compiled graph with a different Morton order.
        step[None] = 0
        offsets.fill(0)
        ti.sync()
        before = snapshot()
        graph.run({"pos": a})
        stats = graph.execution_stats()
        report[method + "_after"] = dict(path=stats.execution_path, reason=stats.fallback_reason, delta=delta(before))
        assert log.to_numpy()[0, 1] == far and face(other, b) == near
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = {}
    for name in ("cpu", "cuda", "vulkan"):
        arch = getattr(ti, name)
        ti.init(arch=arch, enable_fallback=False, offline_cache=False)
        assert ti.cfg.arch == arch
        for tet in (False, True):
            key = name + ("_tet" if tet else "_fold")
            results[key] = inspect(tet)
            print(key, [row["path"] for row in results[key]["graph_swap"]], results[key]["device_after"], flush=True)
            args.output.write_text(json.dumps(results, indent=2) + "\n")
        ti.reset()
