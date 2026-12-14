"""Measure independent Graph.run windows without rebinding any argument except positions."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import taichi_forge as ti


def inspect_bindings():
    runtime = ti.lang.impl.get_runtime()
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    a, b = [ti.Vector.ndarray(3, ti.f32, shape=3) for _ in range(2)]
    a.from_numpy(x)
    b.from_numpy(x + np.array([0, 0, 4], np.float32))
    mesh = ti.Mesh(a, [[0, 1, 2]])
    s = mesh.faces
    assert mesh.with_positions(b).faces is s
    cursor = ti.ndarray(ti.i32, shape=1)
    out = ti.Vector.ndarray(2, ti.f32, shape=64)
    buf = ti.Vector.ndarray(4, ti.f32, shape=1)
    color = mesh.vertex_field(ti.f32)
    color.from_numpy(x[:, 0].copy())
    pos_type = ti.types.ndarray(ti.math.vec3, 1)
    tmp_type = ti.types.ndarray(ti.math.vec4, 1)

    @ti.kernel
    def deform(pos: pos_type, slope: ti.f32):
        pos[1][2] = slope

    @ti.kernel
    def query(pos: pos_type, tmp: tmp_type):
        q = s.closest_point(ti.math.vec3(0.5, 0.25, -0.5), pos)
        tmp[0] = ti.math.vec4(q.weights, ti.sqrt(q.distance_squared))

    @ti.kernel
    def gather(tmp: tmp_type, dst: ti.types.ndarray(ti.math.vec2, 1), count: ti.types.ndarray(ti.i32, 1)):
        # This table has exactly one triangle.
        q = ti.Struct(index=0, weights=tmp[0].xyz)
        dst[count[0]] = ti.math.vec2(tmp[0].w, s.interpolate(q, color))
        count[0] += 1

    def snapshot():
        stats = ti.runtime.stats()
        fields = {"compiled": runtime.get_num_compiled_functions()}
        for name in ("transfer", "synchronization", "submission", "graph"):
            for key, value in asdict(getattr(stats, name)).items():
                if value is not None and not key.endswith("_ns"):
                    fields[name + "." + key] = value
        return fields

    def delta(start):
        return {k: v - start[k] for k, v in snapshot().items() if v != start[k]}

    report = {}

    def run(label, graph=None):
        for kind, sequence in (("first", "ABA"), ("fixed", "AAA"), ("swap", "ABA"), ("in_place", "AAA")):
            cursor.fill(0)
            ti.sync()
            rows, expected = [], []
            for i, state in enumerate(sequence):
                slope = 0.25 if kind == "in_place" and i == 1 else 0.0
                pos = a if state == "A" else b
                row = dict(binding=state, slope=slope)
                if kind == "in_place":
                    start = snapshot()
                    deform(a, slope)
                    row["update"] = delta(start)
                start = snapshot()
                if graph is None:
                    query(pos, buf)
                    gather(buf, out, cursor)
                else:
                    graph.run(dict(pos=pos, tmp=buf, dst=out, count=cursor))
                row["query"] = delta(start)
                if graph is not None:
                    stats = graph.execution_stats()
                    row.update(path=stats.execution_path, reason=stats.fallback_reason)
                rows.append(row)
                h = 4.5 if state == "B" else 0.5 + 0.5 * slope
                expected.append([h / np.sqrt(1 + slope**2), 0.5 - h * slope / (1 + slope**2)])
            # Read back only after all three counter snapshots.
            values = out.to_numpy()[:3]
            assert cursor.to_numpy()[0] == 3
            np.testing.assert_allclose(values, expected, atol=3e-7)
            for row, value in zip(rows, values):
                row["distance"], row["color"] = value.tolist()
            report[label + "_" + kind] = rows

    deform(a, 0.0)
    run("jit")

    def arg(name, dtype):
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, dtype, ndim=1)

    builder = ti.graph.GraphBuilder()
    tmp = arg("tmp", ti.math.vec4)
    builder.dispatch(query, arg("pos", ti.math.vec3), tmp)
    builder.dispatch(gather, tmp, arg("dst", ti.math.vec2), arg("count", ti.i32))
    run("graph", builder.compile())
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
        results[name] = inspect_bindings()
        for window, rows in results[name].items():
            print(name, window, [r.get("path", "jit") for r in rows], [r.get("reason") for r in rows])
        args.output.write_text(json.dumps(results, indent=2) + "\n")
        ti.reset()
