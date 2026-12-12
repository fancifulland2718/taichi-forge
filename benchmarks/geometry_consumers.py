"""Small independent consumers of a single f32 configuration.

Logical faces, physical xyz/attributes, logical-to-physical mapping. Source
IDs translate triangle rows to application IDs after Forge tie breaking.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import taichi_forge as ti


def field(a):
    value = ti.Vector.field(a.shape[1], ti.f32, shape=len(a))
    value.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
    return value


def synthetic(kind):
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, -1], [1, 0, -1], [0, 1, -1]], np.float32)
    mapping = np.array([2, 0, 1, 3, 4, 5], np.int32)
    xyz = np.empty_like(x)
    xyz[mapping] = x
    faces = np.array([[0, 1, 2], [3, 5, 4]], np.int32)
    rng = np.random.default_rng(93)
    p = rng.uniform([0.05, 0.05, 0.2], [0.4, 0.4, 0.4], (128, 3)).astype(np.float32)
    data = dict(
        xyz=xyz,
        mapping=mapping,
        faces=faces,
        source=np.array([31, 7], np.int32),
        queries=p,
        query_ids=np.arange(len(p), dtype=np.int32),
    )
    if kind == "rays":
        d = np.zeros_like(p)
        d[:, 2] = -2
        limits = np.tile(np.array([0, 1], np.float32), (len(p), 1))
        limits[1::3, 0] = 0.25
        limits[2::3, 1] = 0.0625
        shadow = limits.copy()
        shadow[:, 0] = 0
        shadow[:, 1] = 0.5
        light = np.zeros_like(d)
        light[:, 2] = -1
        light[::2, 2] = -0.25
        expected = np.zeros((len(p), 6), np.float32)
        expected[:, 0] = 31
        expected[:, 1] = p[:, 2] / 2
        expected[:, 2] = 1
        expected[:, 3:5] = p[:, :2]
        expected[1::3, 0] = 7
        expected[1::3, 1] += 0.5
        expected[1::3, 2] = 0
        expected[2::3, :5] = [-1, 0, 0, 0, 0]
        expected[1::2, 5] = 1
        data.update(
            directions=d, limits=limits, light=light, shadow_limits=shadow, attributes=xyz[:, :2], expected=expected
        )
    else:
        p[1::2, 2] -= 1.5
        velocity = xyz.copy()
        velocity[:, 2] += 2
        expected = np.zeros((len(p), 8), np.float32)
        expected[:, 0] = 31
        expected[1::2, 0] = 7
        expected[:, 1] = p[:, 2]
        expected[1::2, 1] = -1 - p[1::2, 2]
        expected[:, 4] = 1
        expected[1::2, 4] = -1
        expected[:, 5:7] = p[:, :2]
        expected[:, 7] = 2
        expected[1::2, 7] = 1
        data.update(attributes=velocity, loads=rng.normal(size=p.shape).astype(np.float32), expected=expected)
    return data


def evaluate(data, repeats=0, *, precision="r4"):
    x = field(data["xyz"])
    s = ti.Mesh(x, data["faces"], vertex_map=data["mapping"]).faces
    if precision == "candidate":
        s = s._with_ray_precision("mixed")._with_contact_precision()
    else:
        s = s._with_ray_precision(precision)
    tree = s.build_bvh(x)
    points, attr = field(data["queries"]), field(data["attributes"])
    n = len(data["queries"])
    source = ti.field(ti.i32, shape=s.count)
    source.from_numpy(data["source"])
    rays = "directions" in data
    result = ti.Vector.field(6 if rays else 8, ti.f32, shape=n)
    source_rows = ti.field(ti.i32, shape=n)
    if rays:
        direction, limits, light, shadow = (
            field(data[key]) for key in ("directions", "limits", "light", "shadow_limits")
        )

        @ti.kernel
        def query():
            for i in range(n):
                q = points[i]
                h = tree.ray_cast(q, direction[i], x, limits[i][0], limits[i][1])
                blocked = tree.occluded(q, light[i], x, shadow[i][0], shadow[i][1])
                source_rows[i] = -1
                result[i] = ti.Vector([-1.0, 0.0, 0.0, 0.0, 0.0, ti.cast(blocked, ti.f32)])
                if h.index >= 0:
                    source_rows[i] = source[h.face]
                    uv = s.interpolate(h, attr)
                    result[i] = ti.Vector(
                        [0.0, h.t, ti.cast(h.front_facing, ti.f32), uv.x, uv.y, ti.cast(blocked, ti.f32)]
                    )

    else:
        loads = field(data["loads"])
        reaction = ti.Vector.field(3, ti.f32, shape=len(data["xyz"]))

        @ti.kernel
        def query():
            for j in reaction:
                reaction[j] = ti.math.vec3(0.0)
            for i in range(n):
                q = points[i]
                h = tree.closest_point(q, x)
                source_rows[i] = source[h.face]
                v = s.interpolate(h, attr)
                dist = ti.sqrt(h.distance_squared)
                normal = ti.math.vec3(0.0)
                if dist > 0.0:
                    normal = (q - h.point) / dist
                s.scatter_add(h, loads[i], reaction)
                result[i] = ti.Vector([0.0, dist, normal.x, normal.y, normal.z, v.x, v.y, v.z])

    tree.refit(x)
    query()
    actual = result.to_numpy().astype(float)
    actual[:, 0] = source_rows.to_numpy()
    error = abs(actual.astype(float) - data["expected"])
    report = dict(count=n, maximum=error.max(axis=0).tolist())
    if not rays:
        f = reaction.to_numpy().astype(float)
        q = data["queries"].astype(float)
        loads = data["loads"].astype(float)
        origin = np.array([-0.375, 0.625, 0.25])
        target = data["expected"].astype(float)
        closest = q - target[:, 1:2] * target[:, 2:5]
        report["net"] = float(abs(f.sum(0) - loads.sum(0)).max())
        report["moment"] = float(
            abs(np.cross(data["xyz"] - origin, f).sum(0) - np.cross(closest - origin, loads).sum(0)).max()
        )
        report["work"] = float(abs((f * data["attributes"]).sum() - (target[:, 5:] * loads).sum()))
    if repeats:
        times = {"once": [], "repeated": []}
        for i in range(repeats):
            for mode in (("once", "repeated") if i % 2 else ("repeated", "once")):
                start = time.perf_counter_ns()
                for k in range(8):
                    if k == 0 or mode == "repeated":
                        tree.refit(x)
                    query()
                ti.sync()
                times[mode].append((time.perf_counter_ns() - start) * 1e-6)
        report["eight_ms"] = {mode: float(np.median(samples)) for mode, samples in times.items()}
    return actual, report


def check(data, actual, report):
    expected = data["expected"]
    good = np.isclose(actual, expected, atol=3e-6, rtol=2e-6)
    good[:, 0] = actual[:, 0] == expected[:, 0]
    if not good.all():
        i, j = np.argwhere(~good)[0]
        raise AssertionError(f"query {data['query_ids'][i]}, column {j}: {actual[i,j]} vs {expected[i,j]}")
    for key in ("net", "moment", "work"):
        if key in report:
            assert report[key] < 3e-5, (key, report[key])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    reports = {}
    for backend in ("cpu", "cuda", "vulkan"):
        arch = getattr(ti, backend)
        ti.init(arch=arch, enable_fallback=False, offline_cache=False)
        assert ti.cfg.arch == arch
        for kind in ("rays", "contact"):
            data = synthetic(kind)
            actual, report = evaluate(data, 31)
            check(data, actual, report)
            reports[backend + "_" + kind] = report
        args.output.write_text(json.dumps(reports, indent=2) + "\n")
        ti.reset()
