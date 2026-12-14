"""Rigid copies, affine counterexamples and independent expanded-triangle checks.

python -m benchmarks.geometry_instances cuda results.json [--strict]
"""

from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.features.mesh_instances import (
    Copies,
    rigid_poses,
    transform,
    update_boxes,
    upload,
    world_bounds,
)

from benchmarks.geometry_ray_precision import identity
from benchmarks.geometry_shells import cast, closest, norm, unit


def affine_checks():
    """Host f64 controls only. The device example accepts proper rigid poses."""

    def inverse(a):
        if not np.isfinite(a).all() or np.linalg.cond(a) > 1e5:
            raise ValueError("ill-conditioned linear map")
        return np.linalg.inv(a)

    for bad in (np.diag([0.0, 1, 1]), np.diag([1e-9, 1, 1]), np.diag([np.inf, 1, 1])):
        try:
            inverse(bad)
        except ValueError:
            continue
        raise AssertionError("invalid transform accepted")

    local = np.array([[[0, 0, 0], [1, 1, 0], [0, 0, 1.0]]])
    a = np.diag([2.0, 1, 1])
    q = np.array([2.0, 0, 0])
    # closest also compares the runner-up, here a distant copy.
    pair = np.concatenate([local, local + 9])
    w0 = closest(inverse(a) @ q, pair)[2]
    w1 = closest(q, pair @ a.T)[2]
    np.testing.assert_allclose([w0[1], w1[1]], [0.5, 0.8])
    b = np.array([0.25, 0.5, -1.0])
    n = unit(np.array([1.0, -1, 0]))
    for a in (a, np.diag([-1.0, 2, 0.5]), np.array([[1, 0.7, 0.1], [0, 1, 0.2], [0, 0, 1.0]])):
        inv = inverse(a)
        xyz = local @ a.T + b
        target = np.array([0.4, 0.35, 0.25]) @ xyz[0]
        normal = unit(inv.T @ n)
        e, f = xyz[0, 1:] - xyz[0, 0]
        np.testing.assert_allclose(unit(np.cross(e, f)), np.sign(np.linalg.det(a)) * normal, atol=1e-14)
        o, d = target + normal, -2.5 * normal
        _, t, w = cast(o, d, xyz, 0.3, 0.5)
        p, v = inv @ (o - b), inv @ d
        _, u, z = cast(p, v, local, 0.3, 0.5)
        _, s, y = cast(p, unit(v), local, 0.3 * norm(v), 0.5 * norm(v))
        np.testing.assert_allclose([t, u, s / norm(v)], [0.4] * 3)
        np.testing.assert_allclose([z, y], [w, w])

    # A rod rotates from -60 to +60 degrees. The intermediate tip lies
    # beyond both endpoint boxes even with a nonzero cross section.
    ends = np.array(list(product([-2.0, 2.0], [-0.1, 0.1])))
    limit = max((ends @ np.array([0.5, s * np.sqrt(0.75)])).max() for s in (-1, 1))
    assert limit < 2
    return dict(local_weight=w0[1], world_weight=w1[1], endpoint_x=limit, middle_x=2)


@ti.kernel
def inspect_bounds(
    poses: ti.types.ndarray(ti.f32, 3), local: ti.types.ndarray(ti.f32, 3), result: ti.types.ndarray(ti.f32, 3)
):
    for i in range(poses.shape[0]):
        r, b = transform(poses, i)
        low = ti.Vector([local[i, 0, j] for j in ti.static(range(3))])
        high = ti.Vector([local[i, 1, j] for j in ti.static(range(3))])
        center = b + r @ ((low + high) * 0.5)
        radius = ti.abs(r) @ ((high - low) * 0.5)
        lo, hi = world_bounds(r, b, low, high)
        raw_min, raw_max, scale = b, b, ti.abs(b)
        for j, k in ti.static(ti.ndrange(3, 3)):
            u, v = r[j, k] * low[k], r[j, k] * high[k]
            raw_min[j] += ti.min(u, v)
            raw_max[j] += ti.max(u, v)
            scale[j] += ti.max(ti.abs(u), ti.abs(v))
        pad = scale * 1e-6 + 1e-35
        for j in ti.static(range(3)):
            result[i, 0, j], result[i, 1, j] = center[j] - radius[j], center[j] + radius[j]
            result[i, 2, j], result[i, 3, j] = lo[j], hi[j]
            result[i, 12, j], result[i, 13, j] = raw_min[j], raw_max[j]
            result[i, 14, j], result[i, 15, j] = center[j] - radius[j] - pad[j], center[j] + radius[j] + pad[j]
        for k in range(8):
            p = ti.Vector([ti.select((k >> j) & 1, high[j], low[j]) for j in ti.static(range(3))])
            y = r @ p + b
            for j in ti.static(range(3)):
                result[i, 4 + k, j] = y[j]


def stress(n=4096):
    rng = np.random.default_rng(2914)
    r = np.linalg.qr(rng.normal(size=(n, 3, 3)))[0].astype("f")
    r[::4] = np.eye(3)
    low = (rng.uniform(0.5, 1.5, (n, 3)) * np.exp2(rng.integers(3, 14, (n, 1)))).astype("f")
    high = low + np.spacing(low) * rng.integers(200, 19000, (n, 3)).astype("f")
    b = -(r.astype(float) @ low[..., None])[..., 0].astype("f")
    p = np.concatenate((r, b[..., None]), 2)
    box = np.stack((low, high), 1)
    out = np.empty((n, 16, 3), "f")
    inspect_bounds(p, box, out)
    corners = np.where(np.array(list(product([0, 1], repeat=3)))[None, :, :], high[:, None], low[:, None])
    xyz = corners.astype(float) @ r.astype(float).transpose(0, 2, 1) + b[:, None]
    details = {}
    for mode, index in (("center", 0), ("guarded", 2), ("raw", 12), ("center_guarded", 14)):
        for target, vertices in (("real", xyz), ("device", out[:, 4:12].astype(float))):
            err = np.maximum(out[:, index] - vertices.min(1), vertices.max(1) - out[:, index + 1]).max(1)
            worst = int(err.argmax())
            details[mode + "_" + target] = dict(
                misses=int((err > 0).sum()),
                max_inward=max(float(err[worst]), 0.0),
                worst=worst,
                pose=p[worst].tolist(),
                local=box[worst].tolist(),
            )
            if index == 2:
                assert err[worst] <= 0, (worst, p[worst], box[worst])
    details["max_excess"] = float(np.max((out[:, 3] - out[:, 2]) - np.ptp(xyz, axis=1)))
    details["count"] = n
    return details


def make_inputs(count):
    a = np.repeat(np.eye(3, 4, dtype="f")[None], count, 0)
    rays = []
    for i, pose in enumerate(a):
        pose[:, 3] = [2.75 * (i % 3 - 1), 2.75 * (i // 3), 0.12 * (i % 2)]
        theta = 0.29 * i
        c, s = np.cos(theta), np.sin(theta)
        pose[:2, :2] = [[c, -s], [s, c]]
        for j in range(192 // count):
            angle = 2 * np.pi * (j + 0.311) / (192 // count)
            x, y = np.cos(angle), np.sin(angle)
            radial = [0, 0.537, 0.797, 1.108, 0.661, 0.876, 0.728, 0][j % 8]
            o = [radial * x, radial * y, 1.34]
            d = [0.0, 0.0, -1.75]
            if j % 8 == 7:
                o, d = [0, 0, 0.021], [1.7 * x, 1.7 * y, 0]
            rays.append([*(pose[:, 3] + o), *d, 0, 1.3, (0.13, 1.12)[(j // 2) % 2]])
    b = a.copy()
    c, s = np.cos(0.18), np.sin(0.18)
    b[0, :, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    b[0, :, 3] += [0.043, 0.011, 0.022]
    return (a, b), np.array(rays, "f")


def reference(data, poses, rays, boxes, ids, values):
    world = []
    r = poses[:, :, :3].astype(float)
    trans = poses[:, :, 3].astype(float)
    points = data.positions.astype(float)
    corners = np.array(list(product(*zip(points.min(0), points.max(0)))))
    exact_candidates = 0
    for i, (a, b) in enumerate(zip(r, trans)):
        v = points @ a.T + b
        world.append(v[data.triangles])
        limits = corners @ a.T + b
        for test in (limits, v):
            assert np.all(boxes[i, 0] <= test.min(0)) and np.all(boxes[i, 1] >= test.max(0))
        # Independent segment-box overlap without the device guard.
        origin, direction = rays[:, :3].astype(float), rays[:, 3:6].astype(float)
        parallel = direction == 0
        first = (limits.min(0) - origin) / np.where(parallel, 1, direction)
        last = (limits.max(0) - origin) / np.where(parallel, 1, direction)
        take = ~(parallel & ((first > 0) | (last < 0))).any(1)
        enter = np.where(parallel, -np.inf, np.minimum(first, last)).max(1)
        leave = np.where(parallel, np.inf, np.maximum(first, last)).min(1)
        exact_candidates += int((take & (np.maximum(enter, rays[:, 6]) <= np.minimum(leave, rays[:, 7]))).sum())
    faces = np.concatenate(world)
    shading = data.normals().shading
    errors = np.zeros((len(rays), 5))
    seam = 0
    for q, ray in enumerate(rays.astype(float)):
        o, d = ray[:3], ray[3:6]
        face, t, w = cast(o, d, faces, *ray[6:8])
        owner, k = divmod(face, len(data.triangles))
        assert (owner, face, int(t <= ray[8])) == tuple(ids[q, :3]), (q, ray, face, t, ids[q])
        if face < 0:
            assert np.isinf(values[q, 0])
            continue
        uv = data.uv[data.uv_indices[k]]
        seam += int(np.any((uv[:, 0] == 0) | (uv[:, 0] == 1)))
        normal = unit(r[owner] @ (w @ shading[data.normal_indices[k]]))
        z = values[q].astype(float)
        errors[q] = [
            abs(z[0] - t) * norm(d),
            norm(w - z[1:4]),
            norm(w @ uv - z[4:6]),
            norm(normal - z[6:9]),
            norm(w @ faces[face] - z[9:12]),
        ]
    peak = int(errors.max(1).argmax())
    assert errors.max() < 1e-5, (peak, rays[peak], errors[peak])
    return dict(
        hits=int((ids[:, 0] >= 0).sum()),
        blocked=int(ids[:, 2].sum()),
        seam=seam,
        candidates=int(ids[:, 3].sum()),
        exact=exact_candidates,
        errors=errors.max(0).tolist(),
        worst_row=peak,
        ray=rays[peak].tolist(),
    )


def measure(asset, data, count, frames):
    host, rays = make_inputs(count)
    poses = [rigid_poses(p) for p in host]
    boxes = ti.ndarray(ti.f32, (count, 2, 3))
    q = upload(rays)
    ids, values = ti.ndarray(ti.i32, (len(rays), 4)), ti.ndarray(ti.f32, (len(rays), 12))

    def jit(p):
        update_boxes(p, asset.local, boxes, 0, count)
        asset.trace(p, boxes, q, ids, values)

    start = perf_counter()
    jit(poses[0])
    ti.sync()
    first = (perf_counter() - start) * 1e3

    def arg(name, ndim=2, dtype=ti.f32):
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, dtype, ndim=ndim)

    start = perf_counter()
    builder = ti.graph.GraphBuilder()
    pose = arg("poses", 3)
    bounds = arg("boxes", 3)
    begin, end = [ti.graph.Arg(ti.graph.ArgKind.SCALAR, name, ti.i32) for name in ("first", "end")]
    builder.dispatch(update_boxes, pose, arg("local"), bounds, begin, end)
    builder.dispatch(
        Copies.trace, pose, bounds, arg("q"), arg("ids", 2, ti.i32), arg("values"), template_args={"self": asset}
    )
    graph = builder.compile()
    capture = (perf_counter() - start) * 1e3

    def replay(p):
        graph.run(dict(poses=p, local=asset.local, boxes=boxes, first=0, end=count, q=q, ids=ids, values=values))

    report = dict(poses=count, batch=len(rays), first_jit_ms=first, capture_ms=capture, checks=[])
    saved = []
    for i in (0, 1):
        jit(poses[i])
        saved.append((ids.to_numpy(), values.to_numpy()))
        report["checks"].append(reference(data, host[i], rays, boxes.to_numpy(), *saved[i]))
    assert not np.array_equal(saved[0][0], saved[1][0])
    for i in (0, 1, 0):
        replay(poses[i])
        np.testing.assert_array_equal(ids.to_numpy(), saved[i][0])
        np.testing.assert_allclose(values.to_numpy(), saved[i][1], atol=1e-6)
    poses[0].from_numpy(host[1])
    replay(poses[0])
    np.testing.assert_array_equal(ids.to_numpy(), saved[1][0])
    poses[0].from_numpy(host[0])

    def batch(fn, moving, n):
        times = []
        for j in range(n):
            start = perf_counter()
            fn(poses[j % 2 if moving else 0])
            ti.sync()
            times.append((perf_counter() - start) * 1e3)
        return times

    for moving, name in enumerate(("static", "moving")):
        methods = (jit, replay)
        times = [[], []]
        for fn in methods:
            batch(fn, moving, 12)
        for order in ((0, 1), (1, 0), (0, 1), (1, 0)):
            for j in order:
                times[j].append(batch(methods[j], moving, frames))
        report[name] = {
            key: dict(ms=np.percentile(t, [50, 99]).tolist(), round_ms=np.median(t, axis=1).tolist())
            for key, t in zip(("jit", "graph"), times)
        }
    samples = []
    for _ in range(48):
        start = perf_counter()
        ids.to_numpy()
        values.to_numpy()
        samples.append((perf_counter() - start) * 1e3)
    report["read_ms"] = np.percentile(samples, [50, 99]).tolist()
    return report


def main():
    arch = getattr(ti, sys.argv[1])
    fast = "--strict" not in sys.argv
    ti.init(arch=arch, fast_math=fast, offline_cache=False, enable_fallback=False)
    assert ti.cfg.arch == arch
    result = dict(device=identity(arch), fast_math=fast, affine=affine_checks(), bounds=stress(), cases=[])
    print(result["device"], {k: v["misses"] for k, v in result["bounds"].items() if isinstance(v, dict)}, flush=True)
    data = ti.geometry.SurfaceData.washer(0.36, 0.97, 0.13, 18)
    start = perf_counter()
    asset = Copies(data)
    ti.sync()
    result["asset_ms"] = (perf_counter() - start) * 1e3
    result["frames_per_round"] = 80
    for count in (1, 6):
        item = measure(asset, data, count, result["frames_per_round"])
        result["cases"].append(item)
        print(count, [row["candidates"] for row in item["checks"]], flush=True)
        Path(sys.argv[2]).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
