"""Reproduce scale, refinement and witness checks against quantized triangle soups."""

import json
from pathlib import Path
from runpy import run_path
import sys
from time import perf_counter

import numpy as np
import taichi_forge as ti

from benchmarks.geometry_ray_precision import identity
from benchmarks.geometry_shells import cast, closest, norm

demo = run_path(str(Path(ti.__file__).parent / "examples/features/surface_side.py"))
orientation, side = demo["orientation"], demo["side"]
D = ti.geometry.SurfaceData


def timed(fn, count=1):
    ti.sync()
    start = perf_counter()
    for _ in range(count):
        value = fn()
        ti.sync()
    return value, (perf_counter() - start) * 1000 / count


def winding(p, tri):
    u = tri - p
    a, b, c = (u / norm(u)[..., None]).transpose(1, 0, 2)
    angle = np.arctan2(np.sum(a * np.cross(b, c), axis=1), 1 + np.sum(a * b + b * c + c * a, axis=1))
    return angle.sum() / (2 * np.pi)


def cases():
    cube = D.box([0.5] * 3)
    yield "box", cube, [cube.positions * s for s in (1.0, 2**-8, 2**-12)]
    rev = D(cube.positions, cube.triangles[:, ::-1], cube.uv, cube.uv_indices[:, ::-1], cube.normal_indices[:, ::-1])
    yield "reversed", rev, [rev.positions]
    for n in [12, 24, 48]:
        shell = D.sphere(0.0075, n, n // 2)
        yield f"sphere{n}", shell, [shell.positions]
    ring = D.washer(0.3, 0.8, 0.14, 30)
    warped = ring.positions.copy()
    warped[:, 2] += 0.2 * warped[:, 0] ** 2
    yield "washer", ring, [ring.positions, warped, ring.positions]
    f = cube.triangles[0]
    slots = np.arange(6).reshape(2, 3)
    double = D(cube.positions[f], [[0, 1, 2], [2, 1, 0]], np.zeros((6, 2)), slots, slots)
    yield "opposed", double, [double.positions]


def probes(name, tri):
    # Paired points normal to each of a deterministic subset of face interiors.
    x = tri[np.linspace(0, len(tri) - 1, min(48, len(tri)), dtype=int)]
    a, b, c = x.transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    offset = n * (0.06 * norm(np.roll(x, 1, axis=1) - x).min(1) / norm(n))[:, None]
    center = 0.27 * a + 0.31 * b + 0.42 * c
    group = "opposed" if name == "opposed" else "face"
    yield group, np.vstack((center + offset, center - offset)), np.vstack((-2 * offset, 2 * offset))
    if name in ("box", "reversed"):
        for key, rows in [
            ("edge", [[0.67, 0.61, 0.13], [-0.68, 0.21, -0.59], [0.75, 0.125, 0.125]]),
            ("vertex", [[0.68, 0.61, 0.62], [-0.62, 0.66, -0.71]]),
            ("near_edge", [[0.51, 0.5 - 2**-14, 0.11], [0.51, 0.5 + 2**-14, 0.11]]),
            ("tangent", [[0.5, 0.65, 0.12], [0.65, 0.5, 0.12]]),
            ("tie", [[0, 0, 0], [0.34, 0.34, 0.1]]),
            ("boundary", [[0.5, 0.25, 0.125], [0.5, 0.5, 0], [0.5, 0.5, 0.5]]),
            ("near_zero", [[0.5 - 2**-22, 0.1, 0.25], [0.5 + 2**-22, 0.1, 0.25]]),
        ]:
            yield key, np.asarray(rows) * np.ptp(tri[:, :, 0]), None
    if name == "washer":
        yield "bore", np.array(
            [[0, 0, 0], [0.24, 0.037, 0], [0.33, 0.043, 0], [-0.22, 0.05, 0.03], [-0.34, 0.07, 0.04]]
        ), None


def reference(tri, q, groups):
    rows = []
    for p, g in zip(q, groups):
        k, d, w, margin = closest(p, tri)
        length = norm(tri[k] - np.roll(tri[k], 1, axis=0)).max()
        expected = 0
        if g == "boundary":
            assert d < 1e-12 * length
        elif g != "opposed":
            winding_number = abs(winding(p, tri))
            assert min(winding_number, abs(1 - winding_number)) < 1e-7
            expected = 1 if winding_number < 0.5 else -1
        if g == "face":
            assert w.min() > 0.15 and margin > 1e-5 * length
        rows.append((k, d, length, expected))
    return np.array(rows).T


def summarize(groups, q, ref, result, order, sense):
    face, dist, length, expected = ref
    idx, source, distance, local, valid, zero, value = result.T
    assert np.isfinite(result).all() and np.all((idx >= 0) & (idx < len(order)))
    np.testing.assert_array_equal(source, order[idx.astype(int)])
    error = np.abs(distance - dist) / length
    known = valid != 0
    assert np.all(distance >= 0) and not np.any(known & (zero != 0))
    np.testing.assert_array_equal(np.abs(value[known]), distance[known])
    bad = known & ((np.sign(value) != expected) | (local * sense != expected))
    rows = {}
    for name in dict.fromkeys(groups):
        mask = groups == name
        ids = np.flatnonzero(mask)
        i = ids[error[mask].argmax()]
        count = len(ids)
        boundary = zero[mask].sum()
        correct = np.sum(mask & known & ~bad)
        unresolved = count - boundary - known[mask].sum()
        rows[name] = dict(
            n=count,
            correct=int(correct),
            wrong=int(bad[mask].sum()),
            boundary=int(boundary),
            unresolved=int(unresolved),
            fraction=float(unresolved / count),
            max_relative=float(error[i]),
            worst=q[i].tolist(),
            source=int(source[i]),
        )
        assert not bad[mask].any() and error[i] < 1e-5, rows[name]
        if name == "boundary":
            assert boundary == count and not known[mask].any()
        else:
            assert boundary == 0
        if name in ("opposed", "near_zero"):
            assert unresolved == count
        if name in ("face", "edge", "vertex", "bore"):
            assert correct == count, rows[name]
        if name == "face":
            np.testing.assert_array_equal(source[mask], face[mask])
    return rows


def check(name, data, frames):
    t = data.triangles
    rng = np.random.default_rng(918)
    order = rng.permutation(len(t)).astype(np.int32)
    mapping = rng.permutation(len(data.positions)).astype(np.int32)
    mesh, build = timed(lambda: data.mesh(vertex_map=mapping, face_order=order))
    surface = mesh.faces
    tree, fit = timed(lambda: surface.build_bvh(mesh.positions))
    attrs, allocation = timed(lambda: data.corners(mesh, features=True))
    extra = 12 * (len(t) + len(data.positions) + len(data.incidence.edges))
    vec = ti.types.ndarray(ti.math.vec3, 1)

    @ti.kernel
    def evaluate(target: ti.template(), x: vec, points: vec, sense: ti.i32, out: ti.types.ndarray(ti.f32, 2)):
        for i in range(points.shape[0]):
            p = points[i]
            hit = target.closest_point(p, x)
            r = side(p, hit, attrs, x, sense)
            out[i, 0] = ti.cast(hit.index, ti.f32)
            out[i, 1] = ti.cast(hit.face, ti.f32)
            out[i, 2] = r.distance
            out[i, 3] = ti.cast(r.local_side, ti.f32)
            out[i, 4] = ti.cast(r.signed_valid, ti.f32)
            out[i, 5] = ti.cast(r.zero, ti.f32)
            out[i, 6] = r.signed_distance

    @ti.kernel
    def shoot(x: vec, points: vec, dirs: vec, out: ti.types.ndarray(ti.f32, 2)):
        for i in range(dirs.shape[0]):
            hit = tree.ray_cast(points[i], dirs[i], x, 0.2, 0.8)
            out[i, 0] = ti.cast(hit.index, ti.f32)
            out[i, 1] = ti.cast(hit.face, ti.f32)
            if hit.index >= 0:
                uv = attrs.texcoord(hit)
                normal = attrs.normal(hit)
                position = surface.interpolate(hit, x)
                out[i, 2] = hit.t
                out[i, 3], out[i, 4] = uv[0], uv[1]
                for k in ti.static(range(3)):
                    out[i, 5 + k] = normal[k]
                    out[i, 8 + k] = position[k]

    stats = dict(faces=len(t), mesh_ms=build, build_ms=fit, allocate_ms=allocation, feature_bytes=extra, frames=[])
    buffers = [ti.Vector.ndarray(3, ti.f32, len(mapping)) for _ in range(2)]
    for frame, logical in enumerate(frames):
        f = {}
        sense, f["qualify_ms"] = timed(lambda: orientation(data, logical, embedded=True))
        assert sense == (-1 if name == "reversed" else 0 if name == "opposed" else 1)
        x = buffers[frame % 2]
        x.from_numpy(logical[np.argsort(mapping)])
        tri = logical[t].astype(float)
        chunks = list(probes(name, tri))
        groups = np.concatenate([np.repeat(g, len(p)) for g, p, _ in chunks])
        q = np.vstack([p for _, p, _ in chunks]).astype(np.float32)
        ref = reference(tri, q, groups)
        points = ti.Vector.ndarray(3, ti.f32, len(q))
        points.from_numpy(q)
        out = ti.ndarray(ti.f32, (len(q), 7))
        _, f["refresh_first_ms"] = timed(lambda: attrs.refresh(x))
        _, f["refit_first_ms"] = timed(lambda: tree.refit(x))
        _, f["refresh_ms"] = timed(lambda: attrs.refresh(x), 5)
        _, f["refit_ms"] = timed(lambda: tree.refit(x), 5)
        for label, target in [("scan", surface), ("bvh", tree)]:

            def batch():
                evaluate(target, x, points, sense, out)

            _, f[label + "_first_ms"] = timed(batch)
            _, f[label + "_ms"] = timed(batch, 10)
            f[label] = summarize(groups, q, ref, out.to_numpy(), order, sense)
        if name != "opposed":
            d = chunks[0][2].astype(np.float32)
            rays = ti.Vector.ndarray(3, ti.f32, len(d))
            rays.from_numpy(d)
            buf = ti.ndarray(ti.f32, (len(d), 11))
            shoot(x, points, rays, buf)
            ray = buf.to_numpy()
            assert np.isfinite(ray).all() and np.all(ray[:, 0] >= 0)
            np.testing.assert_array_equal(ray[:, 1], order[ray[:, 0].astype(int)])
            normals = data.normals(logical).shading
            errors = []
            for p, v, row in zip(q, d, ray):
                j, depth, w = cast(p, v, tri, 0.2, 0.8)
                assert j >= 0 and row[1] == j
                uv = w @ data.uv[data.uv_indices[j]]
                n = w @ normals[data.normal_indices[j]]
                length = norm(np.roll(tri[j], 1, axis=0) - tri[j]).max()
                errors.append(
                    [
                        abs(row[2] - depth),
                        norm(row[3:5] - uv),
                        norm(row[5:8] - n / norm(n)),
                        norm(row[8:] - p.astype(float) - row[2] * v) / length,
                    ]
                )
            f["ray_max"] = np.max(errors, axis=0).tolist()
            assert max(f["ray_max"]) < 1e-4, f["ray_max"]
        stats["frames"].append(f)
    return stats


def main():
    arch = getattr(ti, sys.argv[1])
    output = Path(sys.argv[2])
    fast = "--strict" not in sys.argv
    start = perf_counter()
    ti.init(arch=arch, enable_fallback=False, offline_cache=False, fast_math=fast)
    init = (perf_counter() - start) * 1000
    assert ti.cfg.arch == arch and ti.Mesh is ti.geometry.Mesh
    results = dict(device=identity(arch), init_ms=init, fast_math=fast, cases={})
    for name, data, frames in cases():
        print(name, flush=True)
        results["cases"][name] = check(name, data, frames)
        output.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
