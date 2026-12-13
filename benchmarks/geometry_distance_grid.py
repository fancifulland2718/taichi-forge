"""Audit a sampled shell against f64 triangle minima and oriented solid angles."""

import json
from pathlib import Path
import sys

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.features.grid_filter import prefilter
from taichi_forge.examples.features.mesh_distance_grid import ShellGrid

from benchmarks.geometry_ray_precision import identity
from benchmarks.geometry_shells import closest, norm
from benchmarks.geometry_side import timed, winding


@ti.kernel
def witnesses(
    tree: ti.template(),
    x: ti.types.ndarray(ti.math.vec3, 1),
    p: ti.types.ndarray(ti.math.vec3, 1),
    out: ti.types.ndarray(ti.f32, 2),
):
    for j in range(p.shape[0]):
        hit = tree.closest_point(p[j], x)
        out[j, 0] = ti.cast(hit.face, ti.f32)
        if hit.index >= 0:
            q = tree.surface.interpolate(hit, x)
            for a in ti.static(range(3)):
                out[j, 1 + a] = q[a]


@ti.kernel
def interpolate(
    v: ti.types.ndarray(ti.f32, 3),
    m: ti.types.ndarray(ti.i32, 3),
    first: ti.math.vec3,
    h: ti.math.vec3,
    p: ti.types.ndarray(ti.math.vec3, 1),
    out: ti.types.ndarray(ti.f32, 2),
):
    for j in range(p.shape[0]):
        s = ti.geometry.grid_stencil(p[j], first, h, ti.math.ivec3(v.shape))
        a = ti.geometry.sample_grid(v, s, m)
        out[j, 0] = a.value
        out[j, 1] = ti.cast(a.valid, ti.f32)


def reference(p, tri):
    face, distance, _, _ = closest(p, tri)
    length = max(norm(np.roll(tri[face], 1, axis=0) - tri[face]))
    if distance > length * 1e-10:
        w = abs(winding(p, tri))
        assert min(w, abs(1 - w)) < 1e-6
        if w > 0.5:
            distance = -distance
    else:
        distance = 0.0
    return distance, length


def check(data, points, shape, first, h, *, radius=None):
    rng = np.random.default_rng(727)
    # Explicit logical-to-physical permutation and independent face order.
    g, setup = timed(
        lambda: ShellGrid(
            data,
            shape,
            first,
            h,
            vertex_map=rng.permutation(len(data.positions)),
            face_order=rng.permutation(len(data.triangles)),
            chunk=773,
        )
    )
    _, cold = timed(lambda: g.rebuild(points, 0, embedded=True))
    _, warm = timed(lambda: g.rebuild(points, 1, embedded=True), 3)
    v = g.values.to_numpy().ravel()
    m = g.mask.to_numpy().ravel() != 0
    lower = g.clearance.to_numpy().ravel()
    assert np.isfinite(v).all() and np.isfinite(lower).all() and (lower >= 0).all()
    tri = points[data.triangles].astype(float)
    ids = np.sort(rng.choice(g.size, min(g.size, 512), replace=False))
    coords = np.column_stack(np.unravel_index(ids, shape)).astype("f")
    nodes = g.first + coords * g.h
    truth = [reference(p, tri) for p in nodes]
    d = np.array([r[0] for r in truth])
    length = np.array([r[1] for r in truth])
    err = abs(abs(v[ids]) - abs(d)) / length
    assert err.max() < 1e-5 and np.all(lower[ids] <= abs(d) + length * 1e-6)
    assert np.all(~m[ids] | (np.sign(v[ids]) == np.sign(d)))
    hit = np.empty((len(nodes), 4), "f")
    witnesses(g.tree, g.x, nodes, hit)
    assert np.all((hit[:, 0] >= 0) & (hit[:, 0] < len(tri)))
    # Tied triangles can have different witnesses. Check that each
    # reconstruction belongs to its reported face and attains the minimum.
    point_error = abs(norm(nodes.astype(float) - hit[:, 1:]) - abs(d)) / length
    membership = []
    for i, row in enumerate(hit):
        face = tri[int(row[0])]
        a, b, c = face
        uv = np.linalg.lstsq(np.column_stack([b - a, c - a]), row[1:] - a, rcond=None)[0]
        w = np.array([1 - uv.sum(), *uv])
        membership.append(max(-w.min(), norm(w @ face - row[1:]) / length[i]))
    assert max(point_error.max(), max(membership)) < 1e-5
    report = dict(
        nodes=g.size,
        checked=len(ids),
        signed=int(m.sum()),
        zero=int((v == 0).sum()),
        unresolved=int((~m & (v != 0)).sum()),
        grid_bytes=16 * g.size,
        setup_ms=setup,
        first_build_ms=cold,
        warm_build_ms=warm,
        relative=float(err.max()),
        worst=nodes[err.argmax()].tolist(),
        witness_error=float(point_error.max()),
        membership=float(max(membership)),
        batches=[],
    )
    for _ in range(2):
        p = rng.uniform(-0.63, 0.63, (512, 3)).astype("f")
        target = np.array([reference(x, tri)[0] for x in p])
        batch = {}
        raw = np.empty((len(p), 2), "f")
        interpolate(g.values, g.mask, g.first, g.h, p, raw)
        usable = raw[:, 1] > 0
        batch["interpolation"] = dict(
            usable=int(usable.sum()),
            wrong=int(np.count_nonzero(usable & (raw[:, 0] * target < 0))),
            max_abs=float(abs(raw[usable, 0] - target[usable]).max(initial=0)),
        )
        if radius is not None:
            analytic = norm(p.astype(float)) - radius
            batch["triangulation"] = dict(
                wrong=int(np.count_nonzero(analytic * target < 0)), max_abs=float(abs(analytic - target).max())
            )
        x = ti.Vector.ndarray(3, ti.f32, len(p))
        x.from_numpy(p)
        y = ti.ndarray(ti.i32, len(p))
        g.classify(x, y, 1)
        _, batch["resident_ms"] = timed(lambda: g.classify(x, y, 1), 8)
        stored, batch["read_ms"] = timed(y.to_numpy, 8)
        out = np.empty(len(p), np.int32)
        for mode in ("band", "intersection", "clearance"):
            if mode == "clearance":
                g.classify(p, out, 1)
                np.testing.assert_array_equal(stored, out)
            else:
                prefilter(p, g.first, g.h, g.values, g.mask, 3e-6, 1.5 * max(g.h), mode, out)
            unknown = out == 0
            wrong = (~unknown) & (np.sign(target) != out)
            batch[mode] = dict(
                wrong=int(wrong.sum()),
                deferred=int(unknown.sum()),
                inside=int((out < 0).sum()),
                outside=int((out > 0).sum()),
            )
            assert not wrong.any() and not unknown.all(), batch
        report["batches"].append(batch)
    return report


def main():
    arch = getattr(ti, sys.argv[1])
    ti.init(arch=arch, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    D = ti.geometry.SurfaceData
    sphere = D.sphere(0.48, 28, 14)
    plate = D.box([0.49, 0.33, 0.016])
    ring = D.washer(0.22, 0.57, 0.028, 18)
    rotation = np.array([[0.8, 0, -0.6], [0, 1, 0], [0.6, 0, 0.8]])
    results = dict(device=identity(arch))
    for name, data, x in [
        ("sphere", sphere, sphere.positions),
        ("tilted", plate, (plate.positions @ rotation).astype("f")),
        ("annulus", ring, ring.positions),
    ]:
        r = check(
            data, x, (17, 15, 13), [-0.72, -0.7, -0.66], [0.09, 0.1, 0.11], radius=0.48 if name == "sphere" else None
        )
        results[name] = r
        print(name, r["signed"], r["relative"], r["batches"][0], flush=True)
        Path(sys.argv[2]).write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
