"""Cross-check both physical and visual witnesses using the actual f32 inputs."""

import json
from pathlib import Path
import sys

import numpy as np
import taichi_forge as ti
from benchmarks.geometry_shells import cases, cast, closest, norm, unit
from benchmarks.geometry_ray_precision import identity


def frames(rest):
    rot = np.array([[0.96, -0.28, 0], [0.28, 0.96, 0], [0, 0, 1]])
    affine = np.array([[1.05, 0.15, 0.03], [0, 0.93, 0], [0, 0, 1.125]]) @ rot
    for i, matrix in enumerate([np.eye(3), rot, affine, affine, np.eye(3)]):
        p = rest @ matrix.T
        if i in (1, 2, 3):
            p += [0.03, -0.07, 0.025]
        if i == 3:
            p[:, 2] += 0.125 * np.maximum(p[:, 0], 0) ** 2
        yield p.astype(np.float32), None if i == 3 else matrix


def check(data, dynamic=True):
    rng = np.random.default_rng(329)
    t = data.triangles
    mapping = rng.permutation(len(data.positions))
    order = rng.permutation(len(t))
    n = len(t)
    mesh = data.mesh(vertex_map=mapping, face_order=order)
    s = mesh.faces
    tree = s.build_bvh(mesh.positions)
    attrs = data.corners(mesh, features=True, expanded=True)
    force = mesh.vertex_field(ti.math.vec3)
    fields = [ti.Vector.field(3, ti.f32, n) for _ in range(3)]
    origin, direction, load = fields
    output = ti.Vector.field(21, ti.f32, shape=(2, n))
    vec = ti.types.ndarray(ti.math.vec3, 1)

    @ti.func
    def probe(query: ti.template(), mode: ti.template(), x: ti.template()):
        for i in range(n):
            o, d = origin[i], direction[i]
            h = query.closest_point(o, x)
            ray = query.ray_cast(o, d, x, 0.125, 0.875)
            block = query.occluded(o, d, x, 0.125, 0.875)
            outside = query.occluded(o, d, x, 0.125, 0.25)
            after = query.occluded(o, d, x, 0.75, 0.875)
            z = ti.Vector.zero(ti.f32, 21)
            z[0], z[1], z[2], z[3] = (
                ti.cast(h.face, ti.f32),
                ti.cast(ray.face, ti.f32),
                ti.cast(block, ti.f32),
                ti.cast(outside, ti.f32),
            )
            z[4], z[5], z[6] = ti.cast(after, ti.f32), ti.sqrt(h.distance_squared), ray.t
            if h.index >= 0:
                for k in ti.static(range(3)):
                    z[7 + k] = h.weights[k]
                    z[10 + k] = h.point[k]
                if ti.static(mode == 1):
                    s.scatter_add(h, load[i], force)
            if ray.index >= 0:
                uv = attrs.texcoord(ray)
                shading = attrs.normal(ray)
                z[13], z[14] = uv.x, uv.y
                for k in ti.static(range(3)):
                    z[15 + k] = ray.weights[k]
                    z[18 + k] = shading[k]
            output[mode, i] = z

    @ti.kernel
    def run(x: vec):
        for i in force:
            force[i] = ti.math.vec3(0)
        probe(s, 0, x)
        probe(tree, 1, x)

    arrays = [ti.Vector.ndarray(3, ti.f32, len(mapping)) for _ in range(2)]
    original = data.normals()
    rows = data.render.rows
    summaries = []
    for step, (p, affine) in enumerate(frames(data.positions)):
        if step and not dynamic:
            break
        x = arrays[0 if step in (0, 4) else 1]
        x.from_numpy(p[np.argsort(mapping)])
        live = mesh.with_positions(x)
        assert live.faces is s
        tri = p.astype(float)[t]
        normals = data.normals(p)
        if affine is not None:
            assert norm(unit(original.face @ np.linalg.inv(affine)) - normals.face).max() < 1e-5
        center = np.array([0.33, 0.36, 0.31]) @ tri
        o = (center + 0.025 * normals.face).astype("f")
        d = (-0.05 * normals.face).astype("f")
        F = rng.normal(size=o.shape).astype("f")
        for arr, value in zip(fields, (o, d, F)):
            arr.from_numpy(value)
        stale = 0.0
        if step == 2:
            stale = norm(attrs.face.to_numpy() - normals.face).max()
            assert stale > 0.03
        if not step:
            attrs.refresh(mesh.positions)
            np.testing.assert_allclose(attrs.face.to_numpy(), normals.face, atol=1e-5)
        attrs.refresh(x)
        tree.refit(x)
        run(x)
        got = output.to_numpy().astype(float)
        assert np.isfinite(got).all()
        errors = {}

        def residual(name, a, b):
            delta = np.abs(a - b)
            errors[name] = float(delta.max())
            if errors[name] > 1e-5:
                raise AssertionError((name, step, errors[name], np.unravel_index(delta.argmax(), delta.shape)))

        for name in ("face", "shading", "vertex", "edge"):
            residual(name, getattr(attrs, name).to_numpy(), getattr(normals, name))
        residual("expanded", attrs.positions.to_numpy(), p[rows[:, 0]])
        residual("expanded_normals", attrs.normals.to_numpy(), normals.shading[rows[:, 2]])
        residual("expanded_uv", attrs.texcoords.to_numpy(), data.uv[rows[:, 1]])
        residual("scan_tree", got[0], got[1])
        z = got[1]
        # Smooth face interiors only here. Ties and exact clipping endpoints have
        # their own fixtures, with no tolerance-based exemptions in this batch.
        o, d, F = o.astype(float), d.astype(float), F.astype(float)
        near = [closest(q, tri) for q in o]
        rays = [cast(a, b, tri, 0.125, 0.875) for a, b in zip(o, d)]
        bounds = [[cast(a, b, tri, lo, hi)[0] >= 0 for lo, hi in ((0.125, 0.25), (0.75, 0.875))] for a, b in zip(o, d)]
        faces, dist, w, margin = map(np.array, zip(*near))
        ids, depth, rw = map(np.array, zip(*rays))
        assert min(margin) > 1e-6 and min(rw.ravel()) > 0.1 and np.all(ids == np.arange(n))
        np.testing.assert_array_equal(z[:, :5], np.column_stack((faces, ids, ids >= 0, bounds)))
        residual("distance", z[:, 5], dist)
        residual("depth", z[:, 6], depth)
        residual("weights", z[:, 7:10], w)
        residual("closest", z[:, 10:13], (w[:, :, None] * tri[faces]).sum(1))
        residual("uv", z[:, 13:15], (rw[:, :, None] * data.uv[data.uv_indices[ids]]).sum(1))
        residual("ray_weights", z[:, 15:18], rw)
        residual("ray_point", o + d * z[:, 6, None], (z[:, 15:18, None] * tri[ids]).sum(1))
        residual("shade_hit", z[:, 18:21], unit((rw[:, :, None] * normals.shading[data.normal_indices[ids]]).sum(1)))
        expected = np.zeros_like(p, dtype=float)
        np.add.at(expected, t[faces], w[:, :, None] * F[:, None, :])
        actual = force.to_numpy().astype(float)[mapping]
        ref = np.array([0.19, 0.71, -0.23])
        delta = rng.normal(size=p.shape)
        total = norm(F).sum()
        length = 1.0
        virtual = (w[:, :, None] * delta[t[faces]]).sum(1)
        absolute = [
            norm(expected - actual).max(),
            norm(actual.sum(0) - F.sum(0)),
            norm(np.cross(p - ref, actual).sum(0) - np.cross(z[:, 10:13] - ref, F).sum(0)),
            abs((actual * delta).sum() - (F * virtual).sum()),
        ]
        relative = absolute / (total * np.array([1, 1, length, norm(delta).max()]))
        assert relative.max() <= 1e-5
        summaries.append(dict(count=n, stale=stale, errors=errors, absolute=absolute, relative=relative.tolist()))
    return summaries


if __name__ == "__main__":
    arch = getattr(ti, sys.argv[1])
    path = Path(sys.argv[2])
    fast = "--strict" not in sys.argv
    ti.init(arch=arch, enable_fallback=False, offline_cache=False, fast_math=fast)
    assert ti.cfg.arch == arch
    results = dict(device=identity(arch), fast_math=fast, checks={})
    for name, (make, _, _) in cases.items():
        results["checks"][name] = check(make(12), name in ("washer", "capsule", "box"))
        path.write_text(json.dumps(results, indent=2))
        print(name, "passed", flush=True)
