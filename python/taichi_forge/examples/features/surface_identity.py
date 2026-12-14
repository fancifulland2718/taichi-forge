"""Reconstruct a chart seam and expose a false identification by virtual work."""

import sys

import numpy as np
import taichi_forge as ti


def layers():
    """Two triangles meet at a point but have independent displacement fields."""
    p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [-1, 0, 0], [0, -1, 0]], np.float32)
    t = np.array([[0, 1, 2], [5, 4, 3]], np.int32)
    source = ti.geometry.SurfaceTopology(len(p), t)
    labels = np.repeat([0, 1], 3)
    merged = source.exact_f32(p, layers=labels)
    separate = source.exact_f32(p, groups=labels, layers=labels)
    direction = np.array([1.0, 2.0, -0.5])
    virtual = np.array([[2.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    reference = np.stack((direction, -direction))
    results = []
    for case in (separate, merged):
        mesh = ti.Mesh(case.positions, case.topology.triangles)
        surface = mesh.faces
        force = mesh.vertex_field(ti.math.vec3)

        @ti.kernel
        def scatter():
            for j in force:
                force[j] = ti.math.vec3(0.0)
            for i in range(2):
                # The two source witnesses use different corner orders.
                w = ti.math.vec3(1.0 - i, 0.0, i)
                fixed = ti.Struct(index=i, weights=w)
                surface.scatter_add(fixed, (1.0 - 2.0 * i) * ti.math.vec3(1.0, 2.0, -0.5), force)

        scatter()
        f = force.to_numpy().astype(float)
        total = f.sum(0)
        moment = np.cross(case.positions - [0.25, 0.5, 0.75], f).sum(0)
        assert not total.any() and not moment.any()
        # In the counterexample one combined force is zero. No choice of
        # displacement at that row can recover the original work.
        received = f[case.old_to_new[[0, 3]]]
        work = float((received * virtual).sum())
        results.append((received, work))
    np.testing.assert_array_equal(results[0][0], reference)
    assert results[0][1] == float((reference * virtual).sum()) == 3
    assert results[1][1] == 0 and not results[1][0].any()
    return results


def seam():
    """Compare two storage layouts on both sides of the UV cut and on the cap."""
    data = ti.geometry.SurfaceData.cylinder(1, 0.5, 8)
    r = data.render
    source = r.rows[r.indices]
    np.testing.assert_array_equal(source, np.stack([data.triangles, data.uv_indices, data.normal_indices], axis=2))
    recovered = ti.geometry.SurfaceData(data.positions, source[:, :, 0], data.uv, source[:, :, 1], source[:, :, 2])
    order = np.arange(len(data.triangles))[::-1]
    mapping = np.roll(np.arange(len(data.positions)), 5)
    mesh = recovered.mesh(vertex_map=mapping, face_order=order)
    attrs = recovered.corners(mesh, expanded=True)
    single = ti.Mesh(attrs.positions, r.indices)
    shared, expanded = mesh.faces, single.faces
    x = mesh.positions
    dst = ti.Vector.field(10, ti.f32, 3)

    @ti.kernel
    def compare():
        for i in dst:
            o = ti.math.vec3(2.0, 0.0625 * (2 * i - 1), 0.09375)
            d = ti.math.vec3(-2.0, 0.0, 0.0)
            if i == 2:
                o = ti.math.vec3(0.75, 0.125, 2.0)
                d = ti.math.vec3(0.0, 0.0, -2.0)
            a = shared.ray_cast(o, d, x, 0.0, 2.0)
            b = expanded.ray_cast(o, d, attrs.positions, 0.0, 2.0)
            z = ti.Vector.zero(ti.f32, 10)
            z[0], z[1] = ti.cast(a.face, ti.f32), ti.cast(b.face, ti.f32)
            if a.index >= 0 and b.index >= 0:
                uv = attrs.texcoord(a)
                ns = attrs.normal(a)
                ne = expanded.interpolate(b, attrs.normals).normalized()
                z[2], z[3] = abs(a.t - b.t), (a.weights - b.weights).norm()
                z[4] = (uv - expanded.interpolate(b, attrs.texcoords)).norm()
                z[5] = (ns - ne).norm()
                z[6], z[7], z[8], z[9] = uv.x, ns.x, ns.y, ns.z
            dst[i] = z

    worst = 0.0
    for slope in (0.0, 0.25, -0.375, 0.0):
        v = data.positions.copy()
        v[:, 2] += slope * v[:, 0]
        x.from_numpy(v[np.argsort(mapping)])
        attrs.refresh(x)
        compare()
        z = dst.to_numpy()
        assert np.isfinite(z).all() and (z[:, 0] >= 0).all()
        np.testing.assert_array_equal(z[:, 0], z[:, 1])
        assert z[0, 6] > 0.98 and z[1, 6] < 0.02
        np.testing.assert_allclose(z[2, 7:], np.array([-slope, 0, 1]) / np.hypot(slope, 1), rtol=0, atol=1e-5)
        expected = data.normals(v).shading[r.rows[:, 2]]
        worst = max(worst, float(z[:, 2:6].max()), float(abs(attrs.normals.to_numpy() - expected).max()))
    assert worst < 1e-5
    return worst


if __name__ == "__main__":
    arch = getattr(ti, sys.argv[1] if len(sys.argv) > 1 else "cpu")
    ti.init(arch=arch, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print("Separate and incorrectly merged layers", layers())
    print("Largest chart residual", seam())
