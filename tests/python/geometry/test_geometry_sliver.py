import numpy as np

import taichi_forge as ti
from benchmarks.geometry_sliver import ORDERS, RADIUS, batch, evaluate, family, metrics, reference
from tests import test_utils

ARCHS = [ti.cpu, ti.cuda, ti.vulkan]


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_oblique_family():
    data = family()
    src, out = batch(data)
    evaluate(src, out, 3)
    for row in metrics(data, out.to_numpy()).values():
        assert row["wrong"] == row["miss"] == 0
        assert row["distance"] < 4e-8 and row["distance1"] < 1e-11
        assert row["point"] < 6e-8
        assert max(row["attribute"], row["weight"]) < 3e-7
        assert row["reconstruction"] < 2e-7


def controls():
    base = family()
    for i in (0, 2080, 4095):
        yield base[i], 1.0
    # Construct the control, then quantize its vertices and query together.
    rot = np.linalg.qr(np.array([[1.0, 2, 4], [3, -1, 0], [1, 3, -2]]))[0]
    for scale in (2**-8, 1.0, 2**8):
        yield ((base[2080] @ rot + [0.25, -0.125, 0.5]) * scale).astype(np.float32), scale
    for y in (-0.0001, 0.0, 0.0001):
        yield np.array(
            [[0, 0, 0], [1, 0, 0], [0.5, 0.002, 0], [0.75, y, 0.001], [0, 0, 0.5], [1, 0, 0.5], [0, 1, 0.5]], np.float32
        ), 1.0
    yield np.array(
        [[0, 0, 0], [1, 0, 0], [2, 0, 0], [0.75, 0.01, 0.001], [0, 0, 0.5], [1, 0, 0.5], [0, 1, 0.5]], np.float32
    ), 1.0


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_oblique_surface_controls():
    x = ti.Vector.field(3, ti.f32, shape=6)
    mesh = ti.Mesh(x, [[0, 1, 2], [3, 4, 5]])
    s = mesh.faces
    tree = s.build_bvh(x)
    color = mesh.vertex_field(ti.f32)
    forces = mesh.vertex_field(ti.math.vec3)
    force = np.array([1.0, -2.0, 0.5])

    @ti.kernel
    def contact(query: ti.template(), p: ti.math.vec3, r: ti.f32) -> ti.types.vector(9, ti.f32):
        hit = query.closest_point(p, x, r)
        attr = 0.0
        if hit.index >= 0:
            attr = s.interpolate(hit, color)
            s.scatter_add(hit, ti.math.vec3(1, -2, 0.5), forces)
        q, w = hit.point, hit.weights
        return ti.Vector([hit.face, ti.sqrt(hit.distance_squared), q.x, q.y, q.z, w.x, w.y, w.z, attr])

    for data, scale in controls():
        p = data[3]
        tri = np.stack([data[:3], data[4:]])
        d, q, w = reference(tri, np.stack([p, p]))
        assert d[0] < d[1]
        thin = d[0] < RADIUS * scale
        for order in ORDERS:
            perm = np.array(order)
            physical = np.concatenate([tri[0, perm], tri[1]])
            x.from_numpy(physical)
            color.from_numpy(np.r_[(perm == 1), [0, 0, 0]].astype(np.float32))
            tree.refit(x)
            for path in (s, tree):
                for radius in (-1.0, RADIUS * scale):
                    forces.fill(0)
                    row = contact(path, p, radius).to_numpy()
                    if radius >= 0 and not thin:
                        assert row[0] == -1 and np.isinf(row[1])
                        continue
                    assert row[0] == 0
                    np.testing.assert_allclose(row[1], d[0], atol=scale * 1.3e-7, rtol=0)
                    np.testing.assert_allclose(row[2:5], q[0], atol=scale * 1.5e-7, rtol=0)
                    actual = row[5:8][np.argsort(perm)]
                    if np.any(np.cross(tri[0, 1] - tri[0, 0], tri[0, 2] - tri[0, 0])):
                        np.testing.assert_allclose(actual, w[0], atol=4e-7, rtol=0)
                        np.testing.assert_allclose(row[8], w[0, 1], atol=4e-7, rtol=0)
                    np.testing.assert_allclose(actual.astype(float) @ tri[0], q[0], atol=scale * 3e-7, rtol=0)
                    f = forces.to_numpy().astype(float)
                    np.testing.assert_allclose(f.sum(0), force, atol=3e-7, rtol=0)
                    torque = np.cross(physical.astype(float) - p, f).sum(0)
                    np.testing.assert_allclose(torque, np.cross(q[0] - p, force), atol=scale * 7e-7, rtol=0)
