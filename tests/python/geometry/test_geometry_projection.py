import numpy as np
import pytest

import taichi_forge as ti
from benchmarks.geometry_projection import ORDERS, check_controls, errors, evaluate, grid, inputs, numpy_original
from tests import test_utils


def test_quantized_inputs():
    assert numpy_original(grid()) == 2936
    assert numpy_original(grid()[:, [1, 2, 0, 3]]) == 0


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_thin_triangle_all_orders():
    data = inputs()
    src = ti.Vector.ndarray(3, ti.f32, shape=data.shape[:2])
    src.from_numpy(data)
    out = ti.ndarray(ti.f32, shape=(len(data), 9))
    evaluate(src, out, 4)
    for stats in errors(out.to_numpy()).values():
        assert stats["wrong"] == 0
        assert max(stats["distance0"], stats["distance1"]) < 1e-10
        assert stats["point"] < 2e-7
        assert max(stats["weight"], stats["attribute"]) < 5e-7
        assert stats["reconstruction"] < 2e-7

    metrics = check_controls()
    for name, scale in (("oblique", 1), ("tiny", 2**-14), ("large", 2**14)):
        row = metrics[name]
        assert max(row["point"], row["distance"], row["reconstruction"]) < scale * 2e-7
        assert row["weight"] < 2e-7
    for name in ("line", "collapsed"):
        assert metrics[name]["point"] == 0
        assert metrics[name]["distance"] < 3e-7
    tilted = metrics["tilted_thin"]
    assert tilted["distance"] < 5e-8 and tilted["point"] < 1e-7 and tilted["weight"] < 3e-5
    thin = metrics["no_short_edge"]
    assert thin["weight"] < 6e-5 and thin["reconstruction"] < 2e-5
    assert thin["point"] < 2e-6 and thin["distance"] < 2e-6
    for row in metrics.values():
        assert row["minimum"] >= 0 and row["partition"] < 2e-7


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_surface_pair_and_shared_edge():
    a, b, c, p = grid()[(99 - 64) * 64 + 77 - 64]
    x = np.array([a, b, c, [0, 0, 3e-5], [2, 0, 3e-5], [0, 2, 3e-5]], np.float32)
    mesh = ti.Mesh(x, [[0, 1, 2], [3, 4, 5]])
    surface = mesh.faces
    attr = mesh.vertex_field(ti.f32)
    attr.from_numpy(np.array([0, 1, 0, -1, -1, -1], np.float32))

    @ti.kernel
    def query(s: ti.template(), pos: ti.template(), point: ti.math.vec3) -> ti.types.vector(6, ti.f32):
        q = s.closest_point(point, pos)
        w = q.weights
        return ti.Vector([q.face, ti.sqrt(q.distance_squared), w.x, w.y, w.z, s.interpolate(q, attr)])

    for order in ORDERS:
        surface.vertices[0] = list(order)
        face, distance, *values = query(surface, mesh.positions, p).to_numpy()
        assert face == 0 and distance == pytest.approx(1e-5, abs=1e-10)
        np.testing.assert_allclose(np.array(values[:3])[np.argsort(order)], [0.25, 0.5, 0.25], atol=3e-7)
        assert values[3] == pytest.approx(0.5, abs=3e-7)

    shared = ti.Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], [[0, 1, 2], [2, 1, 3]])
    for z in (0, 0.125):
        hit = query(shared.faces, shared.positions, [0.75, 0.25, z]).to_numpy()
        np.testing.assert_allclose(hit, [0, z, 0, 0.75, 0.25, 0.75], atol=1e-7)
