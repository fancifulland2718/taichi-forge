import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._paths.tube import Tube

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS
from tests.python.geometry.test_geometry_chain import make


@test_utils.test(arch=ARCHS, fast_math=False)
@pytest.mark.parametrize("indexed", [False, True])
def test_open_tube_pick(indexed):
    path = make([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1], [1, 2]], [0, 2], [0.1])
    path.x[2] = [3, 0, 0]
    val = ti.field(ti.f32, shape=3)
    val.from_numpy(np.array([5, 2, 6], "f"))
    path.update_all()
    tube = Tube(path, 0, 0, 8, indexed=indexed)
    tube.update(1)

    # Ray hits the middle of the last polygon side, across the u=1 seam.
    @ti.kernel
    def read() -> ti.types.vector(9, ti.f32):
        d = ti.Vector([0.0, -ti.cos(ti.math.pi / 8), ti.sin(ti.math.pi / 8)])
        h = tube.pick(ti.Vector([1.5, 0.0, 0.0]) + d, -d, 0.0, 2.0, val)
        return ti.Vector(
            [
                ti.cast(h.sample.segment, ti.f32),
                h.sample.t,
                h.sample.material,
                h.sample.arclength,
                h.u,
                h.depth,
                h.value,
                h.normal.dot(d),
                ti.cast(h.sample.valid, ti.f32),
            ]
        )

    np.testing.assert_allclose(read(), [1, 0.25, 1.25, 1.5, 0.9375, 1 - 0.1 * np.cos(np.pi / 8), 3, 1, 1], atol=1e-6)
    path.update_all()
    assert read()[-1] == 0
    path.x[2] = [2.0, 0.0, 0.0]
    path.update_all()
    tube.update()
    np.testing.assert_allclose(read()[:5], [1, 0.5, 1.5, 1.5, 0.9375], atol=1e-6)
    path.x[2] = [0.1, 0.0001, 0]
    path.update_all()
    tube.update(1)
    assert tube.epoch[None] == 0 and read()[-1] == 0


@test_utils.test(arch=ARCHS, fast_math=False)
def test_transport_across_seed_switch():
    def x(z):
        return np.array([[0, 0, 0], [np.sqrt(1 - z * z), 0, z], [1, 0.5, 1]], "f")

    path = make(x(0.8999), [[0, 1], [1, 2]], [0, 2], [0.02])
    tube = Tube(path, 0, 0, 8)
    path.update_all()
    tube.update(1)
    old = tube.axis.to_numpy()
    path.x.from_numpy(x(0.9001))
    path.update_all()
    tube.update(0)
    assert tube.epoch[None] == 2
    moved = tube.axis.to_numpy()
    np.testing.assert_allclose(moved, old, atol=0.001)
    normals = tube.normal.to_numpy().reshape(3, 8, 3)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=2), 1, atol=2e-7)
    np.testing.assert_allclose((normals * tube.tangent.to_numpy()[:, None]).sum(2), 0, atol=2e-7)
    ids = tube.surface.vertices.to_numpy()
    assert len(np.intersect1d(ids[:16], ids[16:])) == 8
    tube.update(1)
    assert abs(old[0] @ tube.axis.to_numpy()[0]) < 1e-6
