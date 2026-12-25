from itertools import permutations

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._differential.tet4 import signed_tet_volume

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


@ti.kernel
def _measure(x: ti.types.ndarray(ti.math.vec3, 1), g: ti.types.ndarray(ti.math.vec3, 1)) -> ti.math.vec2:
    t = signed_tet_volume(x[0], x[1], x[2], x[3])
    g[0], g[1], g[2], g[3] = t.g0, t.g1, t.g2, t.g3
    return ti.Vector([t.volume, ti.cast(t.valid, ti.f32)])


@test_utils.test(arch=ARCHS, fast_math=False)
def test_signed_volume_through_zero():
    g = np.empty((4, 3), "f")
    for z in (-1.0, -(2.0**-24), 0.0, 2.0**-24, 1.0):
        p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, z]], "f")
        expected = np.array([[-z, -z, -1], [z, 0, 0], [0, z, 0], [0, 0, 1]]) / 6
        for order, sign in (([0, 1, 2, 3], 1), ([0, 2, 1, 3], -1)):
            volume, valid = _measure(p[order], g)
            assert valid
            np.testing.assert_allclose(volume, sign * z / 6, rtol=2e-7)
            np.testing.assert_allclose(g, sign * expected[order], rtol=2e-7)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_volume_gradient_in_input_order():
    p = np.array([[1, -2, 0], [2, 1, 1], [0, 1, 2], [-1, -2, 3]], float)

    def volume(x):
        return np.linalg.det(x[1:] - x[0]) / 6

    # The determinant is affine in each individual coordinate.
    basis = np.eye(12).reshape(12, 4, 3)
    grad = np.array([(volume(p + e) - volume(p - e)) / 2 for e in basis]).reshape(4, 3)
    g = np.empty((4, 3), "f")
    for perm in permutations(range(4)):
        ids = list(perm)
        sign = np.linalg.det(np.eye(4)[ids])
        for scale, axes in ((0.125, [0, 1, 2]), (4.0, [2, 0, 1])):
            x = scale * p[ids][:, axes] + [0.5, -0.25, 1.0]
            value, valid = _measure(x.astype("f"), g)
            assert valid
            np.testing.assert_allclose(value, sign * scale**3 * volume(p), rtol=3e-7)
            np.testing.assert_allclose(g, sign * scale**2 * grad[ids][:, axes], rtol=3e-7, atol=1e-13)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_volume_rank_loss_and_nonfinite_results():
    g = np.empty((4, 3), "f")
    line = np.arange(4, dtype="f")[:, None] * np.array([1, 2, -1], "f")
    np.testing.assert_array_equal(_measure(line, g), [0, 1])
    np.testing.assert_array_equal(g, 0)
    unit = np.vstack([np.zeros(3), np.eye(3)]).astype("f")
    for bad in (np.nan, np.inf):
        p = unit.copy()
        p[1, 0] = bad
        assert not _measure(p, g)[1]
    assert not _measure(unit * np.float32(2**50), g)[1]  # Volume overflows.
    unit[3] = unit[0]
    assert not _measure(unit * np.float32(2**70), g)[1]  # Only gradients overflow.


@test_utils.test(arch=ARCHS, require=ti.extension.data64, fast_math=False)
def test_oblique_plane_with_widened_inputs():
    @ti.kernel
    def probe(x: ti.types.matrix(4, 3, ti.f32)) -> ti.types.vector(2, ti.f64):
        p = ti.cast(x, ti.f64)
        t = signed_tet_volume(p[0, :], p[1, :], p[2, :], p[3, :])
        return ti.Vector([t.volume, t.g3.z])

    # d = b + c. The f32 triple product can lose the cancellation even
    # though each position and the one-ulp height change are representable.
    p = np.array([[0, 0, 0], [-329, 219, 123], [222, 137, 343], [-107, 356, 466]], "f") / 512
    slope = -93691 / (6 * 512**2)
    for dz in (0, -np.spacing(p[3, 2]), np.spacing(p[3, 2])):
        x = p.copy()
        x[3, 2] += dz
        for ids, sign in (([0, 1, 2, 3], 1), ([0, 2, 1, 3], -1)):
            np.testing.assert_allclose(probe(x[ids]), sign * slope * np.array([float(dz), 1]), rtol=1e-14)
