"""Unsigned turns on ordered edges and their endpoint derivatives."""

import numpy as np
import taichi_forge as ti

from tests import test_utils
from tests.python.test_geometry import ARCHS


def _reference(points):
    e, f = np.diff(points, axis=0)
    angle = np.arctan2(np.linalg.norm(np.cross(e, f)), e @ f)
    return np.r_[angle, e / np.linalg.norm(e) - f / np.linalg.norm(f)]


@test_utils.test(arch=ARCHS, fast_math=False)
def test_turning_angle():
    x = ti.Vector.field(3, ti.f32, shape=3)
    dx = ti.Vector.field(3, ti.f32, shape=3)

    @ti.kernel
    def query() -> ti.types.vector(10, ti.f32):
        h = ti.geometry.turning_angle(x[0], x[1], x[2])
        da, dc = dx[0] - dx[1], dx[2] - dx[1]
        d_angle = h.g0.dot(da) + h.g2.dot(dc)
        d_chord = h.d0 @ da + h.d2 @ dc
        return ti.Vector([
            h.angle, h.chord.x, h.chord.y, h.chord.z,
            d_angle, d_chord.x, d_chord.y, d_chord.z,
            ti.cast(h.valid, ti.f32), ti.cast(h.smooth, ti.f32),
        ])

    direction = np.array([[-0.5, 1.1, 0.7], [0.2, -1.3, 0.5], [0.4, 0.8, 0.6]], "f")
    dx.from_numpy(direction)
    for sign in (-1, 1):
        points = np.array([[-1, 0, 0], [0, 0, 0], [sign, 0, 0]], "f")
        x.from_numpy(points)
        h = np.array(query())
        np.testing.assert_array_equal(h[8:], (1, 0))
        np.testing.assert_allclose(h[:4], _reference(points.astype(float)), atol=3e-7)
        d_chord = 2 * direction[1] - direction[0] - direction[2]
        d_chord[0] = 0
        np.testing.assert_allclose(h[5:8], d_chord, atol=4e-7)
        for slope in (1e-5, 2e-4, 0.55):
            points[2, 1] = slope
            x.from_numpy(points)
            h = np.array(query())
            np.testing.assert_array_equal(h[8:], (1, 1))
            base = points.astype(float)
            np.testing.assert_allclose(h[:4], _reference(base), atol=3e-7)
            step = 1e-8 * direction.astype(float)
            derivative = (_reference(base + step) - _reference(base - step)) / 2e-8
            np.testing.assert_allclose(h[4:8], derivative, atol=6e-6)
    x.fill(0)
    np.testing.assert_array_equal(np.array(query())[8:], (0, 0))
