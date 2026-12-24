"""Contracts of the stable fixed-support, projection and interval operations."""

import numpy as np
import taichi_forge as ti

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_fixed_support_transpose_with_repeated_ids():
    @ti.data_oriented
    class Rows:
        @ti.func
        def row(self, world, i):
            return (i + world) % 3

    rows = Rows()
    scalar = ti.field(ti.f32, 3)
    forces = ti.field(ti.f32, 3)
    scalar.from_numpy(np.array([7, 2, -3], "f"))
    forces.fill(1)

    @ti.kernel
    def apply(
        values: ti.types.ndarray(ti.math.vec3, 1),
        dst: ti.types.ndarray(ti.math.vec3, 1),
    ) -> ti.f32:
        ids = ti.math.ivec3(0, 2, 0)
        weights = ti.math.vec3(0.25, 0.625, 0.125)
        s = ti.geometry.interpolate(ids, weights, scalar)
        ti.geometry.scatter_add(ids, weights, -2.0, forces)
        v = ti.geometry.interpolate(ids, weights, values, rows, 1)
        load = ti.math.vec3(2, -4, 8)
        ti.geometry.scatter_add(ids, weights, load, dst, rows, 1)
        return s + v.dot(load)

    x = np.arange(9, dtype="f").reshape(3, 3)
    dst = np.ones_like(x)
    work = apply(x, dst)
    row = np.array([0.375, 0, 0.625])
    np.testing.assert_array_equal(forces.to_numpy(), 1 - 2 * row)
    np.testing.assert_array_equal(dst - 1, np.outer(np.roll(row, 1), [2, -4, 8]))
    assert work == row @ scalar.to_numpy() + np.sum(x * (dst - 1))


@test_utils.test(arch=ARCHS)
def test_invalid_projection_has_zero_differentials():
    @ti.kernel
    def check() -> ti.f32:
        b = ti.math.vec3(0.25, 0.25, 0.5)
        h = ti.geometry.perspective(b, ti.math.vec3(1, 0, 2))
        tangent = ti.geometry.perspective_jvp(h, b, b)
        db, dz = ti.geometry.perspective_vjp(h, b)
        return (
            ti.cast(h.valid, ti.f32)
            + tangent.norm_sqr()
            + db.norm_sqr()
            + dz.norm_sqr()
        )

    assert check() == 0.0


@test_utils.test(arch=ARCHS)
def test_interval_witnesses_and_reversal():
    @ti.kernel
    def query(start: ti.f32, end: ti.f32) -> ti.types.vector(6, ti.f32):
        a, b = ti.math.vec3(start, 0, 0), ti.math.vec3(end, 0, 0)
        h = ti.geometry.segment_box_interval(a, b, ti.math.vec3(1))
        return ti.Vector(
            [h.lower, h.upper, h.t, h.first.x, h.second.x, h.distance_squared]
        )

    np.testing.assert_array_equal(query(-3, 5), [0.25, 0.5, 0.375, 0, 0, 0])
    np.testing.assert_array_equal(query(5, -3), [0.5, 0.75, 0.625, 0, 0, 0])
    np.testing.assert_array_equal(query(3, 2), [1, 1, 1, 2, 1, 1])
    np.testing.assert_array_equal(query(3, 3), [0, 1, 0.5, 3, 1, 4])
