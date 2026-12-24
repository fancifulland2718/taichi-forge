import errno

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge.math import inf, isinf, isnan, nan, pi, vdir
from tests import test_utils


def _test_inf_nan(dt):
    @ti.kernel
    def make_tests():
        assert isnan(nan) == isnan(-nan) == True
        x = -1.0
        assert isnan(ti.sqrt(x)) == True
        assert isnan(inf) == isnan(1.0) == isnan(-1) == False
        assert isinf(inf) == isinf(-inf) == True
        assert isinf(nan) == isinf(1.0) == isinf(-1) == False

        v = ti.math.vec4(inf, -inf, 1.0, nan)
        assert all(isinf(v) == [1, 1, 0, 0])

        v = ti.math.vec4(nan, -nan, 1, inf)
        assert all(isnan(v) == [1, 1, 0, 0])

    make_tests()


@ti.func
def check_epsilon_equal(mat_cal, mat_ref, epsilon) -> int:
    assert mat_cal.n == mat_ref.n and mat_cal.m == mat_ref.m
    err = 0
    for i in ti.static(range(mat_cal.n)):
        for j in ti.static(range(mat_cal.m)):
            err = ti.abs(mat_cal[i, j] - mat_ref[i, j]) > epsilon
    return err


@pytest.mark.parametrize("dt", [ti.f32, ti.f64])
@test_utils.test()
def test_inf_nan_f32(dt):
    _test_inf_nan(dt)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_classify_mixed_precision_default_f32():
    _classify_mixed_precision()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f64, fast_math=False, offline_cache=False)
def test_classify_mixed_precision_default_f64():
    _classify_mixed_precision()


def _classify_mixed_precision():
    @ti.kernel
    def classify(a: ti.types.ndarray(ti.f64, 1), b: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.i32, 2)):
        for i in a:
            v = ti.Vector([a[i], -a[i]])
            out[i, 0] = isinf(a[i])
            out[i, 1] = isnan(a[i])
            out[i, 2] = isinf(b[i])
            out[i, 3] = isnan(b[i])
            out[i, 4] = isinf(v)[1]
            out[i, 5] = isnan(v)[0]

    low_payload_nan = np.array([0x7FF0000000000001], np.uint64).view(np.float64)[0]
    positive = [np.finfo(np.float32).max, 2.0**128, 1e40, 1e100, 1e300, np.finfo(np.float64).max]
    a = np.array([0, 1, -2, *positive, *(-x for x in positive), inf, -inf, nan, low_payload_nan], np.float64)
    b = np.resize(np.array([inf, -inf, nan, 0, 1, np.finfo(np.float32).max], np.float32), a.shape)
    out = np.empty((len(a), 6), np.int32)
    classify(a, b, out)
    expected = [np.isinf(a), np.isnan(a), np.isinf(b), np.isnan(b), np.isinf(a), np.isnan(a)]
    np.testing.assert_array_equal(out, np.column_stack(expected))


@test_utils.test()
def test_vdir():
    @ti.kernel
    def make_test():
        assert all(vdir(pi / 2) == [0, 1])

    make_test()


@test_utils.test(default_fp=ti.f32, debug=True)
def test_vector_types_f32():
    @ti.dataclass
    class Ray:
        pos: ti.math.vec3
        uv: ti.math.vec2
        mat: ti.math.mat3
        _id: ti.math.uvec2

    @ti.kernel
    def test():
        ray = Ray(ti.math.vec3(pi), ti.math.vec2(0.5, 0.5), ti.math.mat3(1))

    test()


@test_utils.test(require=ti.extension.data64, default_fp=ti.f64, default_ip=ti.i64, debug=True)
def test_vector_types_f64():
    @ti.dataclass
    class Ray:
        pos: ti.math.vec3
        uv: ti.math.vec2
        mat: ti.math.mat3
        id: ti.math.uvec2

    @ti.kernel
    def test():
        pi = 3.14159265358
        N = ti.u64(2**63 - 1)
        ray = Ray(ti.math.vec3(pi), ti.math.vec2(pi), id=ti.math.uvec2(N))

        assert abs(ray.pos.x - pi) < 1e-10
        assert ray.id.x == N

    test()


@test_utils.test(debug=True)
@ti.kernel
def test_translate():
    error = 0
    translate_vec = ti.math.vec3(1.0, 2.0, 3.0)
    translate_mat = ti.math.translate(translate_vec[0], translate_vec[1], translate_vec[2])
    translate_ref = ti.math.mat4(
        [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 2.0],
            [0.0, 0.0, 1.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    error += check_epsilon_equal(translate_mat, translate_ref, 0.00001)
    assert error == 0


@test_utils.test(debug=True)
@ti.kernel
def test_scale():
    error = 0
    scale_vec = ti.math.vec3(1.0, 2.0, 3.0)
    scale_mat = ti.math.scale(scale_vec[0], scale_vec[1], scale_vec[2])
    scale_ref = ti.math.mat4(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    error += check_epsilon_equal(scale_mat, scale_ref, 0.00001)
    assert error == 0


@test_utils.test(debug=True)
@ti.kernel
def test_rotation2d():
    error = 0
    rotationTest = ti.math.rotation2d(ti.math.radians(30))
    rotationRef = ti.math.mat2([[0.866025, -0.500000], [0.500000, 0.866025]])
    error += check_epsilon_equal(rotationRef, rotationTest, 0.00001)
    assert error == 0


@test_utils.test(debug=True, fast_math=False, offline_cache=False)
def test_rotation3d():
    @ti.kernel
    def matrices(angles: ti.types.ndarray(ti.f32, 2), result: ti.types.ndarray(ti.f32, 4)):
        for i in range(angles.shape[0]):
            x, y, z = angles[i, 0], angles[i, 1], angles[i, 2]
            m = ti.math.rotation3d(x, y, z)
            e = ti.math.rot_yaw_pitch_roll(y, x, z)
            composed = (
                ti.math.rot_by_axis(ti.math.vec3(0, 0, 1), z)
                @ ti.math.rot_by_axis(ti.math.vec3(1, 0, 0), x)
                @ ti.math.rot_by_axis(ti.math.vec3(0, 1, 0), y)
            )
            for j, k in ti.static(ti.ndrange(4, 4)):
                result[i, 0, j, k], result[i, 1, j, k] = m[j, k], e[j, k]
                result[i, 2, j, k] = composed[j, k]

    angles = [angle * axis for axis in np.eye(3) for angle in (0, 0.33, -0.8, np.pi / 2, np.pi)]
    angles = np.asarray([*angles, (0.52, -0.785, 1.046), (-1.1, 0.3, 0.4)], dtype=np.float32)
    result = np.empty((len(angles), 3, 4, 4), np.float32)
    matrices(angles, result)
    for (x, y, z), (m, e, composed) in zip(angles.astype(np.float64), result):
        # rot_by_axis follows the transpose of the active rotation convention.
        s, c = np.sin, np.cos
        rx = np.array([[1, 0, 0], [0, c(x), s(x)], [0, -s(x), c(x)]])
        ry = np.array([[c(y), 0, -s(y)], [0, 1, 0], [s(y), 0, c(y)]])
        rz = np.array([[c(z), s(z), 0], [-s(z), c(z), 0], [0, 0, 1]])
        reference = np.eye(4)
        reference[:3, :3] = rz @ rx @ ry
        np.testing.assert_allclose(m, reference, atol=2e-6)
        np.testing.assert_allclose(e, reference, atol=2e-6)
        np.testing.assert_allclose(composed, reference, atol=2e-6)


@test_utils.test(require=ti.extension.data64, default_ip=ti.i64, debug=True)
def test_literal_component_indices_keep_default_integer_width():
    @ti.kernel
    def probe() -> ti.i64:
        v = ti.math.ivec3(2, 3, 5)
        hi = 17179869184  # An ordinary literal still needs i64.
        swapped = v.zy
        tail = v[1:3]
        return hi + v.x + v[1] + swapped.x + tail[1]
    assert probe() == 2**34 + 15
