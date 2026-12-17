import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


def _test_floor_ceil_round(dt):
    @ti.kernel
    def make_tests():
        x = 1.5
        v = ti.math.vec3(1.1, 2.2, 3.3)

        assert ti.floor(x) == 1
        assert ti.floor(x, dt) == 1.0
        assert ti.floor(x, int) == 1

        assert all(ti.floor(v) == [1, 2, 3])
        assert all(ti.floor(v, dt) == [1.0, 2.0, 3.0])
        assert all(ti.floor(v, int) == [1, 2, 3])

        assert ti.ceil(x) == 2
        assert ti.ceil(x, dt) == 2.0
        assert ti.ceil(x, int) == 2

        assert all(ti.ceil(v) == [2, 3, 4])
        assert all(ti.ceil(v, dt) == [2.0, 3.0, 4.0])
        assert all(ti.ceil(v, int) == [2, 3, 4])

        assert ti.round(x) == 2
        assert ti.round(x, dt) == 2.0
        assert ti.round(x, int) == 2

        assert all(ti.round(v) == [1, 2, 3])
        assert all(ti.round(v, dt) == [1.0, 2.0, 3.0])
        assert all(ti.round(v, int) == [1, 2, 3])

    make_tests()


@test_utils.test(default_fp=ti.f32)
def test_floor_ceil_round_f32():
    _test_floor_ceil_round(ti.f32)


@test_utils.test(default_fp=ti.f64, require=ti.extension.data64)
def test_floor_ceil_round_f64():
    _test_floor_ceil_round(ti.f64)


def _check_round_modes(dt, fp):
    @ti.kernel
    def scalar(x: ti.types.ndarray(dt, 1), y: ti.types.ndarray(dt, 2), z: ti.types.ndarray(ti.i32, 2)):
        for i in x:
            a = x[i]
            y[i, 0] = ti.round(a)
            y[i, 1] = ti.round(a, mode="half_even")
            y[i, 2] = ti.round(a, mode="half_away")
            z[i, 0] = ti.round(a, ti.i32, mode="native")
            z[i, 1] = ti.round(a, ti.i32, mode="half_even")
            z[i, 2] = ti.round(a, ti.i32, mode="half_away")

    halves = np.arange(-40, 41, dtype=fp) + fp(0.5)
    x = np.stack((np.nextafter(halves, -fp(np.inf)), halves, np.nextafter(halves, fp(np.inf))), axis=1).ravel()
    y = np.empty((x.size, 3), dtype=fp)
    z = np.empty_like(y, dtype=np.int32)
    scalar(x, y, z)
    assert np.all(np.abs(y[:, 0] - x) <= 0.5)
    np.testing.assert_array_equal(z, y)
    expected = np.rint(x)
    np.testing.assert_array_equal(y[:, 1], expected)
    expected[1::3] = np.copysign(np.ceil(np.abs(halves)), halves)
    np.testing.assert_array_equal(y[:, 2], expected)

    @ti.kernel
    def vector(x: ti.types.ndarray(dt, 1), y: ti.types.ndarray(dt, 2)):
        for i in x:
            pair = ti.Vector([x[i], -x[i]])
            even = ti.round(pair, mode="half_even")
            away = ti.round(pair, mode="half_away")
            y[i, 0], y[i, 1] = even[0], even[1]
            y[i, 2], y[i, 3] = away[0], away[1]

    # Include the largest representable half integer, then integral values
    # above the i32 and i64 ranges. Adding 0.5 first can change an odd integer.
    limit = fp(2 ** np.finfo(fp).nmant)
    x = np.array([2.5, 3.5, limit - fp(0.5), limit + 1, np.finfo(fp).max], dtype=fp)
    y = np.empty((x.size, 4), dtype=fp)
    vector(x, y)
    even, away = np.rint(x), np.ceil(x)
    np.testing.assert_array_equal(y, np.stack((even, -even, away, -away), axis=1))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_round_modes_f32():
    _check_round_modes(ti.f32, np.float32)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_round_modes_f64():
    if ti.cfg.arch == ti.vulkan and not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_float64"):
        pytest.skip("Vulkan device lacks shaderFloat64")
    _check_round_modes(ti.f64, np.float64)


def test_round_host_modes():
    halves = ti.Vector([2.5, -2.5, 3.5, -3.5])
    np.testing.assert_array_equal(ti.round(halves, mode="half_even").to_numpy(), [2, -2, 4, -4])
    np.testing.assert_array_equal(ti.round(halves, mode="half_away").to_numpy(), [3, -3, 4, -4])
    with pytest.raises(ValueError, match="ti.round mode"):
        ti.round(0.5, mode="unknown")
