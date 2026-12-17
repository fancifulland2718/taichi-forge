import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize(
    "a,b",
    [
        (10, 3),
        (-10, 3),
        (10, -3),
        (-10, -3),
    ],
)
@test_utils.test()
def test_py_style_mod(a, b):
    z = ti.field(ti.i32, shape=())

    @ti.kernel
    def func(x: ti.i32, y: ti.i32):
        z[None] = x % y

    func(a, b)
    assert z[None] == a % b


@pytest.mark.parametrize(
    "a,b",
    [
        (10, 3),
        (-10, 3),
        (10, -3),
        (-10, -3),
    ],
)
@test_utils.test()
def test_c_style_mod(a, b):
    z = ti.field(ti.i32, shape=())

    @ti.kernel
    def func(x: ti.i32, y: ti.i32):
        z[None] = ti.raw_mod(x, y)

    func(a, b)
    assert z[None] == _c_mod(a, b)


def _c_mod(a, b):
    return a - b * int(float(a) / b)


@pytest.mark.parametrize("dtype,host_type", [(ti.u32, np.uint32), (ti.u64, np.uint64)])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, fast_math=False)
def test_unsigned_raw_mod_high_bit(dtype, host_type):
    @ti.kernel
    def evaluate(inputs: ti.types.ndarray(dtype, 2), out: ti.types.ndarray(dtype, 2)):
        for i in range(inputs.shape[0]):
            x, y = inputs[i, 0], inputs[i, 1]
            out[i, 0] = ti.raw_mod(x, y)
            out[i, 1] = x % y
            out[i, 2] = ti.raw_div(x, y)

    maximum = int(np.iinfo(host_type).max)
    high = (maximum + 1) // 2
    pairs = [(a, b) for a in (0, 1, 23, high - 1, high, maximum - 1, maximum)
             for b in (1, 2, 5, 7, high, maximum)]
    inputs = np.asarray(pairs, dtype=host_type)
    out = np.empty((len(pairs), 3), dtype=host_type)
    evaluate(inputs, out)
    reference = np.asarray([(a % b, a % b, a // b) for a, b in pairs], dtype=host_type)
    np.testing.assert_array_equal(out, reference)
    assert np.all(out[:, 0] < inputs[:, 1])


@test_utils.test()
def test_mod_scan():
    z = ti.field(ti.i32, shape=())
    w = ti.field(ti.i32, shape=())

    @ti.kernel
    def func(x: ti.i32, y: ti.i32):
        z[None] = x % y
        w[None] = ti.raw_mod(x, y)

    for i in range(-10, 11):
        for j in range(-10, 11):
            if j != 0:
                func(i, j)
                assert z[None] == i % j
                assert w[None] == _c_mod(i, j)


@test_utils.test()
def test_py_style_float_const_mod_one():
    @ti.kernel
    def func() -> ti.f32:
        a = 0.5
        return a % 1

    assert func() == 0.5


@test_utils.test()
def test_py_style_unsigned_mod():
    @ti.kernel
    def func() -> ti.u32:
        return ti.u32(3583196299) % ti.u32(524288)

    assert func() == 212107
