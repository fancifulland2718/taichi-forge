import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize(
    "dtype,host_type", [(ti.i32, np.int32), (ti.u32, np.uint32), (ti.i64, np.int64), (ti.u64, np.uint64)]
)
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, fast_math=False)
def test_math_mod_integer_precision(dtype, host_type):
    if ti.cfg.arch == ti.vulkan and dtype in (ti.i64, ti.u64):
        if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_int64"):
            pytest.skip("Vulkan device lacks shaderInt64")

    @ti.kernel
    def evaluate(inputs: ti.types.ndarray(dtype, 2), out: ti.types.ndarray(dtype, 1)):
        for i in out:
            out[i] = ti.math.mod(inputs[i, 0], inputs[i, 1])

    info = np.iinfo(host_type)
    values = [2**24 + 1, int(info.max)]
    if info.bits == 64:
        values.append(2**53 + 1)
    signs = [1, -1] if info.min < 0 else [1]
    pairs = [(a * x, b * y) for a in values for b in (2, 3, 7) for x in signs for y in signs]
    inputs = np.array(pairs, dtype=host_type)
    output = np.empty(len(inputs), dtype=host_type)
    evaluate(inputs, output)
    np.testing.assert_array_equal(output, np.array([a % b for a, b in pairs], dtype=host_type))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_math_mod_float_vector():
    @ti.kernel
    def evaluate(a: ti.f32, b: ti.i32) -> ti.types.vector(2, ti.f32):
        return ti.math.mod(ti.Vector([a, -a]), b)

    np.testing.assert_array_equal(evaluate(10.25, -3).to_numpy(), [-1.75, -1.25])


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
    return (1 if a >= 0 else -1) * (abs(a) % abs(b))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_signed_raw_divmod_host_static_and_runtime():
    if ti.cfg.arch == ti.vulkan and not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_int64"):
        pytest.skip("Vulkan device lacks shaderInt64")

    @ti.kernel
    def evaluate(x: ti.template(), y: ti.template(), a: ti.i64, b: ti.i64) -> ti.types.vector(4, ti.i64):
        return ti.Vector([
            ti.i64(ti.static(ti.raw_div(x, y))),
            ti.i64(ti.static(ti.raw_mod(x, y))),
            ti.raw_div(a, b),
            ti.raw_mod(a, b),
        ])

    for x in (4, -4, 2**60 + 1, -(2**60 + 1)):
        for y in (3, -3):
            r = _c_mod(x, y)
            q = (x - r) // y
            assert (ti.raw_div(x, y), ti.raw_mod(x, y)) == (q, r)
            assert ti.raw_mod(np.int64(x), np.int64(y)) == r
            assert evaluate(x, y, x, y).to_list() == [q, r, q, r]

    assert ti.raw_div(5.0, 2) == 2.5
    assert ti.raw_mod(-(2**63), 3) == -2
    np.testing.assert_array_equal(ti.raw_div(np.array([-4, -6, 4]), 3), [-1, -2, 1])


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
