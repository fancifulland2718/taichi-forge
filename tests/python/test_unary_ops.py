import numpy as np
import pytest
from taichi_forge.lang.exception import TaichiTypeError

import taichi_forge as ti
from tests import test_utils


def _test_op(dt, taichi_op, np_op):
    print("arch={} default_fp={}".format(ti.lang.impl.current_cfg().arch, ti.lang.impl.current_cfg().default_fp))
    n = 4
    val = ti.field(dt, shape=n)

    def f(i):
        return i * 0.1 + 0.4

    @ti.kernel
    def fill():
        for i in range(n):
            val[i] = taichi_op(ti.func(f)(ti.cast(i, dt)))

    fill()

    # check that it is double precision
    for i in range(n):
        if dt == ti.f64:
            assert abs(np_op(float(f(i))) - val[i]) < 1e-15
        else:
            assert (
                abs(np_op(float(f(i))) - val[i]) < 1e-6
                if ti.lang.impl.current_cfg().arch not in (ti.opengl, ti.gles, ti.vulkan)
                else 1e-5
            )


op_pairs = [
    (ti.sin, np.sin),
    (ti.cos, np.cos),
    (ti.asin, np.arcsin),
    (ti.acos, np.arccos),
    (ti.tan, np.tan),
    (ti.tanh, np.tanh),
    (ti.exp, np.exp),
    (ti.log, np.log),
]


@pytest.mark.parametrize("taichi_op,np_op", op_pairs)
@test_utils.test(default_fp=ti.f32)
def test_trig_f32(taichi_op, np_op):
    _test_op(ti.f32, taichi_op, np_op)


@pytest.mark.parametrize("taichi_op,np_op", op_pairs)
@test_utils.test(require=ti.extension.data64, default_fp=ti.f64)
def test_trig_f64(taichi_op, np_op):
    _test_op(ti.f64, taichi_op, np_op)


@pytest.mark.parametrize("name", ("atan2", "sin", "cos", "tan", "asin", "acos", "exp", "log"))
@test_utils.test(arch=ti.vulkan, fast_math=False, offline_cache=False)
def test_vulkan_f64_transcendental_diagnostic(name):
    if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_float64"):
        pytest.skip("Vulkan device lacks shaderFloat64")
    op = getattr(ti, name)

    @ti.kernel
    def evaluate(x: ti.f64) -> ti.f64:
        if ti.static(name == "atan2"):
            return op(x, x)
        else:
            return op(x)

    with pytest.raises(RuntimeError, match=rf"Vulkan GLSL\.std\.450 {name.capitalize()} .*f64.*f32"):
        evaluate(0.5)


@test_utils.test(arch=ti.vulkan, fast_math=False, offline_cache=False)
def test_vulkan_f64_sqrt_floor_keep_input_precision():
    if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_float64"):
        pytest.skip("Vulkan device lacks shaderFloat64")

    @ti.kernel
    def evaluate(x: ti.f64) -> ti.types.vector(2, ti.f64):
        return ti.Vector([ti.sqrt(x), ti.floor(x)])

    # A conversion to f32 would round this input to one and change both results.
    x = 1.0 - 2.0**-40
    root, whole = evaluate(x)
    assert abs(root - np.sqrt(x)) < 1e-15
    assert whole == 0.0


@test_utils.test()
def test_bit_not_invalid():
    @ti.kernel
    def test(x: ti.f32) -> ti.i32:
        return ~x

    with pytest.raises(TaichiTypeError, match=r"takes integral inputs only"):
        test(1.0)


@test_utils.test()
def test_logic_not_invalid():
    @ti.kernel
    def test(x: ti.f32) -> ti.i32:
        return not x

    with pytest.raises(TaichiTypeError, match=r"takes integral inputs only"):
        test(1.0)


@test_utils.test(arch=[ti.cuda, ti.vulkan, ti.opengl, ti.metal])
def test_frexp():
    @ti.kernel
    def get_frac(x: ti.f32) -> ti.f32:
        a, b = ti.frexp(x)
        return a

    assert test_utils.allclose(get_frac(1.4), 0.7)

    @ti.kernel
    def get_exp(x: ti.f32) -> ti.i32:
        a, b = ti.frexp(x)
        return b

    assert get_exp(1.4) == 1


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_popcnt():
    @ti.kernel
    def test_i32(x: ti.int32) -> ti.int32:
        return ti.math.popcnt(x)

    @ti.kernel
    def test_i64(x: ti.int64) -> ti.int32:
        return ti.math.popcnt(x)

    @ti.kernel
    def test_u32(x: ti.uint32) -> ti.int32:
        return ti.math.popcnt(x)

    @ti.kernel
    def test_u64(x: ti.uint64) -> ti.int32:
        return ti.math.popcnt(x)

    assert test_i32(100) == 3
    assert test_i32(1000) == 6
    assert test_i32(10000) == 5
    assert test_i64(100) == 3
    assert test_i64(1000) == 6
    assert test_i64(10000) == 5
    assert test_u32(100) == 3
    assert test_u32(1000) == 6
    assert test_u32(10000) == 5
    assert test_u64(100) == 3
    assert test_u64(1000) == 6
    assert test_i64(10000) == 5


@test_utils.test(arch=[ti.cpu, ti.metal, ti.cuda, ti.vulkan])
def test_clz():
    @ti.kernel
    def test_i32(x: ti.int32) -> ti.int32:
        return ti.math.clz(x)

    assert test_i32(1) == 31
    assert test_i32(2) == 30
    assert test_i32(3) == 30
    assert test_i32(4) == 29
    assert test_i32(5) == 29
    assert test_i32(1023) == 22
    assert test_i32(1024) == 21


@pytest.mark.parametrize("dtype", (ti.i32, ti.u32))
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_clz_bit_pattern(dtype):
    @ti.kernel
    def counts(x: dtype) -> ti.types.vector(2, dtype):
        return ti.Vector([ti.math.clz(x), ti.math.popcnt(x)])

    samples = (0, 1, 2, 3, 127, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFF81, 0xFFFFFFFC, 0xFFFFFFFE, 0xFFFFFFFF)
    for bits in samples:
        value = bits - (1 << 32) if dtype == ti.i32 and bits >= (1 << 31) else bits
        leading, population = counts(value)
        assert leading == 32 - bits.bit_length()
        assert population == bits.bit_count()
        assert ti.lang.ops.clz(value) == leading


@test_utils.test(arch=[ti.metal])
def test_popcnt():
    @ti.kernel
    def test_i32(x: ti.int32) -> ti.int32:
        return ti.math.popcnt(x)

    @ti.kernel
    def test_u32(x: ti.uint32) -> ti.int32:
        return ti.math.popcnt(x)

    assert test_i32(100) == 3
    assert test_i32(1000) == 6
    assert test_i32(10000) == 5
    assert test_u32(100) == 3
    assert test_u32(1000) == 6
    assert test_u32(10000) == 5


@test_utils.test()
def test_sign():
    @ti.kernel
    def foo(val: ti.f32) -> ti.f32:
        return ti.math.sign(val)

    assert foo(0.5) == 1.0
    assert foo(-0.5) == -1.0
    assert foo(0.0) == 0.0
