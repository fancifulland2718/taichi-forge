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


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, offline_cache=False)
def test_exp_log_f32():
    @ti.kernel
    def evaluate(x: ti.f32) -> ti.types.vector(2, ti.f32):
        return ti.Vector([ti.exp(x), ti.log(x)])

    for x in (0.125, 1.0, 2.0):
        np.testing.assert_allclose(list(evaluate(x)), [np.exp(x), np.log(x)], rtol=1e-5, atol=1e-7)


@test_utils.test(arch=ti.vulkan, default_fp=ti.f32, offline_cache=False)
def test_vulkan_exp_log_explicit_f64_default_mode():
    if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_float64"):
        pytest.skip("Vulkan device lacks shaderFloat64")

    @ti.kernel
    def evaluate(x: ti.f64, y: ti.f64) -> ti.types.vector(2, ti.f64):
        return ti.Vector([ti.exp(x), ti.log(y)])

    for x in (-2.0**-33, 2.0**-33, -0.25, 0.5):
        y = 1.0 + x
        factor, strain = evaluate(x, y)
        np.testing.assert_allclose([factor, strain], [np.exp(x), np.log(y)], rtol=1e-12, atol=0)
        assert (factor < 1) == (x < 0) and factor != 1
    assert list(evaluate(0.0, 1.0)) == [1.0, 0.0]


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, offline_cache=False)
def test_direction_f32():
    @ti.kernel
    def evaluate(y: ti.f32, x: ti.f32) -> ti.types.vector(3, ti.f32):
        return ti.Vector([ti.atan2(y, x), ti.sin(y), ti.cos(x)])

    result = evaluate(3.0, -4.0)
    np.testing.assert_allclose(list(result), [np.arctan2(3, -4), np.sin(3), np.cos(-4)], rtol=1e-5, atol=1e-7)


@test_utils.test(arch=ti.vulkan, default_fp=ti.f32, offline_cache=False)
def test_vulkan_direction_explicit_f64_default_mode():
    if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_float64"):
        pytest.skip("Vulkan device lacks shaderFloat64")

    @ti.kernel
    def evaluate(y: ti.f64, x: ti.f64, r: ti.f64) -> ti.types.vector(3, ti.f64):
        return ti.Vector([ti.atan2(y, x), ti.sin(r), ti.cos(r)])

    eps = 2.0**-33
    for y, x, r in ((1 + eps, 1, np.pi / 2 + eps), (1 - eps, 1, np.pi / 2 - eps), (-eps, -1, 2.0**40 + 0.125)):
        actual = list(evaluate(y, x, r))
        np.testing.assert_allclose(actual, [np.arctan2(y, x), np.sin(r), np.cos(r)], rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", ("tan", "asin", "acos"))
@test_utils.test(arch=ti.vulkan, fast_math=False, offline_cache=False)
def test_vulkan_f64_transcendental_diagnostic(name):
    if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_float64"):
        pytest.skip("Vulkan device lacks shaderFloat64")
    op = getattr(ti, name)

    @ti.kernel
    def evaluate(x: ti.f64) -> ti.f64:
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


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan, ti.opengl, ti.metal])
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


@pytest.mark.parametrize("dtype,numpy_type", [(ti.f32, np.float32), (ti.f64, np.float64)])
@pytest.mark.parametrize("operand", ["direct", "local", "expression"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_frexp_pair(dtype, numpy_type, operand):
    if ti.cfg.arch == ti.vulkan and dtype == ti.f64:
        if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_float64"):
            pytest.skip("Vulkan device lacks shaderFloat64")

    @ti.kernel
    def split(values: ti.types.ndarray(dtype, 1), mantissa: ti.types.ndarray(dtype, 1),
              exponent: ti.types.ndarray(ti.i32, 1)):
        for i in values:
            if ti.static(operand == "direct"):
                a, b = ti.frexp(values[i])
                mantissa[i], exponent[i] = a, b
            elif ti.static(operand == "local"):
                value = values[i]
                a, b = ti.frexp(value)
                mantissa[i], exponent[i] = a, b
            else:
                a, b = ti.frexp(values[i] * 1.0)
                mantissa[i], exponent[i] = a, b

    limits = np.finfo(numpy_type)
    x = np.array([0., 1., -1., -0.125, 1.75, -limits.tiny, limits.max], numpy_type)
    m = np.zeros_like(x)
    e = np.zeros(len(x), np.int32)
    split(x, m, e)
    ref_m, ref_e = np.frexp(x)
    np.testing.assert_array_equal(m, ref_m)
    np.testing.assert_array_equal(e, ref_e)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_frexp_evaluates_input_once():
    counter = ti.field(ti.i32, shape=())

    @ti.kernel
    def split() -> ti.f32:
        a, b = ti.frexp(ti.f32(ti.atomic_add(counter[None], 1)))
        return a + b

    counter[None] = 3
    assert split() == 2.75
    assert counter[None] == 4


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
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


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_popcnt_wide():
    if ti.cfg.arch == ti.vulkan and not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_int64"):
        pytest.skip("Vulkan device lacks shaderInt64")

    @ti.kernel
    def test_i64(x: ti.int64) -> ti.int32:
        return ti.math.popcnt(x)

    @ti.kernel
    def test_u64(x: ti.uint64) -> ti.int32:
        return ti.math.popcnt(x)

    assert test_i64(100) == 3
    assert test_i64(1000) == 6
    assert test_i64(10000) == 5
    assert test_u64(100) == 3
    assert test_u64(1000) == 6
    assert test_u64(10000) == 5
    for bits in (0, 1 << 32, 1 << 63, 0x8123456789ABCDEF, (1 << 64) - 1):
        signed = bits - (1 << 64) if bits >= 1 << 63 else bits
        assert test_i64(signed) == test_u64(bits) == bits.bit_count()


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


@pytest.mark.parametrize("name", ["i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_popcnt_preserves_array_width(name):
    dtype = getattr(ti, name)
    bits = int(name[1:])
    if ti.cfg.arch == ti.vulkan and bits != 32:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not caps.get(f"spirv_has_int{bits}") or (bits < 32 and not caps.get(f"spirv_has_int{bits}_storage")):
            pytest.skip(f"Vulkan device lacks {bits}-bit integer support")

    @ti.kernel
    def count(src: ti.types.ndarray(dtype, 1), dst: ti.types.ndarray(dtype, 1)):
        for i in src:
            dst[i] = ti.math.popcnt(src[i])

    # Include the sign bit, all ones, and carries across every bit boundary.
    mask = (1 << bits) - 1
    patterns = sorted({((1 << i) + delta) & mask for i in range(bits + 1) for delta in (-1, 0, 1)})
    values = np.array(patterns, dtype=f"uint{bits}")
    if name.startswith("i"):
        values = values.view(f"int{bits}")
    result = np.zeros_like(values)
    count(values, result)
    np.testing.assert_array_equal(result, [bin(x).count("1") for x in patterns])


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
def test_popcnt_metal():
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
