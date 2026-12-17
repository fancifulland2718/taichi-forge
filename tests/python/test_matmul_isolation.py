"""A large product must only affect the dot products that use it."""

from contextlib import ExitStack, closing

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


def _inputs(dtype):
    big = 2.0**70 if dtype == np.float32 else 2.0**530
    data, reference = [], []
    for fill in (0, 1):
        for row, col, k in np.ndindex(2, 2, 3):
            left = np.full((2, 3), fill, dtype)
            right = np.full((3, 2), fill, dtype)
            vector = np.full(3, fill, dtype)
            left[row, k] = right[k, col] = vector[k] = big
            data.append(np.r_[left.ravel(), right.ravel(), vector])
            with np.errstate(over="ignore"):
                reference.append(np.r_[(left @ right).ravel(), left @ vector, vector @ right])
    return np.array(data), np.array(reference)


def _products(dtype):
    @ti.kernel
    def products(src: ti.types.ndarray(dtype, 2), dst: ti.types.ndarray(dtype, 2)):
        for n in range(src.shape[0]):
            a = ti.Matrix([[src[n, 3 * i + k] for k in ti.static(range(3))] for i in ti.static(range(2))])
            b = ti.Matrix([[src[n, 6 + 2 * k + j] for j in ti.static(range(2))] for k in ti.static(range(3))])
            v = ti.Vector([src[n, 12 + k] for k in ti.static(range(3))])
            ab, av, vb = a @ b, a @ v, v @ b
            for i in ti.static(range(2)):
                for j in ti.static(range(2)):
                    dst[n, 2 * i + j] = ab[i, j]
                dst[n, 4 + i] = av[i]
                dst[n, 6 + i] = vb[i]

    return products


@pytest.mark.parametrize("dtype,host", [(ti.f32, np.float32), (ti.f64, np.float64)])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_matmul_isolates_overflow(dtype, host):
    if ti.cfg.arch == ti.vulkan and dtype == ti.f64:
        if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_float64"):
            pytest.skip("Vulkan device requires f64")
    inputs, expected = _inputs(host)
    result = np.empty_like(expected)
    _products(dtype)(inputs, result)
    np.testing.assert_array_equal(result, expected)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_matmul_single_term_and_integer_accumulator():
    if ti.cfg.arch == ti.vulkan and not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_int8"):
        pytest.skip("Vulkan device requires 8-bit arithmetic")

    @ti.kernel
    def run(x: ti.i32, result: ti.types.ndarray(ti.f32, 1)):
        y = ti.i8(x)
        left = ti.Matrix([[y, y]])
        right = ti.Matrix([[y], [y]])
        v = ti.Vector([y, y])
        result[0] = (left @ right)[0, 0]
        result[1] = (left @ v)[0]
        result[2] = (v @ right)[0]
        result[3] = (right @ ti.Matrix([[0.25]]))[1, 0]
        result[4] = (right @ ti.Vector([0.25]))[0]
        result[5] = (ti.Vector([0.25]) @ left)[1]

    # Each product fits in i8. Their sum requires the promoted accumulator.
    result = np.empty(6, np.float32)
    run(10, result)
    np.testing.assert_array_equal(result, [200, 200, 200, 2.5, 2.5, 2.5])


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_unified_matmul_isolates_overflow(tmp_path):
    from taichi_forge_runtime.aot import Runtime

    module = ti.aot.Module(artifact_format="unified-bc-library")
    module.add_kernel(_products(ti.f32))
    path = tmp_path / "products.tcm"
    module.archive(str(path))
    arch = ti.cfg.arch.name
    ti.reset()

    inputs, expected = _inputs(np.float32)
    with ExitStack() as stack:
        runtime = stack.enter_context(Runtime(arch))
        library = stack.enter_context(runtime.load_module(path))
        src = stack.enter_context(closing(runtime.ndarray("f32", inputs.shape)))
        dst = stack.enter_context(closing(runtime.ndarray("f32", expected.shape)))
        with library.kernel("products").bind(src, dst).prepare(specialize=True) as prepared:
            for data, ref in ((inputs, expected), (inputs[::-1], expected[::-1])):
                src.write(data.tobytes())
                prepared.submit().wait()
                actual = np.frombuffer(dst.read(), np.float32).reshape(ref.shape)
                np.testing.assert_array_equal(actual, ref)
