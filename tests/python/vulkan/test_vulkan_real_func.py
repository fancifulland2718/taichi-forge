import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize("library", [False, True])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_explicit_real_func_values(library):
    ti.init(arch=ti.vulkan, jit_function_library=library, enable_fallback=False, offline_cache=False)

    @ti.real_func
    def twice(x: ti.f32) -> ti.f32:
        return x + x

    @ti.real_func
    def tagged(x: ti.math.vec2, bias: ti.f32) -> tuple[ti.f32, ti.i32]:
        if x[0] < 0:
            return twice(x[0]) + bias, -1
        return twice(x[1]) - bias, 1

    data = ti.field(ti.f32, shape=4)
    tag = ti.field(ti.i32, shape=4)

    @ti.kernel
    def run():
        for i in range(4):
            data[i] = twice(ti.cast(i + 1, ti.f32))

    @ti.kernel
    def pairs():
        for i in range(4):
            data[i], tag[i] = tagged(ti.math.vec2(i - 2, i + 1), 0.5)

    run()
    np.testing.assert_array_equal(data.to_numpy(), [2, 4, 6, 8])
    pairs()
    np.testing.assert_array_equal(data.to_numpy(), [-3.5, -1.5, 5.5, 7.5])
    np.testing.assert_array_equal(tag.to_numpy(), [-1, -1, 1, 1])


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_matrix_f64():
    if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_float64"):
        pytest.skip("Vulkan device lacks shaderFloat64")
    mat = ti.types.matrix(2, 2, ti.f64)

    @ti.real_func
    def twice(x: mat) -> mat:
        return x + x

    @ti.kernel
    def run(x: ti.f64) -> mat:
        return twice(mat([[x, -x], [x + 2, x - 2]]))

    x = 1.0 + 2.0**-36
    np.testing.assert_array_equal(run(x).to_numpy(), 2 * np.array([[x, -x], [x + 2, x - 2]]))


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_resource_diagnostic():
    x = ti.field(ti.i32, shape=())

    @ti.real_func
    def read(a: ti.i32) -> ti.i32:
        return a + x[None]

    @ti.kernel
    def run() -> ti.i32:
        return read(3)

    with pytest.raises(RuntimeError, match=r"SPIR-V real_func.*ti.func"):
        run()
