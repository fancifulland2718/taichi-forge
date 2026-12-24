import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize("dtype", [ti.u64, ti.i64])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_random_64bit_words(dtype):
    if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_int64"):
        pytest.skip("Vulkan device lacks shaderInt64")

    @ti.kernel
    def draw(values: ti.types.ndarray(dtype, ndim=1)):
        for i in range(values.shape[0]):
            values[i] = ti.random(dtype)

    samples = np.empty(32768, np.uint64 if dtype == ti.u64 else np.int64)
    draw(samples)
    raw = samples.view(np.uint64)
    for word in (raw >> 32, raw & 0xFFFFFFFF):
        assert np.unique(word).size > 32000
        assert 0.48 < np.mean(word >> 31) < 0.52
    assert np.mean((raw >> 32) == (raw & 0xFFFFFFFF)) < 1e-3


@test_utils.test(arch=ti.vulkan, offline_cache=False, fast_math=False)
def test_vulkan_random_double():
    if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_float64"):
        pytest.skip("Vulkan device lacks shaderFloat64")

    @ti.kernel
    def draw(values: ti.types.ndarray(ti.f64, ndim=2)):
        for i in range(values.shape[0]):
            values[i, 0] = ti.random(ti.f64)
            values[i, 1] = ti.randn(ti.f64)

    samples = np.empty((65536, 2), np.float64)
    draw(samples)
    uniform, normal = samples.T
    assert np.all((uniform >= 0) & (uniform < 1))
    assert abs(uniform.mean() - 0.5) < 0.01
    assert np.unique((uniform * 2**53).astype(np.uint64) & 2047).size == 2048
    assert abs(normal.mean()) < 0.03
    assert abs(normal.std() - 1) < 0.03
    assert abs(np.mean(normal**4) - 3) < 0.25
    assert np.mean(normal == normal.astype(np.float32)) < 0.01
