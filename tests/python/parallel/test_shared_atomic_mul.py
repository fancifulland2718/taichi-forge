"""Shared products must return the value preceding each successful update."""

import importlib
import sys

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge_runtime.aot import load_package
from tests import test_utils
from tests.python.aot.execution.test_aot_shared_atomic import _atomic_opcodes


def _product_kernel(dtype):
    @ti.kernel
    def multiply(
        state: ti.types.ndarray(dtype, 1),
        factors: ti.types.ndarray(dtype, 1),
        previous: ti.types.ndarray(dtype, 1),
    ):
        ti.loop_config(block_dim=64)
        for i in range(factors.shape[0]):
            lane = ti.simt.block.thread_idx()
            product = ti.simt.block.SharedArray((1,), dtype)
            if lane == 0:
                product[0] = state[i // 64]
            ti.simt.block.sync()
            previous[i] = ti.atomic_mul(product[0], factors[i])
            ti.simt.block.sync()
            if lane == 0:
                state[i // 64] = product[0]

    return multiply


@pytest.mark.parametrize(
    "dtype, scalar",
    [
        (ti.i32, np.int32),
        (ti.u32, np.uint32),
        (ti.i64, np.int64),
        (ti.u64, np.uint64),
        (ti.f32, np.float32),
        (ti.f64, np.float64),
    ],
)
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_shared_product_and_old_values(tmp_path, dtype, scalar):
    multiply = _product_kernel(dtype)
    state = np.arange(1, 17, dtype=scalar)
    if dtype in (ti.i64, ti.u64):
        state += 1 << 36
    if dtype in (ti.i32, ti.i64, ti.f32, ti.f64):
        state *= -1
    initial = state.copy()
    factors = np.ones(16 * 64, dtype=scalar)
    factors[::8] = 2
    previous = np.zeros_like(factors)

    if ti.cfg.arch == ti.vulkan:
        caps = []
        if dtype in (ti.i64, ti.u64, ti.f64):
            caps = ["spirv_has_int64", "spirv_has_shared_atomic_int64"]
            if dtype == ti.f64:
                caps.append("spirv_has_float64")
            available = ti.lang.impl.get_runtime().prog.get_device_caps()
            if not all(available.get(name) for name in caps):
                pytest.skip("Vulkan device lacks shared 64-bit CAS or required scalar types")
            if ti.tools.vulkan_runtime_diagnostics()["device"]["shared_atomic64_disabled"]:
                with pytest.raises(RuntimeError, match="Vulkan Workgroup 64-bit atomic"):
                    multiply(state, factors, previous)
                return
        module = ti.aot.Module(caps=caps)
        module.add_kernel(multiply)
        path = tmp_path / "shared-product.tcm"
        module.archive(str(path))
        # Validate CAS result type against the actual pointer element type.
        assert 230 in _atomic_opcodes(path)

    multiply(state, factors, previous)
    # Exact products at every step. The eight lanes which double the product
    # observe each pre-update power of two once, in an unspecified order.
    states = initial[:, None] * (1 << np.arange(9)).astype(scalar)
    np.testing.assert_array_equal(state, states[:, -1])
    np.testing.assert_array_equal(
        np.sort(previous.reshape(16, 64)[:, ::8], axis=1),
        np.sort(states[:, :-1], axis=1),
    )
    for group, valid in zip(previous.reshape(16, 64), states):
        assert np.isin(group, valid).all()


@pytest.mark.parametrize("dtype", [ti.i64, ti.u64])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_buffer_atomics_do_not_enable_shared_product(dtype):
    module = ti.aot.Module(caps=["spirv_has_int64", "spirv_has_atomic_int64"])
    with pytest.raises(RuntimeError, match=rf"Vulkan Workgroup atomic_mul\({dtype}\).*spirv_has_shared_atomic_int64"):
        module.add_kernel(_product_kernel(dtype))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_model_sized_shared_product(tmp_path, monkeypatch):
    source = tmp_path / "shared_product.py"
    source.write_text("""import taichi_forge as ti

@ti.data_oriented
class Product:
    def __init__(self, size):
        self.size = size
        scope = ti.experimental.ResourceScope(self)
        scope.dim("size")

    @ti.kernel
    def run(self, out: ti.types.ndarray(ti.i32, 1)):
        ti.loop_config(block_dim=64)
        for i in range(64):
            data = ti.simt.block.SharedArray((self.size,), ti.i32)
            if i == 0:
                data[self.size - 1] = -7
            ti.simt.block.sync()
            if i == 1:
                out[0] = ti.atomic_mul(data[self.size - 1], 3)
            ti.simt.block.sync()
            if i == 0:
                out[1] = data[self.size - 1]
""", encoding="utf8")
    monkeypatch.syspath_prepend(str(tmp_path))
    model = importlib.import_module(source.stem)
    output = tmp_path / "library"
    try:
        ti.aot.export_package(model, output, artifact_format="unified-bc-library")
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as package:
            for size in (1, 7, 1):
                out = runtime.ndarray("i32", (2,))
                package.host.Product(size).run(out)
                np.testing.assert_array_equal(np.frombuffer(out.read(), np.int32), [-7, -21])
    finally:
        sys.modules.pop(source.stem, None)
