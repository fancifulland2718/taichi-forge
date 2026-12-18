"""A Vulkan shared atomic restriction must apply to the shader actually loaded."""

from contextlib import closing
import os

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_shared_atomic64_policy_follows_configuration():
    device = ti.tools.vulkan_runtime_diagnostics()["device"]
    expected = int(os.environ.get("TI_VULKAN_DISABLE_SHARED_ATOMIC64", "0"))
    assert device["shared_atomic64_disabled"] is bool(expected)


def _shared_kernel(op, dtype):
    @ti.kernel
    def update(out: ti.types.ndarray(dtype, 1)):
        ti.loop_config(block_dim=32)
        for i in range(32):
            x = ti.simt.block.SharedArray((1,), dtype)
            if i == 0:
                x[0] = 1
            ti.simt.block.sync()
            if ti.static(op == "add"):
                out[i] = ti.atomic_add(x[0], ti.cast(1, dtype))
            elif ti.static(op == "sub"):
                out[i] = ti.atomic_sub(x[0], ti.cast(1, dtype))
            elif ti.static(op == "mul"):
                out[i] = ti.atomic_mul(x[0], ti.cast(2, dtype))
            elif ti.static(op == "min"):
                out[i] = ti.atomic_min(x[0], ti.cast(-i, dtype))
            else:
                out[i] = ti.atomic_max(x[0], ti.cast(i, dtype))

    return update


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_forced_shared_atomic64_guard(monkeypatch, tmp_path):
    ti.reset()
    monkeypatch.setenv("TI_VULKAN_DISABLE_SHARED_ATOMIC64", "1")
    ti.init(arch=ti.vulkan, enable_fallback=False, offline_cache=False, fast_math=False)
    assert ti.tools.vulkan_runtime_diagnostics()["device"]["shared_atomic64_disabled"]
    out = np.zeros(32, np.float32)
    _shared_kernel("add", ti.f32)(out)
    np.testing.assert_array_equal(np.sort(out), np.arange(1, 33))

    with ti.aot.borrow_runtime() as runtime:
        caps = runtime.device_capabilities()
        # The returned old value is written to an f64 SSBO through its
        # u64 storage representation, even for a native Workgroup atomic.
        storage = ["spirv_has_float64", "spirv_has_int64"]
        if not all(caps.get(c) for c in storage):
            pytest.skip("FP64 ndarray output requires float64 and int64 storage")
        cas = ["spirv_has_shared_atomic_int64"]
        has_cas = caps.get(cas[0])
        if not has_cas and not any(caps.get("spirv_has_shared_atomic_float64_" + suffix)
                                   for suffix in ("add", "minmax")):
            pytest.skip("No supported shared FP64 atomic profile")
        for op in ("add", "sub", "mul", "min", "max"):
            profiles = [cas] if has_cas else []
            suffix = "add" if op in ("add", "sub") else "minmax"
            native = "spirv_has_shared_atomic_float64_" + suffix
            if op != "mul" and caps.get(native):
                profiles.append([native])
            for index, profile in enumerate(profiles):
                module = ti.aot.Module(caps=[*storage, *profile])
                module.add_kernel(_shared_kernel(op, ti.f64))
                artifact = tmp_path / f"{op}-{index}.tcm"
                module.archive(str(artifact))
                with runtime.load_module(artifact) as loaded, closing(runtime.ndarray("f64", (32,))) as data:
                    with pytest.raises(RuntimeError, match="Vulkan Workgroup 64-bit atomic Op"):
                        loaded.kernel("update").prepare(data)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_buffer_atomic_and_plain_shared_double_are_allowed(monkeypatch):
    ti.reset()
    monkeypatch.setenv("TI_VULKAN_DISABLE_SHARED_ATOMIC64", "1")
    ti.init(arch=ti.vulkan, enable_fallback=False, offline_cache=False)
    caps = ti.lang.impl.get_runtime().prog.get_device_caps()
    if not caps.get("spirv_has_float64") or not (
        caps.get("spirv_has_atomic_float64_add")
        or (caps.get("spirv_has_int64") and caps.get("spirv_has_atomic_int64"))
    ):
        pytest.skip("Buffer FP64 atomic add unavailable")

    @ti.kernel
    def accumulate(total: ti.types.ndarray(ti.f64, 1)):
        ti.loop_config(block_dim=32)
        for i in range(32):
            terms = ti.simt.block.SharedArray((32,), ti.f64)
            terms[i] = ti.cast(i + 1, ti.f64)
            ti.simt.block.sync()
            ti.atomic_add(total[0], terms[31 - i])

    total = np.zeros(1, np.float64)
    accumulate(total)
    np.testing.assert_array_equal(total, [528])
