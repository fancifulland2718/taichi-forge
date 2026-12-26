"""Ordinary queues expose float updates separately from independent domains."""

import ctypes
import os
from pathlib import Path
import subprocess
import sys

import pytest
import taichi_forge as ti
from taichi_forge.examples.graph import step_parameters
from taichi_forge_runtime.aot import AotError, Runtime, Scalar
from taichi_forge_runtime.aot import _c_api as abi
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_step_parameters_standalone(tmp_path):
    arch = {ti.cpu: "cpu", ti.cuda: "cuda", ti.vulkan: "vulkan"}[ti.cfg.arch]
    paths = [tmp_path / "batch.tcm"]
    if arch != "vulkan" or ti.lang.impl.get_runtime().prog.get_device_caps().get(ti.DeviceCapability.spirv_has_float64):
        paths.append(tmp_path / "double.tcm")
    step_parameters.run(*paths)
    ti.reset()
    result = subprocess.run(
        [sys.executable, "-S", str(Path(__file__).with_name("aot_step_parameters_probe.py")), arch, *paths],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _disable(runtime, name):
    # Restrict only this test runtime's advertised device features.
    api = runtime._api
    count = abi.UInt()
    api.call(api.ti_get_runtime_capabilities, runtime._handle, ctypes.byref(count), None)
    entries = (abi.CapabilityLevelInfo * count.value)()
    api.call(api.ti_get_runtime_capabilities, runtime._handle, ctypes.byref(count), entries)
    for item in entries:
        if abi.CAPABILITY_NAMES.get(item.capability) == name:
            item.level = 0
    setter = api.library.ti_set_runtime_capabilities_ext
    setter.argtypes = [abi.Handle, abi.UInt, ctypes.POINTER(abi.CapabilityLevelInfo)]
    setter.restype = None
    api.call(setter, runtime._handle, count, entries)
    assert not runtime.device_capabilities().get(name)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_ordinary_vulkan_float_capabilities_are_independent(tmp_path):
    if not ti.lang.impl.get_runtime().prog.get_device_caps().get(ti.DeviceCapability.spirv_has_float64):
        pytest.skip("Simulating capability removal requires a double-capable device")
    batch, double = tmp_path / "batch.tcm", tmp_path / "double.tcm"
    step_parameters.run(batch, double)
    ti.reset()
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0"))
    with Runtime("vulkan", device_index=index) as runtime:
        _disable(runtime, "spirv_has_int64")
        assert "ordinary_parameters_f64" in runtime.execution_control_capabilities()
        module = runtime.load_module(double)
        plan = module.execution_plan("double")
        out = runtime.ndarray("f32", 3)
        args = dict(out=out, gain=1.0, weight=Scalar("f64", 0), marker=12345)
        with plan.prepare(module, args, mutable_parameters=("weight",)) as call:
            call.initialize()
            with call.submit(values={"weight": 1.0 + 2**-30}) as ticket:
                ticket.wait()
            assert memoryview(out.read()).cast("f")[0] == 2**-30
        _disable(runtime, "spirv_has_float64")
        modes = runtime.execution_control_capabilities()
        assert "ordinary_parameters_f32" in modes and "ordinary_parameters_f64" not in modes
        with pytest.raises(AotError, match="spirv_has_float64"):
            plan.prepare(module, args, mutable_parameters=("weight",))
        module.close()
        with pytest.raises(AotError):
            runtime.load_module(double)
        module = runtime.load_module(batch)
        x, y = (runtime.ndarray("f32", 72) for _ in range(2))
        x.write(bytes(72 * 4))
        state = runtime.ndarray("f32", 5)
        state.write(bytes(5 * 4))
        args = dict(n=1, gain=1.0, bias=0.25, x=x, y=y, state=state)
        with module.prepare_execution("batch", args, mutable_parameters=("gain",)) as call:
            call.initialize()
            with call.submit(values=dict(gain=-0.5)) as ticket:
                ticket.wait()
            assert memoryview(state.read()).cast("f").tolist() == [0.25, -0.5, 0.25, 1.0, 1.0]
