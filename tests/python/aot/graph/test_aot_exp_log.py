"""Exercise explicit doubles with the default scalar precision still f32."""

from contextlib import closing
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest
import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph import exp_log
from taichi_forge_runtime.aot import AotError
from tests import test_utils
from tests.python.aot.graph.aot_exp_log_probe import EXPONENT, OUTPUTS, check, inputs


CAPS = ("spirv_has_float64", "spirv_has_int64")


def require_double():
    if ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not all(caps.get(key) for key in CAPS):
            pytest.skip("Vulkan f64 arrays need shaderFloat64 and shaderInt64")


def upload(arrays, step):
    data = inputs(step)
    for key, values in data.items():
        arrays[key].from_numpy(np.array(values, dtype=np.float64))
    return data


def snapshot(arrays):
    return {k: v.to_numpy().tobytes() for k, v in arrays.items()}


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_exp_log_kernel_graph_and_runtime(tmp_path):
    require_double()
    path = tmp_path / "exp_log.tcm"
    graph, arrays = exp_log.build_graph(len(EXPONENT))
    with closing(graph):
        bound = graph.bind({})
        for name in OUTPUTS:
            arrays[name].fill(42)
        for direct in (True, False):
            for step in (0, 1):
                data = upload(arrays, step)
                if step == 0:
                    before = snapshot(arrays)
                    exp_log.export(graph, arrays, tmp_path / "cold.tcm" if direct else path)
                    assert snapshot(arrays) == before
                if direct:
                    exp_log.evaluate(arrays["exponent"], arrays["volume"], arrays["factor"], arrays["strain"])
                    exp_log.update(arrays["factor"], arrays["strain"], arrays["weighted"])
                else:
                    graph.submit(bound).wait()
                check(data, {k: arrays[k].to_numpy().tolist() for k in OUTPUTS})

    arch = ti.cfg.arch.name
    ti.reset()
    result = subprocess.run(
        [sys.executable, "-S", str(Path(__file__).with_name("aot_exp_log_probe.py")), arch, str(path)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr


@test_utils.test(arch=ti.vulkan, default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_exp_log_vulkan_capabilities(tmp_path):
    require_double()
    graph, arrays = exp_log.build_graph(len(EXPONENT))
    path = tmp_path / "exp_log.tcm"
    with closing(graph):
        upload(arrays, 0)
        for name in OUTPUTS:
            arrays[name].fill(42)
        before = snapshot(arrays)
        exp_log.export(graph, arrays, path)
        for key in CAPS:
            with pytest.raises(RuntimeError, match="not supported|requires|capabilit"):
                ti.aot.Module(caps=[key]).add_execution_plan("bad", graph, source_bindings=arrays)
        assert snapshot(arrays) == before

    # Demand a higher capability level in a copy, even on a capable device.
    with ZipFile(path) as archive:
        metadata = json.loads(archive.read("metadata.json"))
        required = {item["key"]: item for item in metadata["required_caps"]}
        for key in CAPS:
            assert required[key]["value"] == 1
            required[key]["value"] = 2
        incompatible = tmp_path / "incompatible.tcm"
        with ZipFile(incompatible, "w") as modified:
            for name in archive.namelist():
                modified.writestr(name, json.dumps(metadata) if name == "metadata.json" else archive.read(name))
    with ti.aot.borrow_runtime() as runtime:
        with pytest.raises(AotError) as err:
            runtime.load_module(incompatible)
        assert err.value.code == -10 and all(key in str(err.value) for key in CAPS)
        with runtime.load_module(path):
            pass


@test_utils.test(arch=ti.vulkan, default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_exp_log_scalar_math_does_not_require_shader_int64(tmp_path):
    if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_float64"):
        pytest.skip("Vulkan device lacks shaderFloat64")

    @ti.kernel
    def signs(x: ti.f64, y: ti.f64, out: ti.types.ndarray(ti.i32, 1)):
        out[0] = ti.exp(x) > 1.0
        out[1] = ti.log(y) < 0.0

    result = ti.ndarray(ti.i32, 2)
    result.fill(42)
    module = ti.aot.Module(caps=["spirv_has_float64"])
    module.add_kernel(signs, template_args={"out": result})
    module.save(str(tmp_path))
    assert result.to_numpy().tolist() == [42, 42]
    metadata = json.loads((tmp_path / "metadata.json").read_bytes())
    required = {item["key"] for item in metadata["required_caps"]}
    assert "spirv_has_float64" in required and "spirv_has_int64" not in required
    signs(2.0**-33, 1.0 - 2.0**-33, result)
    assert result.to_numpy().tolist() == [1, 1]
