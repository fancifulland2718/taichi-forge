"""Verify a double precision periodic filter and fixed FFT bindings."""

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
from taichi_forge.examples.graph import device_fft_f64 as example
from taichi_forge_runtime.aot import AotError
from tests import test_utils
from tests.python.aot.libraries.aot_device_fft_f64_probe import check, inputs


CAPS = ("spirv_has_float64", "spirv_has_int64")


def require_double():
    if ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not all(caps.get(key) for key in CAPS):
            pytest.skip("Vulkan f64 arrays need shaderFloat64 and shaderInt64")


def snapshot(arrays):
    return {k: v.to_numpy().tobytes() for k, v in arrays.items()}


def export_short_cases(path):
    a = {"edge": ti.ndarray(ti.f64, (2, 5, 2))}
    builder = ti.graph.GraphBuilder()
    for n in (8, 9):
        dst = a[f"result{n}"] = ti.ndarray(ti.f64, (2, n))
        work = a[f"work{n}"] = ti.ndarray(ti.f64, (2, n, 2))
        builder.device_fft(a["edge"], dst, work, transform="c2r", output_scale=1 / n)
    for key in ("src", "dst", "bins", "work"):
        a[key] = ti.ndarray(ti.f64, (2, 2, 3, 7, 2))
    scale = 1 + 2**-33
    builder.device_fft(a["src"], a["bins"], a["work"], spatial_rank=3, output_scale=scale)
    builder.device_fft(
        a["bins"], a["dst"], a["work"], spatial_rank=3, direction="inverse", output_scale=1 / (42 * scale)
    )
    with closing(builder.compile()) as graph:
        module = ti.aot.Module(caps=list(CAPS) if ti.cfg.arch == ti.vulkan else [])
        module.add_execution_plan("short_cases", graph, source_bindings=a)
        module.archive(str(path))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_device_fft_f64_export(tmp_path):
    require_double()
    path = tmp_path / "filter.tcm"
    short = tmp_path / "short.tcm"
    a = example.buffers()
    for buf in a.values():
        buf.fill(42)
    before = snapshot(a)
    with closing(example.build_graph(a)) as graph:
        bound = graph.bind({})
        example.export(graph, a, path)
        assert snapshot(a) == before
        for direct in (True, False):
            for step in range(2):
                for key, values in inputs(step).items():
                    a[key].from_numpy(np.array(values, np.float64).reshape(a[key].shape))
                if direct:
                    example.apply(a)
                    ti.sync()
                else:
                    graph.submit(bound).wait()
                check(step, {k: v.to_numpy().ravel().tolist() for k, v in a.items() if k != "workspace"})
    export_short_cases(short)
    arch = ti.cfg.arch.name
    ti.reset()
    probe = Path(__file__).with_name("aot_device_fft_f64_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(path), str(short)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr


@test_utils.test(arch=ti.vulkan, default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_device_fft_f64_vulkan_capabilities(tmp_path):
    require_double()
    arrays = example.buffers()
    path = tmp_path / "filter.tcm"
    with closing(example.build_graph(arrays)) as graph:
        for buf in arrays.values():
            buf.fill(42)
        before = snapshot(arrays)
        example.export(graph, arrays, path)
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
