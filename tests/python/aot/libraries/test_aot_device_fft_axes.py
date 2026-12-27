"""Verify ordered FFT axes with independent ordinary, Graph and Runtime submissions."""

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
from taichi_forge.examples.graph import device_fft_axes as example
from tests import test_utils
from tests.python.aot.libraries.aot_device_fft_axes_probe import CASES, SHAPES, check


CAPS = ("spirv_has_float64", "spirv_has_int64")


def require_double():
    if ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not all(caps.get(key) for key in CAPS):
            pytest.skip("Vulkan f64 arrays need shaderFloat64 and shaderInt64")


def snapshot(arrays):
    return {k: v.to_numpy().tobytes() for k, v in arrays.items()}


def apply(name, a, builder=None):
    fft = ti.linalg.device_fft if builder is None else builder.device_fft
    if name == "periodic":
        example.apply(a, builder)
    elif name == "reverse":
        scratch = dict(workspace=a["workspace"], auxiliary=a["auxiliary"], axes=(2, 1))
        fft(a["signal"], a["spectrum"], transform="r2c", **scratch)
        fft(a["external"], a["filtered"], transform="c2r", output_scale=1 / 306, **scratch)
    else:
        fft(a["src"], a["forward"], a["workspace"], axes=(3, 0, 2), output_scale=0.375)
        fft(a["src"], a["inverse"], a["workspace"], axes=(3, 0, 2), direction="inverse", output_scale=1 / 18)
        fft(a["src"], a["alternate"], a["workspace"], axes=(3, 0, 4), output_scale=0.375)


@pytest.mark.parametrize("dtype", ["f32", "f64"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_fft_axes(tmp_path, dtype):
    if dtype == "f64":
        require_double()
    path = tmp_path / "axes.tcm"
    caps = list(CAPS) if ti.cfg.arch == ti.vulkan and dtype == "f64" else []
    module = ti.aot.Module(caps=caps)
    fp = getattr(ti, dtype)
    dt = np.float64 if dtype == "f64" else np.float32
    retained = []
    for name, shapes in SHAPES.items():
        a = example.buffers(fp) if name == "periodic" else {k: ti.ndarray(fp, dims) for k, dims in shapes.items()}
        for buf in a.values():
            buf.fill(42)
        before = snapshot(a)
        builder = ti.graph.GraphBuilder()
        apply(name, a, builder)
        with closing(builder.compile()) as graph:
            bound = graph.bind({})
            module.add_execution_plan(name, graph, source_bindings=a)
            assert snapshot(a) == before
            for direct in (True, False):
                for label, inputs, expected in CASES[name](dtype):
                    for k, values in inputs.items():
                        a[k].from_numpy(np.array(values, dtype=dt).reshape(shapes[k]))
                    if direct:
                        apply(name, a)
                        ti.sync()
                    else:
                        graph.submit(bound).wait()
                    data = {k: a[k].to_numpy().ravel().tolist() for k in inputs.keys() | expected.keys()}
                    check(name, label, inputs, expected, data, dtype)
        retained.append((a, snapshot(a)))
    module.archive(str(path))
    for arrays, before in retained:
        assert snapshot(arrays) == before
    if ti.cfg.arch == ti.vulkan:
        with ZipFile(path) as archive:
            required = {item["key"] for item in json.loads(archive.read("metadata.json"))["required_caps"]}
            assert required.intersection(CAPS) == set(caps)
    arch = ti.cfg.arch.name
    ti.reset()
    probe = Path(__file__).with_name("aot_device_fft_axes_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(path), dtype, "all"],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
