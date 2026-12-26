"""Verify double precision assembly, constrained solves and acceptance."""

from contextlib import closing
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest
import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph import device_csr_f64 as example
from taichi_forge_runtime.aot import AotError
from tests import test_utils
from tests.python.aot.solvers.aot_device_csr_f64_probe import cases, check


CAPS = ("spirv_has_float64", "spirv_has_int64")


def require_double():
    if ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not all(caps.get(key) for key in CAPS):
            pytest.skip("Vulkan f64 arrays need shaderFloat64 and shaderInt64")


def snapshot(arrays):
    return {k: v.to_numpy().tobytes() for k, v in arrays.items()}


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_device_csr_f64_export(tmp_path):
    require_double()
    path = tmp_path / "constraints.tcm"
    a, source, matrix = example.buffers()
    for buf in a.values():
        buf.fill(42)
    before = snapshot(a)
    for key, replacement in (
        ("contributions", ti.ndarray(ti.f32, 8)),
        ("values", ti.ndarray(ti.f32, 5)),
        ("fitted", ti.ndarray(ti.f32, 3)),
        ("transpose", ti.ndarray(ti.f32, 2)),
    ):
        with pytest.raises(TypeError, match="same dtype"):
            example.apply(dict(a, **{key: replacement}), source, matrix, ti.graph.GraphBuilder())
    assert snapshot(a) == before
    with closing(example.build_graph(a, source, matrix)) as graph:
        bound = graph.bind({})
        example.export(graph, a, path)
        assert snapshot(a) == before
        for direct in (True, False):
            saved = [0.0, 0.0]
            a["saved"].fill(0)
            for name, data, codes in cases():
                example.upload(a, data)
                if direct:
                    example.apply(a, source, matrix)
                    ti.sync()
                else:
                    graph.submit(bound).wait()
                out = {k: v.to_numpy().tolist() for k, v in a.items()}
                check(name, data, codes, out, saved)
                saved = out["saved"]
    arch = ti.cfg.arch.name
    ti.reset()
    probe = Path(__file__).with_name("aot_device_csr_f64_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(path)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr


@test_utils.test(arch=ti.vulkan, default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_device_csr_f64_vulkan_capabilities(tmp_path):
    require_double()
    arrays, source, matrix = example.buffers()
    path = tmp_path / "constraints.tcm"
    with closing(example.build_graph(arrays, source, matrix)) as graph:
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
