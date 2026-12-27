"""Verify restarted GMRES in both directions with independent ordinary, Graph and Runtime submissions."""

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
from taichi_forge.examples.graph import device_csr_gmres as example
from taichi_forge_runtime.aot import AotError
from tests import test_utils
from tests.python.aot.solvers.aot_device_csr_gmres_probe import cases, check


CAPS = ("spirv_has_float64", "spirv_has_int64")


def require_double():
    if ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not all(caps.get(key) for key in CAPS):
            pytest.skip("Vulkan f64 arrays need shaderFloat64 and shaderInt64")


def snapshot(arrays):
    return {k: v.to_numpy().tobytes() for k, v in arrays.items()}


@pytest.mark.parametrize("dtype", ["f32", "f64"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_gmres(tmp_path, dtype):
    if dtype == "f64":
        require_double()
    path = tmp_path / "gmres.tcm"
    caps = list(CAPS) if ti.cfg.arch == ti.vulkan and dtype == "f64" else []
    module = ti.aot.Module(caps=caps)
    retained = []
    for single in (False, True):
        a, extents = example.buffers(getattr(ti, dtype), single)
        for transpose in (False, True):
            for buf in a.values():
                buf.fill(42)
            before = snapshot(a)
            name = ("single_" if single else "") + ("transpose" if transpose else "forward")
            with closing(example.build_graph(a, extents, transpose)) as graph:
                bound = graph.bind({})
                module.add_execution_plan(name, graph, source_bindings=a)
                assert snapshot(a) == before
                for direct in (True, False):
                    for label, data, codes in cases(single, transpose):
                        example.upload(a, data)
                        inputs = {k: a[k] for k in data}
                        saved = snapshot(inputs)
                        if direct:
                            example.apply(a, extents, transpose)
                            ti.sync()
                        else:
                            graph.submit(bound).wait()
                        assert saved == snapshot(inputs)
                        out = {k: v.to_numpy().tolist() for k, v in a.items()}
                        check(label, data, codes, out, dtype, transpose)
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
    probe = Path(__file__).with_name("aot_device_csr_gmres_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(path), dtype, "all"],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr


@test_utils.test(arch=ti.vulkan, default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_device_csr_gmres_vulkan_capabilities(tmp_path):
    require_double()
    arrays, _ = example.buffers(ti.f64)
    path = tmp_path / "forward.tcm"
    with closing(example.build_graph(arrays)) as graph:
        for buf in arrays.values():
            buf.fill(42)
        before = snapshot(arrays)
        module = ti.aot.Module(caps=list(CAPS))
        module.add_execution_plan("forward", graph, source_bindings=arrays)
        module.archive(str(path))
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
