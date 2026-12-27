"""Verify reusable Cholesky factors with independent ordinary, Graph and Runtime submissions."""

from contextlib import ExitStack, closing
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
from taichi_forge.examples.graph import device_cholesky as example
from tests import test_utils
from tests.python.aot.libraries.aot_device_cholesky_probe import (
    READS, SINGLE, cases, check, check_single, single_case, storage,
)


CAPS = ("spirv_has_float64", "spirv_has_int64")


def require_double():
    if ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not all(caps.get(key) for key in CAPS):
            pytest.skip("Vulkan f64 arrays need shaderFloat64 and shaderInt64")


def snapshot(arrays):
    return {k: v.to_numpy().tobytes() for k, v in arrays.items()}


def run_frames(a, dtype, graphs, single=False):
    frames = [("single", "single", single_case(dtype), (0, 0))] if single else list(cases())
    for label, name, changes, codes in frames:
        for key, values in changes.items():
            if isinstance(values, dict):
                for pos, v in values.items():
                    a[key][np.unravel_index(pos, a[key].shape)] = v
            else:
                dt = {"i32": np.int32, "f32": np.float32, "f64": np.float64}[storage(key, dtype)[0]]
                a[key].from_numpy(np.array(values, dtype=dt).reshape(a[key].shape))
        saved = snapshot({k: a[k] for k in READS[name]})
        if graphs:
            graph, bound = graphs[name]
            graph.submit(bound).wait()
        else:
            if single:
                apply_single(a, ti.linalg)
            else:
                example.apply(a, name == "refresh")
            ti.sync()
        assert saved == snapshot({k: a[k] for k in READS[name]})
        data = {k: v.to_numpy().ravel().tolist() for k, v in a.items()}
        if single:
            check_single(dtype, data)
        else:
            check(label, dtype, data, codes)


def apply_single(a, ops):
    ops.device_cholesky_factor(a["a"], a["factor"], a["factor_status"])
    ops.device_cholesky_solve(a["factor"], a["factor_status"], a["rhs"], a["out"], a["status"])


@pytest.mark.parametrize("dtype", ["f32", "f64"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_device_cholesky(tmp_path, dtype):
    if dtype == "f64":
        require_double()
    path = tmp_path / "cholesky.tcm"
    caps = list(CAPS) if ti.cfg.arch == ti.vulkan and dtype == "f64" else []
    module = ti.aot.Module(caps=caps)
    retained = []
    for single in (False, True):
        if single:
            a = {k: ti.ndarray(getattr(ti, storage(k, dtype)[0]), shape) for k, shape in SINGLE.items()}
        else:
            a = example.buffers(getattr(ti, dtype))
        for buf in a.values():
            buf.fill(42)
        before = snapshot(a)
        with ExitStack() as stack:
            graphs = {}
            for name in (("single",) if single else ("refresh", "solve")):
                if single:
                    builder = ti.graph.GraphBuilder()
                    apply_single(a, builder)
                    graph = builder.compile()
                else:
                    graph = example.build_graph(a, name == "refresh")
                stack.enter_context(closing(graph))
                graphs[name] = graph, graph.bind({})
                module.add_execution_plan(name, graph, source_bindings=example.bindings(a, name != "solve"))
                assert snapshot(a) == before
            run_frames(a, dtype, None, single)
            run_frames(a, dtype, graphs, single)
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
    probe = Path(__file__).with_name("aot_device_cholesky_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(path), dtype, "all"],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr


@test_utils.test(arch=ti.vulkan, default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_device_cholesky_double_capabilities():
    require_double()
    arrays = example.buffers(ti.f64)
    for buf in arrays.values():
        buf.fill(42)
    before = snapshot(arrays)
    with closing(example.build_graph(arrays, True)) as graph:
        for cap in CAPS:
            with pytest.raises(RuntimeError, match="not supported|requires|capabilit"):
                ti.aot.Module(caps=[cap]).add_execution_plan("missing", graph, source_bindings=arrays)
        assert snapshot(arrays) == before
        ti.aot.Module(caps=list(CAPS)).add_execution_plan("valid", graph, source_bindings=arrays)
