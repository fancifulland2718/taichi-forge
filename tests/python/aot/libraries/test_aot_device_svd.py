"""Verify reusable SVD factors with independent ordinary, Graph and Runtime submissions."""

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
from taichi_forge.examples.graph import device_svd as example
from tests import test_utils
from tests.python.aot.libraries.aot_device_svd_probe import (
    cases, check, operation, reads, shapes, storage,
)


CAPS = ("spirv_has_float64", "spirv_has_int64")


def require_double():
    if ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not all(caps.get(key) for key in CAPS):
            pytest.skip("Vulkan f64 arrays need shaderFloat64 and shaderInt64")


def snapshot(arrays):
    return {k: v.to_numpy().tobytes() for k, v in arrays.items()}


def run_frames(a, dtype, graphs, group, *, extended=True):
    frames = list(cases(dtype, group, extended=extended))
    for label, name, changes, codes in frames:
        for key, values in changes.items():
            if isinstance(values, dict):
                for pos, v in values.items():
                    a[key][np.unravel_index(pos, a[key].shape)] = v
            else:
                dt = {"i32": np.int32, "f32": np.float32, "f64": np.float64}[storage(key, dtype)[0]]
                a[key].from_numpy(np.array(values, dtype=dt).reshape(a[key].shape))
        saved = snapshot({k: a[k] for k in reads(name)})
        if graphs:
            graph, bound = graphs[name]
            graph.submit(bound).wait()
        else:
            action, options = operation(name)
            example.apply(a, action, **options)
            ti.sync()
        assert saved == snapshot({k: a[k] for k in reads(name)})
        data = {k: v.to_numpy().ravel().tolist() for k, v in a.items()}
        check(label, name, dtype, data, codes)


@pytest.mark.parametrize("dtype", ["f32", "f64"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_device_svd(tmp_path, dtype):
    if dtype == "f64":
        require_double()
    path = tmp_path / "svd.tcm"
    caps = list(CAPS) if ti.cfg.arch == ti.vulkan and dtype == "f64" else []
    module = ti.aot.Module(caps=caps)
    retained = []
    for group in ("batch", "wide", "square"):
        layout = shapes(group)
        a = example.buffers(getattr(ti, dtype), shape=layout["a"], columns=layout["rhs"][-1])
        assert {k: v.shape for k, v in a.items()} == layout
        for buf in a.values():
            buf.fill(42)
        before = snapshot(a)
        with ExitStack() as stack:
            graphs = {}
            for name in dict.fromkeys(frame[1] for frame in cases(dtype, group, extended=True)):
                action, options = operation(name)
                graph = example.build_graph(a, action, **options)
                stack.enter_context(closing(graph))
                graphs[name] = graph, graph.bind({})
                module.add_execution_plan(name, graph, source_bindings=example.bindings(a, action))
                assert snapshot(a) == before
            run_frames(a, dtype, None, group)
            run_frames(a, dtype, graphs, group)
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
    probe = Path(__file__).with_name("aot_device_svd_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(path), dtype, "all"],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr


@test_utils.test(arch=ti.vulkan, default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_device_svd_double_capabilities():
    require_double()
    arrays = example.buffers(ti.f64)
    for buf in arrays.values():
        buf.fill(42)
    before = snapshot(arrays)
    ports = example.bindings(arrays, "refresh")
    with closing(example.build_graph(arrays, "refresh")) as graph:
        for cap in CAPS:
            with pytest.raises(RuntimeError, match="not supported|requires|capabilit"):
                ti.aot.Module(caps=[cap]).add_execution_plan("missing", graph, source_bindings=ports)
        assert snapshot(arrays) == before
        ti.aot.Module(caps=list(CAPS)).add_execution_plan("valid", graph, source_bindings=ports)


@pytest.mark.parametrize("dtype", ["f32", "f64"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=True, offline_cache=False)
def test_svd_fast_math_scaling(dtype):
    if dtype == "f64":
        require_double()
    a = example.buffers(getattr(ti, dtype))
    with ExitStack() as stack:
        graphs = {}
        for name in ("refresh", "solve"):
            graph = stack.enter_context(closing(example.build_graph(a, name)))
            graphs[name] = graph, graph.bind({})
        for plans in (None, graphs):
            run_frames(a, dtype, plans, "batch", extended=False)
