"""Verify grouped radius queries with independent ordinary, Graph and Runtime submissions."""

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
from taichi_forge.examples.graph import device_radius as example
from tests import test_utils
from tests.python.aot.algorithms.aot_device_radius_probe import PLANS, check, frames, shapes, storage


CAPS = ("spirv_has_float64", "spirv_has_int64")


def require_double():
    if ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not all(caps.get(key) for key in CAPS):
            pytest.skip("Vulkan f64 arrays need shaderFloat64 and shaderInt64")


def snapshot(arrays):
    return {k: v.to_numpy().tobytes() for k, v in arrays.items()}


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_device_radius_replay(tmp_path):
    require_double()
    path = tmp_path / "radius.tcm"
    caps = list(CAPS) if ti.cfg.arch == ti.vulkan else []
    module = ti.aot.Module(caps=caps)
    retained = []
    for name, (dim, cap, spheres, closed, unordered) in PLANS.items():
        a, extent = example.buffers(dim, cap, spheres=spheres, n=shapes(name)["sources"][0])
        if "squared_distances" in shapes(name):
            a["squared_distances"] = ti.ndarray(ti.f64, cap)
        assert {k: v.shape for k, v in a.items()} == shapes(name)
        for buf in a.values():
            buf.fill(42)
        before = snapshot(a)
        options = dict(closed=closed, unordered=unordered)
        with closing(example.build_graph(a, extent, **options)) as graph:
            bound = graph.bind({})
            module.add_execution_plan(name, graph, source_bindings=a)
            assert snapshot(a) == before
            for direct in (True, False):
                for label, inputs, code in frames(name):
                    for k, values in inputs.items():
                        dt = {"i32": np.int32, "f32": np.float32}[storage(k)[0]]
                        a[k].from_numpy(np.array(values, dtype=dt).reshape(a[k].shape))
                    saved = snapshot({k: a[k] for k in inputs})
                    if direct:
                        example.apply(a, extent, **options)
                        ti.sync()
                    else:
                        graph.submit(bound).wait()
                    assert saved == snapshot({k: a[k] for k in inputs})
                    check(name, label, {k: v.to_numpy().ravel().tolist() for k, v in a.items()}, code)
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
    probe = Path(__file__).with_name("aot_device_radius_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(path), "all"],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr


@test_utils.test(arch=ti.vulkan, default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_device_radius_double_capabilities():
    require_double()
    arrays, extent = example.buffers()
    for buf in arrays.values():
        buf.fill(42)
    before = snapshot(arrays)
    with closing(example.build_graph(arrays, extent)) as graph:
        for cap in CAPS:
            with pytest.raises(RuntimeError, match="not supported|requires|capabilit"):
                ti.aot.Module(caps=[cap]).add_execution_plan("missing", graph, source_bindings=arrays)
        assert snapshot(arrays) == before
        ti.aot.Module(caps=list(CAPS)).add_execution_plan("valid", graph, source_bindings=arrays)
