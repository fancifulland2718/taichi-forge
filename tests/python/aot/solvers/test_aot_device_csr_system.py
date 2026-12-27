"""Verify mutable CSR combinations and elimination with independent ordinary, Graph and Runtime submissions."""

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
from taichi_forge.examples.graph import sparse_system as example
from tests import test_utils
from tests.python.aot.solvers.aot_device_csr_system_probe import PLANS, check, frames, shapes, storage


CAPS = ("spirv_has_float64", "spirv_has_int64")


def require_double():
    if ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not all(caps.get(key) for key in CAPS):
            pytest.skip("Vulkan f64 arrays need shaderFloat64 and shaderInt64")


def snapshot(arrays):
    return {k: v.to_numpy().tobytes() for k, v in arrays.items()}


def buffers(name, dtype):
    if name == "system":
        return example.buffers(getattr(ti, dtype))
    layout = shapes(name)
    keys = "ce" if name == "boundary" else "abc"
    extents = {p: ti.DeviceExtent(layout[p + "v"][0]) for p in keys}
    a = {"s" + p: extents[p].state for p in keys}
    a.update({k: ti.ndarray(getattr(ti, storage(k, dtype)[0]), shape) for k, shape in layout.items() if k not in a})
    return a, extents


def apply(name, a, extents, builder=None):
    if name == "system":
        return example.apply(a, extents, builder)
    ops = ti.linalg if builder is None else builder
    c = a["cr"], a["cj"], a["cv"]
    if name == "boundary":
        ops.device_csr_eliminate(
            c, a["rhs"], a["fixed"], a["given"], (a["er"], a["ej"], a["ev"]), a["corrected"], a["eliminated"],
            source_extent=extents["c"], extent=extents["e"], upstream_status=a["prior"],
        )
    else:
        ops.device_csr_combine(
            (a["ar"], a["aj"], a["av"]), (a["br"], a["bj"], a["bv"]), a["coeff"], c, a["combined"],
            left_extent=extents["a"], right_extent=extents["b"], extent=extents["c"],
            cols=4, left_status=a["prior"], right_status=a["other"],
        )


@pytest.mark.parametrize("dtype", ["f32", "f64"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_csr_system(tmp_path, dtype):
    if dtype == "f64":
        require_double()
    path = tmp_path / "system.tcm"
    caps = list(CAPS) if ti.cfg.arch == ti.vulkan and dtype == "f64" else []
    module = ti.aot.Module(caps=caps)
    retained = []
    for name in PLANS:
        a, extents = buffers(name, dtype)
        assert {k: v.shape for k, v in a.items()} == shapes(name)
        for buf in a.values():
            buf.fill(42)
        before = snapshot(a)
        builder = ti.graph.GraphBuilder()
        apply(name, a, extents, builder)
        with closing(builder.compile()) as graph:
            bound = graph.bind({})
            module.add_execution_plan(name, graph, source_bindings=a)
            assert snapshot(a) == before
            for direct in (True, False):
                for label, inputs, codes in frames(name, dtype):
                    for k, values in inputs.items():
                        dt = {"i32": np.int32, "f32": np.float32, "f64": np.float64}[storage(k, dtype)[0]]
                        a[k].from_numpy(np.array(values, dtype=dt).reshape(a[k].shape))
                    saved = snapshot({k: a[k] for k in inputs})
                    if direct:
                        apply(name, a, extents)
                        ti.sync()
                    else:
                        graph.submit(bound).wait()
                    assert saved == snapshot({k: a[k] for k in inputs})
                    check(name, label, dtype, {k: v.to_numpy().ravel().tolist() for k, v in a.items()}, codes)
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
    probe = Path(__file__).with_name("aot_device_csr_system_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(path), dtype, "all"],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr


@test_utils.test(arch=ti.vulkan, default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_device_csr_system_double_capabilities():
    require_double()
    arrays, extents = example.buffers(ti.f64)
    for buf in arrays.values():
        buf.fill(42)
    before = snapshot(arrays)
    with closing(example.build_graph(arrays, extents)) as graph:
        for cap in CAPS:
            with pytest.raises(RuntimeError, match="not supported|requires|capabilit"):
                ti.aot.Module(caps=[cap]).add_execution_plan("missing", graph, source_bindings=arrays)
        assert snapshot(arrays) == before
        ti.aot.Module(caps=list(CAPS)).add_execution_plan("valid", graph, source_bindings=arrays)
