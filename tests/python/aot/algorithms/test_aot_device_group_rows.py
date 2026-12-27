"""Verify moving voxel pools and integer keys with independent ordinary, Graph and Runtime submissions."""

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
from taichi_forge.examples.graph import voxel_pool as example
from tests import test_utils
from tests.python.aot.algorithms.aot_device_group_rows_probe import PLANS, check, frames, shapes, storage


def buffers(name):
    if not name.startswith("keys"):
        return example.buffers(PLANS[name] - 1)
    extents = ti.DeviceExtent(6), ti.DeviceExtent(4), ti.DeviceExtent(5)
    a = dict(zip(("state", "group_state", "member_state"), (e.state for e in extents)))
    a.update({k: ti.ndarray(ti.i32, shape) for k, shape in shapes(name).items() if k not in a})
    return a, extents


def apply(name, a, extents, builder=None):
    if not name.startswith("keys"):
        return example.apply(a, extents, builder, radius=0.75 if name == "pool" else 1 + 2**-25)
    ops = ti.algorithms if builder is None else builder
    ops.device_group_rows(
        a["keys"], a["unique"], a["offsets"], a["members"], a["inverse"], a["grouped"],
        extent=extents[0], group_extent=extents[1], member_extent=extents[2], upstream_status=a["prior"],
    )


def snapshot(arrays):
    return {k: v.to_numpy().tobytes() for k, v in arrays.items()}


def exercise(path, names, caps):
    module = ti.aot.Module(caps=caps)
    retained = []
    for name in names:
        a, extents = buffers(name)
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
                for label, inputs, code in frames(name):
                    for k, values in inputs.items():
                        dt = {"i32": np.int32, "f32": np.float32}[storage(k)[0]]
                        a[k].from_numpy(np.array(values, dtype=dt).reshape(a[k].shape))
                    saved = snapshot({k: a[k] for k in inputs})
                    if direct:
                        apply(name, a, extents)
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
            assert required.intersection(("spirv_has_float64", "spirv_has_int64")) == set(caps)
    arch = ti.cfg.arch.name
    ti.reset()
    probe = Path(__file__).with_name("aot_device_group_rows_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(path), ",".join(names)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_integer_rows(tmp_path):
    exercise(tmp_path / "keys.tcm", ("keys3", "keys4"), [])


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_voxel_pool(tmp_path):
    caps = []
    if ti.cfg.arch == ti.vulkan:
        if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_float64"):
            pytest.skip("Voxel coordinates require shaderFloat64")
        caps = ["spirv_has_float64"]
        arrays, extents = example.buffers()
        with closing(example.build_graph(arrays, extents)) as graph:
            with pytest.raises(RuntimeError, match="not supported|requires|capabilit"):
                ti.aot.Module(caps=[]).add_execution_plan("missing", graph, source_bindings=arrays)
    exercise(tmp_path / "pool.tcm", ("pool", "volume"), caps)
