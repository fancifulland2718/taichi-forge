"""Verify grouped integer offset lookup and bidirectional grid transfers with independent ordinary, Graph and Runtime submissions."""

from contextlib import closing
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph import grid_lookup as example
from tests import test_utils
from tests.python.aot.algorithms.aot_device_grid_lookup_probe import PLANS, check, frames, shapes, storage


def buffers(name):
    if name == "transfer":
        return example.buffers()
    extents = ti.DeviceExtent(4), ti.DeviceExtent(5), ti.DeviceExtent(8)
    a = dict(zip(("ss", "qs", "state"), (e.state for e in extents)))
    a.update({k: ti.ndarray(getattr(ti, storage(k)[0]), shape) for k, shape in shapes(name).items() if k not in a})
    return a, extents


def apply(name, a, extents, builder=None):
    if name == "transfer":
        return example.apply(a, extents, builder)
    return example.transfer(a, *extents, a["prior"], builder)


def snapshot(arrays):
    return {k: v.to_numpy().tobytes() for k, v in arrays.items()}


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_grid_lookup(tmp_path):
    path = tmp_path / "grid.tcm"
    module = ti.aot.Module(caps=[])
    retained = []
    for name in PLANS:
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
            assert not required.intersection(("spirv_has_float64", "spirv_has_int64"))
    arch = ti.cfg.arch.name
    ti.reset()
    probe = Path(__file__).with_name("aot_device_grid_lookup_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(path), ",".join(PLANS)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
