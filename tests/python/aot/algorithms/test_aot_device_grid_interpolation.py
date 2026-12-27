"""Check conservative sparse grid transfers in ordinary kernels, Graph JIT and standalone Runtime."""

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
from taichi_forge.examples.graph import sparse_grid_transfer as example
from tests import test_utils
from tests.python.aot.algorithms.aot_device_grid_interpolation_probe import PLANS, check, frames, shapes, storage


def snapshot(arrays):
    return {k: v.to_numpy().tobytes() for k, v in arrays.items()}


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_grid_interpolation(tmp_path):
    path = tmp_path / "grid.tcm"
    module = ti.aot.Module(caps=[])
    retained = []
    for name in PLANS:
        a, extents = example.buffers(*PLANS[name])
        assert {k: v.shape for k, v in a.items()} == shapes(name)
        for buf in a.values():
            buf.fill(42)
        before = snapshot(a)
        builder = ti.graph.GraphBuilder()
        example.apply(a, extents, builder, basis=name)
        with closing(builder.compile()) as graph:
            bound = graph.bind({})
            module.add_execution_plan(name, graph, source_bindings=a)
            assert snapshot(a) == before
            for direct in (True, False):
                for label, inputs, code in frames(name):
                    for k, values in inputs.items():
                        dt = {"i32": np.int32, "f32": np.float32}[storage(k)[0]]
                        a[k].from_numpy(np.asarray(values, dtype=dt).reshape(a[k].shape))
                    saved = snapshot({k: a[k] for k in inputs})
                    if label == "subnormal":
                        assert saved["fractions"] == inputs["fractions"].tobytes()
                    if direct:
                        example.apply(a, extents, basis=name)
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
    probe = Path(__file__).with_name("aot_device_grid_interpolation_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(path), ",".join(PLANS)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
