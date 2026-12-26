"""The same device partition feeds Graph JIT and a frontend-free Runtime."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph.device_segmented_reduce import run
from tests import test_utils
from tests.python.aot.algorithms.aot_device_segmented_reduce_probe import check_frame


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_partition_and_point_ids(tmp_path):
    arch = ti.cfg.arch.name
    archive, direct = tmp_path / "buckets.tcm", tmp_path / "min.tcm"
    frames = run(archive)
    assert [raw for raw, _, _ in frames] == [7, 4, 0, 9, 4]
    for raw, data, _ in frames:
        check_frame(raw, data)

    extent = ti.DeviceExtent(5)
    fixed = {key: ti.ndarray(ti.i32, n) for key, n in (
        ("values", 5), ("offsets", 4), ("output", 3), ("status", 1), ("indices", 3)
    )}
    builder = ti.graph.GraphBuilder().device_segmented_reduce(**fixed, extent=extent, op="min")
    with closing(builder.compile()) as graph:
        module = ti.aot.Module()
        module.add_execution_plan("min", graph, source_bindings=dict(fixed, state=extent.state))
        module.archive(str(direct))
    paths = [archive, direct]
    caps = ["spirv_has_int64", "spirv_has_float64"] if ti.cfg.arch == ti.vulkan else []
    if not caps or all(ti.lang.impl.get_runtime().prog.get_device_caps().get(cap) for cap in caps):
        extent = ti.DeviceExtent(3)
        fixed = dict(values=ti.ndarray(ti.f64, 3), offsets=ti.ndarray(ti.i32, 2),
                     output=ti.ndarray(ti.f64, 1), status=ti.ndarray(ti.i32, 1))
        builder = ti.graph.GraphBuilder().device_segmented_reduce(**fixed, extent=extent)
        with closing(builder.compile()) as graph:
            module = ti.aot.Module(caps=caps)
            module.add_execution_plan("double", graph, source_bindings=dict(fixed, state=extent.state))
            paths.append(tmp_path / "double.tcm")
            module.archive(str(paths[-1]))
    ti.reset()
    probe = Path(__file__).with_name("aot_device_segmented_reduce_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, *map(str, paths)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
