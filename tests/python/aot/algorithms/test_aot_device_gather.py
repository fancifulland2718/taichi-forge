"""Deploy two-column gather and consume the results without a compiler."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph.device_gather import run
from tests import test_utils
from tests.python.aot.algorithms.aot_device_gather_probe import check_frame


def _export(path, types, caps):
    source, selected, packed = ti.DeviceExtent(7), ti.DeviceExtent(4), ti.DeviceExtent(4)
    fixed = dict(
        ids=ti.ndarray(types[0], 7), weights=ti.ndarray(types[1], 7), indices=ti.ndarray(ti.i32, 4),
        order=ti.ndarray(types[0], 4), values=ti.ndarray(types[1], 4), status=ti.ndarray(ti.i32, 1),
        n=source.state, m=selected.state, r=packed.state,
    )
    builder = ti.graph.GraphBuilder().device_gather(
        (fixed["ids"], fixed["weights"]), fixed["indices"], (fixed["order"], fixed["values"]),
        packed, fixed["status"], source_extent=source, index_extent=selected,
    )
    with closing(builder.compile()) as graph:
        module = ti.aot.Module(caps=caps)
        module.add_execution_plan("direct", graph, source_bindings=fixed)
        module.archive(str(path))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_gather_and_select_points(tmp_path):
    arch = ti.cfg.arch.name
    paths = [tmp_path / "buckets.tcm", tmp_path / "direct.tcm"]
    frames = run(paths[0])
    assert [raw for raw, _, _ in frames] == [7, 4, 0, 9, 4]
    for raw, data, _ in frames:
        check_frame(raw, data)
    _export(paths[1], (ti.i32, ti.f32), [])
    caps = ["spirv_has_int64", "spirv_has_float64"] if ti.cfg.arch == ti.vulkan else []
    if not caps or all(ti.lang.impl.get_runtime().prog.get_device_caps().get(cap) for cap in caps):
        paths.append(tmp_path / "wide.tcm")
        _export(paths[-1], (ti.u64, ti.f64), caps)
    ti.reset()
    probe = Path(__file__).with_name("aot_device_gather_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, *map(str, paths)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
