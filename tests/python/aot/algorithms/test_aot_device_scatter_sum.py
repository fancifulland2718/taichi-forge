"""Deploy scatter sums and consume velocities without a compiler."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph.device_scatter_sum import run
from tests import test_utils
from tests.python.aot.algorithms.aot_device_scatter_sum_probe import FRAMES, check_frame


def _export(path, types, caps):
    records, targets, summed = ti.DeviceExtent(4), ti.DeviceExtent(3), ti.DeviceExtent(3)
    fixed = dict(
        src0=ti.ndarray(types[0], 4), src1=ti.ndarray(types[1], 4), indices=ti.ndarray(ti.i32, 4),
        dst0=ti.ndarray(types[0], 3), dst1=ti.ndarray(types[1], 3), status=ti.ndarray(ti.i32, 1),
        m=records.state, n=targets.state, summed=summed.state,
    )
    builder = ti.graph.GraphBuilder().device_scatter_sum(
        (fixed["src0"], fixed["src1"]), fixed["indices"], (fixed["dst0"], fixed["dst1"]),
        summed, fixed["status"], contribution_extent=records, target_extent=targets,
    )
    with closing(builder.compile()) as graph:
        module = ti.aot.Module(caps=caps)
        module.add_execution_plan("direct", graph, source_bindings=fixed)
        module.archive(str(path))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_scatter_sum_and_sample_velocity(tmp_path):
    arch = ti.cfg.arch.name
    paths = [tmp_path / "transfer.tcm", tmp_path / "direct.tcm"]
    frames = run(paths[0])
    assert tuple(counts for counts, _, _ in frames) == FRAMES
    for counts, data, _ in frames:
        check_frame(counts, data)
    _export(paths[1], (ti.i32, ti.f32), [])
    caps = ["spirv_has_int64", "spirv_has_float64"] if ti.cfg.arch == ti.vulkan else []
    if not caps or all(ti.lang.impl.get_runtime().prog.get_device_caps().get(cap) for cap in caps):
        paths.append(tmp_path / "wide.tcm")
        _export(paths[-1], (ti.u64, ti.f64), caps)
    ti.reset()
    probe = Path(__file__).with_name("aot_device_scatter_sum_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, *map(str, paths)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
    assert "direct {" in result.stdout
    if len(paths) == 3:
        assert "wide {" in result.stdout
