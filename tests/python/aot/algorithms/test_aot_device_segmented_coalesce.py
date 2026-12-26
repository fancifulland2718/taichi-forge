"""Replay caller-owned history and directly bound floating contributions in a fresh process."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph.device_segmented_coalesce import run
from tests import test_utils
from tests.python.aot.algorithms.aot_device_segmented_coalesce_probe import check_frame


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_segmented_coalesce_history(tmp_path):
    arch = ti.cfg.arch.name
    archive = tmp_path / "history.tcm"
    for frames in (run(eager=True), run(archive)):
        assert [f[0] for f in frames] == [
            "full",
            "capacity",
            "overflow",
            "length",
            "offsets",
            "recover",
            "empty",
            "restart",
        ]
        for name, data, _ in frames:
            check_frame(name, data)

    direct = tmp_path / "float.tcm"
    source, output = ti.DeviceExtent(6), ti.DeviceExtent(3)
    fixed = {
        name: ti.ndarray(ti.i32, n)
        for name, n in (
            ("ids", 6),
            ("offsets", 3),
            ("unique_ids", 3),
            ("output_offsets", 3),
            ("counts", 3),
            ("inverse", 6),
            ("status", 1),
        )
    }
    fixed.update(values=ti.ndarray(ti.f32, 6), sums=ti.ndarray(ti.f32, 3))
    builder = ti.graph.GraphBuilder().device_segmented_coalesce(**fixed, extent=source, output_extent=output)
    with closing(builder.compile()) as graph:
        module = ti.aot.Module()
        module.add_execution_plan(
            "float", graph, source_bindings=dict(fixed, input_state=source.state, output_state=output.state)
        )
        module.archive(str(direct))
    ti.reset()
    probe = Path(__file__).with_name("aot_device_segmented_coalesce_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(archive), str(direct)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
