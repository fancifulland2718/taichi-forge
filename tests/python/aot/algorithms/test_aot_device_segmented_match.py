"""Replay caller-owned history and directly bound segment lists in a fresh process."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph.device_segmented_match import run
from tests import test_utils
from tests.python.aot.algorithms.aot_device_segmented_match_probe import check_frame


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_segmented_history(tmp_path):
    arch = ti.cfg.arch.name
    archive = tmp_path / "history.tcm"
    frames = run(archive)
    assert [f[0] for f in frames] == ["full", "duplicate", "overflow", "short", "empty", "new"]
    for name, data, _ in frames:
        check_frame(name, data)

    direct = tmp_path / "match.tcm"
    previous, current = ti.DeviceExtent(3), ti.DeviceExtent(4)
    fixed = {
        name: ti.ndarray(ti.i32, n)
        for name, n in (
            ("previous_ids", 3),
            ("previous_offsets", 3),
            ("current_ids", 4),
            ("current_offsets", 3),
            ("current_to_previous", 4),
            ("previous_to_current", 3),
            ("status", 1),
        )
    }
    builder = ti.graph.GraphBuilder().device_segmented_match(**fixed, previous_extent=previous, current_extent=current)
    with closing(builder.compile()) as graph:
        module = ti.aot.Module()
        module.add_execution_plan(
            "match", graph, source_bindings=dict(fixed, previous_state=previous.state, current_state=current.state)
        )
        module.archive(str(direct))
    ti.reset()
    probe = Path(__file__).with_name("aot_device_segmented_match_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(archive), str(direct)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
