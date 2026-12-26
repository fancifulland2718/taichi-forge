"""Record allocation and recovery across device Graph and isolated Runtime replay."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph.device_segmented_scan import run
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_scan_and_emit_records(tmp_path):
    arch = ti.cfg.arch.name
    archive = tmp_path / "allocate.tcm"
    frames = run(archive)
    assert [f[0] for f in frames] == ["full", "short", "empty", "too_many", "overflow", "recovered"]
    assert [f[6] for f in frames] == [0, 0, 0, 4, 1, 0]
    for name, order, starts, totals, records, sums, status, state, _ in frames:
        wanted = [1, 4, 0, 2, 3] if name not in ("short", "empty") else [3, 0, 2] if name == "short" else []
        np.testing.assert_array_equal(order, wanted)
        np.testing.assert_array_equal(state, [len(wanted), int(name == "overflow")])
        expected = [[], [], [], []]
        positions = [0] * len(wanted)
        if name in ("full", "recovered"):
            positions = [0, 1, 0, 2, 0]
            expected = [[305, 409, 409], [101, 101, 208, 208, 208], [502] * 4, []]
        elif name == "short":
            positions = [0, 0, 2]
            expected = [[], [], [502] * 4, [101, 101, 208, 208, 208]]
        np.testing.assert_array_equal(starts, positions)
        np.testing.assert_array_equal(totals, list(map(len, expected)))
        np.testing.assert_array_equal(records, [row + [-1] * (5 - len(row)) for row in expected])
        np.testing.assert_array_equal(sums, list(map(sum, expected)))

    direct = tmp_path / "inclusive.tcm"
    extent = ti.DeviceExtent(4)
    fixed = dict(
        values=ti.ndarray(ti.u32, 4),
        offsets=ti.ndarray(ti.i32, 4),
        output=ti.ndarray(ti.u32, 4),
        totals=ti.ndarray(ti.u32, 3),
        status=ti.ndarray(ti.i32, 1),
    )
    builder = ti.graph.GraphBuilder().device_segmented_scan(**fixed, extent=extent, inclusive=True)
    with closing(builder.compile()) as graph:
        module = ti.aot.Module()
        module.add_execution_plan("inclusive", graph, source_bindings=dict(fixed, state=extent.state))
        module.archive(str(direct))
    ti.reset()
    probe = Path(__file__).with_name("aot_device_segmented_scan_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(archive), str(direct)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
