"""Device producer, stable grouping and two-column consumption across JIT and AOT."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph.stable_bucket_indices import run
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_bucket_points(tmp_path):
    arch = ti.cfg.arch.name
    archive = tmp_path / "points.tcm"
    full = ([0, 2, 4, 5, 5], [1, 4, 0, 2, 3], [305, 409, 101, 208, 502], [7.25, 3, -2, 0])
    short = ([0, 0, 0, 1, 3], [3, 0, 2], [502, 101, 208], [0, 0, -2, 3])
    empty = ([0] * 5, [], [], [0] * 4)
    for frame, (name, raw, expected) in zip(
        run(archive),
        (
            ("full", 7, full),
            ("prefix", 7, full),
            ("prefix", 4, short),
            ("prefix", 0, empty),
            ("prefix", 9, full),
            ("prefix", 2, empty),
        ),
        strict=True,
    ):
        assert frame[0] == name
        for actual, wanted in zip(frame[1:5], expected, strict=True):
            np.testing.assert_array_equal(actual, wanted)
        np.testing.assert_array_equal(frame[5], [min(raw, 7), int(raw > 7)])
        np.testing.assert_array_equal(frame[6], [expected[0][-1], int(raw > 7)])

    # All five ports have the same dtype and length, so only explicit
    # disjointness constraints can reject every alias on reload.
    ports = tmp_path / "ports.tcm"
    source, target = ti.DeviceExtent(2), ti.DeviceExtent(2)
    fixed = {key: ti.ndarray(ti.i32, 2) for key in ("keys", "offsets", "indices")}
    builder = ti.graph.GraphBuilder().stable_bucket_indices(**fixed, output_extent=target, extent=source)
    with closing(builder.compile()) as graph:
        module = ti.aot.Module()
        module.add_execution_plan(
            "ports", graph, source_bindings=dict(fixed, input_state=source.state, output_state=target.state)
        )
        module.archive(str(ports))
    ti.reset()
    probe = Path(__file__).with_name("aot_stable_bucket_indices_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(archive), str(ports)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
