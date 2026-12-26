"""Graph producer, keyed selection and attribute consumer across JIT and AOT."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph.keyed_extrema import run
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_keyed_point_ids(tmp_path):
    arch = ti.cfg.arch.name
    archive = tmp_path / "points.tcm"
    frames = run(archive)
    points = [101, 305, 208, 502, 409, 703, 812]
    for (name, values, indices, ids, state, _), (op, n, expected) in zip(
        frames,
        (
            ("fixed_min", 7, [4, 0, 3, -1]),
            ("fixed_min", 4, [4, -1, -1, 2]),
            ("min", 7, [4, 0, 3, -1]),
            ("min", 4, [1, -1, -1, 2]),
            ("min", 0, [-1] * 4),
            ("min", 9, [4, 0, 3, -1]),
            ("max", 7, [1, 0, 3, -1]),
            ("max", 4, [1, -1, -1, 0]),
            ("max", 0, [-1] * 4),
            ("max", 9, [1, 0, 3, -1]),
        ),
        strict=True,
    ):
        assert name == op
        data = [6, 4, 1, np.nan, -2, -99, -88] if n == 4 else [1, 4, 1, 7, -2, -99, -88]
        np.testing.assert_array_equal(indices, expected)
        np.testing.assert_array_equal(values, [data[i] if i >= 0 else np.nan for i in expected])
        np.testing.assert_array_equal(ids, [points[i] if i >= 0 else -1 for i in expected])
        np.testing.assert_array_equal(state, [min(n, 7), int(n > 7)])

    integer = tmp_path / "integer.tcm"
    extent = ti.DeviceExtent(2)
    fixed = {k: ti.ndarray(ti.i32, 2) for k in ("keys", "values", "output", "indices")}
    builder = ti.graph.GraphBuilder()
    builder.keyed_reduce(**fixed, extent=extent, op="min")
    with closing(builder.compile()) as graph:
        module = ti.aot.Module()
        module.add_execution_plan("integer", graph, source_bindings=dict(fixed, state=extent.state))
        module.archive(str(integer))
    ti.reset()
    probe = Path(__file__).with_name("aot_keyed_extrema_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(archive), str(integer)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
