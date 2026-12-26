"""AOT and JIT candidate production, arg reduction and indexed consumption."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph.extremum_location import run
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_locate_and_gather(tmp_path):
    arch = ti.cfg.arch.name
    archive = tmp_path / "points.tcm"
    frames = run(archive)
    for (op, values, indices, ids, _), (expected_op, expected_values, expected_indices, expected_ids) in zip(
        frames,
        (
            ("min", [-2, 1, np.nan, -2], [4, 1, -1, 4], [409, 305, -1, 409]),
            ("min", [1, 1, np.nan, np.nan], [2, 2, -1, -1], [208, 208, -1, -1]),
            ("max", [7, 4, np.nan, 7], [3, 0, -1, 3], [502, 101, -1, 502]),
            ("max", [6, 6, np.nan, np.nan], [1, 1, -1, -1], [305, 305, -1, -1]),
        ),
        strict=True,
    ):
        assert op == expected_op
        np.testing.assert_array_equal(values, expected_values)
        np.testing.assert_array_equal(indices, expected_indices)
        np.testing.assert_array_equal(ids, expected_ids)

    v, r, i = (ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=1) for name in ("v", "r", "i"))
    builder = ti.graph.GraphBuilder()
    builder.reduce(v, r, count=97, op="min", indices=i)
    offsets = np.array([0, 3, 3, 97], np.int32)
    layout = ti.algorithms.SegmentedLayout.from_offsets(offsets, capacity=98)
    offsets.fill(0)
    fixed = dict(data=ti.ndarray(ti.i32, 98), spans=ti.ndarray(ti.i32, 3), origins=ti.ndarray(ti.i32, 3))
    builder.segmented_reduce(fixed["data"], layout, fixed["spans"], op="min", indices=fixed["origins"])
    striped = tmp_path / "striped.tcm"
    with closing(builder.compile()) as graph:
        module = ti.aot.Module()
        module.add_execution_plan("striped", graph, source_bindings=fixed)
        module.archive(str(striped))
    ti.reset()
    probe = Path(__file__).with_name("aot_extremum_location_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(archive), str(striped)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
