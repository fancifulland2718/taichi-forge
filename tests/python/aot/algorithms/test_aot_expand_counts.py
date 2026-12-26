"""Bucket, expand, map to original points and scan the records in one Graph."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph.expand_counts import run
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_expand_and_scan_records(tmp_path):
    arch = ti.cfg.arch.name
    archive = tmp_path / "expand.tcm"
    frames = run(archive)
    assert [f[0] for f in frames] == [
        "full",
        "exact",
        "too_many",
        "short",
        "empty",
        "zero_item",
        "negative",
        "overflow",
        "recovered",
    ]
    assert [f[1]["status"][0] for f in frames] == [0, 0, 3, 0, 0, 0, 2, 1, 0]
    for name, data, _ in frames:
        error = data["status"][0]
        assert data["scan_status"] == [int(error != 0)]
        assert data["items"] == [3 if name == "short" else 0 if name == "empty" else 5, int(name == "overflow")]
        if name in ("full", "recovered"):
            assert data["counts"][:5] == [1, 2, 2, 3, 4]
            offsets, groups, sums = [0, 1, 3, 5, 8, 12], [0, 3, 8, 12, 12], [1123, 826, 2008, 0]
        elif name == "exact":
            offsets, groups, sums = [0, 1, 3, 6, 9, 13], [0, 3, 9, 13, 13], [1123, 927, 2008, 0]
            assert data["ids"] == [305, 409, 409, 101, 101, 101, 208, 208, 208, 502, 502, 502, 502]
        elif name == "short":
            offsets, groups, sums = [0, 4, 6, 9], [0, 0, 0, 4, 9], [0, 0, 2008, 826]
        elif name == "zero_item":
            offsets, groups, sums = [0, 1, 3, 3, 6, 10], [0, 3, 6, 10, 10], [1123, 624, 2008, 0]
            assert 2 not in data["sources"] and 101 not in data["ids"]
        else:
            offsets, groups, sums = [0], [0] * 5, [0] * 4
        end = offsets[-1]
        assert data["records"] == [end, int(error != 0)]
        assert data["offsets"] == offsets + [end] * (8 - len(offsets))
        assert data["record_groups"] == groups
        assert data["sums"] == sums
        for i, (lo, hi) in enumerate(zip(offsets, offsets[1:])):
            for j in range(lo, hi):
                assert data["sources"][j] == i and data["ordinals"][j] == j - lo
                assert data["ids"][j] == data["points"][data["order"][i]]
                assert data["tags"][j] == data["ids"][j] * 10 + j - lo
        for key in ("sources", "ordinals", "ids", "tags"):
            assert data[key][end:] == [-1] * (13 - end)

    direct = tmp_path / "ranges.tcm"
    source, target = ti.DeviceExtent(3), ti.DeviceExtent(2)
    fixed = dict(counts=ti.ndarray(ti.i32, 3), offsets=ti.ndarray(ti.i32, 4), status=ti.ndarray(ti.i32, 1))
    builder = ti.graph.GraphBuilder().expand_counts(**fixed, extent=source, output_extent=target)
    with closing(builder.compile()) as graph:
        module = ti.aot.Module()
        module.add_execution_plan(
            "ranges", graph, source_bindings=dict(fixed, input_state=source.state, output_state=target.state)
        )
        module.archive(str(direct))
    ti.reset()
    probe = Path(__file__).with_name("aot_expand_counts_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(archive), str(direct)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
