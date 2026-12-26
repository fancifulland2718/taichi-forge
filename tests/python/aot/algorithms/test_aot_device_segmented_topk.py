"""JIT and standalone AOT selection on dynamic record groups."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph.device_segmented_topk import run
from tests import test_utils
from tests.python.aot.algorithms.aot_device_segmented_topk_probe import check_frame


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_select_and_consume_records(tmp_path):
    arch = ti.cfg.arch.name
    smallest, largest_path, direct = (tmp_path / f"{name}.tcm" for name in ("smallest", "largest", "direct"))
    for largest, path in ((False, smallest), (True, largest_path)):
        frames = run(path, largest=largest)
        assert [f[0] for f in frames] == ["full", "changed", "short", "empty", "too_many", "upstream", "recovered"]
        for name, data, _ in frames:
            check_frame(name, data, largest)

    module = ti.aot.Module()
    for dtype in (ti.i32, ti.u32):
        extent, target = ti.DeviceExtent(6), ti.DeviceExtent(4)
        fixed = dict(
            scores=ti.ndarray(dtype, 6),
            offsets=ti.ndarray(ti.i32, 3),
            indices=ti.ndarray(ti.i32, 4),
            output_offsets=ti.ndarray(ti.i32, 3),
            status=ti.ndarray(ti.i32, 1),
        )
        builder = ti.graph.GraphBuilder().device_segmented_topk(
            **fixed, extent=extent, output_extent=target, k=3, largest=True
        )
        with closing(builder.compile()) as graph:
            module.add_execution_plan(
                "topk_" + str(dtype),
                graph,
                source_bindings=dict(fixed, input_state=extent.state, output_state=target.state),
            )
    module.archive(str(direct))
    ti.reset()
    probe = Path(__file__).with_name("aot_device_segmented_topk_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(smallest), str(largest_path), str(direct)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
