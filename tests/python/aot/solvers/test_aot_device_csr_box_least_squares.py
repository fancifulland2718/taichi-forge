"""Replay dynamic bounds, warm starts and an independent cold solve."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph.device_csr_box_least_squares import run
from tests import test_utils
from tests.python.aot.solvers.aot_device_csr_box_least_squares_probe import check_frame


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_csr_box_least_squares(tmp_path):
    arch = ti.cfg.arch.name
    archive = tmp_path / "channels.tcm"
    for frames in (run(eager=True), run(archive)):
        assert [f[0] for f in frames] == [
            "free",
            "clipped",
            "tight",
            "locked",
            "limited",
            "invalid",
            "overflow",
            "released",
            "fixed",
            "changed",
            "empty",
        ]
        for name, data, _ in frames:
            check_frame(name, data)

    direct = tmp_path / "direct.tcm"
    nnz = ti.DeviceExtent(5)
    fixed = dict(
        row_offsets=ti.ndarray(ti.i32, 4),
        column_indices=ti.ndarray(ti.i32, 5),
        values=ti.ndarray(ti.f32, 5),
        b=ti.ndarray(ti.f32, 3),
        weights=ti.ndarray(ti.f32, 3),
        x=ti.ndarray(ti.f32, 2),
        gradient=ti.ndarray(ti.f32, 2),
        lower=ti.ndarray(ti.f32, 2),
        upper=ti.ndarray(ti.f32, 2),
        scale=ti.ndarray(ti.f32, 2),
        error=ti.ndarray(ti.f32, 1),
        limit=ti.ndarray(ti.i32, 1),
        status=ti.ndarray(ti.i32, 1),
        iterations=ti.ndarray(ti.i32, 1),
    )
    builder = ti.graph.GraphBuilder().device_csr_box_least_squares(**fixed, extent=nnz, mu=2.0)
    with closing(builder.compile()) as graph:
        module = ti.aot.Module()
        module.add_execution_plan("direct", graph, source_bindings=dict(fixed, state=nnz.state))
        module.archive(str(direct))
    ti.reset()
    probe = Path(__file__).with_name("aot_device_csr_box_least_squares_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(archive), str(direct)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
