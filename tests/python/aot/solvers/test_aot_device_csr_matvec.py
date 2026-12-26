"""Replay changing CSR rows and an independent transpose in a separate Runtime process."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph.device_csr_matvec import run
from tests import test_utils
from tests.python.aot.solvers.aot_device_csr_matvec_probe import check_frame


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_csr_matvec_products(tmp_path):
    arch = ti.cfg.arch.name
    archive = tmp_path / "products.tcm"
    for frames in (run(eager=True), run(archive)):
        assert [f[0] for f in frames] == ["full", "changed", "bad_column", "overflow", "bad_vector", "recover", "empty"]
        for name, data, _ in frames:
            check_frame(name, data)

    direct = tmp_path / "transpose.tcm"
    nnz = ti.DeviceExtent(5)
    fixed = dict(
        row_offsets=ti.ndarray(ti.i32, 3),
        column_indices=ti.ndarray(ti.i32, 5),
        values=ti.ndarray(ti.f32, 5),
        x=ti.ndarray(ti.f32, 2),
        out=ti.ndarray(ti.f32, 3),
        status=ti.ndarray(ti.i32, 1),
    )
    builder = ti.graph.GraphBuilder().device_csr_transpose_matvec(**fixed, extent=nnz)
    with closing(builder.compile()) as graph:
        module = ti.aot.Module()
        module.add_execution_plan("transpose", graph, source_bindings=dict(fixed, state=nnz.state))
        module.archive(str(direct))
    ti.reset()
    probe = Path(__file__).with_name("aot_device_csr_matvec_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(archive), str(direct)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
