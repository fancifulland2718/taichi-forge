"""Replay changing CSR rows and standalone forward and transpose products in a separate Runtime process."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph.device_csr_matvec import run
from tests import test_utils
from tests.python.aot.solvers.aot_device_csr_matvec_probe import CAPACITY, FORWARD, check_frame, exercise_forward


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_csr_matvec_products(tmp_path):
    arch = ti.cfg.arch.name
    archive = tmp_path / "products.tcm"
    for frames in (run(eager=True), run(archive)):
        assert [f[0] for f in frames] == ["full", "changed", "bad_column", "overflow", "bad_vector", "recover", "empty"]
        for name, data, _ in frames:
            check_frame(name, data)

    direct = tmp_path / "products_direct.tcm"
    module = ti.aot.Module()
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
        module.add_execution_plan("transpose", graph, source_bindings=dict(fixed, state=nnz.state))

    extent = ti.DeviceExtent(CAPACITY)
    arrays = {key: ti.ndarray(getattr(ti, dtype), n) for key, (dtype, n) in FORWARD.items() if key != "state"}
    args = dict(arrays, extent=extent)
    buffers = dict(arrays, state=extent.state)

    def write(key, data):
        buffers[key].from_numpy(np.asarray(data))

    def read(key):
        return buffers[key].to_numpy().tolist()

    exercise_forward(write, lambda: ti.linalg.device_csr_matvec(**args), read)
    with closing(ti.graph.GraphBuilder().device_csr_matvec(**args).compile()) as graph:
        bound = graph.bind({})
        exercise_forward(write, lambda: graph.submit(bound).wait(), read)
        module.add_execution_plan("forward", graph, source_bindings=buffers)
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
