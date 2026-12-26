"""Check eager, retained graph and standalone FFT execution with changing inputs."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph.device_fft import run
from tests import test_utils
from tests.python.aot.libraries.aot_device_fft_probe import check_frame


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_fft_export(tmp_path):
    arch = ti.cfg.arch.name
    archive = tmp_path / "filter.tcm"
    for frames in (run(eager=True), run(archive)):
        assert [f[0] for f in frames] == ["pulse", "wrap", "retune"]
        for name, data, _ in frames:
            check_frame(name, {key: a.ravel().tolist() for key, a in data.items()})

    direct = tmp_path / "direct.tcm"
    a = {key: ti.ndarray(ti.f32, (2, 8, 2)) for key in ("src", "bins", "dst", "workspace")}
    builder = ti.graph.GraphBuilder()
    builder.device_fft(a["src"], a["bins"], a["workspace"])
    builder.device_fft(a["bins"], a["dst"], a["workspace"], direction="inverse")
    with closing(builder.compile()) as graph:
        module = ti.aot.Module()
        module.add_execution_plan("complex_pair", graph, source_bindings=a)
        module.archive(str(direct))
    ti.reset()
    probe = Path(__file__).with_name("aot_device_fft_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(archive), str(direct)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
