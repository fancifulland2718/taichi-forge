"""Check eager, retained graph and standalone FFT execution with changing inputs."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph.device_fft_nd import run
from tests import test_utils
from tests.python.aot.libraries.aot_device_fft_nd_probe import check_frame


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_fft_nd_export(tmp_path):
    arch = ti.cfg.arch.name
    archive = tmp_path / "filter.tcm"
    for frames in (run(eager=True), run(archive)):
        assert [f[0] for f in frames] == ["pulse", "wrap", "retune"]
        for name, data, _ in frames:
            check_frame(name, {key: a.ravel().tolist() for key, a in data.items()})

    direct = tmp_path / "direct.tcm"
    module = ti.aot.Module()
    a = {key: ti.ndarray(ti.f32, (2, 4, 8)) for key in ("signal", "result")}
    a["workspace"] = ti.ndarray(ti.f32, (2, 4, 8, 2))
    for name in ("planes", "volume", "source"):
        a[name] = ti.ndarray(ti.f32, (2, 4, 5, 2))
    builder = ti.graph.GraphBuilder()
    for rank, key in ((2, "planes"), (3, "volume")):
        builder.device_fft(a["signal"], a[key], a["workspace"], transform="r2c", spatial_rank=rank)
    builder.device_fft(a["source"], a["result"], a["workspace"], transform="c2r", output_scale=1 / 32, spatial_rank=2)
    with closing(builder.compile()) as graph:
        module.add_execution_plan("planes", graph, source_bindings=a)

    _add_complex(module, ((4, 8), (2, 4, 8)))
    _consume(module, direct, arch, archive)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_periodic_fft_export(tmp_path):
    arch = ti.cfg.arch.name
    archive = tmp_path / "plane.tcm"
    for frames in (run(eager=True, plane=True), run(archive, plane=True)):
        assert [f[0] for f in frames] == ["pulse", "wrap", "retune"]
        for name, data, _ in frames:
            check_frame(name, {key: a.ravel().tolist() for key, a in data.items()}, plane=True)

    module = ti.aot.Module()
    a = {"edge": ti.ndarray(ti.f32, (2, 5, 2))}
    builder = ti.graph.GraphBuilder()
    for n in (8, 9):
        for key in ("src", "dst", "edited"):
            a[key + str(n)] = ti.ndarray(ti.f32, (2, n))
        bins = a["bins" + str(n)] = ti.ndarray(ti.f32, (2, 5, 2))
        work = a["work" + str(n)] = ti.ndarray(ti.f32, (2, n, 2))
        builder.device_fft(a["src" + str(n)], bins, work, transform="r2c")
        builder.device_fft(bins, a["dst" + str(n)], work, transform="c2r", output_scale=1 / n)
        builder.device_fft(a["edge"], a["edited" + str(n)], work, transform="c2r", output_scale=1 / n)
    with closing(builder.compile()) as graph:
        module.add_execution_plan("parity", graph, source_bindings=a)

    a = {key: ti.ndarray(ti.f32, (2, 2, 3, 7)) for key in ("src", "dst")}
    a["bins"] = ti.ndarray(ti.f32, (2, 2, 3, 4, 2))
    a["workspace"] = ti.ndarray(ti.f32, (2, 2, 3, 7, 2))
    builder = ti.graph.GraphBuilder()
    builder.device_fft(a["src"], a["bins"], a["workspace"], transform="r2c", spatial_rank=3)
    builder.device_fft(a["bins"], a["dst"], a["workspace"], transform="c2r", spatial_rank=3, output_scale=1 / 42)
    with closing(builder.compile()) as graph:
        module.add_execution_plan("mixed", graph, source_bindings=a)
    _add_complex(module, ((5, 7), (2, 3, 7)))
    _consume(module, tmp_path / "direct.tcm", arch, archive, plane=True)


def _add_complex(module, shapes):
    for shape in shapes:
        rank = len(shape)
        a = {key: ti.ndarray(ti.f32, (2, *shape, 2)) for key in ("src", "bins", "dst", "workspace")}
        builder = ti.graph.GraphBuilder()
        builder.device_fft(a["src"], a["bins"], a["workspace"], spatial_rank=rank)
        builder.device_fft(a["bins"], a["dst"], a["workspace"], direction="inverse", spatial_rank=rank)
        with closing(builder.compile()) as graph:
            module.add_execution_plan("complex_" + str(rank), graph, source_bindings=a)


def _consume(module, direct, arch, archive, *, plane=False):
    module.archive(str(direct))
    ti.reset()
    probe = Path(__file__).with_name("aot_device_fft_nd_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(archive), str(direct)] + (["--plane"] if plane else []),
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
