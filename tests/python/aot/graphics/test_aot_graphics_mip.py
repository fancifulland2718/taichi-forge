"""One changing Vulkan mip preview, from Graph bindings through standalone AOT."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph.graphics_mip import run
from tests import test_utils


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_graphics_mip_replay_and_export(tmp_path):
    if not ti.hardware.graphics.is_available():
        pytest.skip("Vulkan graphics commands are unavailable")
    archive = tmp_path / "preview.tcm"
    frames = run(archive)
    red, green = [1, 0, 0, 1], [0, 1, 0, 1]
    for (pixels, paths), color, base in zip(frames, (red, green, red, green), (0.2, 0.2, 0.8, 0.2), strict=True):
        assert paths[:2] == ("native_dispatch", "native_dispatch")
        expected = [color, [0, 0, 0, 1], [0, 0, 1, 1], [base] * 4, [0.6] * 4]
        np.testing.assert_allclose(pixels, expected, atol=1e-6)
    ti.reset()
    probe = Path(__file__).with_name("aot_graphics_mip_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), str(archive)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
