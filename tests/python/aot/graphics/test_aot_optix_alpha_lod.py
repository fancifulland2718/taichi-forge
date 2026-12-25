"""An ordinary kernel and both OptiX queries must see the same updated mip."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph.optix_alpha_lod import run
from tests import test_utils
from tests.python.hardware.test_hardware_optix_alpha import _provider


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_optix_alpha_lod_graph_export(tmp_path):
    archive = tmp_path / "cutout.tcm"
    with _provider() as provider:
        if "alpha_mask_lod" not in provider.identity["supported_features"]:
            pytest.skip("OptiX adapter lacks alpha LOD")
        adapter = provider.identity["library_candidate"]
        frames = run(provider, archive)

    for (rows, _), alphas in zip(frames, ([0.2, 0.65, 0.8], [0.2] * 3, [1, 0.4, 0.2], [0.2, 0.65, 0.8])):
        np.testing.assert_allclose([row[1] for row in rows], alphas, atol=2e-5)
        for row, alpha in zip(rows, alphas):
            assert row[2:] == ((0, 1, 1) if alpha >= 0.5 else (1, 2, 0))
    ti.reset()
    probe = Path(__file__).with_name("aot_optix_alpha_lod_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), str(archive), str(adapter)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
