"""First-use generation, fixed binding replay and standalone consumption."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph.texture_mip_generation import run, sample
from tests import test_utils


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_filtered_mips_cpu_graph_and_standalone(tmp_path):
    archive = tmp_path / "filtered.tcm"
    for (row, _), sign in zip(run(archive, filtered=True), (1, -1, 1), strict=True):
        np.testing.assert_array_equal(row[:3], [0, sign * 3, sign * 1.5])
        np.testing.assert_allclose(row[3], sign * 2.625, atol=1e-5, rtol=0)
    ti.reset()
    _probe("cpu", archive)


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_generate_mips_graph_and_standalone(tmp_path):
    arch = ti.cfg.arch.name
    archive = tmp_path / "heights.tcm"
    for (row, _), value in zip(run(archive), (5, 9), strict=True):
        np.testing.assert_array_equal(row, [1, value, 1, value, (1 + value) / 2])

    # A level-1 update requires existing contents. Export a second plan with
    # a one-time seed, then change only the update buffer between submissions.
    arg, kind = ti.graph.Arg, ti.graph.ArgKind
    image = ti.Texture(ti.Format.r32f, (8, 4), mip_levels=4)
    symbol = arg(kind.TEXTURE, "image", ndim=2)
    transfers = ti.hardware.image
    if arch == "cuda":
        update = transfers.CudaBufferToImageRecording(source="middle", destination="image", mip_level=1)
    else:
        update = transfers.VulkanBufferToImageRecording(
            source="middle", destination="image", image_region=transfers.VulkanImageRegion(mip_level=1)
        )
    builder = ti.graph.GraphBuilder()
    builder.append_native(update, admission="auto")
    builder.generate_mips(symbol, shape=image.shape, mip_levels=4, source_level=1)
    builder.dispatch(sample, symbol, arg(kind.NDARRAY, "output", ti.f32, ndim=1))
    suffix = tmp_path / "suffix.tcm"
    with closing(builder.compile()) as graph:
        module = ti.aot.Module()
        module.add_execution_plan(
            "refresh",
            graph,
            source_bindings={"image": image},
            resource_bindings={image: {f"pixels_{i}": f"seed{i}" for i in range(4)}},
        )
        module.archive(str(suffix))
        base = ti.ndarray(ti.f32, image.shape)
        base.fill(17.0)
        image.generate_mips(base)
        middle = ti.ndarray(ti.f32, image.mip_shape(1))
        output = ti.ndarray(ti.f32, 5)
        bound = graph.bind(dict(middle=middle, image=image, output=output))
        for value in (5.0, 9.0):
            middle.fill(value)
            graph.submit(bound).wait()
            np.testing.assert_array_equal(output.to_numpy(), [17, 17, value, value, value])
    ti.reset()
    _probe(arch, archive, suffix)


def _probe(arch, *archives):
    probe = Path(__file__).with_name("aot_mip_generation_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, *map(str, archives)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
