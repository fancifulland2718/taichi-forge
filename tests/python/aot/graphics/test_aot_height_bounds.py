"""First-use, repeated generation and suffix refresh of paired pyramids."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph.height_bounds import run
from tests import test_utils


@ti.kernel
def _inspect(lower: ti.types.texture(2), upper: ti.types.texture(2), output: ti.types.ndarray(ti.f32, 1)):
    for i in range(2):
        output[i * 2] = lower.fetch(ti.Vector([0, 0]), i * 3).x
        output[i * 2 + 1] = upper.fetch(ti.Vector([0, 0]), i * 3).x


def _refresh(arch, path):
    arg, kind = ti.graph.Arg, ti.graph.ArgKind
    builder = ti.graph.GraphBuilder()
    images = {name: ti.Texture(ti.Format.r32f, (11, 5), mip_levels=4) for name in ("lower", "upper")}
    lower, upper = (arg(kind.TEXTURE, name, ndim=2) for name in images)
    transfers = ti.hardware.image
    # CPU uploads level one through from_ndarray between JIT submissions.
    for name in (() if arch == "cpu" else images):
        if arch == "cuda":
            update = transfers.CudaBufferToImageRecording(source="middle", destination=name, mip_level=1)
        else:
            update = transfers.VulkanBufferToImageRecording(
                source="middle", destination=name, image_region=transfers.VulkanImageRegion(mip_level=1)
            )
        builder.append_native(update, admission="auto")
    builder.generate_height_bounds(lower, upper, shape=(11, 5), mip_levels=4, source_level=1)
    builder.dispatch(_inspect, lower, upper, arg(kind.NDARRAY, "output", ti.f32, ndim=1))
    with closing(builder.compile()) as graph:
        module = ti.aot.Module()
        module.add_execution_plan(
            "refresh",
            graph,
            source_bindings=images,
            resource_bindings={
                image: {f"pixels_{i}": f"{name}_{i}" for i in range(4)} for name, image in images.items()
            },
        )
        module.archive(str(path))
        base = ti.ndarray(ti.f32, (11, 5))
        base.fill(17.0)
        images["lower"].generate_mips(base, reduction="min")
        images["upper"].generate_mips(base, reduction="max")
        middle = ti.ndarray(ti.f32, (5, 2))
        output = ti.ndarray(ti.f32, 4)
        inputs = dict(output=output, **images)
        if arch != "cpu":
            inputs["middle"] = middle
        bound = graph.bind(inputs)
        for value in (9, -5):
            middle.from_numpy(np.array([2] * 9 + [value], np.float32).reshape(5, 2))
            if arch == "cpu":
                for image in images.values():
                    image.from_ndarray(middle, mip_level=1)
            graph.submit(bound).wait()
            np.testing.assert_array_equal(output.to_numpy(), [17, 17, min(2, value), max(2, value)])


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_height_bounds_graph_and_standalone(tmp_path):
    arch = "cpu" if ti.cfg.arch == ti.cpu else ti.cfg.arch.name
    archive = tmp_path / "bounds.tcm"
    first, second, unknown, again = run(archive, corners=(9.0, -5.0, float("nan"), 9.0))
    np.testing.assert_array_equal(unknown[0][1], [-np.inf, np.inf, 0])
    np.testing.assert_array_equal(again[0], first[0])
    np.testing.assert_array_equal(first[0], [[-3, 2, 1], [2, 9, 0], [-3, 9, 0], [-3, 9, 0], [2, 2, 1]])
    np.testing.assert_array_equal(second[0], [[-3, 2, 1], [-5, 2, 1], [-5, 2, 1], [-5, 2, 1], [2, 2, 1]])
    refresh = tmp_path / "refresh.tcm"
    _refresh(arch, refresh)
    ti.reset()
    probe = Path(__file__).with_name("aot_height_bounds_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(archive), str(refresh)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
