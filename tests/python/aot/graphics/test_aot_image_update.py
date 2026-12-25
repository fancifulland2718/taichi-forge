"""Export a kernel-produced mip update followed by sampling of the same image."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import taichi_forge as ti
import taichi_forge_runtime
from tests import test_utils
from tests.python.aot.graphics.aot_image_update_probe import SHAPES, UPDATES
from tests.python.aot.graph.test_aot_binding_recipe_export import selected


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_aot_graph_image_update(tmp_path):
    arch = ti.cfg.arch.name
    cuda = arch == "cuda"
    width, height = SHAPES[1]
    count = width * height

    @ti.kernel
    def produce(stamp: ti.types.ndarray(ti.f32, 1), pixels: ti.types.ndarray(ti.f32, 2)):
        for i, j in pixels:
            if ti.static(cuda):
                pixels[i, j] = stamp[0] + 100 * i + j
            else:
                # Vulkan consumes packed texel bytes with x varying fastest.
                pixels[i, j] = stamp[0] + 100 * j + i

    @ti.kernel
    def sample(image: ti.types.texture(2), output: ti.types.ndarray(ti.f32, 1)):
        for i in range(count):
            output[i] = image.fetch(ti.Vector([i % width, i // width]), 1).x
        output[count] = image.sample_lod(ti.Vector([0.5625, 0.625]), 1.0).x
        output[count + 1] = image.fetch(ti.Vector([2, 1]), 0).x
        output[count + 2] = image.fetch(ti.Vector([1, 1]), 2).x
        output[count + 3] = image.fetch(ti.Vector([0, 0]), 3).x
        output[count + 4] = image.sample_lod(ti.Vector([0.5625, 0.625]), 1.5).x

    module = ti.aot.Module()
    texture = ti.Texture(
        ti.Format.r32f,
        SHAPES[0],
        mip_levels=len(SHAPES),
        sampler=ti.hardware.sampling.SamplerConfig(min_filter="nearest", mag_filter="nearest", mip_filter="linear"),
    )
    seeds = {f"pixels_{level}": f"seed{level}" for level in range(len(SHAPES))}
    image = ti.hardware.image
    cases = dict(UPDATES)
    if cuda:
        cases["selected"] = UPDATES["rectangle"]
    for name, (offset, extent) in cases.items():
        builder = ti.graph.GraphBuilder()
        stamp = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "stamp", ti.f32, ndim=1)
        pixels = builder.private_ndarray("pixels", ti.f32, extent if cuda else extent[::-1])
        builder.dispatch(produce, stamp, pixels)
        region = dict(mip_level=1, offset=offset, extent=extent)
        if cuda:
            recording = image.CudaBufferToImageRecording(source="pixels", destination="image", **region)
        else:
            recording = image.VulkanBufferToImageRecording(
                source="pixels", destination="image", image_region=image.VulkanImageRegion(**region)
            )
        builder.append_native(recording, admission="auto")
        builder.dispatch(
            sample,
            ti.graph.Arg(ti.graph.ArgKind.TEXTURE, "image", ndim=2),
            ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "output", ti.f32, ndim=1),
        )
        sources = dict(image=texture)
        if name == "selected":
            with selected(builder.freeze()) as graph:
                module.add_execution_plan(name, graph, source_bindings=sources, resource_bindings={texture: seeds})
            continue
        graph = builder.compile()
        # Even overwriting all of level 1 leaves the other levels uninitialized.
        with pytest.raises(ti.TaichiRuntimeError, match="resource_bindings"):
            module.add_execution_plan(name + "_unseeded", graph, source_bindings=sources)
        plan = module.add_execution_plan(name, graph, source_bindings=sources, resource_bindings={texture: seeds})
        graph.close()
        document = json.loads(plan.to_json())
        (initial,) = document["initialization"]
        assert (initial["provider"], initial["operation"]) == ("image", "upload_mips")
        producer, update, consumer = document["operations"]
        assert producer["kind"] == consumer["kind"] == "kernel"
        assert update["provider"] == "image"
        assert update["operation"] == ("update_region" if cuda else "buffer_to_image")
        assert update["bindings"]["image"] == initial["bindings"]["image"]
    artifact = tmp_path / "image-update.tcm"
    module.archive(str(artifact))
    ti.reset()
    result = subprocess.run(
        [sys.executable, "-S", str(Path(__file__).with_name("aot_image_update_probe.py")), arch, str(artifact)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Validation Error" not in result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
