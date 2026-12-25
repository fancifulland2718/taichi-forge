"""Export the bound-graph example for independent Runtime consumption."""

import json
import os
from pathlib import Path
import subprocess
import sys

import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph import texture_grad
from tests import test_utils


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_aot_graph_image_sample_grad(tmp_path):
    arch = ti.cfg.arch.name
    cuda = arch == "cuda"
    module = ti.aot.Module()
    graph = texture_grad.build_graph()
    # The Vulkan gradient path does not require the optional anisotropy feature.
    for ratio in ((1, 8) if cuda else (1,)):
        texture = ti.Texture(
            ti.Format.r32f,
            texture_grad.SHAPE,
            mip_levels=texture_grad.LEVELS,
            sampler=ti.hardware.sampling.SamplerConfig(max_anisotropy=ratio),
        )
        plan = module.add_execution_plan(
            f"sample_grad_{ratio}",
            graph,
            source_bindings=dict(image=texture),
            resource_bindings={texture: {f"pixels_{i}": f"seed{i}" for i in range(texture.mip_levels)}},
        )
        document = json.loads(plan.to_json())
        (initial,) = document["initialization"]
        assert (initial["provider"], initial["operation"]) == ("image", "upload_mips")
        producer, transfer, consumer = document["operations"]
        assert producer["kind"] == consumer["kind"] == "kernel"
        assert transfer["operation"] == ("update_region" if cuda else "buffer_to_image")
        assert transfer["bindings"]["image"] == initial["bindings"]["image"]
    graph.close()

    artifact = tmp_path / "sample-grad.tcm"
    module.archive(str(artifact))
    ti.reset()
    result = subprocess.run(
        [sys.executable, "-S", str(Path(__file__).with_name("aot_image_grad_probe.py")), arch, str(artifact)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Validation Error" not in result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
