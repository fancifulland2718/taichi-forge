"""Complete CUDA and Vulkan mip chains survive Graph export and runtime-only use."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import taichi_forge as ti
import taichi_forge_runtime
from tests import test_utils
from tests.python.aot.graph.test_aot_binding_recipe_export import selected
from tests.python.aot.graphics.aot_image_mips_probe import SHAPES, VALUES, expected, sampler_parameters


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_aot_mip_chain_export_and_gradients(tmp_path):
    @ti.kernel
    def sample(image: ti.types.texture(num_dimensions=2), result: ti.types.ndarray(ti.f32, 1)):
        for i in range(3):
            result[i] = image.sample_lod(ti.Vector([0.5, 0.5]), ti.cast(i, ti.f32)).x
            result[i + 3] = image.fetch(ti.Vector([0, 0]), i).x
        result[6] = image.sample_lod(ti.Vector([0.5, 0.5]), 0.5).x

    @ti.kernel
    def clear(
        dresult: ti.types.ndarray(ti.f32, 1), loss: ti.types.ndarray(ti.f32, 1), dloss: ti.types.ndarray(ti.f32, 1)
    ):
        for i in dresult:
            dresult[i] = 0
        loss[0], dloss[0] = 0, 1

    @ti.kernel
    def energy(
        result: ti.types.ndarray(ti.f32, 1, needs_grad=True), loss: ti.types.ndarray(ti.f32, 1, needs_grad=True)
    ):
        for i in result:
            loss[0] += result[i] * result[i] * 0.5

    arch = ti.cfg.arch.name
    start = time.perf_counter()
    texture = ti.Texture(
        ti.Format.r32f, SHAPES[0], mip_levels=3, sampler=ti.hardware.sampling.SamplerConfig(**sampler_parameters())
    )
    for level, values in enumerate(VALUES):
        shape = SHAPES[level] if arch == "cuda" else (len(values),)
        pixels = ti.ndarray(ti.f32, shape)
        pixels.from_numpy(np.array(values, np.float32).reshape(shape))
        if arch == "cuda":
            texture.from_ndarray(pixels, mip_level=level)
        else:
            ti.hardware.image.VulkanBufferToImageRecording(
                image_region=ti.hardware.image.VulkanImageRegion(mip_level=level)
            ).execute(dict(source=pixels, destination=texture))
    output = ti.ndarray(ti.f32, 7)
    sample(texture, output)
    np.testing.assert_allclose(output.to_numpy(), expected(), atol=1e-6, rtol=0)
    module = ti.aot.Module()

    def builder(*, gradients=True):
        b = ti.graph.GraphBuilder()

        def arg(name):
            return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.f32, ndim=1)

        b.dispatch(sample, ti.graph.Arg(ti.graph.ArgKind.TEXTURE, "image", ndim=2), arg("result"))
        if not gradients:
            return b
        dloss = b.private_ndarray("dloss", ti.f32, 1)
        b.dispatch(clear, arg("dresult"), arg("loss"), dloss)
        b.dispatch(energy, arg("result"), arg("loss"))
        b.dispatch(energy.grad, arg("result"), arg("loss"))
        return b

    def export(graph, recipe, *, gradients=True):
        options = dict(source_bindings=dict(image=texture))
        if gradients:
            options["gradients"] = dict(result="dresult", loss="dloss")
        plan = module.add_execution_plan(
            recipe + "_private",
            graph,
            **options,
            resource_bindings={texture: {f"pixels_{i}": f"seed{i}" for i in range(3)}},
        )
        document = json.loads(plan.to_json())
        image = next(r for r in document["resources"] if r.get("operation") == "sampled")
        assert image["parameters"]["mip_levels"] == 3
        assert len(document["initialization"]) == 1
        assert document["initialization"][0]["operation"] == "upload_mips"
        module.add_execution_plan(recipe + "_public", graph, **options, resource_bindings={texture: "public_image"})

    graph = builder().compile()
    export(graph, "ordinary")
    graph.close()
    # CUDA binding frames materialize a JIT Graph before export. Only the
    # ordinary CUDA plan can carry the explicit AOT gradient bindings.
    with selected(builder(gradients=arch != "cuda").freeze()) as graph:
        export(graph, "selected", gradients=arch != "cuda")
    costs = dict(producer_ms=(time.perf_counter() - start) * 1000)
    artifact = tmp_path / "mips.tcm"
    module.archive(str(artifact))
    costs["artifact_bytes"] = artifact.stat().st_size
    (tmp_path / "producer.json").write_text(json.dumps(costs))
    ti.reset()
    for mode in ("standalone", "borrowed"):
        env = os.environ.copy()
        if mode == "standalone":
            # -S skips the site-packages directory of an installed runtime.
            runtime_root = Path(taichi_forge_runtime.__file__).resolve().parent.parent
            tests_root = Path(__file__).resolve().parents[4]
            env["PYTHONPATH"] = os.pathsep.join(map(str, (runtime_root, tests_root)))
        result = subprocess.run(
            [
                sys.executable,
                *(["-S"] if mode == "standalone" else []),
                str(Path(__file__).with_name("aot_image_mips_probe.py")),
                mode,
                str(artifact),
                str(tmp_path / (mode + ".json")),
                arch,
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "Validation Error" not in result.stdout + result.stderr
        assert "cleanup failed" not in result.stdout + result.stderr
