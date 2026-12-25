"""Export a CUDA Graph with device-selected, differently sized mip chains."""

import json
from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import pytest
import taichi_forge as ti
import taichi_forge_runtime
from tests import test_utils
from tests.python.aot.graphics.aot_optix_probe import read


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_cuda_collection_borrowed_mips_and_retirement(tmp_path):
    @ti.kernel
    def fetch(table: ti.types.texture_collection(2, 2), result: ti.types.ndarray(ti.f32, 1)):
        for i in result:
            result[i] = table[i].fetch(ti.Vector([0, 0]), 1).x

    module = ti.aot.Module()
    module.add_kernel(fetch)
    artifact = tmp_path / "borrowed-collection.tcm"
    module.archive(str(artifact))

    image = ti.Texture(ti.Format.r32f, (8, 4), mip_levels=2)
    other = ti.Texture(ti.Format.r32f, (4, 4), mip_levels=2)

    def upload(target, level, value):
        src = ti.ndarray(ti.f32, target.mip_shape(level))
        src.fill(value)
        target.from_ndarray(src, mip_level=level)

    upload(image, 0, 10)
    upload(other, 0, 20)
    upload(other, 1, 21)
    with ti.aot.borrow_runtime() as runtime:
        kernel = runtime.load_module(artifact).kernel("fetch")
        with (
            runtime.import_texture(image) as a,
            runtime.import_texture(other) as b,
            closing(runtime.ndarray("f32", (2,))) as result,
        ):

            def table(left, right):
                return runtime.native_resource(
                    "image",
                    "collection",
                    parameters=dict(dimensions=2, image_count=2),
                    bindings=dict(image_0=left, image_1=right),
                )

            with table(a, b) as original, table(b, a) as swapped:
                with pytest.raises(RuntimeError, match="all mip levels"):
                    kernel.prepare(original, result)
                upload(image, 1, 11)
                with kernel.prepare(original, result) as old, kernel.prepare(swapped, result) as new:
                    old()
                    assert read(result) == [11, 21]
                    upload(image, 1, 12)
                    image._delete_runtime_texture()
                    new()
                    assert read(result) == [21, 12]
                    old()
                    assert read(result) == [12, 21]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_aot_cuda_texture_collection_graph(tmp_path):
    @ti.kernel
    def select(phase: ti.types.ndarray(ti.i32, 1), slots: ti.types.ndarray(ti.i32, 1)):
        for i in slots:
            slots[i] = (i + phase[0]) % 3

    @ti.kernel
    def sample(
        table: ti.types.texture_collection(ndim=2, capacity=3),
        slots: ti.types.ndarray(ti.i32, 1),
        footprint: ti.types.ndarray(ti.f32, 1),
        output: ti.types.ndarray(ti.f32, 2),
    ):
        for i in slots:
            index = slots[i]
            uv = ti.Vector([19.0 / 32.0, 11.0 / 16.0])
            dx = ti.Vector([0.0, footprint[0] / 8.0])
            dy = ti.Vector([footprint[0] / 16.0, 0.0])
            output[i, 0] = table[index].fetch(ti.Vector([1, 1]), 1).x
            output[i, 1] = table[index].sample_lod(uv, 1.0).x
            output[i, 2] = table[index].sample_grad(uv, dx, dy).x

    sampler = ti.hardware.sampling.SamplerConfig(min_filter="nearest", mag_filter="nearest")
    large = ti.Texture(ti.Format.r32f, (16, 8), mip_levels=3, sampler=sampler)
    small = ti.Texture(ti.Format.r32f, (8, 4), mip_levels=2, sampler=sampler)
    table = ti.TextureCollection([large, small, large])
    builder = ti.graph.GraphBuilder()
    slots = builder.private_ndarray("slots", ti.i32, 6)
    builder.dispatch(select, ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "phase", ti.i32, ndim=1), slots)
    builder.dispatch(
        sample,
        ti.graph.Arg(ti.graph.ArgKind.TEXTURE_COLLECTION, "table", ndim=2, capacity=3),
        slots,
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "footprint", ti.f32, ndim=1),
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "output", ti.f32, ndim=2),
    )
    graph = builder.compile()
    module = ti.aot.Module()
    wrong = ti.TextureCollection([large, small])
    with pytest.raises(ti.TaichiRuntimeError, match="capacity"):
        module.add_execution_plan("wrong_capacity", graph, source_bindings=dict(table=wrong))
    plan = module.add_execution_plan(
        "materials",
        graph,
        source_bindings=dict(table=table),
        resource_bindings={
            texture: {f"pixels_{i}": f"{name}_{i}" for i in range(texture.mip_levels)}
            for name, texture in (("large", large), ("small", small))
        },
    )
    graph.close()
    document = json.loads(plan.to_json())
    images = [r for r in document["resources"] if r.get("operation") == "sampled"]
    assert sorted(r["parameters"]["mip_levels"] for r in images) == [2, 3]
    (collection,) = [r for r in document["resources"] if r.get("operation") == "collection"]
    assert collection["provider"] == "image"
    assert collection["parameters"] == dict(dimensions=2, image_count=3)
    members = collection["bindings"]
    assert members["image_0"] == members["image_2"] != members["image_1"]
    uploads = document["initialization"]
    assert len(uploads) == 2 and all(op["operation"] == "upload_mips" for op in uploads)
    assert {op["bindings"]["image"] for op in uploads} == set(members.values())

    artifact = tmp_path / "cuda-collection.tcm"
    module.archive(str(artifact))
    ti.reset()
    result = subprocess.run(
        [sys.executable, "-S", str(Path(__file__).with_name("aot_cuda_texture_collection_probe.py")), str(artifact)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
