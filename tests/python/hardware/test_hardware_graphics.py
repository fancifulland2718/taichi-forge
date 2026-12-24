import gc
import re
import struct
from pathlib import Path

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge.graph._ir import GraphAccess, ResourceEffect
from taichi_forge.lang import impl
from tests import test_utils
from tests.python.hardware.hardware_provider_lifecycle_qualification import (
    stress_iterations,
)
from tests.python.hardware.hardware_process_memory import ProcessMemoryPlateau


def _texture_rgb(texture):
    """Read an rgba8 texture without binding the hardware oracle to Pillow."""
    from taichi_forge._kernels import save_texture_to_numpy

    image = np.zeros(texture.shape + (3,), dtype=np.uint8)
    save_texture_to_numpy(texture, image)
    return np.rot90(image, 3)


def _spirv_header(name):
    path = (
        Path(__file__).parents[3] / "cpp_examples" / "rhi_examples" / "shaders" / name
    )
    words = [
        int(value, 16) for value in re.findall(r"0x[0-9a-fA-F]+", path.read_text())
    ]
    return struct.pack(f"<{len(words)}I", *words)


def _triangle_pipeline():
    return ti.hardware.graphics.VulkanGraphicsPipeline(
        _spirv_header("2_triangle.vert.spv.h"),
        _spirv_header("2_triangle.frag.spv.h"),
        vertex_bindings=(ti.hardware.graphics.VertexBinding(0, 20),),
        vertex_attributes=(
            ti.hardware.graphics.VertexAttribute(0, 0, ti.Format.rg32f, 0),
            ti.hardware.graphics.VertexAttribute(1, 0, ti.Format.rgb32f, 8),
        ),
    )


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_graphics_rejects_unbound_push_constants():
    code = (Path(__file__).parents[1] / "assets/hardware_graphics_push_constant.vert.spv").read_bytes()
    with pytest.raises((RuntimeError, ValueError), match="push constants"):
        ti.hardware.graphics.VulkanGraphicsPipeline(
            code,
            _spirv_header("2_triangle.frag.spv.h"),
            vertex_bindings=(ti.hardware.graphics.VertexBinding(0, 20),),
            vertex_attributes=(
                ti.hardware.graphics.VertexAttribute(0, 0, ti.Format.rg32f, 0),
                ti.hardware.graphics.VertexAttribute(1, 0, ti.Format.rgb32f, 8),
            ),
        )


def _depth_triangle_pipeline(*, enabled, **depth_state):
    vertex_path = (
        Path(__file__).parents[1] / "assets" / "hardware_graphics_depth.vert.spv.h"
    )
    words = [
        int(value, 16)
        for value in re.findall(r"0x[0-9a-fA-F]+", vertex_path.read_text())
    ]
    vertex_spirv = struct.pack(f"<{len(words)}I", *words)
    return ti.hardware.graphics.VulkanGraphicsPipeline(
        vertex_spirv,
        _spirv_header("2_triangle.frag.spv.h"),
        vertex_bindings=(ti.hardware.graphics.VertexBinding(0, 24),),
        vertex_attributes=(
            ti.hardware.graphics.VertexAttribute(0, 0, ti.Format.rgb32f, 0),
            ti.hardware.graphics.VertexAttribute(1, 0, ti.Format.rgb32f, 12),
        ),
        depth_test=enabled,
        depth_write=enabled,
        **depth_state,
    )


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_graphics_attachment_views_rejected_before_recording():
    vertices = ti.ndarray(ti.f32, 15)
    color = ti.Texture(ti.Format.rgba8, (8, 8))
    depth = ti.Texture(ti.Format.depth32f, (8, 8))
    with _triangle_pipeline() as pipeline:
        draw = pipeline.pass_draw(ti.hardware.graphics.Draw(3), vertex_buffers={0: "vertices"})
        recording = pipeline.record_pass((draw,), color="color", depth="depth")
        for name, replacement, message in (
            ("color", ti.Texture(ti.Format.rgba8, (8, 8), mip_levels=2), "single-level"),
            ("depth", ti.Texture(ti.Format.depth32f, (8, 8), mip_levels=2), "single-level"),
            ("color", ti.Texture(ti.Format.rgba8, (8,)), "2D"),
            ("depth", ti.Texture(ti.Format.depth32f, (8, 4)), "shape"),
        ):
            bindings = dict(color=color, depth=depth, vertices=vertices)
            bindings[name] = replacement
            with pytest.raises(RuntimeError, match=message):
                recording.prepare_graph_execute(bindings)
        # Cold rejection must leave the pipeline and valid bindings usable.
        recording.execute(dict(color=color, depth=depth, vertices=vertices))
        ti.sync()


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_graphics_depth_compare_clear_and_equal_depth_rules():
    vertices = _overlapping_depth_vertices()
    color = ti.Texture(ti.Format.rgba8, (64, 64))
    depth = ti.Texture(ti.Format.depth32f, (64, 64))
    cases = (
        ("greater_equal", 0.0, 1), ("greater", 0.0, 1),
        ("less", 1.0, 0), ("less_equal", 1.0, 0),
        ("equal", 0.75, 1), ("not_equal", 0.75, 0),
        ("never", 0.0, None), ("always", 0.0, 0),
    )
    for compare, clear, channel in cases:
        with _depth_triangle_pipeline(enabled=True, depth_compare=compare) as pipeline:
            pipeline.draw(color, {0: vertices}, depth=depth,
                          draw=ti.hardware.graphics.Draw(6), clear_depth=clear)
            ti.sync()
            pixel = _texture_rgb(color)[32, 32]
            if channel is None:
                assert pixel.max() == 0
            else:
                assert pixel[channel] > 200 and pixel[1 - channel] < 2

    equal = vertices.to_numpy().reshape(6, 6)
    equal[:, 2] = 0.5
    vertices.from_numpy(equal.reshape(-1))
    for compare, channel in (("greater", 1), ("greater_equal", 0)):
        with _depth_triangle_pipeline(enabled=True, depth_compare=compare) as pipeline:
            pipeline.draw(color, {0: vertices}, depth=depth,
                          draw=ti.hardware.graphics.Draw(6))
            ti.sync()
            assert _texture_rgb(color)[32, 32, channel] > 200

    for kwargs in ({"depth_compare": "auto"}, {"depth_bias_constant": float("nan")},
                   {"depth_bias_slope": 1e100}):
        with pytest.raises(ValueError):
            _depth_triangle_pipeline(enabled=True, **kwargs)
    with _depth_triangle_pipeline(enabled=True) as pipeline:
        for clear in (-0.1, 1.1, float("inf")):
            with pytest.raises(ValueError, match="clear_depth"):
                pipeline.record(ti.hardware.graphics.Draw(3),
                                vertex_buffers={0: "vertices"}, clear_depth=clear)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_graphics_depth_bias_bound_pass_and_resource_replacement():
    vertices = _overlapping_depth_vertices()
    values = vertices.to_numpy().reshape(6, 6)
    # Identical sloped geometry, first green then red: strict comparison alone
    # keeps green. Positive constant/slope bias lets the second draw pass.
    values[:, 2] = np.tile([0.4, 0.6, 0.5], 2)
    vertices.from_numpy(values.reshape(-1))
    for bias in ({"depth_bias_constant": 65536.0}, {"depth_bias_slope": 1.0}):
        with _depth_triangle_pipeline(enabled=True, depth_compare="greater") as first, \
                _depth_triangle_pipeline(enabled=True, depth_compare="greater", **bias) as second:
            recording = first.record_pass((
                first.pass_draw(ti.hardware.graphics.Draw(3), vertex_buffers={0: "vertices"}),
                second.pass_draw(ti.hardware.graphics.Draw(3, first_vertex=3),
                                 vertex_buffers={0: "vertices"}),
            ), depth="depth")
            builder = ti.graph.GraphBuilder()
            builder.append_native(recording, admission="auto")
            graph = builder.compile()
            for _ in range(2):
                color = ti.Texture(ti.Format.rgba8, (64, 64))
                depth = ti.Texture(ti.Format.depth32f, (64, 64))
                bound = graph.bind({"color": color, "depth": depth, "vertices": vertices})
                for _ in range(3):
                    graph.run(bound)
                ti.sync()
                assert _texture_rgb(color)[32, 32, 0] > 200
            graph.close()


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_graphics_prepared_clear_depth_is_not_reused_across_passes(monkeypatch):
    monkeypatch.setenv("TI_VULKAN_GRAPHICS_RETAINED_REPLAY_PROOF", "1")
    vertices = _overlapping_depth_vertices()
    color = ti.Texture(ti.Format.rgba8, (64, 64))
    depth = ti.Texture(ti.Format.depth32f, (64, 64))
    with _depth_triangle_pipeline(enabled=True) as pipeline:
        draw = pipeline.pass_draw(ti.hardware.graphics.Draw(6), vertex_buffers={0: "vertices"})
        packets = [pipeline.record_pass((draw,), depth="depth", clear_depth=value)
                   .prepare_graph_execute({"color": color, "depth": depth, "vertices": vertices})
                   for value in (0.0, 1.0)]
        for slot in (0, 1, 0, 1):
            packets[slot]()
            ti.sync()
            pixel = _texture_rgb(color)[32, 32]
            assert (pixel[1] > 200) if slot == 0 else (pixel.max() == 0)


def _instanced_triangle_pipeline():
    vertex_path = (
        Path(__file__).parents[1] / "assets" / "hardware_graphics_instanced.vert.spv.h"
    )
    words = [
        int(value, 16)
        for value in re.findall(r"0x[0-9a-fA-F]+", vertex_path.read_text())
    ]
    vertex_spirv = struct.pack(f"<{len(words)}I", *words)
    return ti.hardware.graphics.VulkanGraphicsPipeline(
        vertex_spirv,
        _spirv_header("2_triangle.frag.spv.h"),
        vertex_bindings=(
            ti.hardware.graphics.VertexBinding(0, 20),
            ti.hardware.graphics.VertexBinding(1, 8, instance=True),
        ),
        vertex_attributes=(
            ti.hardware.graphics.VertexAttribute(0, 0, ti.Format.rg32f, 0),
            ti.hardware.graphics.VertexAttribute(1, 0, ti.Format.rgb32f, 8),
            ti.hardware.graphics.VertexAttribute(2, 1, ti.Format.rg32f, 0),
        ),
    )


def _uniform_triangle_pipeline():
    shader_dir = Path(__file__).parents[3] / "python" / "taichi_forge" / "shaders"
    return ti.hardware.graphics.VulkanGraphicsPipeline(
        (shader_dir / "Triangles_vk_vert.spv").read_bytes(),
        (shader_dir / "Triangles_vk_frag.spv").read_bytes(),
        vertex_bindings=(ti.hardware.graphics.VertexBinding(0, 48),),
        vertex_attributes=(
            ti.hardware.graphics.VertexAttribute(0, 0, ti.Format.rgb32f, 0),
            ti.hardware.graphics.VertexAttribute(1, 0, ti.Format.rgb32f, 12),
            ti.hardware.graphics.VertexAttribute(2, 0, ti.Format.rg32f, 24),
            ti.hardware.graphics.VertexAttribute(3, 0, ti.Format.rgba32f, 32),
        ),
        shader_buffer_bindings=(
            ti.hardware.graphics.ShaderBufferBinding(0, 0, "uniform", "read"),
        ),
    )


def _storage_image_pipeline():
    shader_dir = Path(__file__).parents[3] / "python" / "taichi_forge" / "shaders"
    return ti.hardware.graphics.VulkanGraphicsPipeline(
        (shader_dir / "SetImage_vk_vert.spv").read_bytes(),
        (shader_dir / "SetImageBuffer_vk_frag.spv").read_bytes(),
        vertex_bindings=(ti.hardware.graphics.VertexBinding(0, 48),),
        vertex_attributes=(
            ti.hardware.graphics.VertexAttribute(0, 0, ti.Format.rgb32f, 0),
            ti.hardware.graphics.VertexAttribute(1, 0, ti.Format.rgb32f, 12),
            ti.hardware.graphics.VertexAttribute(2, 0, ti.Format.rg32f, 24),
            ti.hardware.graphics.VertexAttribute(3, 0, ti.Format.rgba32f, 32),
        ),
        shader_buffer_bindings=(
            ti.hardware.graphics.ShaderBufferBinding(0, 0, "storage", "read"),
            ti.hardware.graphics.ShaderBufferBinding(0, 1, "uniform", "read"),
        ),
    )


def _bindless_triangle_pipeline(*, descriptor_count=4):
    shader_name = (
        "hardware_graphics_bindless_65.vert.spv"
        if descriptor_count == 65
        else "hardware_graphics_bindless.vert.spv"
    )
    vertex_path = (
        Path(__file__).parents[1] / "assets" / shader_name
    )
    return ti.hardware.graphics.VulkanGraphicsPipeline(
        vertex_path.read_bytes(),
        _spirv_header("2_triangle.frag.spv.h"),
        vertex_bindings=(ti.hardware.graphics.VertexBinding(0, 20),),
        vertex_attributes=(
            ti.hardware.graphics.VertexAttribute(0, 0, ti.Format.rg32f, 0),
        ),
        shader_buffer_bindings=(
            ti.hardware.graphics.ShaderBufferArrayBinding(
                0, 0, descriptor_count, "read"
            ),
            ti.hardware.graphics.ShaderBufferBinding(0, 1, "uniform", "read"),
        ),
    )


def _mesh_triangle_pipeline(*, task_shader=False):
    shader_dir = Path(__file__).parents[1] / "assets"
    return ti.hardware.graphics.VulkanMeshPipeline(
        (shader_dir / "hardware_graphics_mesh.mesh.spv").read_bytes(),
        _spirv_header("2_triangle.frag.spv.h"),
        task_spirv=(
            (shader_dir / "hardware_graphics_mesh.task.spv").read_bytes()
            if task_shader
            else None
        ),
    )


def _triangle_vertices():
    vertices = ti.ndarray(ti.f32, shape=(15,))
    vertices.from_numpy(
        np.array(
            [
                0.0,
                0.5,
                1.0,
                0.0,
                0.0,
                0.5,
                -0.5,
                0.0,
                1.0,
                0.0,
                -0.5,
                -0.5,
                0.0,
                0.0,
                1.0,
            ],
            dtype=np.float32,
        )
    )
    return vertices


def _two_triangle_vertices():
    vertices = ti.ndarray(ti.f32, shape=(30,))
    vertices.from_numpy(
        np.array(
            [
                -0.8,
                0.5,
                1.0,
                0.0,
                0.0,
                -0.1,
                -0.5,
                1.0,
                0.0,
                0.0,
                -0.8,
                -0.5,
                1.0,
                0.0,
                0.0,
                0.1,
                0.5,
                0.0,
                1.0,
                0.0,
                0.8,
                -0.5,
                0.0,
                1.0,
                0.0,
                0.1,
                -0.5,
                0.0,
                1.0,
                0.0,
            ],
            dtype=np.float32,
        )
    )
    return vertices


def _uniform_triangle_vertices():
    vertices = ti.ndarray(ti.f32, shape=(36,))
    vertices.from_numpy(
        np.array(
            [
                0.2,
                0.2,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                1.0,
                1.0,
                1.0,
                1.0,
                0.8,
                0.2,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                1.0,
                1.0,
                1.0,
                1.0,
                0.5,
                0.8,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                1.0,
                1.0,
                1.0,
                1.0,
            ],
            dtype=np.float32,
        )
    )
    return vertices


def _fullscreen_triangle_vertices():
    vertices = ti.ndarray(ti.f32, shape=(36,))
    values = np.zeros((3, 12), dtype=np.float32)
    values[:, :3] = np.array(
        [(-1.0, -1.0, 0.0), (3.0, -1.0, 0.0), (-1.0, 3.0, 0.0)],
        dtype=np.float32,
    )
    values[:, 6:8] = np.array([(0.0, 0.0), (2.0, 0.0), (0.0, 2.0)], dtype=np.float32)
    values[:, 8:12] = 1.0
    vertices.from_numpy(values.reshape(-1))
    return vertices


def _overlapping_depth_vertices():
    vertices = ti.ndarray(ti.f32, shape=(36,))
    vertices.from_numpy(
        np.array(
            [
                -0.6,
                -0.6,
                0.75,
                0.0,
                1.0,
                0.0,
                0.6,
                -0.6,
                0.75,
                0.0,
                1.0,
                0.0,
                0.0,
                0.6,
                0.75,
                0.0,
                1.0,
                0.0,
                -0.6,
                -0.6,
                0.25,
                1.0,
                0.0,
                0.0,
                0.6,
                -0.6,
                0.25,
                1.0,
                0.0,
                0.0,
                0.0,
                0.6,
                0.25,
                1.0,
                0.0,
                0.0,
            ],
            dtype=np.float32,
        )
    )
    return vertices


@test_utils.test(arch=ti.cpu)
def test_vulkan_graphics_contract_rejects_non_vulkan_runtime():
    assert not ti.hardware.graphics.is_available()
    assert not ti.hardware.graphics.is_bindless_buffer_available()
    assert not any(ti.hardware.graphics.bindless_buffer_capabilities().values())
    assert not ti.hardware.graphics.is_mesh_shader_available()
    assert not any(ti.hardware.graphics.mesh_shader_capabilities().values())
    with pytest.raises(RuntimeError, match="requires the Vulkan backend"):
        _triangle_pipeline()
    with pytest.raises(ValueError, match="positive uint32"):
        ti.hardware.graphics.Draw(0)
    with pytest.raises(ValueError, match="minimum must not exceed maximum"):
        ti.hardware.graphics.Draw(3, index_bounds=(2, 1))
    with pytest.raises(ValueError, match="signed int32"):
        ti.hardware.graphics.Draw(3, vertex_offset=1 << 31)
    with pytest.raises(TypeError, match="ti.Format"):
        ti.hardware.graphics.VertexAttribute(0, 0, "rg32f")
    with pytest.raises(ValueError, match="four-byte aligned"):
        ti.hardware.graphics.IndirectDraw(1, 3, command_offset=2)
    with pytest.raises(ValueError, match="four-byte aligned"):
        ti.hardware.graphics.IndirectDraw(1, 3, count_offset=2)
    with pytest.raises(ValueError, match="positive uint32"):
        ti.hardware.graphics.IndirectDraw(0, 3)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_bindless_buffer_feature_report_keeps_axes_independent():
    if not ti.hardware.graphics.is_available():
        pytest.skip("Vulkan graphics commands are unavailable")
    capabilities = dict(ti.hardware.graphics.bindless_buffer_capabilities())
    assert set(capabilities) == {
        "descriptor_indexing",
        "storage_buffer_non_uniform_indexing",
        "fixed_count",
        "partially_bound",
        "update_after_bind",
        "variable_count",
        "runtime_array",
        "update_unused_while_pending",
        "max_fixed_count",
        "max_update_after_bind_descriptors_in_all_pools",
        "max_per_stage_update_after_bind_storage_buffers",
        "max_descriptor_set_update_after_bind_storage_buffers",
    }
    if capabilities["fixed_count"]:
        assert capabilities["descriptor_indexing"]
        assert capabilities["storage_buffer_non_uniform_indexing"]
        assert capabilities["max_fixed_count"] > 0
    if capabilities["variable_count"]:
        assert capabilities["runtime_array"]
    if capabilities["update_after_bind"]:
        assert capabilities["max_descriptor_set_update_after_bind_storage_buffers"] > 0

    operation = next(
        item
        for item in ti.hardware.report().operations
        if item.descriptor.operation_id == "raster.draw.vulkan"
    )
    assert operation.native_facts["bindless_storage_buffer_fixed_count"] == bool(
        capabilities["fixed_count"]
    )
    assert operation.native_facts["max_bindless_storage_buffer_fixed_count"] == (
        capabilities["max_fixed_count"]
    )


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_mesh_shader_feature_report_keeps_task_and_limits_independent():
    if not ti.hardware.graphics.is_available():
        pytest.skip("Vulkan graphics commands are unavailable")
    capabilities = dict(ti.hardware.graphics.mesh_shader_capabilities())
    assert set(capabilities) == {
        "mesh_shader",
        "task_shader",
        "max_task_group_count_x",
        "max_task_group_count_y",
        "max_task_group_count_z",
        "max_task_group_total_count",
        "max_task_group_invocations",
        "max_task_group_size_x",
        "max_task_group_size_y",
        "max_task_group_size_z",
        "max_mesh_group_count_x",
        "max_mesh_group_count_y",
        "max_mesh_group_count_z",
        "max_mesh_group_total_count",
        "max_mesh_group_invocations",
        "max_mesh_group_size_x",
        "max_mesh_group_size_y",
        "max_mesh_group_size_z",
        "max_mesh_output_vertices",
        "max_mesh_output_primitives",
    }
    if capabilities["mesh_shader"]:
        assert capabilities["max_mesh_group_count_x"] > 0
        assert capabilities["max_mesh_group_count_y"] > 0
        assert capabilities["max_mesh_group_count_z"] > 0
        assert capabilities["max_mesh_group_total_count"] > 0
        assert all(capabilities[f"max_mesh_group_size_{axis}"] > 0 for axis in "xyz")
        assert capabilities["max_mesh_output_vertices"] >= 3
        assert capabilities["max_mesh_output_primitives"] >= 1
    if capabilities["task_shader"]:
        assert capabilities["mesh_shader"]
        assert capabilities["max_task_group_total_count"] > 0
        assert all(capabilities[f"max_task_group_size_{axis}"] > 0 for axis in "xyz")

    operation = next(
        item
        for item in ti.hardware.report().operations
        if item.descriptor.operation_id == "raster.mesh_tasks.vulkan"
    )
    assert operation.native_facts["mesh_shader"] == bool(capabilities["mesh_shader"])
    assert operation.native_facts["task_shader"] == bool(capabilities["task_shader"])


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_mesh_shader_executes_directly_and_through_graph():
    if not ti.hardware.graphics.is_mesh_shader_available():
        pytest.skip("Vulkan mesh shaders are unavailable")

    with _mesh_triangle_pipeline() as pipeline:
        with pytest.raises(TypeError, match="MeshDraw"):
            pipeline.pass_draw(ti.hardware.graphics.Draw(3))
        draw = pipeline.pass_draw(ti.hardware.graphics.MeshDraw(1, 1, 1))
        recording = pipeline.record_pass((draw,), color="target")
        assert tuple(
            (effect.resource, effect.access) for effect in recording.resource_effects
        ) == (("target", GraphAccess.WRITE),)

        direct = ti.Texture(ti.Format.rgba8, (64, 64))
        recording.execute({"target": direct})
        ti.sync()
        assert _texture_rgb(direct)[32, 32].max() > 32

        builder = ti.graph.GraphBuilder()
        builder.append_native(recording, admission="auto")
        graph = builder.compile()
        target = ti.Texture(ti.Format.rgba8, (64, 64))
        graph.run({"target": target})
        ti.sync()
        assert _texture_rgb(target)[32, 32].max() > 32
        assert graph._debug_info["optimization"]["backend_command_nodes"] == 1

        capabilities = ti.hardware.graphics.mesh_shader_capabilities()
        if capabilities["max_mesh_group_count_x"] < 0xFFFFFFFF:
            oversized = pipeline.record_pass(
                (
                    pipeline.pass_draw(
                        ti.hardware.graphics.MeshDraw(
                            capabilities["max_mesh_group_count_x"] + 1, 1, 1
                        )
                    ),
                ),
                color="target",
            )
            with pytest.raises(RuntimeError, match="group counts exceed"):
                oversized.execute({"target": target})

    telemetry = ti.hardware.telemetry()
    operation = telemetry.operations["raster.mesh_tasks.vulkan"]
    assert operation.executed >= 2
    assert operation.executed_backend_commands >= 2


@pytest.mark.parametrize("stage", ("mesh", "task"))
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_mesh_local_size_is_rejected_before_pipeline_registration(stage):
    if not ti.hardware.graphics.is_mesh_shader_available(task_shader=stage == "task"):
        pytest.skip("Required mesh/task feature is unavailable")
    shader_dir = Path(__file__).parents[1] / "assets"
    code = (shader_dir / f"hardware_graphics_mesh.{stage}.spv").read_bytes()
    words = list(struct.unpack(f"<{len(code) // 4}I", code))
    limit = ti.hardware.graphics.mesh_shader_capabilities()[f"max_{stage}_group_size_x"]
    assert 0 < limit < 0xFFFFFFFF
    # Override only WorkgroupSize.x with a new constant. Keep LocalSize=1;
    # this detects accidentally validating the shadowed execution mode.
    offset, unsigned_type, builtin = 5, None, None
    while offset < len(words):
        count, op = words[offset] >> 16, words[offset] & 0xFFFF
        if op == 21 and words[offset + 2 : offset + 4] == [32, 0]:  # OpTypeInt
            unsigned_type = words[offset + 1]
        if op == 71 and words[offset + 2 : offset + 4] == [11, 25]:  # BuiltIn WorkgroupSize
            builtin = words[offset + 1]
        if op == 44 and words[offset + 2] == builtin:  # OpConstantComposite
            assert unsigned_type is not None
            new_id = words[3]
            words[3] += 1
            words[offset + 3] = new_id
            words[offset:offset] = [(4 << 16) | 43, unsigned_type, new_id, limit + 1]
            break
        offset += count
    else:
        pytest.fail("Fixture has no WorkgroupSize composite")
    invalid = struct.pack(f"<{len(words)}I", *words)
    program = impl.get_runtime().prog
    before = program._debug_vulkan_graphics_pipeline_count()
    for _ in range(3):
        with pytest.raises((RuntimeError, ValueError), match=f"{stage.capitalize()} shader local_size_x"):
            ti.hardware.graphics.VulkanMeshPipeline(
                invalid if stage == "mesh" else (shader_dir / "hardware_graphics_mesh.mesh.spv").read_bytes(),
                _spirv_header("2_triangle.frag.spv.h"),
                task_spirv=invalid if stage == "task" else None,
            )
    assert program._debug_vulkan_graphics_pipeline_count() == before
    # Failed preparation must not poison the next valid pipeline.
    with _mesh_triangle_pipeline(task_shader=stage == "task"):
        pass


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_task_mesh_pipeline_uses_independent_task_admission():
    if not ti.hardware.graphics.is_mesh_shader_available(task_shader=True):
        pytest.skip("Vulkan task shaders are unavailable")

    with _mesh_triangle_pipeline(task_shader=True) as pipeline:
        recording = pipeline.record_pass(
            (pipeline.pass_draw(ti.hardware.graphics.MeshDraw()),), color="target"
        )
        target = ti.Texture(ti.Format.rgba8, (64, 64))
        recording.execute({"target": target})
        ti.sync()
        assert _texture_rgb(target)[32, 32].max() > 32


@pytest.mark.parametrize("descriptor_count", (4, 65))
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_bindless_buffer_table_executes_and_rebinds_graph_generation(
    descriptor_count,
):
    if not ti.hardware.graphics.is_bindless_buffer_available():
        pytest.skip("Vulkan bindless graphics buffers are unavailable")
    limit = ti.hardware.graphics.bindless_buffer_capabilities()["max_fixed_count"]
    if descriptor_count > limit:
        pytest.skip("Device storage descriptor limit is below the fixture size")
    if limit < 0xFFFFFFFF:
        with pytest.raises(ValueError, match="device limit"):
            _bindless_triangle_pipeline(descriptor_count=limit + 1)

    with _bindless_triangle_pipeline(descriptor_count=descriptor_count) as pipeline:
        with pytest.raises(ValueError, match="count must match"):
            pipeline.pass_draw(
                ti.hardware.graphics.Draw(3),
                vertex_buffers={0: "vertices"},
                shader_buffers={(0, 0): ("c0", "c1"), (0, 1): "selector"},
            )

        vertices = _triangle_vertices()
        colors = []
        for value in ((1.0, 0.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0)):
            color = ti.ndarray(ti.f32, shape=4)
            color.from_numpy(np.array(value, dtype=np.float32))
            colors.append(color)
        selector = ti.ndarray(ti.u32, shape=4)
        selector.from_numpy(
            np.array([descriptor_count - 1, 0, 0, 0], dtype=np.uint32)
        )
        color_names = tuple(f"color{i}" for i in range(descriptor_count))

        draw = pipeline.pass_draw(
            ti.hardware.graphics.Draw(3),
            vertex_buffers={0: "vertices"},
            shader_buffers={
                (0, 0): color_names,
                (0, 1): "selector",
            },
        )
        recording = pipeline.record_pass((draw,), color="target")
        assert tuple(
            (effect.resource, effect.access) for effect in recording.resource_effects
        ) == (
            ("target", GraphAccess.WRITE),
            ("vertices", GraphAccess.READ),
            *((name, GraphAccess.READ) for name in color_names),
            ("selector", GraphAccess.READ),
        )

        builder = ti.graph.GraphBuilder()
        builder.append_native(recording, admission="auto")
        graph = builder.compile()
        target = ti.Texture(ti.Format.rgba8, (8, 8))
        bindings = {
            "target": target,
            "vertices": vertices,
            **{name: colors[0] for name in color_names},
            color_names[-1]: colors[1],
            "selector": selector,
        }
        graph.run(bindings)
        ti.sync()
        first = _texture_rgb(target)[4, 4]
        assert first[0] < 8 and first[1] < 8 and first[2] > 32

        replacement = ti.ndarray(ti.f32, shape=4)
        replacement.from_numpy(np.array((0.0, 1.0, 0.0, 1.0), dtype=np.float32))
        bindings[color_names[-1]] = replacement
        graph.run(bindings)
        ti.sync()
        second = _texture_rgb(target)[4, 4]
        assert second[0] < 8 and second[1] > 32 and second[2] < 8

        assert graph._debug_info["optimization"]["backend_command_nodes"] == 1


@pytest.mark.parametrize("entrypoint", ("run", "submit"))
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_graphics_draw_executes_directly_and_through_graph(entrypoint):
    if not ti.hardware.graphics.is_available():
        pytest.skip("Vulkan graphics commands are unavailable")

    pipeline = _triangle_pipeline()
    vertices = _triangle_vertices()
    color = ti.Texture(ti.Format.rgba8, (64, 64))
    draw = ti.hardware.graphics.Draw(3)

    assert pipeline.draw(color, {0: vertices}, draw=draw) is color
    ti.sync()
    image = _texture_rgb(color)
    assert image[32, 32].max() > 32
    assert image[2, 2].max() == 0

    recording = pipeline.record(
        draw,
        color="target",
        vertex_buffers={0: "vertices"},
        clear_color=(0.0, 0.0, 0.0, 1.0),
    )
    assert tuple(
        (effect.resource, effect.access) for effect in recording.resource_effects
    ) == (
        ("target", GraphAccess.WRITE),
        ("vertices", GraphAccess.READ),
    )

    @ti.kernel
    def tint_vertices(values: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in range(3):
            values[i * 5 + 2] = 1.0
            values[i * 5 + 3] = 0.0
            values[i * 5 + 4] = 0.0

    builder = ti.graph.GraphBuilder()
    builder.dispatch(tint_vertices, ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "vertices", ti.f32, ndim=1))
    builder.append_native(recording, admission="auto")
    graph = builder.compile()
    graph_color = ti.Texture(ti.Format.rgba8, (64, 64))
    pipeline.draw(
        graph_color,
        {0: vertices},
        draw=draw,
        clear_color=(0.0, 0.0, 1.0, 1.0),
    )
    ti.sync()
    assert _texture_rgb(graph_color)[2, 2].max() > 32

    getattr(graph, entrypoint)({"target": graph_color, "vertices": vertices})
    ti.sync()
    graph_image = _texture_rgb(graph_color)
    assert graph_image[32, 32].max() > 32
    assert graph_image[32, 32, 1:].max() == 0
    assert graph_image[2, 2].max() == 0
    assert graph._debug_info["optimization"]["backend_command_nodes"] == 1

    report = pipeline.memory_report()
    assert report.known_resident_requested_bytes == 0
    assert report.opaque_component_count == 1

    pipeline.close()
    with pytest.raises(RuntimeError, match="closed"):
        graph.run({"target": color, "vertices": vertices})


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_graphics_viewport_uses_offset_and_extent():
    if not ti.hardware.graphics.is_available():
        pytest.skip("Vulkan graphics commands are unavailable")

    with _triangle_pipeline() as pipeline:
        vertices = _triangle_vertices()
        color = ti.Texture(ti.Format.rgba8, (64, 64))
        draw = ti.hardware.graphics.Draw(3)

        pipeline.draw(
            color,
            {0: vertices},
            draw=draw,
            viewport=(16, 16, 32, 32),
        )
        ti.sync()
        image = _texture_rgb(color)
        assert image[32, 32].max() > 32
        assert image[8, 8].max() == 0

        with pytest.raises(RuntimeError, match="inside the color attachment"):
            pipeline.draw(
                color,
                {0: vertices},
                draw=draw,
                viewport=(48, 48, 32, 32),
            )


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_graphics_indexed_draw_uses_declared_bounds():
    if not ti.hardware.graphics.is_available():
        pytest.skip("Vulkan graphics commands are unavailable")

    descriptor = ti.hardware.capability("raster.draw.vulkan")
    assert "index:u32" in descriptor.dtypes
    assert all("index:i32" not in dtype for dtype in descriptor.dtypes)

    with _triangle_pipeline() as pipeline:
        vertices = _triangle_vertices()
        indices = ti.ndarray(ti.u32, shape=(3,))
        indices.from_numpy(np.array([1, 2, 3], dtype=np.uint32))
        color = ti.Texture(ti.Format.rgba8, (64, 64))

        draw = ti.hardware.graphics.Draw(
            3,
            vertex_offset=-1,
            index_bounds=(1, 3),
        )
        pipeline.draw(color, {0: vertices}, index_buffer=indices, draw=draw)
        ti.sync()
        assert _texture_rgb(color)[32, 32].max() > 32

        with pytest.raises(RuntimeError, match="vertex binding 0 is too small"):
            pipeline.draw(
                color,
                {0: vertices},
                index_buffer=indices,
                draw=ti.hardware.graphics.Draw(3, index_bounds=(0, 99)),
            )

        signed_indices = ti.ndarray(ti.i32, shape=(3,))
        signed_indices.from_numpy(np.array([0, 1, 2], dtype=np.int32))
        with pytest.raises(RuntimeError, match="index buffer must use u32"):
            pipeline.draw(
                color,
                {0: vertices},
                index_buffer=signed_indices,
                draw=ti.hardware.graphics.Draw(3, index_bounds=(0, 2)),
            )

        with pytest.raises(ValueError, match="require declared index_bounds"):
            pipeline.record(
                ti.hardware.graphics.Draw(3),
                vertex_buffers={0: "vertices"},
                index_buffer="indices",
            )
        with pytest.raises(ValueError, match="index_bounds require"):
            pipeline.record(
                ti.hardware.graphics.Draw(3, index_bounds=(0, 2)),
                vertex_buffers={0: "vertices"},
            )


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_graphics_instanced_draw_uses_all_vertex_bindings():
    if not ti.hardware.graphics.is_available():
        pytest.skip("Vulkan graphics commands are unavailable")

    with _instanced_triangle_pipeline() as pipeline:
        vertices = _triangle_vertices()
        offsets = ti.ndarray(ti.f32, shape=(6,))
        offsets.from_numpy(np.array([8.0, 8.0, -0.5, 0.0, 0.5, 0.0], dtype=np.float32))
        color = ti.Texture(ti.Format.rgba8, (64, 64))
        pipeline.draw(
            color,
            {0: vertices, 1: offsets},
            draw=ti.hardware.graphics.Draw(
                3,
                instance_count=2,
                first_instance=1,
            ),
        )
        ti.sync()
        image = _texture_rgb(color)
        assert image[32, 16].max() > 32
        assert image[32, 48].max() > 32
        assert image[2, 2].max() == 0


@test_utils.test(arch=ti.vulkan, offline_cache=False, debug=True)
def test_vulkan_graphics_depth_attachment_controls_visibility_and_lifetime():
    if not ti.hardware.graphics.is_available():
        pytest.skip("Vulkan graphics commands are unavailable")

    vertices = _overlapping_depth_vertices()
    draw = ti.hardware.graphics.Draw(6)

    with _depth_triangle_pipeline(enabled=False) as pipeline:
        color_without_depth = ti.Texture(ti.Format.rgba8, (64, 64))
        pipeline.draw(color_without_depth, {0: vertices}, draw=draw)
        ti.sync()
        without_depth = _texture_rgb(color_without_depth)[32, 32]
        assert without_depth[0] > without_depth[1]

    with _depth_triangle_pipeline(enabled=True) as pipeline:
        color_with_depth = ti.Texture(ti.Format.rgba8, (64, 64))
        depth = ti.Texture(ti.Format.depth32f, (64, 64))
        pipeline.draw(color_with_depth, {0: vertices}, depth=depth, draw=draw)
        del depth
        gc.collect()
        ti.sync()
        with_depth = _texture_rgb(color_with_depth)[32, 32]
        assert with_depth[1] > with_depth[0]


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_graphics_draw_validates_bindings_and_runtime_generation():
    if not ti.hardware.graphics.is_available():
        pytest.skip("Vulkan graphics commands are unavailable")

    pipeline = _triangle_pipeline()
    with pytest.raises(ValueError, match="exactly"):
        pipeline.record(
            ti.hardware.graphics.Draw(3),
            vertex_buffers={1: "vertices"},
        )
    recording = pipeline.record(
        ti.hardware.graphics.Draw(3), vertex_buffers={0: "vertices"}
    )
    with pytest.raises(RuntimeError, match="missing color"):
        recording.execute({"vertices": _triangle_vertices()})

    ti.reset()
    with pytest.raises(RuntimeError, match="previous Taichi runtime"):
        pipeline.record(ti.hardware.graphics.Draw(3), vertex_buffers={0: "vertices"})


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_graphics_pipeline_close_releases_program_resources():
    if not ti.hardware.graphics.is_available():
        pytest.skip("Vulkan graphics commands are unavailable")

    program = impl.get_runtime().prog
    baseline = program._debug_vulkan_graphics_pipeline_count()
    iterations = stress_iterations(16)
    process_memory = ProcessMemoryPlateau(
        "vulkan-graphics-pipeline-churn", ("vulkan-graphics",)
    )
    process_memory.capture("before")
    for iteration in range(iterations):
        pipeline = _triangle_pipeline()
        assert program._debug_vulkan_graphics_pipeline_count() == baseline + 1
        pipeline.close()
        assert program._debug_vulkan_graphics_pipeline_count() == baseline
        if iteration + 1 == max(1, iterations // 2):
            ti.sync()
            process_memory.capture("midpoint")
    ti.sync()
    process_memory.capture("after")
    process_memory.finish(iterations)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_graphics_close_defers_inflight_resource_without_waiting():
    if not ti.hardware.graphics.is_available():
        pytest.skip("Vulkan graphics commands are unavailable")

    program = impl.get_runtime().prog
    ti.sync()
    baseline = dict(program._debug_vulkan_graphics_resource_stats())
    pipeline = _triangle_pipeline()
    color = ti.Texture(ti.Format.rgba8, (64, 64))
    vertices = _triangle_vertices()
    pipeline.draw(color, {0: vertices}, draw=ti.hardware.graphics.Draw(3))
    memory_before_close = program._runtime_statistics_snapshot()["memory"]
    waits_before = program._runtime_statistics_snapshot()["synchronization"][
        "backend_waits"
    ]

    pipeline.close()

    waits_after = program._runtime_statistics_snapshot()["synchronization"][
        "backend_waits"
    ]
    retiring = dict(program._debug_vulkan_graphics_resource_stats())
    hardware = ti.hardware.telemetry()
    runtime_memory = program._runtime_statistics_snapshot()["memory"]
    assert waits_after == waits_before
    assert retiring["live"] == baseline["live"]
    assert retiring["retiring"] == baseline["retiring"] + 1
    assert retiring["completion_retained"] >= 1
    assert runtime_memory["live_resources"] == (
        memory_before_close["live_resources"] - 1
    )
    assert runtime_memory["retiring_resources"] >= (
        memory_before_close["retiring_resources"] + 1
    )
    assert runtime_memory["inflight_resources"] >= (
        memory_before_close["inflight_resources"] + 1
    )
    assert hardware.resources["vulkan_graphics_pipeline"]["retiring"] >= 1
    assert hardware.runtime["physical_queue_counts_exact"]
    operation = hardware.operations["raster.draw.vulkan"]
    assert operation.recordings >= 1
    assert operation.executed >= 1
    assert operation.executed_backend_commands >= 1

    ti.sync()
    completed = dict(program._debug_vulkan_graphics_resource_stats())
    assert completed["live"] == baseline["live"]
    assert completed["retiring"] == baseline["retiring"]


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_graphics_pass_batches_multiple_draws_and_graph_nodes():
    if not ti.hardware.graphics.is_available():
        pytest.skip("Vulkan graphics commands are unavailable")

    with _triangle_pipeline() as pipeline:
        vertices = _two_triangle_vertices()
        indices = ti.ndarray(ti.u32, shape=(3,))
        indices.from_numpy(np.array([3, 4, 5], dtype=np.uint32))
        pass_draws = (
            pipeline.pass_draw(
                ti.hardware.graphics.Draw(3, first_vertex=0),
                vertex_buffers={0: "vertices"},
            ),
            pipeline.pass_draw(
                ti.hardware.graphics.Draw(3, index_bounds=(3, 5)),
                vertex_buffers={0: "vertices"},
                index_buffer="indices",
            ),
        )
        recording = pipeline.record_pass(
            pass_draws,
            color="target",
            clear_color=(0.0, 0.0, 0.0, 1.0),
        )
        assert recording.command_count == 1
        assert tuple(
            (effect.resource, effect.access) for effect in recording.resource_effects
        ) == (
            ("target", GraphAccess.WRITE),
            ("vertices", GraphAccess.READ),
            ("indices", GraphAccess.READ),
        )

        color = ti.Texture(ti.Format.rgba8, (64, 64))
        program = impl.get_runtime().prog
        ti.sync()
        queue_before = dict(program._debug_vulkan_queue_submission_stats())
        assert (
            recording.execute(
                {"target": color, "vertices": vertices, "indices": indices}
            )
            is color
        )
        ti.sync()
        queue_after = dict(program._debug_vulkan_queue_submission_stats())
        assert (
            queue_after["queue_submit_calls"] - queue_before["queue_submit_calls"] <= 3
        )
        assert (
            queue_after["submitted_command_buffers"]
            - queue_before["submitted_command_buffers"]
            <= 3
        )
        image = _texture_rgb(color)
        assert image[32, 52, 0] > 32
        assert image[32, 20, 1] > 32
        assert image[2, 2].max() == 0

        builder = ti.graph.GraphBuilder()
        builder.append_native(recording, admission="auto")
        graph = builder.compile()
        graph_color = ti.Texture(ti.Format.rgba8, (64, 64))
        graph_bindings = graph.bind(
            {"target": graph_color, "vertices": vertices, "indices": indices}
        )
        assert graph_bindings.fast_path_qualified
        graph.run(graph_bindings)
        assert graph.binding_statistics()["version_fast_replays"] == 1
        ti.sync()
        graph_image = _texture_rgb(graph_color)
        assert graph_image[32, 52, 0] > 32
        assert graph_image[32, 20, 1] > 32
        assert graph._debug_info["optimization"]["backend_command_nodes"] == 1


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_graphics_indirect_draw_abis_and_gpu_count_graph():
    if not ti.hardware.graphics.is_indirect_available():
        pytest.skip("Vulkan indirect graphics commands are unavailable")

    capabilities = dict(ti.hardware.graphics.indirect_capabilities())
    assert capabilities["fixed_count"]
    assert capabilities["max_draw_count"] >= 1

    with _triangle_pipeline() as pipeline:
        vertices = _triangle_vertices()
        command = ti.ndarray(ti.u32, shape=4)
        command.from_numpy(np.array([3, 1, 0, 0], dtype=np.uint32))
        draw = pipeline.pass_draw(
            ti.hardware.graphics.IndirectDraw(1, vertex_record_limit=3),
            vertex_buffers={0: "vertices"},
            indirect_buffer="commands",
        )
        recording = pipeline.record_pass((draw,), color="target")
        assert tuple(
            (effect.resource, effect.access) for effect in recording.resource_effects
        ) == (
            ("target", GraphAccess.WRITE),
            ("vertices", GraphAccess.READ),
            ("commands", GraphAccess.READ),
        )
        with pytest.raises(ValueError, match="smaller than the Vulkan"):
            pipeline.pass_draw(
                ti.hardware.graphics.IndirectDraw(
                    1,
                    vertex_record_limit=3,
                    command_stride=12,
                ),
                vertex_buffers={0: "vertices"},
                indirect_buffer="commands",
            )
        with pytest.raises(ValueError, match="indirect-count binding"):
            pipeline.pass_draw(
                ti.hardware.graphics.IndirectDraw(
                    1,
                    vertex_record_limit=3,
                    count_offset=0,
                ),
                vertex_buffers={0: "vertices"},
                indirect_buffer="commands",
            )
        color = ti.Texture(ti.Format.rgba8, (64, 64))
        with pytest.raises(RuntimeError, match="must use u32"):
            recording.execute(
                {
                    "target": color,
                    "vertices": vertices,
                    "commands": ti.ndarray(ti.f32, shape=4),
                }
            )
        with pytest.raises(RuntimeError, match="too small"):
            recording.execute(
                {
                    "target": color,
                    "vertices": vertices,
                    "commands": ti.ndarray(ti.u32, shape=3),
                }
            )
        with pytest.raises(RuntimeError, match="vertex binding 0 is too small"):
            recording.execute(
                {
                    "target": color,
                    "vertices": ti.ndarray(ti.f32, shape=10),
                    "commands": command,
                }
            )
        recording.execute({"target": color, "vertices": vertices, "commands": command})
        ti.sync()
        center = _texture_rgb(color)[32, 32]
        assert center.max() > 32

        indices = ti.ndarray(ti.u32, shape=3)
        indices.from_numpy(np.array([0, 1, 2], dtype=np.uint32))
        indexed_command = ti.ndarray(ti.u32, shape=5)
        indexed_command.from_numpy(np.array([3, 1, 0, 0, 0], dtype=np.uint32))
        indexed_draw = pipeline.pass_draw(
            ti.hardware.graphics.IndirectDraw(
                1,
                vertex_record_limit=3,
                index_element_limit=3,
            ),
            vertex_buffers={0: "vertices"},
            index_buffer="indices",
            indirect_buffer="commands",
        )
        indexed_recording = pipeline.record_pass((indexed_draw,), color="target")
        indexed_color = ti.Texture(ti.Format.rgba8, (64, 64))
        indexed_recording.execute(
            {
                "target": indexed_color,
                "vertices": vertices,
                "indices": indices,
                "commands": indexed_command,
            }
        )
        ti.sync()
        assert _texture_rgb(indexed_color)[32, 32].max() > 32

    if not ti.hardware.graphics.is_indirect_available(count_buffer=True):
        return

    @ti.kernel
    def publish_visible_draw(
        commands: ti.types.ndarray(dtype=ti.u32, ndim=1),
        count: ti.types.ndarray(dtype=ti.u32, ndim=1),
    ):
        commands[0] = 3
        commands[1] = 1
        commands[2] = 3
        commands[3] = 0
        count[0] = 1

    with _triangle_pipeline() as pipeline:
        vertices = _two_triangle_vertices()
        command = ti.ndarray(ti.u32, shape=4)
        count = ti.ndarray(ti.u32, shape=1)
        target = ti.Texture(ti.Format.rgba8, (64, 64))
        draw = pipeline.pass_draw(
            ti.hardware.graphics.IndirectDraw(
                1,
                vertex_record_limit=6,
                count_offset=0,
            ),
            vertex_buffers={0: "vertices"},
            indirect_buffer="commands",
            count_buffer="count",
        )
        recording = pipeline.record_pass((draw,), color="target")
        command_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "commands", ti.u32, ndim=1)
        count_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "count", ti.u32, ndim=1)
        builder = ti.graph.GraphBuilder()
        builder.dispatch(publish_visible_draw, command_arg, count_arg)
        builder.append_native(recording, admission="auto")
        graph = builder.compile()
        graph.run(
            {
                "target": target,
                "vertices": vertices,
                "commands": command,
                "count": count,
            }
        )
        ti.sync()
        image = _texture_rgb(target)
        assert image[32, 20, 1] > 32
        assert image[32, 52].max() == 0
        assert graph._debug_info["optimization"]["backend_command_nodes"] == 1

        extent = ti.DeviceExtent(1)
        for requested in (0, 1, 7):
            extent.set(requested)
            recording.execute(dict(target=target, vertices=vertices, commands=command, count=extent.state))
            result = _texture_rgb(target)
            assert bool(result[32, 20, 1] > 32) == bool(requested)
        assert extent.snapshot().overflow


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_graphics_pass_load_and_depth_semantics():
    if not ti.hardware.graphics.is_available():
        pytest.skip("Vulkan graphics commands are unavailable")

    vertices = _two_triangle_vertices()
    with _triangle_pipeline() as pipeline:
        color = ti.Texture(ti.Format.rgba8, (64, 64))
        pipeline.draw(
            color,
            {0: vertices},
            draw=ti.hardware.graphics.Draw(3, first_vertex=0),
            clear_color=(0.0, 0.0, 1.0, 1.0),
        )
        load_recording = pipeline.record_pass(
            (
                pipeline.pass_draw(
                    ti.hardware.graphics.Draw(3, first_vertex=3),
                    vertex_buffers={0: "vertices"},
                ),
            ),
            color="target",
            color_load_op="load",
        )
        assert load_recording.resource_effects[0] == ResourceEffect(
            "target", GraphAccess.READ_WRITE
        )
        load_recording.execute({"target": color, "vertices": vertices})
        ti.sync()
        image = _texture_rgb(color)
        assert image[32, 52, 0] > 32
        assert image[32, 20, 1] > 32
        assert image[2, 2, 2] > 32

    depth_vertices = _overlapping_depth_vertices()
    with _depth_triangle_pipeline(enabled=True) as pipeline:
        color = ti.Texture(ti.Format.rgba8, (64, 64))
        depth = ti.Texture(ti.Format.depth32f, (64, 64))
        recording = pipeline.record_pass(
            (
                pipeline.pass_draw(
                    ti.hardware.graphics.Draw(3, first_vertex=0),
                    vertex_buffers={0: "vertices"},
                ),
                pipeline.pass_draw(
                    ti.hardware.graphics.Draw(3, first_vertex=3),
                    vertex_buffers={0: "vertices"},
                ),
            ),
            color="target",
            depth="depth",
        )
        recording.execute({"target": color, "depth": depth, "vertices": depth_vertices})
        ti.sync()
        center = _texture_rgb(color)[32, 32]
        assert center[1] > center[0]


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_graphics_descriptor_declarations_match_spirv_before_recording():
    gfx = ti.hardware.graphics
    shader_dir = Path(__file__).parents[3] / "python" / "taichi_forge" / "shaders"
    vertices = _uniform_triangle_vertices()
    parameters = ti.ndarray(ti.f32, 4)
    color = ti.Texture(ti.Format.rgba8, (8, 8))
    for declaration in (None, (0, 0, "storage"), (0, 1, "uniform"), (63, 0, "uniform")):
        declarations = () if declaration is None else (gfx.ShaderBufferBinding(*declaration, "read"),)
        with gfx.VulkanGraphicsPipeline(
            (shader_dir / "Triangles_vk_vert.spv").read_bytes(),
            (shader_dir / "Triangles_vk_frag.spv").read_bytes(),
            vertex_bindings=(gfx.VertexBinding(0, 48),),
            vertex_attributes=(
                gfx.VertexAttribute(0, 0, ti.Format.rgb32f, 0),
                gfx.VertexAttribute(1, 0, ti.Format.rgb32f, 12),
                gfx.VertexAttribute(2, 0, ti.Format.rg32f, 24),
                gfx.VertexAttribute(3, 0, ti.Format.rgba32f, 32),
            ),
            shader_buffer_bindings=declarations,
        ) as pipeline:
            buffers = {} if declaration is None else {declaration[:2]: "parameters"}
            draw = pipeline.pass_draw(gfx.Draw(3), vertex_buffers={0: "vertices"}, shader_buffers=buffers)
            recording = pipeline.record_pass((draw,), color="target")
            bindings = dict(target=color, vertices=vertices)
            if declaration is not None:
                bindings["parameters"] = parameters
            with pytest.raises(RuntimeError, match="descriptor"):
                recording.prepare_graph_execute(bindings)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_graphics_pass_binds_real_uniform_descriptor():
    if not ti.hardware.graphics.is_available():
        pytest.skip("Vulkan graphics commands are unavailable")

    with _uniform_triangle_pipeline() as pipeline:
        vertices = _uniform_triangle_vertices()
        parameters = ti.ndarray(ti.f32, shape=(4,))
        parameters.from_numpy(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
        color = ti.Texture(ti.Format.rgba8, (64, 64))
        draw = pipeline.pass_draw(
            ti.hardware.graphics.Draw(3),
            vertex_buffers={0: "vertices"},
            shader_buffers={(0, 0): "parameters"},
        )
        recording = pipeline.record_pass((draw,), color="target")
        assert tuple(
            (effect.resource, effect.access) for effect in recording.resource_effects
        ) == (
            ("target", GraphAccess.WRITE),
            ("vertices", GraphAccess.READ),
            ("parameters", GraphAccess.READ),
        )
        recording.execute(
            {"target": color, "vertices": vertices, "parameters": parameters}
        )
        ti.sync()
        center = _texture_rgb(color)[32, 32]
        assert center[0] > 32
        assert center[1] < 8
        assert center[2] < 8


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_graphics_pass_binds_real_storage_descriptor():
    if not ti.hardware.graphics.is_available():
        pytest.skip("Vulkan graphics commands are unavailable")

    with _storage_image_pipeline() as pipeline:
        vertices = _fullscreen_triangle_vertices()
        pixels = ti.ndarray(ti.u32, shape=(4,))
        pixels.from_numpy(
            np.array([0x000000FF, 0x0000FF00, 0x00FF0000, 0x000000FF], np.uint32)
        )
        parameters = ti.ndarray(ti.u32, shape=(12,))
        parameter_words = np.zeros(12, dtype=np.uint32)
        parameter_words[0:2] = np.array([0.0, 0.0], np.float32).view(np.uint32)
        parameter_words[2:4] = np.array([1.0, 1.0], np.float32).view(np.uint32)
        parameter_words[4:6] = np.array([1.0, 1.0], np.float32).view(np.uint32)
        parameter_words[6:9] = (0, 2, 2)
        parameters.from_numpy(parameter_words)
        color = ti.Texture(ti.Format.rgba8, (64, 64))
        draw = pipeline.pass_draw(
            ti.hardware.graphics.Draw(3),
            vertex_buffers={0: "vertices"},
            shader_buffers={(0, 0): "pixels", (0, 1): "parameters"},
        )
        recording = pipeline.record_pass((draw,), color="target")
        recording.execute(
            {
                "target": color,
                "vertices": vertices,
                "pixels": pixels,
                "parameters": parameters,
            }
        )
        ti.sync()
        center = _texture_rgb(color)[32, 32]
        assert center[0] < 8
        assert center[1] < 8
        assert center[2] > 32


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_graphics_pass_shader_buffer_effects_are_explicit():
    if not ti.hardware.graphics.is_available():
        pytest.skip("Vulkan graphics commands are unavailable")

    with ti.hardware.graphics.VulkanGraphicsPipeline(
        _spirv_header("2_triangle.vert.spv.h"),
        _spirv_header("2_triangle.frag.spv.h"),
        vertex_bindings=(ti.hardware.graphics.VertexBinding(0, 20),),
        vertex_attributes=(
            ti.hardware.graphics.VertexAttribute(0, 0, ti.Format.rg32f, 0),
            ti.hardware.graphics.VertexAttribute(1, 0, ti.Format.rgb32f, 8),
        ),
        shader_buffer_bindings=(
            ti.hardware.graphics.ShaderBufferBinding(0, 0, "uniform", "read"),
            ti.hardware.graphics.ShaderBufferBinding(0, 1, "storage", "read_write"),
        ),
    ) as pipeline:
        draw = pipeline.pass_draw(
            ti.hardware.graphics.Draw(3),
            vertex_buffers={0: "vertices"},
            shader_buffers={(0, 0): "parameters", (0, 1): "state"},
        )
        recording = pipeline.record_pass((draw,), color="target", color_load_op="load")
        assert tuple(
            (effect.resource, effect.access) for effect in recording.resource_effects
        ) == (
            ("target", GraphAccess.READ_WRITE),
            ("vertices", GraphAccess.READ),
            ("parameters", GraphAccess.READ),
            ("state", GraphAccess.READ_WRITE),
        )
        with pytest.raises(ValueError, match="require store_op='store'"):
            pipeline.record_pass((draw,), color_store_op="discard")
        with pytest.raises(ValueError, match="exactly"):
            pipeline.pass_draw(
                ti.hardware.graphics.Draw(3),
                vertex_buffers={0: "vertices"},
                shader_buffers={(0, 0): "parameters"},
            )
