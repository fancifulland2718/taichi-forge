"""Vulkan color attachments select one level of a managed mip chain."""

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from tests.python.hardware.test_hardware_graphics import (
    _depth_triangle_pipeline,
    _overlapping_depth_vertices,
    _triangle_pipeline,
    _triangle_vertices,
)
from tests.python.hardware.test_hardware_graphics_identity import _definition
from tests.python.hardware.test_hardware_graphics_mrt import _pipeline as _mrt_pipeline


def _target():
    if not ti.hardware.graphics.is_available():
        pytest.skip("Vulkan graphics commands are unavailable")
    target = ti.Texture(ti.Format.rgba8, (65, 49), mip_levels=3)
    for level, value in enumerate((17, 41, 93)):
        shape = target.mip_shape(level)
        pixels = ti.Vector.ndarray(4, ti.u8, shape)
        pixels.from_numpy(np.full((*shape, 4), value, np.uint8))
        target.from_ndarray(pixels, mip_level=level)
    return target


def _pixels(target, level):
    width, height = target.mip_shape(level)
    data = ti.ndarray(ti.u8, 4 * width * height)
    region = ti.hardware.image.VulkanImageRegion(mip_level=level)
    ti.hardware.image.copy_image_to_buffer(data, target, image_region=region)
    return data.to_numpy().reshape(height, width, 4)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_graphics_draw_and_record_select_color_mip(monkeypatch):
    monkeypatch.setenv("TI_VULKAN_GRAPHICS_RETAINED_REPLAY_PROOF", "1")
    gfx = ti.hardware.graphics
    target = _target()
    vertices = _triangle_vertices()
    draw = gfx.Draw(3)
    with _triangle_pipeline() as pipeline:
        partial = ti.Texture(ti.Format.rgba8, target.shape, mip_levels=3)
        partial.from_ndarray(ti.Vector.ndarray(4, ti.u8, target.shape))
        with pytest.raises(RuntimeError, match="initialization"):
            pipeline.draw(partial, {0: vertices}, draw=draw, mip_level=1)
        with pytest.raises(RuntimeError, match="single-level|mip"):
            pipeline.draw(target, {0: vertices}, draw=draw)
        with pytest.raises((ValueError, RuntimeError), match="mip"):
            pipeline.draw(target, {0: vertices}, draw=draw, mip_level=target.mip_levels)
        # This rectangle fits the base image but overruns the selected level by one.
        with pytest.raises(RuntimeError, match="viewport"):
            pipeline.draw(target, {0: vertices}, draw=draw, mip_level=1, viewport=(1, 0, 32, 24))

        pipeline.draw(target, {0: vertices}, draw=draw, mip_level=1, clear_color=(0, 0, 1, 1))
        middle = _pixels(target, 1)
        np.testing.assert_array_equal(middle[0, 0], [0, 0, 255, 255])
        assert middle[12, 16, 0] > 32
        np.testing.assert_array_equal(_pixels(target, 0), 17)
        np.testing.assert_array_equal(_pixels(target, 2), 93)

        base_draw, mip_draw = (
            pipeline.record(draw, color="target", vertex_buffers={0: "vertices"}, mip_level=level) for level in (0, 1)
        )
        assert _definition(base_draw).semantic_graph_id != _definition(mip_draw).semantic_graph_id
        bindings = dict(target=target, vertices=vertices)
        base_draw.execute(bindings)
        base = _pixels(target, 0)
        assert base[24, 32, 0] > 32
        np.testing.assert_array_equal(_pixels(target, 1), middle)
        mip_draw.execute(bindings)
        np.testing.assert_array_equal(_pixels(target, 1)[0, 0], [0, 0, 0, 255])
        np.testing.assert_array_equal(_pixels(target, 0), base)
        np.testing.assert_array_equal(_pixels(target, 2), 93)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_graphics_pass_depth_matches_selected_color_mip():
    gfx = ti.hardware.graphics
    target = _target()
    with _depth_triangle_pipeline(enabled=True, depth_compare="greater") as pipeline:
        draw = pipeline.pass_draw(gfx.Draw(6), vertex_buffers={0: "vertices"})
        recording = pipeline.record_pass(
            (draw,), colors=(gfx.ColorAttachment("target", mip_level=1),), depth="depth", clear_depth=0
        )
        bindings = dict(target=target, vertices=_overlapping_depth_vertices())
        wrong_depth = ti.Texture(ti.Format.depth32f, target.shape)
        with pytest.raises(RuntimeError, match="shape|extent"):
            recording.prepare_graph_execute(dict(bindings, depth=wrong_depth))

        depth = ti.Texture(ti.Format.depth32f, target.mip_shape(1))
        execute = recording.prepare_graph_execute(dict(bindings, depth=depth))
        execute()
        # The first green triangle (z=0.75) blocks the later red triangle (z=0.25).
        np.testing.assert_array_equal(_pixels(target, 1)[12, 16, :3], [0, 255, 0])
        np.testing.assert_array_equal(_pixels(target, 0), 17)
        np.testing.assert_array_equal(_pixels(target, 2), 93)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_graphics_mrt_distinct_mips_and_integer_id():
    gfx = ti.hardware.graphics
    color = _target()
    ids = ti.Texture(ti.Format.r32u, (128, 96), mip_levels=3)
    for level in range(3):
        data = ti.ndarray(ti.u32, ids.mip_shape(level))
        data.fill(73)
        ids.from_ndarray(data, mip_level=level)
    signed = ti.Texture(ti.Format.r32i, color.mip_shape(1))
    with _mrt_pipeline(color_targets=(gfx.ColorTarget(),) * 3) as pipeline:
        draw = pipeline.pass_draw(gfx.Draw(3), vertex_buffers={0: "vertices"})
        recording = pipeline.record_pass(
            (draw,),
            colors=(
                gfx.ColorAttachment("color", mip_level=1),
                gfx.ColorAttachment("ids", mip_level=2, clear_value=(0xFEDCBA98, 0, 0, 0)),
                gfx.ColorAttachment("signed"),
            ),
        )
        recording.execute(dict(vertices=_triangle_vertices(), color=color, ids=ids, signed=signed))
        actual = _pixels(ids, 2).view(np.uint32)
        assert actual[0, 0, 0] == 0xFEDCBA98 and actual[12, 16, 0] == 0xF1234567
        np.testing.assert_array_equal(_pixels(ids, 1).view(np.uint32), 73)
        np.testing.assert_array_equal(_pixels(color, 0), 17)
