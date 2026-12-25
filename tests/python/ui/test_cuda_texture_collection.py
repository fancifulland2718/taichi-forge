"""CUDA sampled-image collections in direct kernels and bound Graphs."""

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge.examples.graph import texture_collection
from tests import test_utils


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_collection_device_selection_update_and_old_binding():
    try:
        original, flipped, patched, replacement, restored = texture_collection.run()
    except RuntimeError as error:
        if ti.cfg.arch == ti.vulkan and "non-uniform indexing" in str(error):
            pytest.skip("Non-uniform indexing unavailable")
        raise
    np.testing.assert_allclose(original[0], [[14, 44, 21.5, 14, 14], [44, 14, 36.5, 40, 44]])
    np.testing.assert_allclose(flipped[0], original[0][::-1])
    np.testing.assert_allclose(patched[0], [[44, 22, 38.5, 40, 44], [22, 44, 27.5, 22, 14]])
    np.testing.assert_allclose(replacement[0], [[64, 22, 53.5, 60, 64], [22, 64, 32.5, 22, 14]])
    np.testing.assert_allclose(restored[0], patched[0])
    if ti.cfg.arch == ti.cuda:
        assert flipped[1] == patched[1] == ("cuda_exact_replay",)


def _upload(image, level, values):
    pixels = ti.ndarray(ti.f32, image.mip_shape(level))
    pixels.from_numpy(values)
    image.from_ndarray(pixels, mip_level=level)


def _ramp(shape, levels, offset):
    sampler = ti.hardware.sampling.SamplerConfig(mip_filter="linear")
    image = ti.Texture(ti.Format.r32f, shape, mip_levels=levels, sampler=sampler)
    for level in range(levels):
        x, y = np.indices(image.mip_shape(level), dtype=np.float32)
        _upload(image, level, offset + 100 * level + 10 * x + y)
    return image


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_cuda_collection_same_coordinates_replay_and_rebind():
    table = ti.TextureCollection((_ramp((16, 8), 3, 0), _ramp((8, 16), 2, 1000)))
    swapped = ti.TextureCollection(table.members[::-1])
    assert swapped.snapshot_id > table.snapshot_id

    @ti.kernel
    def read(
        images: ti.types.texture_collection(ndim=2, capacity=2),
        slots: ti.types.ndarray(ti.i32, 1),
        result: ti.types.ndarray(ti.f32, 3),
    ):
        for lane in slots:
            uv = ti.Vector([0.375, 0.25])
            xy = ti.Vector([2, 1])
            dx, dy = ti.Vector([0.25, 0.0]), ti.Vector([0.0, 0.0625])
            # Identical operands in one thread except for the selected member.
            for side in ti.static(range(2)):
                index = slots[lane ^ side]
                result[lane, side, 0] = images[index].fetch(xy, 1).x
                result[lane, side, 1] = images[index].sample_lod(uv, 0.5).x
                result[lane, side, 2] = images[index].sample_grad(uv, dx, dy).x
                # Only the first image owns this level.
                result[lane, side, 3] = images[index].fetch(xy, 2).x

    slots = ti.ndarray(ti.i32, 2)
    result = ti.ndarray(ti.f32, (2, 2, 4))
    # Bilinear coordinates are uv * mip_shape - 0.5. The U footprint spans
    # four texels of the wide image and two of the tall one.
    samples = np.array([[121, 91, 210, 221], [1121, 1070, 1111.5, 0]], np.float32)

    def check(expected):
        np.testing.assert_allclose(result.to_numpy(), [expected, expected[::-1]], rtol=0, atol=1e-5)

    slots.from_numpy(np.array([0, 1], np.int32))
    read(table, slots, result)
    check(samples)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(
        read,
        ti.graph.Arg(ti.graph.ArgKind.TEXTURE_COLLECTION, "images", ndim=2, capacity=2),
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "slots", ti.i32, ndim=1),
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "result", ti.f32, ndim=3),
    )
    graph = builder.compile()
    bound = graph.bind(dict(images=table, slots=slots, result=result))
    for collection, expected in ((table, samples), (swapped, samples[::-1])):
        if collection is swapped:
            bound.update(images=swapped)
        for order in ([0, 1], [1, 0]):
            slots.from_numpy(np.array(order, np.int32))
            result.fill(-1)
            graph.run(bound)
            check(expected[order])
        assert graph.execution_stats().segments[0].last_path == "cuda_exact_replay"

    revision = bound.revision
    with pytest.raises(ti.TaichiRuntimeError, match="capacity"):
        bound.update(images=ti.TextureCollection(table.members[:1]))
    assert bound.revision == revision
    result.fill(-1)
    graph.run(bound)
    check(samples)

    ti.reset()
    assert swapped.collection is None
    with pytest.raises((RuntimeError, ti.TaichiRuntimeError), match="reset|runtime"):
        read(swapped, slots, result)
    with pytest.raises((RuntimeError, ti.TaichiRuntimeError), match="reset|runtime"):
        graph.run(bound)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_cuda_collection_normalized_color_anisotropy_and_bounds():
    color = np.array([32, 64, 128, 240], np.uint8)
    rgba = ti.Texture(ti.Format.rgba8, (8, 4))
    pixels = ti.Vector.ndarray(4, ti.u8, rgba.shape)
    pixels.from_numpy(np.broadcast_to(color, (*rgba.shape, 4)).copy())
    rgba.from_ndarray(pixels)
    sampler = ti.hardware.sampling.SamplerConfig(max_anisotropy=8)
    stripe = ti.Texture(ti.Format.r32f, (64, 32), mip_levels=4, sampler=sampler)
    for level in range(stripe.mip_levels):
        values = np.zeros(stripe.mip_shape(level), np.float32)
        if level == 0:
            values[31:33, :] = 1
        _upload(stripe, level, values)
    table = ti.TextureCollection((rgba, stripe))

    @ti.kernel
    def sample(
        images: ti.types.texture_collection(ndim=2, capacity=2),
        slots: ti.types.ndarray(ndim=1),
        out: ti.types.ndarray(ti.math.vec4, 2),
    ):
        for i in slots:
            slot = slots[i]
            uv = ti.Vector([0.5, 0.5])
            out[i, 0] = images[slot].fetch(ti.Vector([1, 1]), 0)
            out[i, 1] = images[slot].sample_lod(uv, 0.0)
            for j in ti.static(range(2)):
                dx = ti.Vector([(8.0 if j == 0 else 1.0) / 64, 0.0])
                dy = ti.Vector([0.0, (1.0 if j == 0 else 8.0) / 32])
                out[i, 2 + j] = images[slot].sample_grad(uv, dx, dy)

    out = ti.Vector.ndarray(4, ti.f32, (4, 4))
    for dtype, host_type, invalid in ((ti.i32, np.int32, -1), (ti.u32, np.uint32, 0xFFFFFFFF)):
        slots = ti.ndarray(dtype, 4)
        slots.from_numpy(np.array([0, 1, 2, invalid], host_type))
        out.fill(-1)
        sample(table, slots, out)
        rows = out.to_numpy()
        np.testing.assert_allclose(rows[0], np.tile(color / 255, (4, 1)), atol=1e-6)
        np.testing.assert_allclose(rows[1, :2, 0], [0, 1], atol=1e-6)
        # Direction matters, but the exact anisotropic tap pattern varies by GPU.
        across, along = rows[1, 2:, 0]
        assert 0 <= across < along - 0.25 and abs(along - 1) < 0.1
        np.testing.assert_array_equal(rows[2:], 0)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_cuda_collection_requires_2d_complete_uploads_and_integer_slots():
    line = ti.Texture(ti.Format.r32f, (4,))
    _upload(line, 0, np.ones(line.shape, np.float32))
    with pytest.raises((RuntimeError, ValueError), match="2D"):
        ti.TextureCollection((line,))

    @ti.kernel
    def read(images: ti.types.texture_collection(ndim=2, capacity=1)) -> ti.f32:
        return images[0].fetch(ti.Vector([0, 0]), 0).x

    @ti.kernel
    def invalid(images: ti.types.texture_collection(ndim=2, capacity=1)) -> ti.f32:
        return images[0.5].fetch(ti.Vector([0, 0]), 0).x

    image = ti.Texture(ti.Format.r32f, (4, 2), mip_levels=2)
    _upload(image, 0, np.full(image.shape, 7, np.float32))
    table = ti.TextureCollection((image,))
    with pytest.raises((RuntimeError, ti.TaichiRuntimeError), match="all mip levels"):
        read(table)
    _upload(image, 1, np.zeros(image.mip_shape(1), np.float32))
    assert read(table) == 7
    with pytest.raises(ti.TaichiTypeError, match="i32 or u32"):
        invalid(table)
