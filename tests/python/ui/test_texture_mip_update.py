"""A device producer, mip upload and sampled readers share one bound Graph."""

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


def _initialized_image(cuda, tag):
    image = ti.Texture(
        ti.Format.r32f, (16, 8), mip_levels=3, sampler=ti.hardware.sampling.SamplerConfig(mip_filter="linear")
    )
    expected = []
    for level in range(image.mip_levels):
        shape = image.mip_shape(level)
        x, y = np.indices(shape, dtype=np.float32)
        data = tag + 100 * level + 10 * x + y
        expected.append(data)
        source = ti.ndarray(ti.f32, shape)
        # Vulkan uploads raw texels with x varying fastest.
        source.from_numpy(data if cuda else data.T.copy().reshape(shape))
        image.from_ndarray(source, mip_level=level)
    return image, expected


@pytest.mark.parametrize("offset,extent", [((0, 0), None), ((2, 1), (3, 2))], ids=["whole", "rectangle"])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_texture_mip_update_graph_replay_and_rebind(offset, extent):
    cuda = ti.lang.impl.current_cfg().arch == ti.cuda
    first, original = _initialized_image(cuda, -500)
    second, replacement = _initialized_image(cuda, -1000)
    w, h = extent or first.mip_shape(1)
    shape = (w, h) if cuda else (h, w)
    seed = ti.ndarray(ti.f32, 1)
    pixels, other_pixels = (ti.ndarray(ti.f32, shape) for _ in range(2))
    fetched = ti.ndarray(ti.f32, (3, 16, 8))
    filtered = ti.ndarray(ti.f32, 2)

    @ti.kernel
    def produce(base: ti.types.ndarray(ti.f32, 1), patch: ti.types.ndarray(ti.f32, 2)):
        for x, y in ti.ndrange(w, h):
            value = base[0] + 10 * x + y
            if ti.static(cuda):
                patch[x, y] = value
            else:
                patch[y, x] = value

    @ti.kernel
    def fetch(tex: ti.types.texture(2), result: ti.types.ndarray(ti.f32, 3)):
        for level in ti.static(range(3)):
            for x, y in ti.ndrange(16 >> level, 8 >> level):
                result[level, x, y] = tex.fetch(ti.Vector([x, y]), level).x

    @ti.kernel
    def sample(tex: ti.types.texture(2), result: ti.types.ndarray(ti.f32, 1)):
        # Texel (3, 1) at level one lies inside both update regions.
        uv = ti.Vector([0.4375, 0.375])
        result[0] = tex.sample_lod(uv, 1.0).x
        result[1] = tex.sample_lod(uv, 0.5).x

    region = dict(mip_level=1, offset=offset, extent=extent)
    if cuda:
        upload = ti.hardware.image.CudaBufferToImageRecording(source="pixels", destination="image", **region)
    else:
        upload = ti.hardware.image.VulkanBufferToImageRecording(
            source="pixels", destination="image", image_region=ti.hardware.image.VulkanImageRegion(**region)
        )

    def array_arg(name, ndim):
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.f32, ndim=ndim)

    builder = ti.graph.GraphBuilder()
    texture = ti.graph.Arg(ti.graph.ArgKind.TEXTURE, "image", ndim=2)
    builder.dispatch(produce, array_arg("seed", 1), array_arg("pixels", 2))
    builder.append_native(upload, admission="auto")
    builder.dispatch(fetch, texture, array_arg("fetched", 3))
    builder.dispatch(sample, texture, array_arg("filtered", 1))
    graph = builder.compile()
    bound = graph.bind(dict(seed=seed, pixels=pixels, image=first, fetched=fetched, filtered=filtered))

    def check_levels(expected):
        result = fetched.to_numpy()
        for i, data in enumerate(expected):
            np.testing.assert_array_equal(result[i, : data.shape[0], : data.shape[1]], data)

    def replay(base, expected, *, path="cuda_exact_replay"):
        seed.fill(base)
        graph.run(bound)
        if cuda:
            (segment,) = graph.execution_stats().segments
            assert segment.dispatch_count == 4
            if path is not None:
                assert segment.last_path == path
            else:
                assert segment.last_path in ("cuda_capture", "cuda_exact_replay")
        x, y = np.indices((w, h), dtype=np.float32)
        i, j = offset
        patch = base + 10 * x + y
        expected[1][i : i + w, j : j + h] = patch
        np.testing.assert_array_equal(bound.snapshot()["pixels"].to_numpy(), patch if cuda else patch.T)
        check_levels(expected)
        center = expected[1][3, 1]
        fine = expected[0][6:8, 2:4].mean()
        np.testing.assert_allclose(filtered.to_numpy(), [center, (center + fine) / 2], rtol=0, atol=1e-5)

    replay(17, original, path="cuda_capture")
    revision = bound.revision
    invalid = [dict(pixels=ti.ndarray(ti.f32, (1, 1))), dict(image=ti.Texture(ti.Format.r32f, (16, 8)))]
    if cuda:
        invalid.append(dict(pixels=ti.ndarray(ti.f32, (h, w))))  # Same bytes, wrong pitch.
    if extent is not None:
        # The rectangle fits the allocation but extends beyond its 4 by 2 mip.
        invalid.append(dict(image=ti.Texture(ti.Format.r32f, (8, 4), mip_levels=3)))
    errors = (ti.TaichiRuntimeError, ValueError, TypeError) if cuda else (RuntimeError, ValueError)
    for change in invalid:
        with pytest.raises(errors):
            bound.update(**change)
        assert bound.revision == revision
    replay(61, original)
    bound.update(pixels=other_pixels)
    replay(93, original, path="cuda_capture")
    bound.update(image=second)
    replay(125, replacement, path="cuda_capture")
    fetch(first, fetched)
    check_levels(original)
    bound.update(pixels=pixels, image=first)
    # Returning to an old pair may recapture if its cache entry was evicted.
    replay(233, original, path=None)
    replay(317, original)
    fetch(second, fetched)
    check_levels(replacement)
    graph.close()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_cuda_image_update_requires_full_initialization_and_packed_channels():
    recording = ti.hardware.image.CudaBufferToImageRecording
    for invalid in (dict(mip_level=True), dict(offset=(-1, 0)), dict(extent=(1, 0)), dict(offset=(0, 1, 0))):
        with pytest.raises((ValueError, TypeError)):
            recording(**invalid)

    @ti.kernel
    def sample(tex: ti.types.texture(2), out: ti.types.ndarray(ti.f32, 3)):
        for x, y in ti.ndrange(5, 3):
            color = tex.fetch(ti.Vector([x, y]), 1)
            for c in ti.static(range(4)):
                out[x, y, c] = color[c]

    image = ti.Texture(ti.Format.rgba8, (11, 7), mip_levels=2)
    base = ti.Vector.ndarray(4, ti.u8, image.shape)
    base.fill(0)
    image.from_ndarray(base)
    patch = ti.Vector.ndarray(4, ti.u8, (3, 2))
    output = ti.ndarray(ti.f32, (5, 3, 4))
    builder = ti.graph.GraphBuilder()
    builder.append_native(recording(fmt=ti.Format.rgba8, mip_level=1, offset=(1, 1), extent=(3, 2)), admission="auto")
    builder.dispatch(
        sample,
        ti.graph.Arg(ti.graph.ArgKind.TEXTURE, "destination", ndim=2),
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "out", ti.f32, ndim=3),
    )
    graph = builder.compile()
    bindings = dict(source=patch, destination=image, out=output)
    with pytest.raises(ti.TaichiRuntimeError, match="initialization"):
        graph.bind(bindings)
    initial = ti.Vector.ndarray(4, ti.u8, (5, 3))
    initial.fill(17)
    image.from_ndarray(initial, mip_level=1)
    with pytest.raises((ti.TaichiRuntimeError, TypeError, ValueError)):
        graph.bind(dict(bindings, source=ti.ndarray(ti.f32, (3, 2))))
    bound = graph.bind(bindings)
    expected = np.full((5, 3, 4), 17, np.uint8)
    for bias in (0, 32):
        values = np.arange(24, dtype=np.uint8).reshape(3, 2, 4) + bias
        patch.from_numpy(values)
        graph.run(bound)
        expected[1:4, 1:3] = values
        np.testing.assert_allclose(output.to_numpy(), expected / 255.0, atol=1e-6)
    graph.close()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_cuda_selected_image_update_retains_copy_operands():
    from tests.python.aot.graph.test_aot_binding_recipe_export import selected

    @ti.kernel
    def read(tex: ti.types.texture(2), out: ti.types.ndarray(ti.f32, 1)):
        out[0] += tex.fetch(ti.Vector([2, 1]), 1).x

    builder = ti.graph.GraphBuilder()
    builder.append_native(
        ti.hardware.image.CudaBufferToImageRecording(mip_level=1, offset=(2, 1), extent=(3, 2)), admission="auto"
    )
    builder.dispatch(
        read,
        ti.graph.Arg(ti.graph.ArgKind.TEXTURE, "destination", ndim=2),
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "out", ti.f32, ndim=1),
    )
    image, _ = _initialized_image(True, -500)
    pixels = ti.ndarray(ti.f32, (3, 2))
    output = ti.ndarray(ti.f32, 1)
    output.fill(0)
    with selected(builder.freeze()) as executor:
        bindings = dict(source=pixels, destination=image, out=output)
        bound = executor.bind(bindings)
        pixels.fill(5)
        executor.run(bound)
        np.testing.assert_array_equal(output.to_numpy(), [5])
        other, _ = _initialized_image(True, -1000)
        for change in (dict(source=ti.ndarray(ti.f32, (3, 2))), dict(destination=other)):
            with pytest.raises((ValueError, RuntimeError, ti.TaichiRuntimeError), match="non-updatable"):
                bound.update(**change)
        # A failed publication must not invalidate the original executable.
        for value in (11, 17):
            pixels.fill(value)
            executor.run(bound)
        # No intervening host read. Retiring the wrapper cannot drop an
        # in-flight update or the read which immediately follows it.
        image._delete_runtime_texture()
    np.testing.assert_array_equal(output.to_numpy(), [5 + 11 + 17])
