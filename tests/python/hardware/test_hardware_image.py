import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge.graph._ir import GraphAccess
from tests import test_utils


@pytest.mark.parametrize(
    "fmt,dtype,host,channels",
    [(ti.Format.r32f, ti.f32, np.float32, 1), (ti.Format.rgba8, ti.u8, np.uint8, 4)],
)
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_image_same_texture_distinct_mips(fmt, dtype, host, channels):
    image = ti.hardware.image
    region = image.VulkanImageRegion
    tex = ti.Texture(fmt, (32, 16), mip_levels=3)
    coarse = (np.arange(8 * 16 * channels).reshape(8, 16, channels) % 127).astype(host)
    base = coarse.repeat(2, axis=0).repeat(2, axis=1)
    sentinel = np.full((4, 8, channels), 33, host)

    def upload(level, data):
        buf = ti.ndarray(dtype, data.size)
        buf.from_numpy(data.ravel())
        image.copy_buffer_to_image(tex, buf, image_region=region(mip_level=level))
        return buf

    def check(level, expected):
        buf = ti.ndarray(dtype, expected.size)
        image.copy_image_to_buffer(buf, tex, image_region=region(mip_level=level))
        np.testing.assert_array_equal(buf.to_numpy().reshape(expected.shape), expected)

    inputs = [upload(0, base), upload(1, np.zeros_like(coarse)), upload(2, sentinel)]
    image.copy(tex, tex, source_region=region(extent=(16, 8, 1)), destination_region=region(mip_level=1))
    check(1, base[:8, :16])
    check(0, base)
    with pytest.raises(RuntimeError, match="must not alias"):
        image.copy(tex, tex)
    with pytest.raises(RuntimeError, match="must not alias"):
        image.blit(tex, tex)
    try:
        image.blit(tex, tex, destination_region=region(mip_level=1), filter="linear")
    except RuntimeError as exc:
        if "unsupported for the selected format and filter" in str(exc):
            pytest.skip("Vulkan device lacks linear blit support for the tested format")
        raise
    check(0, base)
    check(1, coarse)
    check(2, sentinel)
    del inputs


@test_utils.test(arch=ti.vulkan, offline_cache=False)
@pytest.mark.parametrize("source_kind", ["scalar_field", "vector_array"])
def test_buffer_image_dense_ranges_prepare_once_and_preserve_padding(
    source_kind, monkeypatch
):
    width, height, pitch = 3, 2, 5
    texture = ti.Texture(ti.Format.rgba32f, (width, height))
    if source_kind == "scalar_field":
        field = ti.field(ti.f32)
        fields = ti.FieldsBuilder()
        fields.dense(ti.ij, (12, 4)).place(field)
        tree = fields.finalize()
        field.fill(-11)
        source = ti.experimental.ndarray_view(
            field, slices=(slice(1, 11), slice(None))
        )
    else:
        field = ti.Vector.ndarray(4, ti.f32, shape=12)
        field.fill(-11)
        source = ti.experimental.ndarray_view(field, slices=(slice(1, 11),))
    destination = ti.field(ti.f32, shape=(12, 4))
    destination.fill(-99)
    target = ti.experimental.ndarray_view(
        destination, slices=(slice(1, 11), slice(None))
    )
    layout = ti.hardware.image.VulkanBufferImageLayout(row_length=pitch)
    upload = ti.hardware.image.VulkanBufferToImageRecording(
        source="pixels", destination="image", buffer_layout=layout
    )
    download = ti.hardware.image.VulkanImageToBufferRecording(
        source="image", destination="result", buffer_layout=layout
    )
    builder = ti.graph.GraphBuilder()
    builder.append_native(upload, admission="auto")
    builder.append_native(download, admission="auto")
    graph = builder.compile()
    bindings = graph.bind({"pixels": source, "image": texture, "result": target})

    def unexpected_prepare(*args, **kwargs):
        raise AssertionError("image layout/descriptor preparation entered replay")

    with monkeypatch.context() as patched:
        patched.setattr(type(upload), "_prepare_packet", unexpected_prepare)
        patched.setattr(type(download), "_prepare_packet", unexpected_prepare)
        patched.setattr(type(upload), "_native_binding", unexpected_prepare)
        patched.setattr(type(download), "_native_binding", unexpected_prepare)
        for base in (0, 100, 200):
            values = np.arange(48, dtype=np.float32).reshape(12, 4) + base
            field.from_numpy(values)
            graph.run(bindings)
            expected = np.full((12, 4), -99, dtype=np.float32)
            for row in range(height):
                start = 1 + row * pitch
                expected[start:start + width] = values[start:start + width]
            np.testing.assert_array_equal(destination.to_numpy(), expected)
    if source_kind == "scalar_field":
        tree.destroy()
        with pytest.raises(RuntimeError, match="destroyed|retired|invalid|SNodeTree"):
            graph.run(bindings)
    graph.close()


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_buffer_image_dense_layout_rejection_preserves_existing_binding():
    field = ti.field(ti.f32, shape=16)
    field.from_numpy(np.arange(16, dtype=np.float32))
    texture = ti.Texture(ti.Format.r32f, (4, 2))
    output = ti.ndarray(ti.f32, 8)
    source = ti.experimental.ndarray_view(field, slices=(slice(2, 10),))
    upload = ti.hardware.image.VulkanBufferToImageRecording()
    builder = ti.graph.GraphBuilder()
    builder.append_native(upload, admission="auto")
    graph = builder.compile()
    bindings = graph.bind({"source": source, "destination": texture})
    revision = bindings.revision
    for view, reason in (
        (ti.experimental.ndarray_view(field, slices=(slice(0, 16, 2),)), "compact"),
        (ti.experimental.ndarray_view(field, slices=(slice(0, 2),)), "too small"),
    ):
        with pytest.raises(RuntimeError, match=reason):
            bindings.update(source=view)
        assert bindings.revision == revision
    graph.run(bindings)
    ti.hardware.image.copy_image_to_buffer(output, texture)
    np.testing.assert_array_equal(output.to_numpy(), np.arange(2, 10))
    ti.reset()
    with pytest.raises(RuntimeError, match="compiled before ti.reset"):
        graph.run(bindings)


@test_utils.test(arch=ti.cpu)
def test_vulkan_image_copy_rejects_non_vulkan_runtime():
    with pytest.raises(RuntimeError, match="requires the Vulkan backend"):
        ti.hardware.image.VulkanImageCopyRecording()


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_image_copy_direct_graph_ordering_and_lifetime():
    source = ti.Texture(ti.Format.r32f, (4, 4))
    destination = ti.Texture(ti.Format.r32f, (4, 4))
    output = ti.ndarray(ti.f32, shape=(4, 4))

    @ti.kernel
    def write(
        texture: ti.types.rw_texture(
            num_dimensions=2, fmt=ti.Format.r32f, lod=0
        ),
        base: ti.f32,
    ):
        for i, j in ti.ndrange(4, 4):
            texture.store(
                ti.Vector([i, j]),
                ti.Vector([base + i * 10.0 + j, 0.0, 0.0, 0.0]),
            )

    @ti.kernel
    def read(
        texture: ti.types.texture(num_dimensions=2),
        result: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ):
        for i, j in ti.ndrange(4, 4):
            result[i, j] = texture.fetch(ti.Vector([i, j]), 0).x

    pattern = np.fromfunction(lambda i, j: i * 10 + j, (4, 4), dtype=np.float32)
    for iteration in range(16):
        base = float(iteration * 100)
        write(source, base)
        write(destination, -1000.0 - base)
        assert ti.hardware.image.copy(destination, source) is destination
        read(destination, output)
        np.testing.assert_allclose(output.to_numpy(), pattern + base)

    recording = ti.hardware.image.VulkanImageCopyRecording(
        source="input", destination="output"
    )
    assert tuple(
        (effect.resource, effect.access) for effect in recording.resource_effects
    ) == (("input", GraphAccess.READ), ("output", GraphAccess.WRITE))
    builder = ti.graph.GraphBuilder()
    builder.append_native(recording, admission="auto")
    graph = builder.compile()
    write(source, 2000.0)
    write(destination, -2000.0)
    graph.run({"input": source, "output": destination})
    read(destination, output)
    np.testing.assert_allclose(output.to_numpy(), pattern + 2000.0)
    assert graph._debug_info["optimization"]["backend_command_nodes"] == 1

    ti.reset()
    with pytest.raises(RuntimeError, match="previous Taichi runtime"):
        recording.validate_graph_lifetime()
    with pytest.raises(RuntimeError, match="compiled before ti.reset"):
        graph.run({"input": source, "output": destination})


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_image_copy_validation():
    source = ti.Texture(ti.Format.r32f, (4, 4))
    different_extent = ti.Texture(ti.Format.r32f, (2, 2))
    different_format = ti.Texture(ti.Format.rgba8, (4, 4))
    recording = ti.hardware.image.VulkanImageCopyRecording()

    with pytest.raises(RuntimeError, match="extents"):
        recording.execute(
            {"source": source, "destination": different_extent}
        )
    with pytest.raises(RuntimeError, match="formats"):
        recording.execute(
            {"source": source, "destination": different_format}
        )
    with pytest.raises(RuntimeError, match="must not alias"):
        recording.execute({"source": source, "destination": source})


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_image_region_copy_preserves_pixels_outside_region():
    source = ti.Texture(ti.Format.r32f, (6, 6))
    destination = ti.Texture(ti.Format.r32f, (6, 6))
    output = ti.ndarray(ti.f32, shape=(6, 6))

    @ti.kernel
    def write_pattern(
        texture: ti.types.rw_texture(
            num_dimensions=2, fmt=ti.Format.r32f, lod=0
        ),
        base: ti.f32,
    ):
        for i, j in ti.ndrange(6, 6):
            texture.store(
                ti.Vector([i, j]),
                ti.Vector([base + i * 10.0 + j, 0.0, 0.0, 0.0]),
            )

    @ti.kernel
    def read(
        texture: ti.types.texture(num_dimensions=2),
        result: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ):
        for i, j in ti.ndrange(6, 6):
            result[i, j] = texture.fetch(ti.Vector([i, j]), 0).x

    write_pattern(source, 0.0)
    write_pattern(destination, -1000.0)
    source_region = ti.hardware.image.VulkanImageRegion(
        offset=(1, 2), extent=(3, 2)
    )
    destination_region = ti.hardware.image.VulkanImageRegion(offset=(2, 1))
    recording = ti.hardware.image.VulkanImageCopyRecording(
        source_region=source_region,
        destination_region=destination_region,
    )
    assert recording.resource_effects[0].subresource == (
        "image",
        0,
        0,
        1,
        (1, 2, 0),
        (3, 2, 1),
    )
    assert recording.resource_effects[0].to_dict()["subresource"] == (
        "image",
        0,
        0,
        1,
        (1, 2, 0),
        (3, 2, 1),
    )
    assert recording.resource_effects[1].subresource[-1] == (3, 2, 1)

    builder = ti.graph.GraphBuilder()
    builder.append_native(recording, admission="auto")
    graph = builder.compile()
    graph.run({"source": source, "destination": destination})
    read(destination, output)
    actual = output.to_numpy()
    expected = np.fromfunction(
        lambda i, j: -1000.0 + i * 10.0 + j,
        (6, 6),
        dtype=np.float32,
    )
    expected[2:5, 1:3] = np.fromfunction(
        lambda i, j: (i + 1) * 10.0 + (j + 2),
        (3, 2),
        dtype=np.float32,
    )
    np.testing.assert_allclose(actual, expected)

    unsupported = ti.hardware.image.VulkanImageCopyRecording(
        source_region=ti.hardware.image.VulkanImageRegion(
            extent=(1, 1), mip_level=1
        ),
        destination_region=ti.hardware.image.VulkanImageRegion(extent=(1, 1)),
    )
    with pytest.raises(RuntimeError, match="mip level"):
        unsupported.execute({"source": source, "destination": destination})


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_buffer_image_region_round_trip_with_pitch_and_offset():
    texture = ti.Texture(ti.Format.r32f, (5, 4))
    image_region = ti.hardware.image.VulkanImageRegion(
        offset=(1, 1), extent=(3, 2)
    )
    layout = ti.hardware.image.VulkanBufferImageLayout(
        byte_offset=8, row_length=5, image_height=4
    )
    source_values = np.full(20, -99.0, dtype=np.float32)
    source_values[2:5] = (10.0, 11.0, 12.0)
    source_values[7:10] = (20.0, 21.0, 22.0)
    source = ti.ndarray(ti.f32, shape=20)
    destination = ti.ndarray(ti.f32, shape=20)
    source.from_numpy(source_values)
    destination.from_numpy(np.full(20, -77.0, dtype=np.float32))

    upload = ti.hardware.image.VulkanBufferToImageRecording(
        source="input_buffer",
        destination="image",
        buffer_layout=layout,
        image_region=image_region,
    )
    download = ti.hardware.image.VulkanImageToBufferRecording(
        source="image",
        destination="output_buffer",
        buffer_layout=layout,
        image_region=image_region,
    )
    assert upload.resource_effects[0].access == GraphAccess.READ
    assert upload.resource_effects[1].subresource[-1] == (3, 2, 1)

    builder = ti.graph.GraphBuilder()
    builder.append_native(upload, admission="auto")
    builder.append_native(download, admission="auto")
    graph = builder.compile()
    graph.run(
        {
            "input_buffer": source,
            "image": texture,
            "output_buffer": destination,
        }
    )
    ti.sync()
    actual = destination.to_numpy()
    np.testing.assert_allclose(actual[2:5], source_values[2:5])
    np.testing.assert_allclose(actual[7:10], source_values[7:10])
    untouched = np.ones(20, dtype=bool)
    untouched[2:5] = False
    untouched[7:10] = False
    np.testing.assert_allclose(actual[untouched], -77.0)

    too_small = ti.ndarray(ti.f32, shape=4)
    with pytest.raises(RuntimeError, match="too small"):
        upload.execute({"input_buffer": too_small, "image": texture})
    misaligned = ti.hardware.image.VulkanBufferToImageRecording(
        buffer_layout=ti.hardware.image.VulkanBufferImageLayout(byte_offset=2),
        image_region=image_region,
    )
    with pytest.raises(RuntimeError, match="texel block size"):
        misaligned.execute({"source": source, "destination": texture})

    excessive_pitch = ti.hardware.image.VulkanBufferToImageRecording(
        buffer_layout=ti.hardware.image.VulkanBufferImageLayout(
            row_length=0x7FFFFFFF
        ),
        image_region=image_region,
    )
    with pytest.raises(RuntimeError, match="row pitch"):
        excessive_pitch.execute({"source": source, "destination": texture})


@test_utils.test(arch=ti.vulkan, offline_cache=False, debug=True)
def test_vulkan_byte_aligned_buffer_image_copy_passes_validation():
    texture = ti.Texture(ti.Format.r8, (1, 1))
    source = ti.ndarray(ti.u8, shape=4)
    destination = ti.ndarray(ti.u8, shape=4)
    source.from_numpy(np.array([0, 123, 0, 0], dtype=np.uint8))
    destination.from_numpy(np.zeros(4, dtype=np.uint8))
    layout = ti.hardware.image.VulkanBufferImageLayout(byte_offset=1)
    region = ti.hardware.image.VulkanImageRegion(extent=(1, 1))
    ti.hardware.image.copy_buffer_to_image(
        texture, source, buffer_layout=layout, image_region=region
    )
    ti.hardware.image.copy_image_to_buffer(
        destination, texture, buffer_layout=layout, image_region=region
    )
    np.testing.assert_array_equal(
        destination.to_numpy(), np.array([0, 123, 0, 0], dtype=np.uint8)
    )


@test_utils.test(arch=ti.vulkan, offline_cache=False, debug=True)
def test_vulkan_image_blit_is_feature_gated_and_scales():
    source = ti.Texture(ti.Format.r32f, (4, 4))
    destination = ti.Texture(ti.Format.r32f, (2, 2))
    output = ti.ndarray(ti.f32, shape=(2, 2))

    @ti.kernel
    def fill(
        texture: ti.types.rw_texture(
            num_dimensions=2, fmt=ti.Format.r32f, lod=0
        )
    ):
        for i, j in ti.ndrange(4, 4):
            texture.store(ti.Vector([i, j]), ti.Vector([7.0, 0.0, 0.0, 0.0]))

    @ti.kernel
    def read(
        texture: ti.types.texture(num_dimensions=2),
        result: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ):
        for i, j in ti.ndrange(2, 2):
            result[i, j] = texture.fetch(ti.Vector([i, j]), 0).x

    fill(source)
    recording = ti.hardware.image.VulkanImageBlitRecording(filter="linear")
    assert recording.queue == "graphics"
    try:
        recording.execute({"source": source, "destination": destination})
    except RuntimeError as exc:
        if "unsupported for the selected format and filter" in str(exc):
            pytest.skip("active Vulkan device does not support linear r32f blit")
        raise
    read(destination, output)
    np.testing.assert_allclose(output.to_numpy(), 7.0)

    with pytest.raises(ValueError, match="filter"):
        ti.hardware.image.VulkanImageBlitRecording(filter="cubic")
