"""Convenience uploads must obey the same image/layout contract as recordings."""

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_texture_pil_upload_and_download():
    Image = pytest.importorskip("PIL.Image")
    width, height = 32, 16
    y, x = np.indices((height, width))
    pixels = np.stack([x * 8, y * 16, x + y, (x + y) % 2 * 255], axis=2).astype(np.uint8)
    rgb = pixels[..., :3]

    @ti.kernel
    def sample(tex: ti.types.texture(2), dst: ti.types.ndarray(ti.f32, 3)):
        for i, j in ti.ndrange(width, height):
            value = tex.fetch(ti.Vector([i, j]), 0)
            for k in ti.static(range(4)):
                dst[i, j, k] = value[k]

    for source in (rgb, pixels):
        tex = ti.Texture(ti.Format.rgba8, (width, height))
        tex.from_image(Image.fromarray(source))
        actual = np.empty((width, height, 4), np.float32)
        sample(tex, actual)
        np.testing.assert_array_equal(np.rint(actual[..., :3] * 255), np.rot90(rgb))
        np.testing.assert_array_equal(actual[..., 3], 1)
        image = tex.to_image()
        assert image.mode == "RGB" and image.size == (width, height)
        np.testing.assert_array_equal(np.asarray(image), rgb)

    # Test export independently using the raw x-contiguous upload path.
    tex = ti.Texture(ti.Format.rgba8, (width, height))
    src = ti.Vector.ndarray(4, ti.u8, shape=(width, height))
    src.from_numpy(pixels[:, ::-1].copy().reshape(width, height, 4))
    tex.from_ndarray(src)
    np.testing.assert_array_equal(np.asarray(tex.to_image()), rgb)


@pytest.mark.parametrize("source_kind", ["ndarray", "field"])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=True)
def test_texture_upload_1d_reuses_live_graph(source_kind):
    pixels = ti.ndarray(ti.u8, 4) if source_kind == "ndarray" else ti.field(ti.u8, shape=4)
    image = ti.Texture(ti.Format.r8, (4,))
    upload = image.from_ndarray if source_kind == "ndarray" else image.from_field
    result = ti.ndarray(ti.f32, 4, needs_grad=True)
    loss = ti.ndarray(ti.f32, 1, needs_grad=True)

    @ti.kernel
    def sample(
        texture: ti.types.texture(num_dimensions=1), output: ti.types.ndarray(ti.f32, 1)
    ):
        for i in output:
            output[i] = texture.fetch(ti.Vector([i]), 0).x

    @ti.kernel
    def energy(
        output: ti.types.ndarray(ti.f32, 1, needs_grad=True),
        value: ti.types.ndarray(ti.f32, 1, needs_grad=True),
    ):
        for i in output:
            value[0] += 0.5 * output[i] * output[i]

    builder = ti.graph.GraphBuilder()
    builder.dispatch(
        sample,
        ti.graph.Arg(ti.graph.ArgKind.TEXTURE, "image", ndim=1),
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "output", ti.f32, ndim=1),
    )
    graph = builder.compile()
    bound = graph.bind(dict(image=image, output=result))
    for values in ([0, 64, 128, 255], [255, 128, 64, 0]):
        pixels.from_numpy(np.array(values, np.uint8))
        upload(pixels)
        graph.run(bound)
        result.grad.fill(0)
        loss.fill(0)
        loss.grad.fill(1)
        energy(result, loss)
        energy.grad(result, loss)
        expected = np.array(values, np.float32) / 255
        np.testing.assert_allclose(result.to_numpy(), expected, atol=1e-6)
        np.testing.assert_allclose(result.grad.to_numpy(), expected, atol=1e-6)
    graph.close()


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_texture_upload_rejects_incompatible_storage_before_copy():
    image = ti.Texture(ti.Format.r32f, (3, 5))
    for shape, dtype in (((15,), ti.f32), ((3, 4), ti.f32), ((3, 5), ti.u8)):
        source = ti.ndarray(dtype, shape)
        with pytest.raises(RuntimeError, match="[Tt]exture upload"):
            image.from_ndarray(source)
