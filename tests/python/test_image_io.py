import os

import numpy as np
import pytest
from taichi_forge.lang.misc import get_host_arch_list
from taichi_forge.lang.util import to_numpy_type

import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=ti.cpu)
def test_png_unsigned_full_range(tmp_path):
    for dtype in (np.uint16, np.uint32, np.uint64):
        top = int(np.iinfo(dtype).max)
        unit = top // 255
        # Check both sides of every quantization boundary without using
        # NumPy arithmetic at the source width for the reference.
        values = [0] + [x for i in range(1, 256) for x in (i * unit - 1, i * unit)]
        rgba = np.broadcast_to(np.array(values, dtype)[:, None, None], (len(values), 2, 4)).copy()
        path = str(tmp_path / f"{dtype.__name__}.png")
        ti.tools.imwrite(rgba, path)
        expected = np.array([x * 255 // top for x in values], np.uint8)
        np.testing.assert_array_equal(ti.tools.imread(path), np.broadcast_to(expected[:, None, None], rgba.shape))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_png_half_precision(tmp_path):
    if ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not (caps.get("spirv_has_float16") and caps.get("spirv_has_int16_storage")):
            pytest.skip("Vulkan field needs half-precision arithmetic and storage")
    pixels = np.array([[-1, 0, 0.5, 0.75, 1, 2], [0, 0.25, 0.1, 0.2, 0.9, 1]], np.float16).T.copy()
    field = ti.field(ti.f16, shape=pixels.shape)
    field.from_numpy(pixels)
    for channels in (1, 3, 4):
        src = np.repeat(pixels[..., None], channels, axis=2)
        ref = (np.clip(src.astype(np.float32), 0, 1) * 255).astype(np.uint8)
        path = str(tmp_path / f"half-{channels}.png")
        ti.tools.imwrite(field if channels == 1 else src, path)
        np.testing.assert_array_equal(ti.tools.imread(path), ref)


# jpg is also supported but hard to test here since it's lossy:
@pytest.mark.parametrize("comp,ext", [(3, "bmp"), (1, "png"), (3, "png"), (4, "png")])
@pytest.mark.parametrize("resx,resy", [(201, 173)])
@pytest.mark.parametrize("is_field", [False, True])
@pytest.mark.parametrize("dt", [ti.u8])
@test_utils.test(arch=get_host_arch_list())
def test_image_io(resx, resy, comp, ext, is_field, dt):
    if comp != 1:
        shape = (resx, resy, comp)
    else:
        shape = (resx, resy)
    if is_field:
        pixel_t = ti.field(dt, shape)
    pixel = np.random.randint(256, size=shape, dtype=to_numpy_type(dt))
    if is_field:
        pixel_t.from_numpy(pixel)
    fn = test_utils.make_temp_file(suffix="." + ext)
    if is_field:
        ti.tools.imwrite(pixel_t, fn)
    else:
        ti.tools.imwrite(pixel, fn)
    pixel_r = ti.tools.imread(fn)
    if comp == 1:
        # from (resx, resy, 1) to (resx, resy)
        pixel_r = pixel_r.reshape((resx, resy))
    assert (pixel_r == pixel).all()
    os.remove(fn)


@pytest.mark.parametrize("comp,ext", [(3, "png"), (4, "png")])
@pytest.mark.parametrize("resx,resy", [(91, 81)])
@pytest.mark.parametrize("dt", [ti.f32, ti.f64])
@test_utils.test(arch=get_host_arch_list())
def test_image_io_vector(resx, resy, comp, ext, dt):
    shape = (resx, resy)
    pixel = np.random.rand(*shape, comp).astype(to_numpy_type(dt))
    pixel_t = ti.Vector.field(comp, dt, shape)
    pixel_t.from_numpy(pixel)
    fn = test_utils.make_temp_file(suffix="." + ext)
    ti.tools.imwrite(pixel_t, fn)
    pixel_r = (ti.tools.imread(fn).astype(to_numpy_type(dt)) + 0.5) / 256.0
    assert np.allclose(pixel_r, pixel, atol=2e-2)
    os.remove(fn)


@pytest.mark.parametrize("comp,ext", [(3, "png")])
@pytest.mark.parametrize("resx,resy", [(91, 81)])
@pytest.mark.parametrize("dt", [ti.u16, ti.u32, ti.u64])
@test_utils.test(arch=get_host_arch_list())
def test_image_io_uint(resx, resy, comp, ext, dt):
    shape = (resx, resy)
    np_type = to_numpy_type(dt)
    # Repeat each byte across the wider channel to encode exactly the
    # same normalized intensity in both formats, including full white.
    expected = np.random.randint(256, size=(*shape, comp), dtype=np.uint8)
    pixel = expected.astype(np_type) * (np.iinfo(np_type).max // 255)
    pixel_t = ti.Vector.field(comp, dt, shape)
    pixel_t.from_numpy(pixel)
    fn = test_utils.make_temp_file(suffix="." + ext)
    ti.tools.imwrite(pixel_t, fn)
    np.testing.assert_array_equal(ti.tools.imread(fn), expected)
    os.remove(fn)


@pytest.mark.parametrize("comp", [1, 3])
@pytest.mark.parametrize("resx,resy", [(91, 81)])
@pytest.mark.parametrize("scale", [1, 2, 3])
@test_utils.test(arch=get_host_arch_list())
def test_image_resize_sum(resx, resy, comp, scale):
    shape = (resx, resy)
    if comp != 1:
        shape = shape + (comp,)
    old_img = np.random.rand(*shape).astype(np.float32)
    if resx == resy:
        new_img = ti.tools.imresize(old_img, resx * scale)
    else:
        new_img = ti.tools.imresize(old_img, resx * scale, resy * scale)
    assert np.sum(old_img) * scale**2 == test_utils.approx(np.sum(new_img))
