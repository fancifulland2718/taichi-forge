import weakref
from collections import OrderedDict

import numpy as np
from taichi_forge._lib import core as _ti_core
from taichi_forge.types import ndarray as ndarray_type
from taichi_forge.lang import ops
from taichi_forge.lang._texture import Texture
from taichi_forge.lang.impl import ndarray
from taichi_forge.lang.kernel_impl import kernel
from taichi_forge.types.annotations import template
from taichi_forge.types.primitive_types import f32, u8, u32

import taichi_forge as ti

# Source wrappers are weak keys: a staging object must accelerate a live
# source, not keep every historical Field/Ndarray alive until process exit.
vbo_field_cache = weakref.WeakKeyDictionary()
depth_ndarray_cache = {}
indices_ndarray_cache = weakref.WeakKeyDictionary()
transforms_ndarray_cache = weakref.WeakKeyDictionary()


def get_depth_ndarray(window):
    w, h = window.get_window_shape()
    # Depth readback uses a flat buffer. Equal-area resizes only change
    # the interpretation of its contents in the caller.
    shape = (w * h,)
    cached = depth_ndarray_cache.get(window)
    if not _cached_ndarray_matches(cached, shape):
        cached = ndarray(dtype=ti.f32, shape=shape)
        depth_ndarray_cache[window] = cached
    return cached


def remove_window_staging_cache(window):
    depth_ndarray_cache.pop(window, None)


def get_vbo_field(vertices):
    if vertices not in vbo_field_cache:
        N = vertices.shape[0]
        pos = 3
        normal = 3
        tex_coord = 2
        color = 4
        vertex_stride = pos + normal + tex_coord + color
        vbo = np.ndarray((N, vertex_stride), dtype=np.float32)
        vbo_field_cache[vertices] = vbo
        return vbo
    return vbo_field_cache[vertices]


def get_vbo_field_v2(vertices):
    N = vertices.shape[0]
    pos = 3
    normal = 3
    tex_coord = 2
    color = 4
    vertex_stride = pos + normal + tex_coord + color
    vbo = np.ndarray((N, vertex_stride), dtype=np.float32)
    return vbo


def get_indices_field(indices):
    if isinstance(indices, np.ndarray):
        return indices
    indices_arr = indices.to_numpy()
    indices_ndarray_cache[indices] = indices_arr
    return indices_arr


def get_indices_field_v2(indices):
    if isinstance(indices, np.ndarray):
        return indices
    indices_arr = indices.to_numpy()
    return indices_arr


def get_transforms_field(transforms):
    if isinstance(transforms, np.ndarray):
        return transforms
    transforms_arr = transforms.to_numpy()
    transforms_ndarray_cache[transforms] = transforms_arr
    return transforms_arr


def get_transforms_field_v2(transforms):
    if isinstance(transforms, np.ndarray):
        return transforms
    transforms_arr = transforms.to_numpy()
    return transforms_arr


@kernel
def copy_to_vbo_vector(
    vbo: ndarray_type(element_dim=1),
    attribute: ndarray_type(element_dim=1),
    offset: template(),
    size: template(),
    default: template(),
):
    for i in attribute:
        vbo[i][offset : offset + size] = default
        vbo[i][offset : offset + attribute.element_shape()[0]] = attribute[i]


@kernel
def copy_to_vbo_scalar(
    vbo: ndarray_type(element_dim=1),
    attribute: ndarray_type(element_dim=0),
    offset: template(),
):
    for i in attribute:
        vbo[i][offset] = attribute[i]


@kernel
def copy_all_to_vbo(
    vbo: ndarray_type(element_dim=1),
    vertex: template(),
    normal: template(),
    texcoords: template(),
    color: template(),
):
    for i in vertex:
        if ti.static(vertex.n == 3):
            vbo[i][0:3] = vertex[i]
        else:
            vbo[i][0:2] = vertex[i]
            vbo[i][3] = 0.0
        if ti.static(normal != 0):
            vbo[i][3:6] = normal[i]
        if ti.static(texcoords != 0):
            vbo[i][6:8] = texcoords[i]
        if ti.static(color != 0):
            if ti.static(color.n == 3):
                vbo[i][8:11] = color[i]
                vbo[i][11] = 1.0
            else:
                vbo[i][8:12] = color[i]


@kernel
def copy_all_to_vbo_particle(  # The vbo copy function used for vertices of particles and circles
    vbo: ndarray_type(element_dim=1),
    vertex: template(),
    radius: template(),
    color: template(),
):
    for i in vertex:
        if ti.static(vertex.n == 3):
            vbo[i][0:3] = vertex[i]
        else:
            vbo[i][0:2] = vertex[i]
            vbo[i][3] = 0.0
        if ti.static(radius != 0):
            vbo[i][3] = radius[i]
        if ti.static(color != 0):
            if ti.static(color.n == 3):
                vbo[i][8:11] = color[i]
                vbo[i][11] = 1.0
            else:
                vbo[i][8:12] = color[i]


@ti.kernel
def copy_texture_to_rgba8(
    src: ti.types.texture(num_dimensions=2),
    dst: ti.types.ndarray(),
    w: ti.i32,
    h: ti.i32,
):
    for i, j in ti.ndrange(w, h):
        c = src.fetch(ti.Vector([i, j]), 0)
        c = ops.max(0.0, ops.min(1.0, c))
        c = c * 255
        px = ti.cast(c, u32)
        dst[i, j] = px[0] << 0 | px[1] << 8 | px[2] << 16 | px[3] << 24


@ti.kernel
def copy_image_f32_to_rgba8(
    src: ti.template(),
    dst: ti.types.ndarray(),
    num_components: ti.template(),
    gray_scale: ti.template(),
):
    for i, j in ti.ndrange(src.shape[0], src.shape[1]):
        px = ti.Vector([0, 0, 0, 0xFF], dt=u32)
        if ti.static(gray_scale):
            c = 0.0
            c = src[i, j]
            c = ops.max(0.0, ops.min(1.0, c))
            c = c * 255
            px[0] = px[1] = px[2] = ti.cast(c, u32)
        else:
            for k in ti.static(range(num_components)):
                c = 0.0
                if ti.static(len(src.shape) == 3):
                    # 3D field source image
                    c = src[i, j, k]
                else:
                    # 2D vector field source image
                    c = src[i, j][k]
                c = ops.max(0.0, ops.min(1.0, c))
                c = c * 255
                px[k] = ti.cast(c, u32)
        pack = px[0] << 0 | px[1] << 8 | px[2] << 16 | px[3] << 24
        dst[i, j] = pack


@ti.kernel
def copy_image_f32_to_rgba8_np(
    src: ti.types.ndarray(),
    dst: ti.types.ndarray(),
    num_components: ti.template(),
    gray_scale: ti.template(),
):
    for I in ti.grouped(dst):
        i, j = I[0], I[1]
        px = ti.Vector([0, 0, 0, 0xFF], dt=u32)
        if ti.static(gray_scale):
            c = 0.0
            c = src[i, j]
            c = ops.max(0.0, ops.min(1.0, c))
            c = c * 255
            px[0] = px[1] = px[2] = ti.cast(c, u32)
        else:
            for k in ti.static(range(num_components)):
                c = src[i, j, k]
                c = ops.max(0.0, ops.min(1.0, c))
                c = c * 255
                px[k] = ti.cast(c, u32)
        pack = px[0] << 0 | px[1] << 8 | px[2] << 16 | px[3] << 24
        dst[i, j] = pack


@ti.kernel
def copy_image_u8_to_rgba8(
    src: ti.template(),
    dst: ti.types.ndarray(),
    num_components: ti.template(),
    gray_scale: ti.template(),
):
    for i, j in ti.ndrange(src.shape[0], src.shape[1]):
        px = ti.Vector([0, 0, 0, 0xFF], dt=u32)
        if ti.static(gray_scale):
            px[0] = px[1] = px[2] = ti.cast(src[i, j], u32)
        else:
            for k in ti.static(range(num_components)):
                if ti.static(len(src.shape) == 3):
                    # 3D field source image
                    px[k] = ti.cast(src[i, j, k], u32)
                else:
                    # 2D vector field source image
                    px[k] = ti.cast(src[i, j][k], u32)
        pack = px[0] << 0 | px[1] << 8 | px[2] << 16 | px[3] << 24
        dst[i, j] = pack


@ti.kernel
def copy_image_u8_to_rgba8_np(
    src: ti.types.ndarray(),
    dst: ti.types.ndarray(),
    num_components: ti.template(),
    gray_scale: ti.template(),
):
    for I in ti.grouped(dst):
        i, j = I[0], I[1]
        px = ti.Vector([0, 0, 0, 0xFF], dt=u32)
        if ti.static(gray_scale):
            px[0] = px[1] = px[2] = ti.cast(src[i, j], u32)
        else:
            for k in ti.static(range(num_components)):
                px[k] = ti.cast(src[i, j, k], u32)
        pack = px[0] << 0 | px[1] << 8 | px[2] << 16 | px[3] << 24
        dst[i, j] = pack


@ti.kernel
def copy_image_f32_to_rgba8_ti_ndarray(
    src: ti.types.ndarray(),
    dst: ti.types.ndarray(),
    num_components: ti.template(),
    gray_scale: ti.template(),
    image_shape: ti.template(),
):
    # Ordinary display preparation specializes the image range. AOT consumers
    # can explicitly select None to use the ndarray's runtime extents while
    # retaining the same conversion and channel specialization.
    for i, j in ti.ndrange(
        src.shape[0] if ti.static(image_shape is None) else image_shape[0],
        src.shape[1] if ti.static(image_shape is None) else image_shape[1],
    ):
        px = ti.Vector([0, 0, 0, 0xFF], dt=u32)
        if ti.static(gray_scale):
            c = 0.0
            c = src[i, j]
            c = ops.max(0.0, ops.min(1.0, c))
            c = c * 255
            px[0] = px[1] = px[2] = ti.cast(c, u32)
        else:
            for k in ti.static(range(num_components)):
                c = src[i, j][k]
                c = ops.max(0.0, ops.min(1.0, c))
                c = c * 255
                px[k] = ti.cast(c, u32)
        pack = px[0] << 0 | px[1] << 8 | px[2] << 16 | px[3] << 24
        dst[i, j] = pack


@ti.kernel
def copy_image_u8_to_rgba8_ti_ndarray(
    src: ti.types.ndarray(),
    dst: ti.types.ndarray(),
    num_components: ti.template(),
    gray_scale: ti.template(),
    image_shape: ti.template(),
):
    for i, j in ti.ndrange(image_shape[0], image_shape[1]):
        px = ti.Vector([0, 0, 0, 0xFF], dt=u32)
        if ti.static(gray_scale):
            px[0] = px[1] = px[2] = ti.cast(src[i, j], u32)
        else:
            for k in ti.static(range(num_components)):
                px[k] = ti.cast(src[i, j][k], u32)
        pack = px[0] << 0 | px[1] << 8 | px[2] << 16 | px[3] << 24
        dst[i, j] = pack


@ti.kernel
def copy_image_f32_to_rgba8_texture(
    src: ti.template(),
    dst: ti.types.rw_texture(num_dimensions=2, fmt=ti.Format.rgba8, lod=0),
    num_components: ti.template(),
    gray_scale: ti.template(),
):
    for i, j in ti.ndrange(src.shape[0], src.shape[1]):
        px = ti.Vector([0.0, 0.0, 0.0, 1.0])
        if ti.static(gray_scale):
            c = src[i, j]
            c = ops.max(0.0, ops.min(1.0, c))
            c = ti.floor(c * 255.0) / 255.0
            px[0] = px[1] = px[2] = c
        else:
            for k in ti.static(range(num_components)):
                c = 0.0
                if ti.static(len(src.shape) == 3):
                    c = src[i, j, k]
                else:
                    c = src[i, j][k]
                c = ops.max(0.0, ops.min(1.0, c))
                px[k] = ti.floor(c * 255.0) / 255.0
        dst.store(ti.Vector([i, j]), px)


@ti.kernel
def copy_image_u8_to_rgba8_texture(
    src: ti.template(),
    dst: ti.types.rw_texture(num_dimensions=2, fmt=ti.Format.rgba8, lod=0),
    num_components: ti.template(),
    gray_scale: ti.template(),
):
    for i, j in ti.ndrange(src.shape[0], src.shape[1]):
        px = ti.Vector([0.0, 0.0, 0.0, 1.0])
        if ti.static(gray_scale):
            c = ti.cast(src[i, j], f32) / 255.0
            px[0] = px[1] = px[2] = c
        else:
            for k in ti.static(range(num_components)):
                c = 0
                if ti.static(len(src.shape) == 3):
                    c = src[i, j, k]
                else:
                    c = src[i, j][k]
                px[k] = ti.cast(c, f32) / 255.0
        dst.store(ti.Vector([i, j]), px)


@ti.kernel
def copy_ndarray_f32_to_rgba8_texture(
    src: ti.types.ndarray(),
    dst: ti.types.rw_texture(num_dimensions=2, fmt=ti.Format.rgba8, lod=0),
    num_components: ti.template(),
    gray_scale: ti.template(),
):
    for i, j in ti.ndrange(src.shape[0], src.shape[1]):
        px = ti.Vector([0.0, 0.0, 0.0, 1.0])
        if ti.static(gray_scale):
            c = src[i, j]
            c = ops.max(0.0, ops.min(1.0, c))
            c = ti.floor(c * 255.0) / 255.0
            px[0] = px[1] = px[2] = c
        else:
            for k in ti.static(range(num_components)):
                c = 0.0
                if ti.static(len(src.shape) == 3):
                    c = src[i, j, k]
                else:
                    c = src[i, j][k]
                c = ops.max(0.0, ops.min(1.0, c))
                px[k] = ti.floor(c * 255.0) / 255.0
        dst.store(ti.Vector([i, j]), px)


@ti.kernel
def copy_ndarray_u8_to_rgba8_texture(
    src: ti.types.ndarray(),
    dst: ti.types.rw_texture(num_dimensions=2, fmt=ti.Format.rgba8, lod=0),
    num_components: ti.template(),
    gray_scale: ti.template(),
):
    for i, j in ti.ndrange(src.shape[0], src.shape[1]):
        px = ti.Vector([0.0, 0.0, 0.0, 1.0])
        if ti.static(gray_scale):
            c = ti.cast(src[i, j], f32) / 255.0
            px[0] = px[1] = px[2] = c
        else:
            for k in ti.static(range(num_components)):
                c = 0
                if ti.static(len(src.shape) == 3):
                    c = src[i, j, k]
                else:
                    c = src[i, j][k]
                px[k] = ti.cast(c, f32) / 255.0
        dst.store(ti.Vector([i, j]), px)


# ggui renderer always assumes the input image to be u8 RGBA
# if the user input is not in this format, a staging ti field is needed
# NumPy staging is shared by shape and therefore has no source-object owner.
# Taichi objects use a separate weak-key cache so they cannot pin an old
# Program generation through a module-global dictionary.
_NUMPY_IMAGE_FIELD_CACHE_MAX_ENTRIES = 8
image_field_cache = OrderedDict()
_image_object_field_cache = weakref.WeakKeyDictionary()
image_texture_cache = weakref.WeakKeyDictionary()
image_packed_ndarray_cache = weakref.WeakKeyDictionary()
_runtime_image_staging_cache = weakref.WeakKeyDictionary()
_NUMPY_RGBA8_HOST_PACK_MAX_PIXELS = 1024 * 1024
_TAICHI_NDARRAY_RGBA8_HOST_PACK_MAX_PIXELS = 128 * 128
_TAICHI_FIELD_RGBA8_HOST_PACK_MAX_PIXELS = 128 * 128


def clear_staging_caches():
    """Release all GGUI staging state at the current Program boundary."""
    vbo_field_cache.clear()
    depth_ndarray_cache.clear()
    indices_ndarray_cache.clear()
    transforms_ndarray_cache.clear()
    image_field_cache.clear()
    _image_object_field_cache.clear()
    image_texture_cache.clear()
    image_packed_ndarray_cache.clear()
    _runtime_image_staging_cache.clear()


def _copy_numpy_image_to_rgba8(src, dst, num_components, gray_scale):
    if num_components < 1 or num_components > 4:
        raise Exception("the image must have between 1 and 4 channels")
    if src.dtype == np.uint8:
        values = src
    elif src.dtype == np.float32:
        values = np.clip(src, 0.0, 1.0) * 255.0
    else:
        raise Exception("dtype of input image must either be u8 or f32")

    if gray_scale:
        c = values.astype(np.uint32, copy=False)
        dst[...] = c | (c << 8) | (c << 16) | np.uint32(0xFF000000)
        return

    px = values.astype(np.uint32, copy=False)
    r = px[..., 0]
    g = px[..., 1] if num_components > 1 else 0
    b = px[..., 2] if num_components > 2 else 0
    a = px[..., 3] if num_components > 3 else np.uint32(0xFF)
    dst[...] = r | (g << 8) | (b << 16) | (a << 24)


def _should_pack_numpy_image_on_host(image):
    return int(image.shape[0]) * int(image.shape[1]) <= _NUMPY_RGBA8_HOST_PACK_MAX_PIXELS


def _should_pack_taichi_image_on_host(image):
    max_pixels = (
        _TAICHI_FIELD_RGBA8_HOST_PACK_MAX_PIXELS
        if hasattr(image, "snode")
        else _TAICHI_NDARRAY_RGBA8_HOST_PACK_MAX_PIXELS
    )
    return int(image.shape[0]) * int(image.shape[1]) <= max_pixels


def _try_pack_taichi_image_on_host(image, staging_img, num_components, gray_scale):
    if not _should_pack_taichi_image_on_host(image):
        return False
    if image.dtype not in (u8, f32):
        return False
    if hasattr(image, "snode") and image.dtype != f32:
        return False
    try:
        image_np = image.to_numpy()
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False
    _copy_numpy_image_to_rgba8(image_np, staging_img, num_components, gray_scale)
    return True


def _get_image_channel_info(image):
    if len(image.shape) == 2:
        if hasattr(image, "n"):
            return image.n, False
        return 3, True
    if len(image.shape) == 3:
        return image.shape[2], False
    raise Exception("the shape of the image must be of the form (width,height) or (width,height,channels)")


def to_rgba8_texture(image):
    if isinstance(image, (Texture, np.ndarray)):
        return None
    if image.dtype not in (u8, f32):
        return None
    try:
        channels, is_grayscale = _get_image_channel_info(image)
    except Exception:
        return None
    if channels < 1 or channels > 4:
        return None

    texture_shape = (image.shape[0], image.shape[1])
    cached = image_texture_cache.get(image)
    if cached is None or cached.shape != texture_shape:
        cached = ti.Texture(ti.Format.rgba8, texture_shape)
        image_texture_cache[image] = cached

    is_ti_ndarray = hasattr(image, "to_numpy") and not hasattr(image, "snode")
    if is_ti_ndarray:
        if image.dtype == u8:
            copy_ndarray_u8_to_rgba8_texture(image, cached, channels, is_grayscale)
        else:
            copy_ndarray_f32_to_rgba8_texture(image, cached, channels, is_grayscale)
    elif image.dtype == u8:
        copy_image_u8_to_rgba8_texture(image, cached, channels, is_grayscale)
    else:
        copy_image_f32_to_rgba8_texture(image, cached, channels, is_grayscale)
    return cached


def _cached_ndarray_matches(cached, shape):
    return cached is not None and getattr(cached, "arr", None) is not None and cached.shape == shape


def record_rgba8_packed_ndarray(builder, image, destination, *, channels=3, grayscale=False):
    """Record the existing float-image conversion with runtime image extents.

    ``image`` is a two-dimensional f32 ndarray graph argument (scalar for
    grayscale, otherwise a vector with ``channels`` elements); ``destination``
    is a two-dimensional u32 ndarray argument with the same runtime shape.
    This records device work only and does not create a window or allocate
    image storage. It can be used by normal Graph and AOT component producers.
    """
    if type(channels) is not int or not 1 <= channels <= 4:
        raise ValueError("RGBA8 graph staging requires one to four channels")
    if type(grayscale) is not bool or (grayscale and channels != 1):
        raise ValueError("Grayscale graph staging requires exactly one channel")
    builder.dispatch(
        copy_image_f32_to_rgba8_ti_ndarray, image, destination,
        template_args=dict(num_components=channels, gray_scale=grayscale, image_shape=None),
    )


def to_rgba8_packed_ndarray(image, destination=None):
    """Pack a Taichi image into a device-side u32 RGBA8 ndarray.

    This is the fast GGUI staging path for device images. It keeps conversion on
    the Taichi backend device, so CUDA/Vulkan set_image can avoid the old
    device -> host numpy -> graphics upload round trip.
    """
    from taichi_forge_runtime.aot._runtime import NdArray as RuntimeArray

    if isinstance(image, RuntimeArray):
        return _pack_runtime_image(image, destination)
    if isinstance(image, (Texture, np.ndarray)):
        return None
    if image.dtype not in (u8, f32):
        return None
    try:
        channels, is_grayscale = _get_image_channel_info(image)
    except Exception:
        return None
    if channels < 1 or channels > 4:
        return None

    packed_shape = (image.shape[0], image.shape[1])
    if destination is not None:
        if tuple(destination.shape) != packed_shape:
            raise ValueError(
                "RGBA8 destination shape does not match the source image"
            )
        cached = destination
    else:
        cached = image_packed_ndarray_cache.get(image)
        if not _cached_ndarray_matches(cached, packed_shape):
            cached = ndarray(dtype=u32, shape=packed_shape)
            image_packed_ndarray_cache[image] = cached

    is_ti_ndarray = hasattr(image, "to_numpy") and not hasattr(image, "snode")
    if is_ti_ndarray:
        if image.dtype == u8:
            copy_image_u8_to_rgba8_ti_ndarray(image, cached, channels, is_grayscale, packed_shape)
        else:
            copy_image_f32_to_rgba8_ti_ndarray(image, cached, channels, is_grayscale, packed_shape)
    elif image.dtype == u8:
        copy_image_u8_to_rgba8(image, cached, channels, is_grayscale)
    else:
        copy_image_f32_to_rgba8(image, cached, channels, is_grayscale)
    return cached


class _RuntimeImageStaging:
    """Loan the ordinary display converter to a borrowed AOT Runtime once."""

    def __init__(self, image):
        from taichi_forge_runtime.aot._runtime import Module, NdArray as RuntimeArray

        runtime = image._memory._runtime
        channels = image.element_shape[0] if image.element_shape else 1
        dtype = f32 if image.dtype == 'f32' else u8
        element = ti.types.vector(channels, dtype) if image.element_shape else dtype
        builder = ti.graph.GraphBuilder()
        builder.dispatch(
            copy_image_f32_to_rgba8_ti_ndarray if dtype == f32 else copy_image_u8_to_rgba8_ti_ndarray,
            ti.graph.Arg(ti.graph.ArgKind.NDARRAY, 'src', element, ndim=2),
            ti.graph.Arg(ti.graph.ArgKind.NDARRAY, 'dst', u32, ndim=2),
            template_args=dict(num_components=channels, gray_scale=not image.element_shape,
                               image_shape=tuple(image.shape)),
        )
        self.graph = builder.compile()
        native = self.graph._spec.nodes[0].compiled_graph
        self.module = Module(runtime, runtime._borrower.import_jit_kernels([('pack', native, 0, False)]))
        self.kernel = self.module.kernel('pack')
        # Keep the exact allocation/family alive without retaining the weak
        # cache key. Explicit family close still revokes the native lease.
        self.source = RuntimeArray(image._memory, image.dtype, image._code, image.shape, image.element_shape)
        self.source._group_owner = getattr(image, '_group_owner', None)
        self.bindings = weakref.WeakKeyDictionary()

    def run(self, destination):
        from taichi_forge.lang._storage_view import DenseNdarrayView

        prepared = self.bindings.get(destination)
        if prepared is None:
            runtime = self.module._runtime
            target = (runtime.import_dense_view(destination) if isinstance(destination, DenseNdarrayView)
                      else runtime.import_ndarray(destination))
            prepared = self.kernel.prepare(self.source, target)
            self.bindings[destination] = prepared
        prepared.run()


def _check_runtime_image(image):
    runtime = image._memory._runtime
    if getattr(runtime, '_frontend_program', None) is not ti.lang.impl.get_runtime().prog:
        raise ValueError('Runtime display images must borrow the current Program')
    image._descriptor(runtime)
    if (image.dtype not in ('f32', 'u8') or len(image.shape) != 2
            or len(image.element_shape) > 1
            or (image.element_shape and not 1 <= image.element_shape[0] <= 4)):
        raise ValueError('Runtime display image requires a 2D u8/f32 scalar or one-to-four-channel vector')


def _pack_runtime_image(image, destination):
    from taichi_forge.lang._storage_view import DenseNdarrayView

    _check_runtime_image(image)
    if image._memory._runtime.arch not in ('cuda', 'vulkan'):
        raise ValueError('Device display staging requires CUDA or Vulkan')
    shape = tuple(image.shape)
    if destination is not None:
        dtype = destination._element_type if isinstance(destination, DenseNdarrayView) else destination.dtype
        if tuple(destination.shape) != shape or dtype != u32:
            raise ValueError('RGBA8 destination shape or dtype does not match the source image')
    else:
        destination = image_packed_ndarray_cache.get(image)
        if not _cached_ndarray_matches(destination, shape):
            destination = ndarray(dtype=u32, shape=shape)
            image_packed_ndarray_cache[image] = destination
    staging = _runtime_image_staging_cache.get(image)
    if staging is None:
        staging = _RuntimeImageStaging(image)
        _runtime_image_staging_cache[image] = staging
    staging.run(destination)
    return destination


def to_rgba8(image):
    from taichi_forge_runtime.aot._runtime import NdArray as RuntimeArray

    if isinstance(image, RuntimeArray):
        _check_runtime_image(image)
        buffers = _image_object_field_cache.get(image)
        if buffers is None:
            buffers = None, np.empty(image.shape, dtype=np.uint32)
            _image_object_field_cache[image] = buffers
        source, packed = buffers
        shape = image.shape + image.element_shape
        dtype = np.float32 if image.dtype == "f32" else np.uint8
        channels = image.element_shape[0] if image.element_shape else 1
        small = _should_pack_taichi_image_on_host(image)

        def pack(buffer):
            pixels = np.frombuffer(buffer, dtype=dtype).reshape(shape)
            if small:
                _copy_numpy_image_to_rgba8(pixels, packed, channels, not image.element_shape)
            else:
                _ti_core._pack_cpu_display_rgba8(pixels, packed)

        if not image._with_cpu_read_buffer(pack):
            if source is None:
                source = np.empty(shape, dtype=dtype)
                _image_object_field_cache[image] = source, packed
            image.read_into(source)
            if small:
                _copy_numpy_image_to_rgba8(source, packed, channels, not image.element_shape)
            else:
                converter = copy_image_f32_to_rgba8_np if image.dtype == "f32" else copy_image_u8_to_rgba8_np
                converter(source, packed, channels, not image.element_shape)
        return packed
    is_texture = isinstance(image, Texture)
    is_grayscale = not hasattr(image, "n") and len(image.shape) == 2
    is_numpy = isinstance(image, np.ndarray)
    is_non_grayscale_field = (hasattr(image, "n") and getattr(image, "m", 1) == 1) or len(image.shape) == 3

    if not is_texture and not is_grayscale and not is_numpy and not is_non_grayscale_field:
        raise Exception(
            "the input image needs to be either:\n"
            "a Vector field (matrix with 1 column)\n"
            "a 2D(grayscale)/3D field\n"
            "a 2D(grayscale)/3D numpy ndarray\n"
            "a texture"
        )
    channels = 3

    if not is_grayscale:
        if len(image.shape) == 2:
            channels = image.n
        elif len(image.shape) == 3:
            channels = image.shape[2]
        else:
            raise Exception("the shape of the image must be of the form (width,height) or (width,height,channels)")

    staging_key = image.shape[0:2] if is_numpy else image
    staging_cache = image_field_cache if is_numpy else _image_object_field_cache

    if staging_key not in staging_cache:
        staging_img = np.ndarray(image.shape[0:2], dtype=np.uint32)
        staging_cache[staging_key] = staging_img
        if is_numpy and len(staging_cache) > _NUMPY_IMAGE_FIELD_CACHE_MAX_ENTRIES:
            staging_cache.popitem(last=False)
    else:
        staging_img = staging_cache[staging_key]
        if is_numpy:
            staging_cache.move_to_end(staging_key)
        
    is_ti_ndarray = hasattr(image, 'to_numpy') and not hasattr(image, 'snode')

    if is_texture:
        copy_texture_to_rgba8(image, staging_img, *image.shape[0:2])
    elif is_numpy:
        if _should_pack_numpy_image_on_host(image):
            _copy_numpy_image_to_rgba8(image, staging_img, channels, is_grayscale)
        elif image.dtype == np.uint8:
            copy_image_u8_to_rgba8_np(image, staging_img, channels, is_grayscale)
        elif image.dtype == np.float32:
            copy_image_f32_to_rgba8_np(image, staging_img, channels, is_grayscale)
        else:
            raise Exception("dtype of input image must either be u8 or f32")
    elif is_ti_ndarray:
        if _try_pack_taichi_image_on_host(image, staging_img, channels, is_grayscale):
            pass
        elif image.dtype == u8:
            copy_image_u8_to_rgba8_ti_ndarray(image, staging_img, channels, is_grayscale, image.shape[:2])
        elif image.dtype == f32:
            copy_image_f32_to_rgba8_ti_ndarray(image, staging_img, channels, is_grayscale, image.shape[:2])
        else:
            raise Exception("dtype of input image must either be u8 or f32")
    else:
        if _try_pack_taichi_image_on_host(image, staging_img, channels, is_grayscale):
            pass
        elif image.dtype == u8:
            copy_image_u8_to_rgba8(image, staging_img, channels, is_grayscale)
        elif image.dtype == f32:
            copy_image_f32_to_rgba8(image, staging_img, channels, is_grayscale)
        else:
            raise Exception("dtype of input image must either be u8 or f32")

    return staging_img
