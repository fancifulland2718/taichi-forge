"""Device box reduction and ordered publication of a managed 2D mip chain."""

from functools import lru_cache
import math
import operator

import taichi_forge as ti
from taichi_forge.graph._ir import GraphAccess, ResourceEffect
from taichi_forge.graph._native import BackendCommandRecording
from taichi_forge.hardware._native_adapter import native_recording_node, validate_runtime_generation
from taichi_forge.lang import impl
from taichi_forge.lang._ndarray import Ndarray
from taichi_forge.lang._texture import Texture
from taichi_forge.lang.exception import TaichiRuntimeError


@ti.func
def _packed(x, y, width, height):
    # Both upload ABIs use (width,height) storage. Vulkan copies x-fast
    # texels, whereas the CUDA array axes already match logical pixels[x,y].
    if ti.static(ti.cfg.arch == ti.vulkan):
        index = y * width + x
        return ti.Vector([index // height, index % height])
    else:
        return ti.Vector([x, y])


@ti.kernel
def _pack(source: ti.types.ndarray(ti.f32, 2), target: ti.types.ndarray(ti.f32, 2)):
    for x, y in target:
        target[_packed(x, y, target.shape[0], target.shape[1])] = source[x, y]


@lru_cache(maxsize=32)
def _read_level(level):
    @ti.kernel
    def read(image: ti.types.texture(2), target: ti.types.ndarray(ti.f32, 2)):
        for x, y in target:
            target[_packed(x, y, target.shape[0], target.shape[1])] = image.fetch(ti.Vector([x, y]), level).x

    return read


@ti.func
def _span(i, size):
    # Adjacent pairs with a possible trailing triple. Size one is an identity.
    return ti.min(2, size) + ti.cast(size > 1 and 2 * i + 3 == size, ti.i32)


@ti.kernel
def _downsample(source: ti.types.ndarray(ti.f32, 2), target: ti.types.ndarray(ti.f32, 2)):
    for x, y in target:
        w, h = source.shape[0], source.shape[1]
        nx, ny = _span(x, w), _span(y, h)
        value = ti.f32(0.0)
        for i in range(nx):
            for j in range(ny):
                # Scale each contribution before summing to avoid overflowing
                # an intermediate unnormalized sum of large finite texels.
                value += source[_packed(2 * x + i, 2 * y + j, w, h)] / ti.cast(nx * ny, ti.f32)
        target[_packed(x, y, target.shape[0], target.shape[1])] = value


def _index(value):
    if isinstance(value, bool):
        raise TypeError("Mip generation requires integer extents and levels")
    return operator.index(value)


def _shapes(shape, count, source_level, has_pixels):
    if ti.cfg.arch not in (ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Mip generation requires CUDA or Vulkan")
    shape = tuple(map(_index, shape))
    if len(shape) != 2 or min(shape) < 1 or math.prod(shape) > 0x7FFFFFFF:
        raise ValueError("Mip generation requires positive 2D extents with signed 32-bit pixel indices")
    count, source_level = _index(count), _index(source_level)
    if not 2 <= count <= max(shape).bit_length() or not 0 <= source_level < count - 1:
        raise ValueError("Mip generation needs a source level with at least one allocated coarser level")
    if has_pixels and source_level:
        raise ValueError("Input pixels must cover level zero")
    return tuple(tuple(max(1, size >> level) for size in shape) for level in range(count))


def _check_image(image, shapes, first, *, exporting=False):
    if not isinstance(image, Texture) or image._runtime_prog is not impl.get_runtime().prog or image.tex is None:
        raise TaichiRuntimeError("Mip generation requires a live Texture in the current Program")
    if image._creation_metadata[:3] != (ti.Format.r32f, shapes[0], len(shapes)):
        raise ValueError("Mip generation requires a matching 2D r32f texture and mip count")
    if first and not exporting and not image.tex._has_uploaded_prefix(first):
        raise TaichiRuntimeError("Mip generation requires initialization of the source and all finer levels")


def _check_array(array, shape):
    if (
        not isinstance(array, Ndarray)
        or array._runtime_prog is not impl.get_runtime().prog
        or array.arr is None
        or array.dtype != ti.f32
        or tuple(array.element_shape)
        or tuple(array.shape) != shape
    ):
        raise ValueError(f"Mip generation requires a matching scalar f32 ndarray of shape {shape}")


def _build(image, pixels, shapes, source_level, allocate, dispatch):
    source = pixels
    if pixels is None or ti.cfg.arch == ti.vulkan:
        source = allocate(source_level, shapes[source_level])
        if pixels is None:
            dispatch(_read_level(source_level), image, source)
        else:
            dispatch(_pack, pixels, source)
    levels = [] if pixels is None else [source]
    for level in range(source_level + 1, len(shapes)):
        target = allocate(level, shapes[level])
        dispatch(_downsample, source, target)
        levels.append(target)
        source = target
    return levels


def generate(image, pixels, source_level):
    source_level = _index(source_level)
    shapes = _shapes(image.shape, image.mip_levels, source_level, pixels is not None)
    first = source_level + 1 if pixels is None else 0
    _check_image(image, shapes, first)
    if pixels is not None:
        _check_array(pixels, shapes[0])
    levels = _build(
        image,
        pixels,
        shapes,
        source_level,
        lambda _, size: ti.ndarray(ti.f32, size),
        lambda kernel, *args: kernel(*args),
    )
    image.tex._upload_generated_mips([array.arr for array in levels], first)


class _PublishMips(BackendCommandRecording):
    """One complete device transfer sequence, after all generating kernels."""

    def __init__(self, image, pixels, levels, shapes):
        names = tuple(array.name for array in levels)
        base = None if pixels is None else pixels.name
        ports = names if base is None or base in names else (base, *names)
        super().__init__(backend=ti.cfg.arch.name, binding_names=(image.name, *ports), command_count=len(names))
        object.__setattr__(self, "_runtime_prog", impl.get_runtime().prog)
        object.__setattr__(self, "_runtime_generation", int(impl.runtime_generation()))
        object.__setattr__(self, "image", image.name)
        object.__setattr__(self, "base", base)
        object.__setattr__(self, "levels", names)
        object.__setattr__(self, "shapes", shapes)
        object.__setattr__(self, "first", len(shapes) - len(names))
        symbols = (pixels, *levels) if base is not None and base not in names else tuple(levels)
        object.__setattr__(self, "_graph_binding_symbols", (image, *symbols))

    @property
    def _graph_semantic_fingerprint(self):
        return repr(("r32f_box_tail3_v1", self.shapes, self.first, self.levels, self.base))

    @property
    def resource_effects(self):
        access = GraphAccess.READ_WRITE if self.first else GraphAccess.WRITE
        return (
            ResourceEffect(self.image, access),
            *(ResourceEffect(name, GraphAccess.READ) for name in self.binding_names[1:]),
        )

    def validate_graph_lifetime(self):
        validate_runtime_generation(self, "Mip generation belongs to a previous runtime")

    def validate_graph_bindings(self, bindings):
        self.validate_graph_lifetime()
        _check_image(bindings[self.image], self.shapes, self.first)
        if self.base is not None:
            _check_array(bindings[self.base], self.shapes[0])
        for level, name in enumerate(self.levels, self.first):
            _check_array(bindings[name], self.shapes[level])

    def execute(self, bindings):
        self.validate_graph_bindings(bindings)
        image = bindings[self.image]
        image.tex._upload_generated_mips([bindings[name].arr for name in self.levels], self.first)

    def node(self):
        return native_recording_node(
            self,
            runtime_bindings=tuple(
                (name, "texture" if name == self.image else "ndarray") for name in self.binding_names
            ),
            debug_info={"kind": "generate_mips", "first_level": self.first, "mip_levels": len(self.shapes)},
        )

    def _export_aot(self, context):
        self.validate_graph_lifetime()
        owner = context.source_images.require_transfer(self.image)
        _check_image(owner, self.shapes, self.first, exporting=True)
        if not self.first:
            # Put the full upload in the repeated body. The native recorder
            # validates every level before publishing the image to later reads.
            target = context.source_images.resource(context, self.image, full_overwrite=True)
            context.binding_constraints.append(
                dict(
                    kind="array_layout",
                    array=context.binding(self.base),
                    dtype="f32",
                    exact_shape=list(self.shapes[0]),
                    element_shape=[],
                    record_bytes=4,
                    alignment=4,
                )
            )
            context.native(
                "image",
                "upload_mips",
                parameters=dict(mip_levels=len(self.shapes)),
                bindings=dict(image=target, **{f"pixels_{i}": name for i, name in enumerate(self.levels)}),
            )
        else:
            # The preceding fetch requires an initialized image. A suffix
            # update is never allowed to confer whole-chain initialization.
            for level, name in enumerate(self.levels, self.first):
                if context.arch == ti.cuda:
                    copy = ti.hardware.image.CudaBufferToImageRecording(
                        source=name, destination=self.image, mip_level=level
                    )
                else:
                    copy = ti.hardware.image.VulkanBufferToImageRecording(
                        source=name,
                        destination=self.image,
                        image_region=ti.hardware.image.VulkanImageRegion(mip_level=level),
                    )
                copy._export_aot(context)
        context.reconstructed_binding_validators.add(id(self))
        return ()


def append(builder, image, pixels, shape, mip_levels, source_level):
    source_level = _index(source_level)
    shapes = _shapes(shape, mip_levels, source_level, pixels is not None)
    if getattr(image, "tag", None) != ti.graph.ArgKind.TEXTURE or len(image.texture_shape) != 2:
        raise TypeError("Mip generation requires a symbolic 2D sampled texture")
    if pixels is not None and (
        getattr(pixels, "tag", None) != ti.graph.ArgKind.NDARRAY
        or pixels.field_dim != 2
        or pixels.dtype() != ti.f32
        or tuple(pixels.element_shape)
        or pixels.name == image.name
    ):
        raise TypeError("Mip generation requires a distinct scalar f32 2D ndarray symbol")
    with builder._private_recording_scope():
        levels = _build(
            image,
            pixels,
            shapes,
            source_level,
            lambda level, size: builder.private_ndarray(f"mip_{level}", ti.f32, size),
            builder.dispatch,
        )
        publish = _PublishMips(image, pixels, levels, shapes)
        return builder.append_native(publish.node(), admission="explicit")
