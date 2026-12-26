"""Device box reduction and ordered publication of a managed 2D mip chain."""

from functools import lru_cache
import math
import operator

import taichi_forge as ti
from taichi_forge.algorithms._height_bounds import _height_key, _height_value, _NEG_INF, _POS_INF
from taichi_forge.graph._ir import GraphAccess, ResourceEffect
from taichi_forge.graph._native import BackendCommandRecording
from taichi_forge.hardware._native_adapter import native_recording_node, validate_runtime_generation
from taichi_forge.lang import impl
from taichi_forge.lang._ndarray import Ndarray
from taichi_forge.lang._texture import Texture
from taichi_forge.lang.exception import TaichiRuntimeError


@ti.func
def _packed(x, y, width, height):
    # Vulkan copies x-fast texels. CPU and CUDA preserve logical pixels[x,y].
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


@ti.func
def _extremum(source: ti.template(), x, y, minimum: ti.template()):
    w, h = source.shape[0], source.shape[1]
    best = ti.i32(_POS_INF) if ti.static(minimum) else ti.i32(_NEG_INF)
    for i in range(ti.i32(0), ti.cast(_span(x, w), ti.i32)):
        for j in range(ti.i32(0), ti.cast(_span(y, h), ti.i32)):
            key = _height_key(source[_packed(2 * x + i, 2 * y + j, w, h)], minimum)
            if ti.static(minimum):
                best = ti.min(best, key)
            else:
                best = ti.max(best, key)
    return _height_value(best)


@ti.kernel
def _minimum(source: ti.types.ndarray(ti.f32, 2), target: ti.types.ndarray(ti.f32, 2)):
    for x, y in target:
        target[_packed(x, y, target.shape[0], target.shape[1])] = _extremum(source, x, y, True)


@ti.kernel
def _maximum(source: ti.types.ndarray(ti.f32, 2), target: ti.types.ndarray(ti.f32, 2)):
    for x, y in target:
        target[_packed(x, y, target.shape[0], target.shape[1])] = _extremum(source, x, y, False)


_REDUCERS = {"mean": _downsample, "min": _minimum, "max": _maximum}


def _index(value):
    if isinstance(value, bool):
        raise TypeError("Mip generation requires integer extents and levels")
    return operator.index(value)


def _shapes(shape, count, source_level, has_pixels):
    if ti.cfg.arch not in (ti.cpu, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Mip generation requires CPU, CUDA or Vulkan")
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


def _build(image, pixels, shapes, source_level, reduction, allocate, dispatch):
    if not isinstance(reduction, str) or reduction not in _REDUCERS:
        raise ValueError("Mip reduction must be 'mean', 'min' or 'max'")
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
        dispatch(_REDUCERS[reduction], source, target)
        levels.append(target)
        source = target
    return levels


def generate(image, pixels, source_level, reduction):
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
        reduction,
        lambda _, size: ti.ndarray(ti.f32, size),
        lambda kernel, *args: kernel(*args),
    )
    image.tex._upload_generated_mips([array.arr for array in levels], first)


def _check_distinct(image, peer):
    if image.tex is peer.tex or image._device_allocation_ptr() == peer._device_allocation_ptr():
        raise ValueError("Height bounds require distinct min and max textures")


class _PublishMips(BackendCommandRecording):
    """One complete device transfer sequence, after all generating kernels."""

    def __init__(self, image, pixels, levels, shapes, reduction, peer):
        names = tuple(array.name for array in levels)
        base = None if pixels is None else pixels.name
        ports = names if base is None or base in names else (base, *names)
        images = (image,) if peer is None else (image, peer)
        super().__init__(
            backend="cpu" if ti.cfg.arch == ti.cpu else ti.cfg.arch.name,
            binding_names=(*(i.name for i in images), *ports),
            command_count=len(names),
        )
        object.__setattr__(self, "reduction", reduction)
        object.__setattr__(self, "peer", None if peer is None else peer.name)
        object.__setattr__(self, "ports", ports)
        object.__setattr__(self, "_runtime_prog", impl.get_runtime().prog)
        object.__setattr__(self, "_runtime_generation", int(impl.runtime_generation()))
        object.__setattr__(self, "image", image.name)
        object.__setattr__(self, "base", base)
        object.__setattr__(self, "levels", names)
        object.__setattr__(self, "shapes", shapes)
        object.__setattr__(self, "first", len(shapes) - len(names))
        symbols = (pixels, *levels) if base is not None and base not in names else tuple(levels)
        object.__setattr__(self, "_graph_binding_symbols", (*images, *symbols))

    @property
    def _graph_semantic_fingerprint(self):
        key = ("r32f_box_tail3_v1", self.shapes, self.first, self.levels, self.base)
        return repr(key if self.reduction == "mean" else (*key, self.reduction, self.peer))

    @property
    def resource_effects(self):
        access = GraphAccess.READ_WRITE if self.first else GraphAccess.WRITE
        return (
            ResourceEffect(self.image, access),
            # The peer is used only for identity validation, never sampled here.
            *(ResourceEffect(name, GraphAccess.READ) for name in self.ports),
        )

    def validate_graph_lifetime(self):
        validate_runtime_generation(self, "Mip generation belongs to a previous runtime")

    def validate_graph_bindings(self, bindings):
        self.validate_graph_lifetime()
        _check_image(bindings[self.image], self.shapes, self.first)
        if self.peer is not None:
            _check_image(bindings[self.peer], self.shapes, self.first)
            _check_distinct(bindings[self.image], bindings[self.peer])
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
                (name, "texture" if name in (self.image, self.peer) else "ndarray") for name in self.binding_names
            ),
            debug_info={"kind": "generate_mips", "first_level": self.first, "mip_levels": len(self.shapes)},
        )

    def _export_aot(self, context):
        self.validate_graph_lifetime()
        owner = context.source_images.require_transfer(self.image)
        _check_image(owner, self.shapes, self.first, exporting=True)
        if self.peer is not None:
            peer = context.source_images.require_transfer(self.peer)
            _check_image(peer, self.shapes, self.first, exporting=True)
            _check_distinct(owner, peer)
            if any(context.public_resource(item) is not None for item in (owner, peer)):
                raise TaichiRuntimeError("Paired height bounds require Runtime-owned AOT images")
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
        elif context.arch == ti.cpu:
            target = context.source_images.resource(context, self.image)
            for level, name in enumerate(self.levels, self.first):
                context.native(
                    "image",
                    "refresh_mip",
                    parameters=dict(level=level),
                    bindings=dict(image=target, pixels=name),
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


def _check_symbol(image):
    if getattr(image, "tag", None) != ti.graph.ArgKind.TEXTURE or len(image.texture_shape) != 2:
        raise TypeError("Mip generation requires a symbolic 2D sampled texture")


def append_pair(builder, lower, upper, pixels, shape, mip_levels, source_level):
    _check_symbol(lower)
    _check_symbol(upper)
    shape = tuple(shape)
    if lower.name == upper.name or upper.name == getattr(pixels, "name", None):
        raise ValueError("Height bounds require distinct texture and pixel symbols")
    append(builder, lower, pixels, shape, mip_levels, source_level, "min", peer=upper)
    return append(builder, upper, pixels, shape, mip_levels, source_level, "max")


def append(builder, image, pixels, shape, mip_levels, source_level, reduction, *, peer=None):
    source_level = _index(source_level)
    shapes = _shapes(shape, mip_levels, source_level, pixels is not None)
    _check_symbol(image)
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
            reduction,
            lambda level, size: builder.private_ndarray(f"mip_{level}", ti.f32, size),
            builder.dispatch,
        )
        publish = _PublishMips(image, pixels, levels, shapes, reduction, peer)
        return builder.append_native(publish.node(), admission="explicit")
