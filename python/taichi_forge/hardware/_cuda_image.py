"""Typed CUDA texture updates shared by JIT Graph capture and AOT export."""

from dataclasses import dataclass

from taichi_forge._lib import core
from taichi_forge.graph._ir import GraphAccess
from taichi_forge.graph._native import BackendCommandRecording, _CudaGraphCaptureRecipe
from taichi_forge.graph._native_definition import NativeArrayBinding, NativeDefinition, NativeOperationBinding
from taichi_forge.hardware._image import _image_reference, _index
from taichi_forge.hardware._native_adapter import native_recording_node, validate_runtime_generation
from taichi_forge.hardware._runtime import active_backend
from taichi_forge.lang import impl
from taichi_forge.lang._ndarray import Ndarray
from taichi_forge.lang._texture import Texture
from taichi_forge.lang.enums import Format
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.types.texture_type import FORMAT2TY_CH, is_float_sampled_texture_format


def _pair(values, name, minimum):
    pair = tuple(_index(value, name, minimum=minimum) for value in values)
    if len(pair) != 2:
        raise ValueError(f"CUDA image {name} must have two components")
    return pair


@dataclass(frozen=True)
class _ImageUpdate(_CudaGraphCaptureRecipe):
    kind = "cuda_image_update"
    source: str
    destination: str
    fmt: object
    mip_level: int
    offset: tuple
    extent: tuple | None

    def resolve(self, texture):
        if not isinstance(texture, Texture) or texture._runtime_prog is not impl.get_runtime().prog:
            raise TaichiRuntimeError("CUDA image update needs a texture in the current Program")
        fmt, shape, _, _ = texture._creation_metadata
        if len(shape) != 2 or fmt != self.fmt:
            raise TaichiRuntimeError("CUDA image update requires a matching 2D texture format")
        size = texture.mip_shape(self.mip_level)
        remaining = tuple(n - start for n, start in zip(size, self.offset))
        extent = self.extent or remaining
        if any(n <= 0 or n > limit for n, limit in zip(extent, remaining)):
            raise TaichiRuntimeError("CUDA image update exceeds the target mip")
        return extent

    def ports(self, symbol=None):
        scope = ("image", self.mip_level, 0, 1, (*self.offset, 0), None if self.extent is None else (*self.extent, 1))
        return (
            NativeArrayBinding("pixels", self.source, GraphAccess.READ),
            _image_reference(self.destination, GraphAccess.WRITE, scope, symbol),
        )

    def append_to_graph(self, builder, program):
        from taichi_forge.graph._graph import Arg, ArgKind
        from taichi_forge.types.compound_types import vector

        dtype, channels = FORMAT2TY_CH[self.fmt]
        builder._dispatch_cuda_image_update(
            program,
            Arg(ArgKind.NDARRAY, self.source, dtype if channels == 1 else vector(channels, dtype), ndim=2),
            Arg(ArgKind.TEXTURE, self.destination, ndim=2),
            self.fmt,
            self.mip_level,
            self.offset,
            self.extent,
        )


class CudaBufferToImageRecording(BackendCommandRecording):
    """Update a rectangle of a previously initialized CUDA 2D texture in a Graph.

    The source is an exact, packed ndarray of shape (width, height), with
    logical y contiguous. Multi-channel formats use vector elements. Offset
    and extent are (x, y) and (width, height) in the specified mip. Omitting
    extent copies the remainder of that level. Use Texture.from_ndarray for
    ordinary uploads and provide all levels before binding the Graph.
    """

    _graph_binding_frame_capture_safe = True

    def __init__(
        self, *, source="source", destination="destination", fmt=Format.r32f, mip_level=0, offset=(0, 0), extent=None
    ):
        if impl.get_runtime().prog is None or active_backend() != "cuda":
            raise TaichiRuntimeError("CUDA image update requires the CUDA backend")
        if fmt not in FORMAT2TY_CH or not is_float_sampled_texture_format(fmt) or FORMAT2TY_CH[fmt][1] == 3:
            raise ValueError("CUDA image update requires a sampled format with 1, 2 or 4 channels")
        super().__init__(
            backend="cuda", binding_names=(source, destination), command_count=1, replay_mode="stream_capture"
        )
        recipe = _ImageUpdate(
            source,
            destination,
            fmt,
            _index(mip_level, "mip_level"),
            _pair(offset, "offset", 0),
            None if extent is None else _pair(extent, "extent", 1),
        )
        object.__setattr__(self, "_cuda_capture_recipe", recipe)
        object.__setattr__(self, "_runtime_prog", impl.get_runtime().prog)
        object.__setattr__(self, "_runtime_generation", int(impl.runtime_generation()))

    @property
    def resource_effects(self):
        return tuple(port.effect for port in self._cuda_capture_recipe.ports())

    @property
    def _graph_semantic_fingerprint(self):
        return repr(self._cuda_capture_recipe)

    def validate_graph_lifetime(self):
        validate_runtime_generation(self, "CUDA image update belongs to a previous runtime")

    def validate_graph_bindings(self, bindings):
        self.validate_graph_lifetime()
        update = self._cuda_capture_recipe
        texture = bindings[update.destination]
        extent = update.resolve(texture)
        pixels = bindings[update.source]
        dtype, channels = FORMAT2TY_CH[update.fmt]
        if (
            not isinstance(pixels, Ndarray)
            or pixels._runtime_prog is not self._runtime_prog
            or tuple(pixels.shape) != extent
            or pixels.dtype != dtype
            or tuple(pixels.element_shape) != (() if channels == 1 else (channels,))
        ):
            raise TaichiRuntimeError("CUDA image update requires a matching packed 2D ndarray")
        if not texture.tex._has_complete_cuda_uploads():
            raise TaichiRuntimeError("CUDA image update requires initialization of every mip level")

    def execute(self, bindings):
        raise TaichiRuntimeError("CUDA image update is a Graph recording. Use Texture.from_ndarray for uploads")

    def _as_graph_native_node(self):
        source, destination = self.binding_names
        return native_recording_node(
            self,
            runtime_bindings=((source, "ndarray"), (destination, "texture")),
            debug_info={"kind": self._cuda_capture_recipe.kind},
            publish_time_binding_validation_stable=True,
        )

    def _export_aot(self, context):
        self.validate_graph_lifetime()
        if context.arch != core.Arch.cuda:
            raise TaichiRuntimeError("CUDA image update export requires CUDA")
        update = self._cuda_capture_recipe
        owner = context.source_images.require_transfer(update.destination)
        extent = update.resolve(owner)
        # This operation never replaces the initial seed, even for a full level.
        symbol = context.source_images.resource(context, update.destination)
        context.binding(update.source)
        pixels, image = update.ports(symbol)
        definition = NativeDefinition(
            "image", "update_region", dict(mip_level=update.mip_level, offset=update.offset, extent=extent)
        )
        NativeOperationBinding(definition, (pixels,), (("image", image),)).lower(context)
        context.reconstructed_binding_validators.add(id(self))
        return ()
