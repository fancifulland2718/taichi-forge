"""Low-level Vulkan graphics pipelines and draw-command recordings.

This module deliberately stops below renderer semantics.  Callers provide
SPIR-V, vertex layouts, buffers, and attachments; Forge only owns the native
pipeline object and runtime ordering needed to record the draw.
"""

from dataclasses import dataclass
from functools import partial
import math
from numbers import Real
import os
from types import MappingProxyType

from taichi_forge._lib import core as _ti_core
from taichi_forge.graph._ir import GraphAccess, ResourceEffect
from taichi_forge.graph._native import BackendCommandRecording
from taichi_forge._hardware_telemetry import (
    hardware_failure_phase,
    instrument_hardware_recording,
)
from taichi_forge.hardware._memory import HardwareMemoryComponent, make_memory_report
from taichi_forge.hardware._graphics_identity import (
    graphics_pipeline_identity,
    graphics_recording_identity,
)
from taichi_forge.hardware._native_adapter import (
    graph_bindings_are_validated,
    native_recording_node,
    runtime_generation_matches,
    validate_exact_bindings,
    validate_runtime_generation,
)
from taichi_forge.hardware._runtime import active_backend
from taichi_forge.hardware._shader_artifact import ShaderBuildInfo, SpirvShader
from taichi_forge.lang import impl
from taichi_forge.lang._ndarray import Ndarray
from taichi_forge.lang._texture import Texture
from taichi_forge.lang.exception import TaichiRuntimeError


def _check_shared_graphics_binding(array):
    if not getattr(array, "_torch_vulkan_graphics", True):
        raise TaichiRuntimeError("Create the TorchVulkanBuffer with graphics=True for graphics bindings")


_TOPOLOGIES = {"triangles": 0, "lines": 1, "points": 2}
_POLYGON_MODES = {"fill": 0, "line": 1, "point": 2}
_BLEND_OPS = {name: index for index, name in enumerate(
    ("add", "subtract", "reverse_subtract", "min", "max")
)}
_BLEND_FACTORS = {name: index for index, name in enumerate(
    ("zero", "one", "src_color", "one_minus_src_color", "dst_color",
     "one_minus_dst_color", "src_alpha", "one_minus_src_alpha",
     "dst_alpha", "one_minus_dst_alpha")
)}
_DEPTH_COMPARE_OPS = {
    name: index for index, name in enumerate(
        ("never", "less", "equal", "less_equal", "greater", "not_equal", "greater_equal", "always")
    )
}
_CULL_MODES = {
    "none": (False, False),
    "front": (True, False),
    "back": (False, True),
}
_ATTACHMENT_LOAD_OPS = frozenset(("clear", "load"))
_ATTACHMENT_STORE_OPS = frozenset(("store",))
_SHADER_BUFFER_KINDS = frozenset(("uniform", "storage"))
_SHADER_BUFFER_ACCESSES = frozenset(("read", "write", "read_write"))


def _finite_f32(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value) or abs(value) > 3.4028234663852886e38:
        raise ValueError(f"{name} must be finite and representable as f32")
    return value


def _clear_depth(value):
    value = _finite_f32(value, "clear_depth")
    if not 0.0 <= value <= 1.0:
        raise ValueError("clear_depth must be in [0, 1]")
    return value


def _depth_params(compare, constant, slope):
    try:
        compare = _DEPTH_COMPARE_OPS[compare]
    except (KeyError, TypeError) as exc:
        raise ValueError("unsupported graphics depth_compare") from exc
    return (compare, _finite_f32(constant, "depth_bias_constant"),
            _finite_f32(slope, "depth_bias_slope"))


def _u32(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    minimum = 1 if positive else 0
    if not minimum <= value <= 0xFFFFFFFF:
        qualifier = "positive " if positive else "nonnegative "
        raise ValueError(f"{name} must be a {qualifier}uint32 value")
    return value


def _i32(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if not -(1 << 31) <= value < (1 << 31):
        raise ValueError(f"{name} must be a signed int32 value")
    return value


def _name(value, label):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _bytes(value, label):
    if isinstance(value, SpirvShader):
        stage = label.removesuffix("_spirv")
        if value.stage != stage or value.entry_point != "main":
            raise ValueError(f"{label} requires the {stage} entry 'main'")
        return value.code
    if not isinstance(value, (bytes, bytearray, memoryview)):
        raise TypeError(f"{label} must be a bytes-like SPIR-V binary")
    value = bytes(value)
    if not value or len(value) % 4:
        raise ValueError(f"{label} must be nonempty and four-byte aligned")
    return value


@dataclass(frozen=True)
class ColorAttachment:
    """A color output at its tuple position (fragment output location).

    Use integer clear values for integer textures. Set ``mip_level`` to render
    to one level of an initialized 2D chain. Omitting it requires a single
    level. Clear, load, store and viewport apply to the selected extent.
    """

    name: str
    load_op: str = "clear"
    store_op: str = "store"
    clear_value: tuple = (0, 0, 0, 1)
    mip_level: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "name", _name(self.name, "color binding"))
        if self.mip_level is not None:
            _u32(self.mip_level, "color mip_level")
        if self.load_op not in _ATTACHMENT_LOAD_OPS:
            raise ValueError("color load_op must be 'clear' or 'load'")
        if self.store_op != "store":
            raise ValueError("color attachments currently require store_op='store'")
        values = tuple(self.clear_value)
        if len(values) != 4 or any(not isinstance(x, Real) or not math.isfinite(x) for x in values):
            raise ValueError("clear_value must contain four finite numbers")
        object.__setattr__(self, "clear_value", values)


@dataclass(frozen=True)
class ColorTarget:
    """Per-output fixed pipeline state. Bit 0..3 enables R/G/B/A writes.

    RGB and alpha have independent factors and operations. Defaults retain the
    source-alpha/one-minus-source-alpha equation for both. Integer ID targets
    must leave blending disabled. Blend constants and dual-source blending are
    not exposed.
    """

    blending: bool = False
    write_mask: int = 15
    src_color_factor: str = "src_alpha"
    dst_color_factor: str = "one_minus_src_alpha"
    color_op: str = "add"
    src_alpha_factor: str = "src_alpha"
    dst_alpha_factor: str = "one_minus_src_alpha"
    alpha_op: str = "add"

    def __post_init__(self):
        if not isinstance(self.blending, bool):
            raise TypeError("blending must be bool")
        mask = _u32(self.write_mask, "color write_mask")
        if mask > 15:
            raise ValueError("color write_mask must be in [0, 15]")
        for name in ("src_color_factor", "dst_color_factor", "src_alpha_factor", "dst_alpha_factor"):
            if getattr(self, name) not in _BLEND_FACTORS:
                raise ValueError(f"unsupported {name}")
        for name in ("color_op", "alpha_op"):
            if getattr(self, name) not in _BLEND_OPS:
                raise ValueError(f"unsupported {name}")


def _color_targets(values, blending):
    if values is None:
        return ()
    targets = tuple(values)
    if blending or not all(isinstance(x, ColorTarget) for x in targets):
        raise ValueError("color_targets requires ColorTarget values and blending=False")
    return tuple((x.blending, x.write_mask,
                  _BLEND_FACTORS[x.src_color_factor], _BLEND_FACTORS[x.dst_color_factor],
                  _BLEND_OPS[x.color_op], _BLEND_FACTORS[x.src_alpha_factor],
                  _BLEND_FACTORS[x.dst_alpha_factor], _BLEND_OPS[x.alpha_op]) for x in targets)


@dataclass(frozen=True)
class VertexBinding:
    """One Vulkan vertex-buffer binding declaration."""

    binding: int
    stride: int
    instance: bool = False

    def __post_init__(self):
        _u32(self.binding, "binding")
        _u32(self.stride, "stride", positive=True)
        if not isinstance(self.instance, bool):
            raise TypeError("instance must be a bool")


@dataclass(frozen=True)
class VertexAttribute:
    """One shader input location sourced from a vertex binding."""

    location: int
    binding: int
    format: object
    offset: int = 0

    def __post_init__(self):
        _u32(self.location, "location")
        _u32(self.binding, "binding")
        _u32(self.offset, "offset")
        if not isinstance(self.format, _ti_core.Format):
            raise TypeError("format must be a ti.Format value")


@dataclass(frozen=True)
class Draw:
    """Immutable direct or indexed draw range."""

    element_count: int
    instance_count: int = 1
    first_vertex: int = 0
    first_index: int = 0
    first_instance: int = 0
    vertex_offset: int = 0
    index_bounds: tuple | None = None

    def __post_init__(self):
        _u32(self.element_count, "element_count", positive=True)
        _u32(self.instance_count, "instance_count", positive=True)
        _u32(self.first_vertex, "first_vertex")
        _u32(self.first_index, "first_index")
        _u32(self.first_instance, "first_instance")
        _i32(self.vertex_offset, "vertex_offset")
        if self.index_bounds is not None:
            if not isinstance(self.index_bounds, (tuple, list)):
                raise TypeError("index_bounds must contain minimum and maximum indices")
            if len(self.index_bounds) != 2:
                raise ValueError(
                    "index_bounds must contain minimum and maximum indices"
                )
            index_bounds = tuple(
                _u32(value, f"index_bounds[{index}]")
                for index, value in enumerate(self.index_bounds)
            )
            if index_bounds[0] > index_bounds[1]:
                raise ValueError("index_bounds minimum must not exceed maximum")
            object.__setattr__(self, "index_bounds", index_bounds)


@dataclass(frozen=True)
class MeshDraw:
    """One direct VK_EXT_mesh_shader workgroup dispatch inside a render pass."""

    group_count_x: int = 1
    group_count_y: int = 1
    group_count_z: int = 1

    def __post_init__(self):
        _u32(self.group_count_x, "group_count_x", positive=True)
        _u32(self.group_count_y, "group_count_y", positive=True)
        _u32(self.group_count_z, "group_count_z", positive=True)

    @property
    def index_bounds(self):
        return None

    @property
    def vertex_offset(self):
        return 0

    @property
    def first_index(self):
        return 0


@dataclass(frozen=True)
class IndirectDraw:
    """Vulkan indirect-command ABI and conservative resource bounds.

    The command buffer contains ``VkDrawIndirectCommand`` records for a
    non-indexed pass or ``VkDrawIndexedIndirectCommand`` records when an index
    buffer is bound.  Bounds are caller/producer promises used to validate the
    backing geometry without reading commands back to the host. A count
    buffer can also hold nonnegative i32 counts, including DeviceExtent.state
    at offset zero. Its overflow word remains available to the producer.
    """

    max_draw_count: int
    vertex_record_limit: int
    instance_record_limit: int = 1
    index_element_limit: int = 0
    command_offset: int = 0
    command_stride: int = 0
    count_offset: int | None = None
    first_instance_may_be_nonzero: bool = False

    def __post_init__(self):
        _u32(self.max_draw_count, "max_draw_count", positive=True)
        _u32(self.vertex_record_limit, "vertex_record_limit", positive=True)
        _u32(self.instance_record_limit, "instance_record_limit", positive=True)
        _u32(self.index_element_limit, "index_element_limit")
        _u32(self.command_offset, "command_offset")
        _u32(self.command_stride, "command_stride")
        if self.count_offset is not None:
            _u32(self.count_offset, "count_offset")
        if self.command_offset % 4:
            raise ValueError("command_offset must be four-byte aligned")
        if self.command_stride % 4:
            raise ValueError("command_stride must be zero or four-byte aligned")
        if self.count_offset is not None and self.count_offset % 4:
            raise ValueError("count_offset must be four-byte aligned")
        if not isinstance(self.first_instance_may_be_nonzero, bool):
            raise TypeError("first_instance_may_be_nonzero must be a bool")

    def _resolved_stride(self, indexed):
        # VkDrawIndirectCommand and VkDrawIndexedIndirectCommand have fixed
        # native ABI sizes; this is not a policy limit on command counts.
        command_size = 20 if indexed else 16
        stride = self.command_stride or command_size
        if stride < command_size:
            raise ValueError("command_stride is smaller than the Vulkan indirect command ABI")
        return stride


def _validate_draw_indexing(draw, indexed):
    if indexed:
        if draw.index_bounds is None:
            raise ValueError("indexed draws require declared index_bounds")
        if draw.first_vertex != 0:
            raise ValueError("indexed draws use vertex_offset instead of first_vertex")
    else:
        if draw.index_bounds is not None:
            raise ValueError("index_bounds require an indexed draw")
        if draw.vertex_offset != 0:
            raise ValueError("vertex_offset requires an indexed draw")
        if draw.first_index != 0:
            raise ValueError("first_index requires an indexed draw")


@dataclass(frozen=True)
class ShaderBufferBinding:
    """One SPIR-V descriptor buffer declared by a graphics pipeline."""

    set_index: int
    binding: int
    kind: str = "storage"
    access: str = "read"

    def __post_init__(self):
        _u32(self.set_index, "set_index")
        _u32(self.binding, "binding")
        if self.kind not in _SHADER_BUFFER_KINDS:
            raise ValueError("shader buffer kind must be 'uniform' or 'storage'")
        if self.access not in _SHADER_BUFFER_ACCESSES:
            raise ValueError(
                "shader buffer access must be 'read', 'write', or 'read_write'"
            )
        if self.kind == "uniform" and self.access != "read":
            raise ValueError("uniform shader buffers are read-only")


@dataclass(frozen=True)
class ShaderBufferArrayBinding:
    """One fixed-count storage-buffer descriptor array in caller SPIR-V."""

    set_index: int
    binding: int
    descriptor_count: int
    access: str = "read"

    def __post_init__(self):
        _u32(self.set_index, "set_index")
        _u32(self.binding, "binding")
        _u32(self.descriptor_count, "descriptor_count", positive=True)
        if self.descriptor_count < 2:
            raise ValueError("descriptor_count must be at least two")
        if self.access not in _SHADER_BUFFER_ACCESSES:
            raise ValueError(
                "shader buffer access must be 'read', 'write', or 'read_write'"
            )


@dataclass(frozen=True)
class ShaderImageBinding:
    """One scalar, read-only combined image sampler in caller SPIR-V.

    The bound Texture owns the image view and sampler. Storage-image writes,
    descriptor arrays, and sampling a pass attachment are not supported here.
    """

    set_index: int
    binding: int

    def __post_init__(self):
        _u32(self.set_index, "set_index")
        _u32(self.binding, "binding")


def _shader_image_declarations(values, buffer_keys):
    values = tuple(values)
    if not all(isinstance(item, ShaderImageBinding) for item in values):
        raise TypeError("shader_image_bindings must contain ShaderImageBinding values")
    by_key = {(item.set_index, item.binding): item for item in values}
    if len(by_key) != len(values):
        raise ValueError("shader image set/binding pairs must be unique")
    if by_key.keys() & buffer_keys:
        raise ValueError("shader image and buffer set/binding pairs must be different")
    return values, MappingProxyType(by_key)


@dataclass(frozen=True)
class ShaderAccelerationStructureBinding:
    """One read-only Vulkan InstanceTLAS descriptor in caller SPIR-V.

    Reuses a managed TLAS, including device refits; never a raw handle or BLAS.
    """

    set_index: int
    binding: int

    def __post_init__(self):
        _u32(self.set_index, "set_index")
        _u32(self.binding, "binding")


def _shader_as_declarations(values, occupied_keys, program):
    values = tuple(values)
    if not all(isinstance(item, ShaderAccelerationStructureBinding) for item in values):
        raise TypeError("shader_acceleration_structure_bindings must contain ShaderAccelerationStructureBinding values")
    by_key = {(item.set_index, item.binding): item for item in values}
    if len(by_key) != len(values) or by_key.keys() & occupied_keys:
        raise ValueError("shader AS set/binding pairs must be unique across resources")
    if values and not getattr(program, "_vulkan_graphics_shader_as_available", lambda: False)():
        raise TaichiRuntimeError("Vulkan graphics AS bindings are unavailable in this build/runtime")
    return values, MappingProxyType(by_key)


@dataclass(frozen=True)
class GraphicsPassDraw:
    """One pipeline and its symbolic resources inside a graphics pass."""

    pipeline: object
    draw: Draw
    vertex_buffers: object
    index_buffer: str | None = None
    shader_buffers: object = None
    indirect_buffer: str | None = None
    count_buffer: str | None = None
    shader_images: object = None
    shader_acceleration_structures: object = None

    def __post_init__(self):
        if not isinstance(self.pipeline, VulkanGraphicsPipeline):
            raise TypeError("pipeline must be a VulkanGraphicsPipeline")
        if not isinstance(self.draw, (Draw, IndirectDraw, MeshDraw)):
            raise TypeError("draw must be a Draw, IndirectDraw, or MeshDraw value")
        if isinstance(self.draw, MeshDraw) != isinstance(
            self.pipeline, VulkanMeshPipeline
        ):
            raise TypeError("MeshDraw values require a VulkanMeshPipeline")
        if not isinstance(self.vertex_buffers, dict):
            raise TypeError("vertex_buffers must map binding integers to names")
        vertices = {}
        for binding, name in self.vertex_buffers.items():
            vertices[_u32(binding, "vertex-buffer binding")] = _name(
                name, "vertex-buffer name"
            )
        required_vertices = frozenset(
            item.binding for item in self.pipeline.vertex_bindings
        )
        if frozenset(vertices) != required_vertices:
            raise ValueError(
                "vertex_buffers must bind exactly the pipeline vertex bindings"
            )

        indirect = isinstance(self.draw, IndirectDraw)
        indirect_buffer = self.indirect_buffer
        count_buffer = self.count_buffer
        if indirect:
            indirect_buffer = _name(indirect_buffer, "indirect-command binding")
            if self.draw.count_offset is None:
                if count_buffer is not None:
                    raise ValueError(
                        "count_buffer requires an IndirectDraw count_offset"
                    )
            else:
                count_buffer = _name(count_buffer, "indirect-count binding")
        elif indirect_buffer is not None or count_buffer is not None:
            raise ValueError("direct draws cannot bind indirect command buffers")

        index_buffer = self.index_buffer
        if index_buffer is not None:
            index_buffer = _name(index_buffer, "index-buffer binding")
        if indirect:
            if index_buffer is not None and self.draw.index_element_limit == 0:
                raise ValueError("indexed indirect draws require index_element_limit")
            if index_buffer is None and self.draw.index_element_limit != 0:
                raise ValueError("index_element_limit requires an indexed indirect draw")
            self.draw._resolved_stride(index_buffer is not None)
        else:
            _validate_draw_indexing(self.draw, index_buffer is not None)

        shader_buffers = {} if self.shader_buffers is None else self.shader_buffers
        if not isinstance(shader_buffers, dict):
            raise TypeError(
                "shader_buffers must map (set_index, binding) pairs to names"
            )
        normalized_shader = {}
        for key, name in shader_buffers.items():
            if not isinstance(key, (tuple, list)) or len(key) != 2:
                raise TypeError("shader-buffer keys must contain set_index and binding")
            normalized_key = (
                _u32(key[0], "shader-buffer set_index"),
                _u32(key[1], "shader-buffer binding"),
            )
            declaration = self.pipeline._shader_buffer_by_key.get(normalized_key)
            if isinstance(declaration, ShaderBufferArrayBinding):
                if not isinstance(name, (tuple, list)):
                    raise TypeError(
                        "shader buffer array bindings require a sequence of names"
                    )
                if len(name) != declaration.descriptor_count:
                    raise ValueError(
                        "shader buffer array binding count must match descriptor_count"
                    )
                normalized_shader[normalized_key] = tuple(
                    _name(item, "shader-buffer array name") for item in name
                )
            else:
                normalized_shader[normalized_key] = _name(name, "shader-buffer name")
        required_shader = frozenset(
            (item.set_index, item.binding)
            for item in self.pipeline.shader_buffer_bindings
        )
        if frozenset(normalized_shader) != required_shader:
            raise ValueError(
                "shader_buffers must bind exactly the pipeline shader buffers"
            )

        shader_images = {} if self.shader_images is None else self.shader_images
        if not isinstance(shader_images, dict):
            raise TypeError("shader_images must map (set_index, binding) pairs to names")
        normalized_images = {}
        for key, name in shader_images.items():
            if not isinstance(key, (tuple, list)) or len(key) != 2:
                raise TypeError("shader-image keys must contain set_index and binding")
            normalized_images[
                (_u32(key[0], "shader-image set_index"),
                 _u32(key[1], "shader-image binding"))
            ] = _name(name, "shader-image name")
        if normalized_images.keys() != self.pipeline._shader_image_by_key.keys():
            raise ValueError("shader_images must bind exactly the pipeline shader images")

        structures = {} if self.shader_acceleration_structures is None else self.shader_acceleration_structures
        if not isinstance(structures, dict):
            raise TypeError("shader_acceleration_structures must map (set_index, binding) pairs to names")
        normalized_as = {}
        for key, name in structures.items():
            if not isinstance(key, (tuple, list)) or len(key) != 2:
                raise TypeError("shader-AS keys must contain set_index and binding")
            normalized_as[(_u32(key[0], "shader-AS set_index"), _u32(key[1], "shader-AS binding"))] = _name(
                name, "shader-AS name"
            )
        if normalized_as.keys() != self.pipeline._shader_as_by_key.keys():
            raise ValueError("shader_acceleration_structures must bind exactly the pipeline AS declarations")
        object.__setattr__(self, "shader_acceleration_structures", MappingProxyType(normalized_as))
        object.__setattr__(self, "_ordered_shader_acceleration_structures", tuple(sorted(normalized_as.items())))

        object.__setattr__(self, "vertex_buffers", MappingProxyType(vertices))
        object.__setattr__(
            self, "_ordered_vertex_buffers", tuple(sorted(vertices.items()))
        )
        object.__setattr__(self, "index_buffer", index_buffer)
        object.__setattr__(self, "shader_buffers", MappingProxyType(normalized_shader))
        object.__setattr__(
            self,
            "_ordered_shader_buffers",
            tuple(
                (key, name, self.pipeline._shader_buffer_by_key[key])
                for key, name in sorted(normalized_shader.items())
            ),
        )
        object.__setattr__(self, "indirect_buffer", indirect_buffer)
        object.__setattr__(self, "count_buffer", count_buffer)
        object.__setattr__(self, "shader_images", MappingProxyType(normalized_images))
        object.__setattr__(self, "_ordered_shader_images", tuple(sorted(normalized_images.items())))


@instrument_hardware_recording("raster.draw.vulkan")
class VulkanGraphicsDrawRecording(BackendCommandRecording):
    """One immutable Vulkan graphics draw with runtime-bound resources."""

    def __init__(
        self,
        pipeline,
        draw,
        *,
        color="color",
        vertex_buffers=None,
        depth=None,
        index_buffer=None,
        clear_color=(0, 0, 0, 1),
        clear_depth=0.0,
        viewport=None,
        mip_level=None,
    ):
        if not isinstance(pipeline, VulkanGraphicsPipeline):
            raise TypeError(
                "Vulkan graphics recordings require a VulkanGraphicsPipeline"
            )
        pipeline._validate_lifetime()
        pipeline_handle = int(pipeline._handle)
        if not isinstance(draw, Draw):
            raise TypeError("draw must be a ti.hardware.graphics.Draw value")
        if (
            pipeline.shader_buffer_bindings
            or pipeline.shader_image_bindings
            or pipeline.shader_acceleration_structure_bindings
        ):
            raise ValueError(
                "pipelines with shader resources require pass_draw()/record_pass()"
            )
        color = _name(color, "color binding")
        if depth is not None:
            depth = _name(depth, "depth binding")
        if index_buffer is not None:
            index_buffer = _name(index_buffer, "index-buffer binding")
        _validate_draw_indexing(draw, index_buffer is not None)
        if not isinstance(vertex_buffers, dict):
            raise TypeError("vertex_buffers must map binding integers to names")
        normalized_vertices = {}
        for binding, name in vertex_buffers.items():
            binding = _u32(binding, "vertex-buffer binding")
            normalized_vertices[binding] = _name(name, "vertex-buffer name")
        required_bindings = frozenset(item.binding for item in pipeline.vertex_bindings)
        if frozenset(normalized_vertices) != required_bindings:
            raise ValueError(
                "vertex_buffers must bind exactly the pipeline vertex bindings"
            )

        binding_names = [color]
        if depth is not None:
            binding_names.append(depth)
        binding_names.extend(
            normalized_vertices[key] for key in sorted(normalized_vertices)
        )
        if index_buffer is not None:
            binding_names.append(index_buffer)
        if len(binding_names) != len(set(binding_names)):
            raise ValueError("graphics resource binding names must be unique")

        # The original single-color call takes floats. Explicit mip selection
        # uses the typed pass ABI, including exact integer clear values.
        clear_color = (
            tuple(float(component) for component in clear_color)
            if mip_level is None
            else ColorAttachment(color, clear_value=clear_color, mip_level=mip_level).clear_value
        )
        if len(clear_color) != 4:
            raise ValueError("clear_color must contain four values")
        if viewport is None:
            viewport = (0, 0, 0, 0)
        else:
            viewport = tuple(
                _u32(component, f"viewport[{index}]")
                for index, component in enumerate(viewport)
            )
            if len(viewport) != 4:
                raise ValueError("viewport must contain x, y, width, and height")

        experimental_retained_replay = (
            os.environ.get("TI_VULKAN_GRAPHICS_RETAINED_REPLAY_PROOF") == "1"
        )
        super().__init__(
            backend="vulkan",
            binding_names=tuple(binding_names),
            command_count=1,
            queue="graphics",
            stream_binding="runtime_ordered",
            barrier_policy="internal",
            workspace_ownership="provider_generation",
            replay_mode="rerecord",
            no_host_readback=True,
        )
        object.__setattr__(
            self, "_experimental_retained_replay", experimental_retained_replay
        )
        object.__setattr__(self, "pipeline", pipeline)
        # The immutable native handle is the Graph definition's lifetime
        # identity. Graph replay sends it to the native registry, whose
        # submission lock makes close-vs-submit fail closed without rescanning
        # the Python pipeline object on every invocation.
        object.__setattr__(self, "_pipeline_handle", pipeline_handle)
        object.__setattr__(self, "draw", draw)
        object.__setattr__(self, "color", color)
        object.__setattr__(self, "mip_level", mip_level)
        object.__setattr__(self, "depth", depth)
        object.__setattr__(
            self, "vertex_buffers", MappingProxyType(normalized_vertices)
        )
        object.__setattr__(
            self,
            "_ordered_vertex_buffers",
            tuple(sorted(normalized_vertices.items())),
        )
        object.__setattr__(self, "index_buffer", index_buffer)
        object.__setattr__(self, "clear_color", clear_color)
        object.__setattr__(self, "clear_depth", _clear_depth(clear_depth))
        object.__setattr__(self, "viewport", viewport)

    def _graph_identity_factory(self):
        return graphics_recording_identity(self, single_draw=True)

    def _export_aot_bindings(self, context):
        from ._aot_vulkan_graphics import preflight

        preflight(self, context)

    def _export_aot(self, context):
        from ._aot_vulkan_graphics import export

        return export(self, context)

    @property
    def resource_effects(self):
        access = GraphAccess.WRITE if self.mip_level is None else GraphAccess.READ_WRITE
        effects = [ResourceEffect(self.color, access)]
        if self.depth is not None:
            effects.append(ResourceEffect(self.depth, GraphAccess.WRITE))
        effects.extend(
            ResourceEffect(name, GraphAccess.READ)
            for _, name in self._ordered_vertex_buffers
        )
        if self.index_buffer is not None:
            effects.append(ResourceEffect(self.index_buffer, GraphAccess.READ))
        return tuple(effects)

    def validate_graph_bindings(self, bindings):
        color = bindings[self.color]
        depth = None if self.depth is None else bindings[self.depth]
        if not isinstance(color, Texture):
            raise TaichiRuntimeError("graphics color binding must be a Texture")
        if depth is not None and not isinstance(depth, Texture):
            raise TaichiRuntimeError("graphics depth binding must be a Texture")
        if any(
            not isinstance(bindings[name], Ndarray)
            for name in self.vertex_buffers.values()
        ):
            raise TaichiRuntimeError("graphics vertex bindings must be Taichi ndarrays")
        index = None if self.index_buffer is None else bindings[self.index_buffer]
        if index is not None and not isinstance(index, Ndarray):
            raise TaichiRuntimeError("graphics index binding must be a Taichi ndarray")
        for name in self.vertex_buffers.values():
            _check_shared_graphics_binding(bindings[name])
        if index is not None:
            _check_shared_graphics_binding(index)

    def execute(self, bindings):
        if not graph_bindings_are_validated(bindings):
            validate_exact_bindings(self, bindings, "Vulkan graphics")
            self.validate_graph_lifetime()
            self.validate_graph_bindings(bindings)
        color = bindings[self.color]
        depth = None if self.depth is None else bindings[self.depth]
        vertices = tuple(
            (binding, bindings[name].arr)
            for binding, name in self._ordered_vertex_buffers
        )
        index = None if self.index_buffer is None else bindings[self.index_buffer]
        draw = self.draw
        index_min, index_max = (
            (0, 0) if draw.index_bounds is None else draw.index_bounds
        )
        raw_draw = (
            self._pipeline_handle,
            vertices,
            None if index is None else index.arr,
            (),
            draw.element_count,
            draw.instance_count,
            draw.first_vertex,
            draw.first_index,
            draw.first_instance,
            draw.vertex_offset,
            index_min,
            index_max,
            index is not None,
        )
        with hardware_failure_phase("provider_execution_failure"):
            if self.mip_level is not None:
                # Resolve the identical typed attachment packet as record_pass.
                program = self.pipeline._runtime_prog
                packet = program._prepare_vulkan_graphics_pass(
                    ((color.tex, True, self.clear_color, self.mip_level),),
                    None if depth is None else depth.tex,
                    (raw_draw,),
                    depth is not None,
                    self.viewport,
                    self._experimental_retained_replay
                    and os.environ.get("TI_VULKAN_GRAPHICS_RETAINED_REPLAY_PROOF") == "1",
                    self.clear_depth,
                )
                program._execute_vulkan_graphics_pass(packet)
                return color
            self.pipeline._runtime_prog._vulkan_graphics_pass(
                color.tex,
                None if depth is None else depth.tex,
                (raw_draw,),
                True,
                depth is not None,
                self.clear_color,
                self.viewport,
                self._experimental_retained_replay
                and os.environ.get("TI_VULKAN_GRAPHICS_RETAINED_REPLAY_PROOF") == "1",
                self.clear_depth,
            )
        return color

    def validate_graph_lifetime(self):
        self.pipeline._validate_lifetime()

    def memory_report(self):
        return self.pipeline.memory_report()

    def _as_graph_native_node(self):
        return native_recording_node(
            self,
            runtime_bindings=lambda item: tuple(
                (
                    name,
                    "texture" if name in {item.color, item.depth} else "ndarray",
                )
                for name in item.binding_names
            ),
            lifetime_leases=lambda item: (item.pipeline,),
            debug_info=lambda item: {
                "kind": "vulkan_graphics_draw",
                "mip_level": item.mip_level,
                "indexed": item.index_buffer is not None,
                "vertex_binding_count": len(item.vertex_buffers),
            },
            publish_time_binding_validation_stable=True,
        )


def _merge_graphics_access(left, right):
    if left is None or left == right:
        return right if left is None else left
    if GraphAccess.READ_WRITE in (left, right):
        return GraphAccess.READ_WRITE
    return GraphAccess.READ_WRITE


@dataclass(frozen=True)
class _PreparedGraphicsPass:
    command: object
    color: object
    owners: tuple


@dataclass(frozen=True)
class _PreparedGraphicsAction:
    recording: object
    packet: _PreparedGraphicsPass

    def __call__(self):
        return self.recording.execute(self.packet)

    def _vulkan_graph_command(self):
        # Cold materialization hook. The ordinary action still uses its original
        # queue and submission path; only a complete recipe embeds this packet.
        return self.recording._runtime_prog._vulkan_graphics_graph_command(self.packet.command)


@instrument_hardware_recording("raster.draw.vulkan")
class VulkanGraphicsPassRecording(BackendCommandRecording):
    """One renderer-neutral Vulkan render pass containing one or more draws."""

    _supports_prepared_graphics_graph_command = True

    def _export_aot_bindings(self, context):
        from ._aot_vulkan_graphics import preflight

        preflight(self, context)

    def _export_aot(self, context):
        from ._aot_vulkan_graphics import export

        return export(self, context)

    def __init__(
        self,
        draws,
        *,
        color="color",
        colors=None,
        depth=None,
        color_load_op="clear",
        color_store_op="store",
        depth_load_op="clear",
        depth_store_op="store",
        clear_color=(0.0, 0.0, 0.0, 1.0),
        clear_depth=0.0,
        viewport=None,
    ):
        draws = tuple(draws)
        if not draws:
            raise ValueError("graphics passes require at least one draw")
        if not all(isinstance(item, GraphicsPassDraw) for item in draws):
            raise TypeError("draws must contain GraphicsPassDraw values")
        for item in draws:
            item.pipeline._validate_lifetime()
        pipeline_handles = tuple(int(item.pipeline._handle) for item in draws)

        if colors is None:
            colors = (ColorAttachment(color, color_load_op, color_store_op, clear_color),)
        else:
            colors = tuple(colors)
            if (color != "color" or color_load_op != "clear" or color_store_op != "store"
                    or tuple(clear_color) != (0.0, 0.0, 0.0, 1.0)):
                raise ValueError("colors cannot be combined with single-color options")
            if not all(isinstance(x, ColorAttachment) for x in colors):
                raise TypeError("colors must contain ColorAttachment values")
        if not colors and depth is None:
            raise ValueError("depth-only graphics passes require a depth binding")
        color_names = tuple(x.name for x in colors)
        if len(set(color_names)) != len(color_names):
            raise ValueError("color attachment names must be distinct")
        color = color_names[0] if colors else None
        if colors:
            color_load_op = colors[0].load_op
            color_store_op = colors[0].store_op
            clear_color = colors[0].clear_value
        if depth is not None:
            depth = _name(depth, "depth binding")
            if depth in color_names:
                raise ValueError("color and depth bindings must be different")
        if color_load_op not in _ATTACHMENT_LOAD_OPS:
            raise ValueError("color_load_op must be 'clear' or 'load'")
        if depth_load_op not in _ATTACHMENT_LOAD_OPS:
            raise ValueError("depth_load_op must be 'clear' or 'load'")
        if color_store_op not in _ATTACHMENT_STORE_OPS:
            raise ValueError("the current Vulkan RHI only supports color store")
        if depth_store_op not in _ATTACHMENT_STORE_OPS:
            raise ValueError("the current Vulkan RHI only supports depth store")

        if viewport is None:
            viewport = (0, 0, 0, 0)
        else:
            viewport = tuple(
                _u32(component, f"viewport[{index}]")
                for index, component in enumerate(viewport)
            )
            if len(viewport) != 4:
                raise ValueError("viewport must contain x, y, width, and height")

        effects = {}
        for attachment in colors:
            effects[attachment.name] = (
                GraphAccess.WRITE
                if attachment.load_op == "clear" and attachment.mip_level is None
                else GraphAccess.READ_WRITE
            )
        if depth is not None:
            effects[depth] = (
                GraphAccess.WRITE
                if depth_load_op == "clear"
                else GraphAccess.READ_WRITE
            )

        pipelines = []
        pipeline_ids = set()
        attachment_names = frozenset(
            name for name in (*color_names, depth) if name is not None
        )
        for item in draws:
            if id(item.pipeline) not in pipeline_ids:
                pipelines.append(item.pipeline)
                pipeline_ids.add(id(item.pipeline))
            for name in item.vertex_buffers.values():
                if name in attachment_names:
                    raise ValueError(
                        "graphics attachment bindings cannot also name ndarray resources"
                    )
                effects[name] = _merge_graphics_access(
                    effects.get(name), GraphAccess.READ
                )
            if item.index_buffer is not None:
                if item.index_buffer in attachment_names:
                    raise ValueError(
                        "graphics attachment bindings cannot also name ndarray resources"
                    )
                effects[item.index_buffer] = _merge_graphics_access(
                    effects.get(item.index_buffer), GraphAccess.READ
                )
            for name in (item.indirect_buffer, item.count_buffer):
                if name is None:
                    continue
                if name in attachment_names:
                    raise ValueError(
                        "graphics attachment bindings cannot also name indirect resources"
                    )
                effects[name] = _merge_graphics_access(
                    effects.get(name), GraphAccess.READ
                )
            for key, name in item.shader_buffers.items():
                declaration = item.pipeline._shader_buffer_by_key[key]
                access = {
                    "read": GraphAccess.READ,
                    "write": GraphAccess.WRITE,
                    "read_write": GraphAccess.READ_WRITE,
                }[declaration.access]
                names = name if isinstance(name, tuple) else (name,)
                for resource_name in names:
                    if resource_name in attachment_names:
                        raise ValueError(
                            "graphics attachment bindings cannot also name ndarray resources"
                        )
                    effects[resource_name] = _merge_graphics_access(
                        effects.get(resource_name), access
                    )

        ndarray_names = frozenset(effects).difference(attachment_names)
        sampled_names = set()
        for item in draws:
            for name in item.shader_images.values():
                if name in attachment_names:
                    raise ValueError("graphics sampled images cannot name pass attachments")
                if name in ndarray_names:
                    raise ValueError("graphics sampled images cannot also name ndarray resources")
                sampled_names.add(name)
                effects[name] = GraphAccess.READ
        texture_names = attachment_names | sampled_names
        as_names = set()
        for item in draws:
            for name in item.shader_acceleration_structures.values():
                if name in texture_names or name in ndarray_names:
                    raise ValueError("graphics AS names cannot also name image or buffer resources")
                as_names.add(name)
                effects[name] = GraphAccess.READ
        runtime_prog = pipelines[0]._runtime_prog
        if any(pipeline._runtime_prog is not runtime_prog for pipeline in pipelines[1:]):
            raise ValueError("all graphics-pass pipelines must belong to one runtime")

        experimental_retained_replay = (
            os.environ.get("TI_VULKAN_GRAPHICS_RETAINED_REPLAY_PROOF") == "1"
            and all(x.load_op == "clear" for x in colors)
            and (depth is None or depth_load_op == "clear")
        )
        super().__init__(
            backend="vulkan",
            binding_names=tuple(effects),
            command_count=1,
            queue="graphics",
            stream_binding="runtime_ordered",
            barrier_policy="internal",
            workspace_ownership="provider_generation",
            replay_mode="rerecord",
            no_host_readback=True,
        )
        object.__setattr__(
            self, "_experimental_retained_replay", experimental_retained_replay
        )
        object.__setattr__(self, "draws", draws)
        object.__setattr__(self, "_pipeline_handles", pipeline_handles)
        object.__setattr__(self, "pipelines", tuple(pipelines))
        object.__setattr__(self, "_runtime_prog", runtime_prog)
        object.__setattr__(self, "_runtime_generation", int(impl.runtime_generation()))
        object.__setattr__(self, "color", color)
        object.__setattr__(self, "colors", colors)
        object.__setattr__(self, "depth", depth)
        object.__setattr__(self, "color_load_op", color_load_op)
        object.__setattr__(self, "color_store_op", color_store_op)
        object.__setattr__(self, "depth_load_op", depth_load_op)
        object.__setattr__(self, "depth_store_op", depth_store_op)
        object.__setattr__(self, "clear_color", clear_color)
        object.__setattr__(self, "clear_depth", _clear_depth(clear_depth))
        object.__setattr__(self, "viewport", viewport)
        object.__setattr__(
            self,
            "_resource_effects",
            tuple(ResourceEffect(name, access) for name, access in effects.items()),
        )
        object.__setattr__(self, "_ndarray_names", ndarray_names)
        object.__setattr__(self, "_sampled_names", frozenset(sampled_names))
        object.__setattr__(self, "_texture_names", texture_names)
        object.__setattr__(self, "_acceleration_structure_names", frozenset(as_names))

    def _graph_identity_factory(self):
        return graphics_recording_identity(self)

    @property
    def resource_effects(self):
        return self._resource_effects

    def validate_graph_bindings(self, bindings):
        colors = tuple(bindings[x.name] for x in self.colors)
        depth = None if self.depth is None else bindings[self.depth]
        if not all(isinstance(x, Texture) for x in colors):
            raise TaichiRuntimeError("graphics color binding must be a Texture")
        if depth is not None and not isinstance(depth, Texture):
            raise TaichiRuntimeError("graphics depth binding must be a Texture")
        for name in self._sampled_names:
            texture = bindings[name]
            if not isinstance(texture, Texture):
                raise TaichiRuntimeError("graphics sampled-image bindings must be Textures")
            if any(texture is color for color in colors) or texture is depth:
                raise TaichiRuntimeError("graphics sampled images cannot alias pass attachments")
        if any(not isinstance(bindings[name], Ndarray) for name in self._ndarray_names):
            raise TaichiRuntimeError(
                "graphics vertex, index, shader, and indirect bindings must be "
                "Taichi ndarrays"
            )

        for name in self._ndarray_names:
            _check_shared_graphics_binding(bindings[name])

    def _prepare_packet(self, bindings):
        validate_exact_bindings(self, bindings, "Vulkan graphics pass")
        self.validate_graph_lifetime()
        self.validate_graph_bindings(bindings)
        if self._acceleration_structure_names:
            from taichi_forge.hardware._ray import InstanceTLAS

            for name in self._acceleration_structure_names:
                scene = bindings[name]
                if not isinstance(scene, InstanceTLAS) or scene._runtime_prog is not self._runtime_prog:
                    raise TaichiRuntimeError("graphics AS bindings require an InstanceTLAS from this runtime")
                scene._validate_lifetime()
        color = None if self.color is None else bindings[self.color]
        depth = None if self.depth is None else bindings[self.depth]

        raw_draws = []
        for item, pipeline_handle in zip(self.draws, self._pipeline_handles):
            vertices = tuple(
                (binding, bindings[name].arr)
                for binding, name in item._ordered_vertex_buffers
            )
            index = (
                None if item.index_buffer is None else bindings[item.index_buffer].arr
            )
            shader_buffers = []
            for key, name, declaration in item._ordered_shader_buffers:
                if isinstance(declaration, ShaderBufferArrayBinding):
                    shader_buffers.append(
                        (
                            key[0],
                            key[1],
                            tuple(bindings[item].arr for item in name),
                            True,
                            True,
                        )
                    )
                else:
                    shader_buffers.append(
                        (
                            key[0],
                            key[1],
                            bindings[name].arr,
                            declaration.kind == "storage",
                        )
                    )
            draw = item.draw
            if isinstance(draw, MeshDraw):
                raw_draws.append(
                    (
                        pipeline_handle,
                        (),
                        None,
                        tuple(shader_buffers),
                        draw.group_count_x,
                        draw.group_count_y,
                        draw.group_count_z,
                        True,
                    )
                )
            elif isinstance(draw, IndirectDraw):
                command = bindings[item.indirect_buffer].arr
                count = (
                    None
                    if item.count_buffer is None
                    else bindings[item.count_buffer].arr
                )
                raw_draws.append(
                    (
                        pipeline_handle,
                        vertices,
                        index,
                        tuple(shader_buffers),
                        command,
                        count,
                        draw.command_offset,
                        0 if draw.count_offset is None else draw.count_offset,
                        draw.max_draw_count,
                        draw._resolved_stride(index is not None),
                        draw.vertex_record_limit,
                        draw.instance_record_limit,
                        draw.index_element_limit,
                        draw.first_instance_may_be_nonzero,
                        index is not None,
                    )
                )
            else:
                index_min, index_max = (
                    (0, 0) if draw.index_bounds is None else draw.index_bounds
                )
                raw_draws.append(
                    (
                        pipeline_handle,
                        vertices,
                        index,
                        tuple(shader_buffers),
                        draw.element_count,
                        draw.instance_count,
                        draw.first_vertex,
                        draw.first_index,
                        draw.first_instance,
                        draw.vertex_offset,
                        index_min,
                        index_max,
                        index is not None,
                    )
                )

            if item._ordered_shader_acceleration_structures:
                raw_draws[-1] += (
                    {
                        "images": tuple(
                            (key[0], key[1], bindings[name].tex) for key, name in item._ordered_shader_images
                        ),
                        "acceleration_structures": tuple(
                            (key[0], key[1], bindings[name]._handle)
                            for key, name in item._ordered_shader_acceleration_structures
                        ),
                    },
                )
            elif item._ordered_shader_images:
                raw_draws[-1] += (tuple(
                    (key[0], key[1], bindings[name].tex)
                    for key, name in item._ordered_shader_images
                ),)

        with hardware_failure_phase("provider_plan_failure"):
            command = self._runtime_prog._prepare_vulkan_graphics_pass(
                tuple(
                    (bindings[x.name].tex, x.load_op == "clear", x.clear_value)
                    + (() if x.mip_level is None else (x.mip_level,))
                    for x in self.colors
                ),
                None if depth is None else depth.tex,
                tuple(raw_draws),
                depth is not None and self.depth_load_op == "clear",
                self.viewport,
                self._experimental_retained_replay
                and os.environ.get("TI_VULKAN_GRAPHICS_RETAINED_REPLAY_PROOF") == "1",
                self.clear_depth,
            )
        owners = tuple(bindings[name] for name in self.binding_names)
        native_owners = tuple(
            owner.tex if isinstance(owner, Texture) else owner.arr
            for owner in owners
            if isinstance(owner, (Texture, Ndarray))
        )
        result = (depth if not self.colors else color if len(self.colors) == 1
                  else tuple(bindings[x.name] for x in self.colors))
        return _PreparedGraphicsPass(command, result, owners + native_owners)

    def execute(self, bindings):
        packet = (bindings if isinstance(bindings, _PreparedGraphicsPass)
                  else self._prepare_packet(bindings))
        validate_runtime_generation(self, "Vulkan graphics pass belongs to a previous Taichi runtime generation")
        with hardware_failure_phase("provider_execution_failure"):
            self._runtime_prog._execute_vulkan_graphics_pass(packet.command)
        return packet.color

    def prepare_graph_execute(self, bindings):
        return _PreparedGraphicsAction(self, self._prepare_packet(bindings))

    def validate_graph_lifetime(self):
        for pipeline in self.pipelines:
            pipeline._validate_lifetime()

    def memory_report(self):
        reports = tuple(pipeline.memory_report() for pipeline in self.pipelines)
        return make_memory_report(
            "vulkan_graphics_pass",
            "vulkan",
            tuple(
                HardwareMemoryComponent(
                    f"pipeline_{index}_shader_modules_and_driver_state",
                    None,
                    False,
                    "provider_generation",
                    "driver",
                    resident=report.lifecycle_state == "ready",
                )
                for index, report in enumerate(reports)
            ),
            lifecycle_state=(
                "ready"
                if all(report.lifecycle_state == "ready" for report in reports)
                else "runtime_invalid"
            ),
            ownership_scope="pass_generation",
        )

    def _as_graph_native_node(self):
        return native_recording_node(
            self,
            runtime_bindings=lambda item: tuple(
                (
                    name,
                    (
                        "texture"
                        if name in item._texture_names
                        else "acceleration_structure" if name in item._acceleration_structure_names else "ndarray"
                    ),
                )
                for name in item.binding_names
            ),
            lifetime_leases=lambda item: item.pipelines,
            debug_info=lambda item: {
                "kind": "vulkan_graphics_pass",
                "draw_count": len(item.draws),
                "pipeline_count": len(item.pipelines),
                "sampled_image_count": sum(len(draw.shader_images) for draw in item.draws),
                "indexed_draw_count": sum(draw.index_buffer is not None for draw in item.draws),
                "indirect_draw_count": sum(isinstance(draw.draw, IndirectDraw) for draw in item.draws),
                "indirect_count_draw_count": sum(draw.count_buffer is not None for draw in item.draws),
                "mesh_draw_count": sum(isinstance(draw.draw, MeshDraw) for draw in item.draws),
                "bindless_buffer_table_count": sum(
                    isinstance(declaration, ShaderBufferArrayBinding)
                    for pipeline in item.pipelines
                    for declaration in pipeline.shader_buffer_bindings
                ),
                "color_load_op": item.color_load_op,
                "color_attachments": tuple((x.name, x.load_op, x.store_op, x.clear_value) for x in item.colors),
                "color_mip_levels": tuple(x.mip_level for x in item.colors),
                "depth_load_op": item.depth_load_op,
            },
            publish_time_binding_validation_stable=True,
        )


@instrument_hardware_recording("raster.mesh_tasks.vulkan")
class VulkanMeshPassRecording(VulkanGraphicsPassRecording):
    """Mesh/task specialization of the low-level Vulkan graphics pass."""

    def _export_aot_bindings(self, context):
        from ._aot_vulkan_graphics import preflight

        preflight(self, context)

    def _export_aot(self, context):
        from ._aot_vulkan_graphics import export

        return export(self, context)

    def __init__(self, *args, **kwargs):
        VulkanGraphicsPassRecording.__init__.__wrapped__(self, *args, **kwargs)

    def execute(self, bindings):
        return VulkanGraphicsPassRecording.execute.__wrapped__(self, bindings)


class VulkanGraphicsPipeline:
    """A caller-defined Vulkan raster pipeline, without renderer semantics."""

    # Normal close and submission share the Program submission guard. Recording
    # locks a weak pipeline owner only for command construction; fatal-path
    # retirement fails clearly instead of extending GPU ownership past reset.
    graph_runtime_lifetime_check_required = False

    def __init__(
        self,
        vertex_spirv,
        fragment_spirv,
        *,
        vertex_bindings,
        vertex_attributes,
        shader_buffer_bindings=(),
        shader_image_bindings=(),
        shader_acceleration_structure_bindings=(),
        topology="triangles",
        polygon_mode="fill",
        cull_mode="none",
        depth_test=False,
        depth_write=False,
        depth_compare="greater_equal",
        depth_bias_constant=0.0,
        depth_bias_slope=0.0,
        blending=False,
        color_targets=None,
        name="",
    ):
        program = impl.get_runtime().prog
        if program is None:
            raise TaichiRuntimeError(
                "VulkanGraphicsPipeline requires an initialized Taichi runtime"
            )
        if active_backend() != "vulkan":
            raise TaichiRuntimeError(
                "VulkanGraphicsPipeline requires the Vulkan backend; the active "
                f"backend is {active_backend()}"
            )
        if not program.vulkan_graphics_pipeline_available():
            raise TaichiRuntimeError(
                "Vulkan graphics commands are unavailable in this build/runtime"
            )
        vertex_bindings = tuple(vertex_bindings)
        vertex_attributes = tuple(vertex_attributes)
        shader_buffer_bindings = tuple(shader_buffer_bindings)
        if not vertex_bindings or not all(
            isinstance(item, VertexBinding) for item in vertex_bindings
        ):
            raise TypeError("vertex_bindings must contain VertexBinding values")
        if not vertex_attributes or not all(
            isinstance(item, VertexAttribute) for item in vertex_attributes
        ):
            raise TypeError("vertex_attributes must contain VertexAttribute values")
        if not all(
            isinstance(item, (ShaderBufferBinding, ShaderBufferArrayBinding))
            for item in shader_buffer_bindings
        ):
            raise TypeError(
                "shader_buffer_bindings must contain ShaderBufferBinding or "
                "ShaderBufferArrayBinding values"
            )
        shader_buffer_by_key = {
            (item.set_index, item.binding): item for item in shader_buffer_bindings
        }
        if len(shader_buffer_by_key) != len(shader_buffer_bindings):
            raise ValueError("shader buffer set/binding pairs must be unique")
        shader_image_bindings, shader_image_by_key = _shader_image_declarations(
            shader_image_bindings, shader_buffer_by_key.keys()
        )
        shader_acceleration_structure_bindings, shader_as_by_key = _shader_as_declarations(
            shader_acceleration_structure_bindings, shader_buffer_by_key.keys() | shader_image_by_key.keys(), program
        )
        array_bindings = tuple(
            item
            for item in shader_buffer_bindings
            if isinstance(item, ShaderBufferArrayBinding)
        )
        if array_bindings:
            capabilities = bindless_buffer_capabilities()
            if not capabilities["fixed_count"]:
                raise TaichiRuntimeError(
                    "fixed-count Vulkan storage-buffer descriptor arrays are "
                    "unavailable on the active device"
                )
            device_limit = int(capabilities["max_fixed_count"])
            if any(item.descriptor_count > device_limit for item in array_bindings):
                raise ValueError(
                    "descriptor_count exceeds the Vulkan graphics device limit"
                )
        try:
            topology_value = _TOPOLOGIES[topology]
        except (KeyError, TypeError) as exc:
            raise ValueError("unsupported graphics topology") from exc
        try:
            polygon_value = _POLYGON_MODES[polygon_mode]
        except (KeyError, TypeError) as exc:
            raise ValueError("unsupported graphics polygon_mode") from exc
        try:
            front_cull, back_cull = _CULL_MODES[cull_mode]
        except (KeyError, TypeError) as exc:
            raise ValueError("unsupported graphics cull_mode") from exc
        if not isinstance(name, str):
            raise TypeError("name must be a string")

        depth_params = _depth_params(depth_compare, depth_bias_constant, depth_bias_slope)
        self._runtime_prog = program
        self._runtime_generation = int(impl.runtime_generation())
        vertex_code = _bytes(vertex_spirv, "vertex_spirv")
        fragment_code = _bytes(fragment_spirv, "fragment_spirv")
        self._shader_artifacts = tuple(
            value if isinstance(value, SpirvShader) else SpirvShader(code, stage)
            for stage, value, code in (
                ("vertex", vertex_spirv, vertex_code),
                ("fragment", fragment_spirv, fragment_code),
            )
        )
        targets = _color_targets(color_targets, blending)
        pipeline_id = graphics_pipeline_identity(
            shaders=(("vertex", vertex_code), ("fragment", fragment_code)),
            vertex_bindings=vertex_bindings,
            vertex_attributes=vertex_attributes,
            shader_buffers=shader_buffer_bindings,
            shader_images=shader_image_bindings,
            shader_acceleration_structures=shader_acceleration_structure_bindings,
            topology=topology_value,
            polygon_mode=polygon_value,
            front_cull=front_cull,
            back_cull=back_cull,
            depth_test=bool(depth_test),
            depth_write=bool(depth_write),
            depth=depth_params,
            blending=bool(blending),
            color_targets=targets,
        )
        self.vertex_bindings = vertex_bindings
        self.vertex_attributes = vertex_attributes
        self.shader_buffer_bindings = shader_buffer_bindings
        self._shader_buffer_by_key = MappingProxyType(shader_buffer_by_key)
        self.shader_image_bindings = shader_image_bindings
        self._shader_image_by_key = shader_image_by_key
        self.shader_acceleration_structure_bindings = shader_acceleration_structure_bindings
        self._shader_as_by_key = shader_as_by_key
        from ._graphics_definition import GraphicsPipelineDefinition

        self._definition = GraphicsPipelineDefinition(
            self._shader_artifacts, self.vertex_bindings, self.vertex_attributes, topology=topology_value, polygon_mode=polygon_value,
            front_cull=front_cull, back_cull=back_cull,
            depth_test=bool(depth_test), depth_write=bool(depth_write),
            depth=depth_params, targets=targets, blending=bool(blending),
        )
        with hardware_failure_phase("provider_plan_failure"):
            self._handle = int(
                program._create_vulkan_graphics_pipeline(
                    vertex_code,
                    fragment_code,
                    tuple(
                        (item.binding, item.stride, item.instance)
                        for item in self._definition.vertices
                    ),
                    tuple(
                        (item.location, item.binding, item.format, item.offset)
                        for item in self._definition.attributes
                    ),
                    *self._definition.driver_arguments(name),
                )
            )
        self._graphics_pipeline_id = pipeline_id

    @property
    def closed(self):
        return self._handle is None

    def shader_artifacts(self):
        """Cold source facts, separate from allocation-independent execution ID.

        Identical bytes/state execute the same plan even if build provenance
        differs. Returned dictionaries are detached from the frozen artifacts.
        """
        return tuple(artifact.to_dict() for artifact in self._shader_artifacts)

    def record(self, draw, **kwargs):
        self._validate_lifetime()
        return VulkanGraphicsDrawRecording(self, draw, **kwargs)

    def pass_draw(
        self,
        draw,
        *,
        vertex_buffers,
        index_buffer=None,
        shader_buffers=None,
        shader_images=None,
        shader_acceleration_structures=None,
        indirect_buffer=None,
        count_buffer=None,
    ):
        self._validate_lifetime()
        return GraphicsPassDraw(
            self,
            draw,
            vertex_buffers,
            index_buffer=index_buffer,
            shader_buffers=shader_buffers,
            shader_images=shader_images,
            shader_acceleration_structures=shader_acceleration_structures,
            indirect_buffer=indirect_buffer,
            count_buffer=count_buffer,
        )

    def record_pass(self, draws, **kwargs):
        self._validate_lifetime()
        recording = VulkanGraphicsPassRecording(draws, **kwargs)
        if self not in recording.pipelines:
            raise ValueError("record_pass draws must include the owning pipeline")
        return recording

    def draw(
        self,
        color,
        vertex_buffers,
        *,
        draw,
        depth=None,
        index_buffer=None,
        clear_color=(0, 0, 0, 1),
        clear_depth=0.0,
        viewport=None,
        mip_level=None,
    ):
        """Draw to a single-level texture or the selected mip of a fully uploaded chain."""
        symbolic_vertices = {binding: f"vertex_{binding}" for binding in vertex_buffers}
        recording = self.record(
            draw,
            color="color",
            depth=None if depth is None else "depth",
            vertex_buffers=symbolic_vertices,
            index_buffer=None if index_buffer is None else "index",
            clear_color=clear_color,
            clear_depth=clear_depth,
            viewport=viewport,
            mip_level=mip_level,
        )
        bindings = {"color": color}
        if depth is not None:
            bindings["depth"] = depth
        bindings.update(
            (symbolic_vertices[binding], resource)
            for binding, resource in vertex_buffers.items()
        )
        if index_buffer is not None:
            bindings["index"] = index_buffer
        recording.execute(bindings)
        return color

    def _validate_lifetime(self):
        if self._handle is None:
            raise TaichiRuntimeError("VulkanGraphicsPipeline has been closed")
        validate_runtime_generation(
            self,
            "VulkanGraphicsPipeline belongs to a previous Taichi runtime generation",
        )

    def validate_graph_lifetime(self):
        self._validate_lifetime()

    def memory_report(self):
        handle_present = self._handle is not None
        runtime_valid = handle_present and runtime_generation_matches(self)
        return make_memory_report(
            "vulkan_graphics_pipeline",
            "vulkan",
            (
                HardwareMemoryComponent(
                    "pipeline_shader_modules_and_driver_state",
                    None,
                    False,
                    "provider_generation",
                    "driver",
                    resident=runtime_valid,
                ),
            ),
            lifecycle_state=(
                "ready"
                if runtime_valid
                else "closed" if not handle_present else "runtime_invalid"
            ),
            ownership_scope="pipeline_generation",
        )

    def _graph_provider_memory_report(self):
        return self.memory_report()

    def close(self):
        if self._handle is None:
            return None
        handle = self._handle
        self._handle = None
        if runtime_generation_matches(self):
            self._runtime_prog._destroy_vulkan_graphics_pipeline(handle)
        return None

    destroy = close

    def __enter__(self):
        self._validate_lifetime()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False


class VulkanMeshPipeline(VulkanGraphicsPipeline):
    """Caller-SPIR-V VK_EXT_mesh_shader pipeline without renderer semantics."""

    def __init__(
        self,
        mesh_spirv,
        fragment_spirv,
        *,
        task_spirv=None,
        shader_buffer_bindings=(),
        shader_image_bindings=(),
        shader_acceleration_structure_bindings=(),
        topology="triangles",
        polygon_mode="fill",
        cull_mode="none",
        depth_test=False,
        depth_write=False,
        depth_compare="greater_equal",
        depth_bias_constant=0.0,
        depth_bias_slope=0.0,
        blending=False,
        name="",
        color_targets=None,
    ):
        program = impl.get_runtime().prog
        if program is None:
            raise TaichiRuntimeError(
                "VulkanMeshPipeline requires an initialized Taichi runtime"
            )
        if active_backend() != "vulkan":
            raise TaichiRuntimeError(
                "VulkanMeshPipeline requires the Vulkan backend; the active "
                f"backend is {active_backend()}"
            )
        task_enabled = task_spirv is not None
        if not is_mesh_shader_available(task_shader=task_enabled):
            requirement = "task and mesh" if task_enabled else "mesh"
            raise TaichiRuntimeError(
                f"Vulkan {requirement} shader features are unavailable on "
                "the active device"
            )

        shader_buffer_bindings = tuple(shader_buffer_bindings)
        if not all(
            isinstance(item, (ShaderBufferBinding, ShaderBufferArrayBinding))
            for item in shader_buffer_bindings
        ):
            raise TypeError(
                "shader_buffer_bindings must contain ShaderBufferBinding or "
                "ShaderBufferArrayBinding values"
            )
        shader_buffer_by_key = {
            (item.set_index, item.binding): item for item in shader_buffer_bindings
        }
        if len(shader_buffer_by_key) != len(shader_buffer_bindings):
            raise ValueError("shader buffer set/binding pairs must be unique")
        shader_image_bindings, shader_image_by_key = _shader_image_declarations(
            shader_image_bindings, shader_buffer_by_key.keys()
        )
        shader_acceleration_structure_bindings, shader_as_by_key = _shader_as_declarations(
            shader_acceleration_structure_bindings, shader_buffer_by_key.keys() | shader_image_by_key.keys(), program
        )
        array_bindings = tuple(
            item
            for item in shader_buffer_bindings
            if isinstance(item, ShaderBufferArrayBinding)
        )
        if array_bindings:
            capabilities = bindless_buffer_capabilities()
            if not capabilities["fixed_count"]:
                raise TaichiRuntimeError(
                    "fixed-count Vulkan storage-buffer descriptor arrays are "
                    "unavailable on the active device"
                )
            device_limit = int(capabilities["max_fixed_count"])
            if any(item.descriptor_count > device_limit for item in array_bindings):
                raise ValueError(
                    "descriptor_count exceeds the Vulkan graphics device limit"
                )
        try:
            topology_value = _TOPOLOGIES[topology]
        except (KeyError, TypeError) as exc:
            raise ValueError("unsupported graphics topology") from exc
        try:
            polygon_value = _POLYGON_MODES[polygon_mode]
        except (KeyError, TypeError) as exc:
            raise ValueError("unsupported graphics polygon_mode") from exc
        try:
            front_cull, back_cull = _CULL_MODES[cull_mode]
        except (KeyError, TypeError) as exc:
            raise ValueError("unsupported graphics cull_mode") from exc
        if not isinstance(name, str):
            raise TypeError("name must be a string")

        depth_params = _depth_params(depth_compare, depth_bias_constant, depth_bias_slope)
        self._runtime_prog = program
        self._runtime_generation = int(impl.runtime_generation())
        task_code = b"" if task_spirv is None else _bytes(task_spirv, "task_spirv")
        mesh_code = _bytes(mesh_spirv, "mesh_spirv")
        fragment_code = _bytes(fragment_spirv, "fragment_spirv")
        self._shader_artifacts = tuple(
            value if isinstance(value, SpirvShader) else SpirvShader(code, stage)
            for stage, value, code in (
                ("task", task_spirv, task_code),
                ("mesh", mesh_spirv, mesh_code),
                ("fragment", fragment_spirv, fragment_code),
            ) if code
        )
        targets = _color_targets(color_targets, blending)
        pipeline_id = graphics_pipeline_identity(
            shaders=(("task", task_code), ("mesh", mesh_code), ("fragment", fragment_code)),
            shader_buffers=shader_buffer_bindings,
            shader_images=shader_image_bindings,
            shader_acceleration_structures=shader_acceleration_structure_bindings,
            topology=topology_value,
            polygon_mode=polygon_value,
            front_cull=front_cull,
            back_cull=back_cull,
            depth_test=bool(depth_test),
            depth_write=bool(depth_write),
            depth=depth_params,
            blending=bool(blending),
            color_targets=targets,
        )
        self.vertex_bindings = ()
        self.vertex_attributes = ()
        from ._graphics_definition import GraphicsPipelineDefinition

        self._definition = GraphicsPipelineDefinition(
            self._shader_artifacts, self.vertex_bindings, self.vertex_attributes, topology=topology_value, polygon_mode=polygon_value,
            front_cull=front_cull, back_cull=back_cull,
            depth_test=bool(depth_test), depth_write=bool(depth_write),
            depth=depth_params, targets=targets, blending=bool(blending),
        )
        self.shader_buffer_bindings = shader_buffer_bindings
        self._shader_buffer_by_key = MappingProxyType(shader_buffer_by_key)
        self.shader_image_bindings = shader_image_bindings
        self._shader_image_by_key = shader_image_by_key
        self.shader_acceleration_structure_bindings = shader_acceleration_structure_bindings
        self._shader_as_by_key = shader_as_by_key
        with hardware_failure_phase("provider_plan_failure"):
            self._handle = int(
                program._create_vulkan_mesh_pipeline(
                    task_code,
                    mesh_code,
                    fragment_code,
                    *self._definition.driver_arguments(name),
                )
            )
        self._graphics_pipeline_id = pipeline_id

    def record(self, draw, **kwargs):
        raise TypeError("mesh pipelines require pass_draw()/record_pass()")

    def pass_draw(self, draw, *, shader_buffers=None, shader_images=None, shader_acceleration_structures=None):
        self._validate_lifetime()
        if not isinstance(draw, MeshDraw):
            raise TypeError("VulkanMeshPipeline draws require a MeshDraw value")
        return GraphicsPassDraw(
            self,
            draw,
            {},
            shader_buffers=shader_buffers,
            shader_images=shader_images,
            shader_acceleration_structures=shader_acceleration_structures,
        )

    def record_pass(self, draws, **kwargs):
        self._validate_lifetime()
        recording = VulkanMeshPassRecording(draws, **kwargs)
        if self not in recording.pipelines:
            raise ValueError("record_pass draws must include the owning pipeline")
        if not all(
            isinstance(pipeline, VulkanMeshPipeline) for pipeline in recording.pipelines
        ):
            raise ValueError("mesh passes cannot mix classic and mesh pipelines")
        return recording

    def draw(self, *args, **kwargs):
        raise TypeError("mesh pipelines require pass_draw()/record_pass()")


def is_available():
    """Return whether the initialized runtime accepts Vulkan graphics draws."""

    program = impl.get_runtime().prog
    return bool(
        program is not None
        and active_backend() == "vulkan"
        and program.vulkan_graphics_pipeline_available()
    )


def indirect_capabilities():
    """Return active-device Vulkan indirect-draw capability facts."""

    unavailable = {
        "fixed_count": 0,
        "multi_draw": 0,
        "first_instance": 0,
        "count_buffer": 0,
        "max_draw_count": 0,
    }
    program = impl.get_runtime().prog
    if program is None or active_backend() != "vulkan":
        return MappingProxyType(unavailable)
    return MappingProxyType(dict(program.vulkan_graphics_indirect_capabilities()))


def is_indirect_available(*, count_buffer=False):
    """Return whether fixed-count or count-buffer indirect draws are usable."""

    if not isinstance(count_buffer, bool):
        raise TypeError("count_buffer must be a bool")
    capabilities = indirect_capabilities()
    return bool(
        capabilities["fixed_count"]
        and (not count_buffer or capabilities["count_buffer"])
    )


def bindless_buffer_capabilities():
    """Return independent Vulkan storage-buffer descriptor-indexing facts."""

    unavailable = {
        "descriptor_indexing": 0,
        "storage_buffer_non_uniform_indexing": 0,
        "fixed_count": 0,
        "partially_bound": 0,
        "update_after_bind": 0,
        "variable_count": 0,
        "runtime_array": 0,
        "update_unused_while_pending": 0,
        "max_fixed_count": 0,
        "max_update_after_bind_descriptors_in_all_pools": 0,
        "max_per_stage_update_after_bind_storage_buffers": 0,
        "max_descriptor_set_update_after_bind_storage_buffers": 0,
    }
    program = impl.get_runtime().prog
    if program is None or active_backend() != "vulkan":
        return MappingProxyType(unavailable)
    return MappingProxyType(dict(program.vulkan_bindless_buffer_capabilities()))


def is_bindless_buffer_available():
    """Return whether fixed-count non-uniform storage-buffer tables are usable."""

    return bool(bindless_buffer_capabilities()["fixed_count"])


def mesh_shader_capabilities():
    """Return independent VK_EXT_mesh_shader feature and limit facts."""

    unavailable = {
        "mesh_shader": 0,
        "task_shader": 0,
        "max_task_group_count_x": 0,
        "max_task_group_count_y": 0,
        "max_task_group_count_z": 0,
        "max_task_group_total_count": 0,
        "max_task_group_invocations": 0,
        "max_task_group_size_x": 0,
        "max_task_group_size_y": 0,
        "max_task_group_size_z": 0,
        "max_mesh_group_count_x": 0,
        "max_mesh_group_count_y": 0,
        "max_mesh_group_count_z": 0,
        "max_mesh_group_total_count": 0,
        "max_mesh_group_invocations": 0,
        "max_mesh_group_size_x": 0,
        "max_mesh_group_size_y": 0,
        "max_mesh_group_size_z": 0,
        "max_mesh_output_vertices": 0,
        "max_mesh_output_primitives": 0,
    }
    program = impl.get_runtime().prog
    if program is None or active_backend() != "vulkan":
        return MappingProxyType(unavailable)
    return MappingProxyType(dict(program.vulkan_mesh_shader_capabilities()))


def is_mesh_shader_available(*, task_shader=False):
    """Return whether mesh-only or task-plus-mesh pipelines are available."""

    if not isinstance(task_shader, bool):
        raise TypeError("task_shader must be a bool")
    capabilities = mesh_shader_capabilities()
    return bool(
        capabilities["mesh_shader"] and (not task_shader or capabilities["task_shader"])
    )


__all__ = [
    "ShaderBuildInfo",
    "SpirvShader",
    "ColorAttachment",
    "ColorTarget",
    "Draw",
    "GraphicsPassDraw",
    "IndirectDraw",
    "MeshDraw",
    "ShaderBufferArrayBinding",
    "ShaderBufferBinding",
    "ShaderImageBinding",
    "ShaderAccelerationStructureBinding",
    "VertexAttribute",
    "VertexBinding",
    "VulkanGraphicsDrawRecording",
    "VulkanGraphicsPassRecording",
    "VulkanGraphicsPipeline",
    "VulkanMeshPassRecording",
    "VulkanMeshPipeline",
    "bindless_buffer_capabilities",
    "indirect_capabilities",
    "is_available",
    "is_bindless_buffer_available",
    "is_indirect_available",
    "is_mesh_shader_available",
    "mesh_shader_capabilities",
]
