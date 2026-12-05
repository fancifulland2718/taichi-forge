"""Explicit Vulkan acceleration-structure and batch ray-query provider."""

from dataclasses import dataclass
from functools import partial
import math
import weakref

from taichi_forge._lib import core as _ti_core
from taichi_forge.graph._ir import GraphAccess, ResourceEffect
from taichi_forge.graph._native_definition import NativeArrayBinding, NativeDefinition
from taichi_forge.graph._native import BackendCommandRecording
from taichi_forge._hardware_telemetry import (
    hardware_failure_phase,
    instrument_hardware_recording,
)
from taichi_forge.hardware._memory import HardwareMemoryComponent, make_memory_report
from taichi_forge.hardware._ray_identity import RayResourceIdentity, identify_ray_recording
from taichi_forge.hardware._ray_memory import aggregate_ray_memory, ray_resource_resident
from taichi_forge.hardware._native_adapter import (
    native_recording_node,
    runtime_generation_matches,
    static_resource_effect,
    validate_exact_bindings,
    validate_runtime_generation,
)
from taichi_forge.hardware._runtime import active_backend
from taichi_forge.lang import impl
from taichi_forge.lang._ndarray import Ndarray
from taichi_forge.lang._storage_view import describe_storage
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.types.primitive_types import f32, i32, u32
from taichi_forge.types.ray_type import _AccelerationStructureResource


@dataclass(frozen=True)
class _PreparedRayCommand:
    command: object
    # Keep the native ndarray wrappers themselves, not just mutable Python shells.
    owners: tuple


def _scene_opacity_manifest(scene):
    """Cold recording metadata, not a replay-time topology scan."""
    topology = getattr(scene, "_topology", ())
    micromaps = tuple(
        (i, blas._micromap_id)
        for i, blas in enumerate(topology)
        if isinstance(blas, TriangleBLAS) and blas._micromap_id is not None
    )
    nonopaque = tuple(
        i
        for i, blas in enumerate(topology)
        if isinstance(blas, TriangleBLAS) and not blas.opaque and blas._micromap_id is None
    )
    return {
        **({"opacity_micromaps": micromaps} if micromaps else {}),
        **({"nonopaque_blas": nonopaque} if nonopaque else {}),
    }


def _ray_storage(value, width, dtypes, name):
    description = describe_storage(value)
    if not description.supported:
        raise TaichiRuntimeError(
            f"Vulkan ray {name} requires describable dense storage: "
            f"{description.failure_reason}"
        )
    descriptor = description.descriptor
    if descriptor.scalar_type not in dtypes:
        raise TaichiRuntimeError(f"Vulkan ray {name} requires dtype {dtypes}")
    shape = tuple(descriptor.index_shape)
    element = tuple(descriptor.element_shape)
    if not (
        (element == () and len(shape) == 2 and shape[1] == width)
        or (element == (width,) and len(shape) == 1)
    ):
        raise TaichiRuntimeError(
            f"Vulkan ray {name} requires scalar shape (N, {width}) "
            f"or packed vector-{width} shape (N,)"
        )
    if shape[0] <= 0:
        raise TaichiRuntimeError(f"Vulkan ray {name} must not be empty")
    return description, shape[0]


@instrument_hardware_recording("ray.query.batch.vulkan")
class VulkanRayQueryRecording(BackendCommandRecording):
    """One batch query over compact dense storage against a fixed scene/TLAS."""

    def _export_aot(self, context):
        from ._aot_vulkan_ray import export_query

        return export_query(self, context)

    def __init__(self, scene, ray_count, *, rays="rays", hits="hits", hit_indices=None):
        if not isinstance(scene, (TriangleScene, InstanceTLAS)):
            raise TypeError(
                "Vulkan ray query recording requires a TriangleScene or " "InstanceTLAS"
            )
        if getattr(scene, "_procedural_geometry", False):
            raise TaichiRuntimeError("AABB candidates require a programmable Vulkan ray query")
        if (
            isinstance(ray_count, bool)
            or not isinstance(ray_count, int)
            or ray_count <= 0
            or ray_count > 0xFFFFFFFF
        ):
            raise ValueError("Vulkan ray query count must be in [1, UINT32_MAX]")
        names = (rays, hits) if hit_indices is None else (rays, hits, hit_indices)
        if any(not isinstance(name, str) or not name for name in names):
            raise ValueError("Vulkan ray query binding names must be nonempty strings")
        if len(set(names)) != len(names):
            raise ValueError("Vulkan ray query binding names must be unique")
        super().__init__(
            backend="vulkan",
            binding_names=names,
            command_count=1,
            queue="compute",
            stream_binding="runtime_ordered",
            barrier_policy="internal",
            workspace_ownership="provider_generation",
            replay_mode="rerecord",
            no_host_readback=True,
        )
        object.__setattr__(self, "scene", scene)
        object.__setattr__(self, "_definition", NativeDefinition("vulkan_ray", "query", dict(ray_count=ray_count)))
        object.__setattr__(self, "rays", rays)
        object.__setattr__(self, "hits", hits)
        object.__setattr__(self, "hit_indices", hit_indices)
        identify_ray_recording(
            self, "trace_closest", scene._effect_name, ray_count=ray_count,
            hit_layout="legacy_float4" if hit_indices is None else "typed",
        )

    @property
    def ray_count(self):
        return self._definition.parameters["ray_count"]

    @property
    def _arrays(self):
        arrays = (
            NativeArrayBinding("rays", self.rays, GraphAccess.READ),
            NativeArrayBinding("hits", self.hits, GraphAccess.WRITE),
        )
        if self.hit_indices is not None:
            arrays += (NativeArrayBinding("hit_indices", self.hit_indices, GraphAccess.WRITE),)
        return arrays

    @property
    def resource_effects(self):
        effects = (
            ResourceEffect(self.rays, GraphAccess.READ),
            ResourceEffect(self.hits, GraphAccess.WRITE),
            static_resource_effect(self.scene._effect_name, GraphAccess.READ),
        )
        if self.hit_indices is not None:
            effects += (ResourceEffect(self.hit_indices, GraphAccess.WRITE),)
        return effects

    def execute(self, bindings):
        packet = (
            bindings
            if isinstance(bindings, _PreparedRayCommand)
            else self._prepare_packet(bindings)
        )
        with hardware_failure_phase("provider_execution_failure"):
            return self.scene._runtime_prog._execute_vulkan_ray_query(packet.command)

    def prepare_graph_execute(self, bindings):
        """Prepare fixed native bindings without tracing rays or synchronizing."""
        return partial(self.execute, self._prepare_packet(bindings))

    def _prepare_packet(self, bindings):
        validate_exact_bindings(self, bindings, "Vulkan ray query")
        descriptions = self._binding_descriptions(bindings)
        self.validate_graph_lifetime()
        command = self.scene._runtime_prog._prepare_vulkan_ray_query(
            self.scene._handle,
            isinstance(self.scene, InstanceTLAS),
            descriptions[0].descriptor,
            descriptions[1].descriptor,
            self.ray_count,
            None if self.hit_indices is None else descriptions[2].descriptor,
        )
        values = tuple(bindings[name] for name in self.binding_names)
        owners = (
            *values,
            *descriptions,
            *(value.arr for value in values if isinstance(value, Ndarray)),
        )
        return _PreparedRayCommand(command, owners)

    def _binding_descriptions(self, bindings):
        specifications = [(self.rays, 8, (f32,)), (self.hits, 4, (f32,))]
        if self.hit_indices is not None:
            specifications.append((self.hit_indices, 4, (i32, u32)))
        descriptions = []
        for name, width, dtypes in specifications:
            description, count = _ray_storage(bindings[name], width, dtypes, name)
            if count != self.ray_count:
                raise TaichiRuntimeError(
                    f"Vulkan ray binding {name!r} has the wrong ray count"
                )
            descriptions.append(description)
        return descriptions

    def validate_graph_bindings(self, bindings):
        self._binding_descriptions(bindings)

    def validate_graph_lifetime(self):
        self.scene._validate_lifetime()

    def memory_report(self):
        return self.scene.memory_report()

    def _as_graph_native_node(self):
        return native_recording_node(
            self,
            lifetime_leases=lambda item: (item.scene,),
            debug_info=lambda item: {
                "kind": "vulkan_triangle_ray_query",
                "ray_count": item.ray_count,
                "scene_kind": item.scene._scene_kind,
                **_scene_opacity_manifest(item.scene),
                "hit_layout": (
                    "typed" if item.hit_indices is not None else "legacy_float4"
                ),
            },
            publish_time_binding_validation_stable=True,
        )


class _GeometryRecording:
    """Provider-local cold bindings shared by scene refit and BLAS build/refit."""

    def _binding_descriptions(self, bindings):
        owner = self.geometry_owner
        specifications = [(self.vertices, f32, owner.vertex_count, "vertex")]
        if hasattr(self, "indices"):
            specifications.append((self.indices, i32, owner.triangle_count, "triangle"))
        descriptions = []
        for name, dtype, expected, kind in specifications:
            description, count = _ray_storage(bindings[name], 3, (dtype,), name)
            if count != expected:
                raise TaichiRuntimeError(
                    f"Vulkan ray binding {name!r} has the wrong {kind} count"
                )
            descriptions.append(description)
        return descriptions

    def validate_graph_bindings(self, bindings):
        self._binding_descriptions(bindings)

    def _prepare_packet(self, bindings):
        validate_exact_bindings(self, bindings, "Vulkan ray geometry")
        self.validate_graph_lifetime()
        descriptions = self._binding_descriptions(bindings)
        owner = self.geometry_owner
        command = owner._runtime_prog._prepare_vulkan_ray_geometry(
            owner._handle,
            isinstance(owner, TriangleBLAS),
            descriptions[0].descriptor,
            descriptions[1].descriptor if len(descriptions) == 2 else None,
            owner.vertex_count,
            owner.triangle_count,
        )
        values = tuple(bindings[name] for name in self.binding_names)
        return _PreparedRayCommand(
            command,
            (
                *values,
                *descriptions,
                *(value.arr for value in values if isinstance(value, Ndarray)),
            ),
        )

    def prepare_graph_execute(self, bindings):
        return partial(self.execute, self._prepare_packet(bindings))

    def execute(self, bindings):
        packet = (
            bindings
            if isinstance(bindings, _PreparedRayCommand)
            else self._prepare_packet(bindings)
        )
        with hardware_failure_phase("provider_execution_failure"):
            return self.geometry_owner._runtime_prog._execute_vulkan_ray_geometry(
                packet.command
            )


@instrument_hardware_recording("ray.as_refit.vulkan")
class VulkanRayRefitRecording(_GeometryRecording, BackendCommandRecording):
    """One vertex-only BLAS update for a :class:`TriangleScene`."""

    def _export_aot(self, context):
        from ._aot_vulkan_ray import export_refit

        return export_refit(self, context)

    def __init__(self, scene, *, vertices="vertices"):
        if not isinstance(scene, TriangleScene):
            raise TypeError("Vulkan ray refit recording requires a TriangleScene")
        if not isinstance(vertices, str) or not vertices:
            raise ValueError("Vulkan ray refit binding name must be a nonempty string")
        super().__init__(
            backend="vulkan",
            binding_names=(vertices,),
            command_count=1,
            queue="compute",
            stream_binding="runtime_ordered",
            barrier_policy="internal",
            workspace_ownership="provider_generation",
            replay_mode="rerecord",
            no_host_readback=True,
        )
        object.__setattr__(self, "scene", scene)
        object.__setattr__(self, "geometry_owner", scene)
        object.__setattr__(self, "vertices", vertices)
        identify_ray_recording(self, "scene_refit", scene._effect_name)

    @property
    def resource_effects(self):
        return (
            ResourceEffect(self.vertices, GraphAccess.READ),
            static_resource_effect(self.scene._effect_name, GraphAccess.WRITE),
        )

    def validate_graph_lifetime(self):
        self.scene._validate_lifetime()

    def memory_report(self):
        return self.scene.memory_report()

    def _as_graph_native_node(self):
        return native_recording_node(
            self,
            lifetime_leases=lambda item: (item.scene,),
            debug_info=lambda item: {
                "kind": "vulkan_triangle_ray_refit",
                "vertex_count": item.scene.vertex_count,
                "scene_kind": "updatable_triangle_blas_tlas",
            },
            publish_time_binding_validation_stable=True,
        )


class _TypedRayScene:
    # Every native scene operation resolves a live handle under the Program's
    # submission gate. A second Python lifetime check cannot extend that lease.
    graph_runtime_lifetime_check_required = False

    def record_typed(
        self, ray_count, *, rays="rays", hits="hits", hit_indices="hit_indices"
    ):
        """Record typed triangle hits without an intermediate conversion kernel.

        ``hits`` is f32 ``(N, 4)``: (t, u, v, reserved=0).
        ``hit_indices`` is i32/u32 ``(N, 4)``: (primitive, instance, custom, hit).
        Instance is the zero-based TLAS ordinal, not the application custom ID.
        Misses write (-1, 0, 0, 0) and (-1, -1, -1, 0), respectively;
        u32 uses UINT32_MAX for absent indices. u32 preserves the full unsigned
        index range; i32 interprets those same 32 bits as signed integers.
        Vector-4 AOS arrays are also supported. ``t`` is the ray parameter;
        it is a metric distance only for a unit direction. Triangle weights are
        (1-u-v, u, v). The legacy :meth:`record` output is unchanged.
        """
        self._validate_lifetime()
        return VulkanRayQueryRecording(
            self, ray_count, rays=rays, hits=hits, hit_indices=hit_indices
        )

    def trace_typed(self, rays, hits, hit_indices):
        """Execute :meth:`record_typed` into caller-owned compact device storage."""
        recording = self.record_typed(_ray_storage(rays, 8, (f32,), "rays")[1])
        recording.execute({"rays": rays, "hits": hits, "hit_indices": hit_indices})
        return hits, hit_indices


class TriangleScene(_TypedRayScene):
    """One updatable triangle BLAS and one identity-instance TLAS.

    ``vertices`` and ``indices`` accept compact dense fields, ndarrays and
    program-owned views with scalar ``(N, 3)`` or AOS vector-3 ``(N,)`` layout.
    Indices are signed i32 for parity with Forge mesh storage but must all be
    nonnegative and in range; this provider does not read them back to validate
    mesh topology.

    :meth:`refit` updates the BLAS and refreshes this owner's one-instance TLAS
    bounds. The vertex count and indices are fixed for the scene lifetime.
    Inputs are copied device-to-device into retained build buffers; no geometry
    upload or host bounds readback is introduced for field/view inputs.
    """

    def __init__(self, vertices, indices):
        program = impl.get_runtime().prog
        if program is None:
            raise TaichiRuntimeError(
                "TriangleScene requires an initialized Taichi runtime"
            )
        if active_backend() != "vulkan":
            raise TaichiRuntimeError(
                "TriangleScene requires the Vulkan backend; the active backend is "
                f"{active_backend()}"
            )
        if not program.vulkan_ray_query_available():
            raise TaichiRuntimeError(
                "TriangleScene requires VK_KHR_acceleration_structure and "
                "VK_KHR_ray_query"
            )
        vertex_storage, vertex_count = _ray_storage(vertices, 3, (f32,), "vertices")
        index_storage, triangle_count = _ray_storage(indices, 3, (i32,), "indices")
        self._runtime_prog = program
        self._runtime_generation = int(impl.runtime_generation())
        self._definition = NativeDefinition(
            "vulkan_ray", "triangle_scene", dict(vertex_count=vertex_count, triangle_count=triangle_count)
        )
        self._handle = int(
            program._create_vulkan_triangle_ray_scene(
                vertex_storage.descriptor,
                index_storage.descriptor,
                self.vertex_count,
                self.triangle_count,
            )
        )
        self._effect_name = RayResourceIdentity(
            "vulkan_triangle_scene", vertex_count=vertex_count, triangle_count=triangle_count
        )
        self._scene_kind = "updatable_triangle_blas_tlas"
        self._memory_stats = dict(
            program._vulkan_triangle_ray_scene_memory_stats(self._handle)
        )

    @property
    def vertex_count(self):
        return self._definition.parameters["vertex_count"]

    @property
    def triangle_count(self):
        return self._definition.parameters["triangle_count"]

    @property
    def closed(self):
        return self._handle is None

    def record(self, ray_count, *, rays="rays", hits="hits"):
        self._validate_lifetime()
        return VulkanRayQueryRecording(
            self, ray_count, rays=rays, hits=hits
        )

    def trace(self, rays, hits):
        ray_count = _ray_storage(rays, 8, (f32,), "rays")[1]
        recording = self.record(ray_count)
        recording.execute({"rays": rays, "hits": hits})
        return hits

    def record_refit(self, *, vertices="vertices"):
        self._validate_lifetime()
        return VulkanRayRefitRecording(self, vertices=vertices)

    def refit(self, vertices):
        recording = self.record_refit()
        recording.execute({"vertices": vertices})
        return self

    def _validate_lifetime(self):
        if self._handle is None:
            raise TaichiRuntimeError("TriangleScene has been closed")
        validate_runtime_generation(
            self,
            "TriangleScene belongs to a previous Taichi runtime generation",
        )

    def validate_graph_lifetime(self):
        self._validate_lifetime()

    def memory_report(self):
        """Return exact requested buffers and explicitly opaque driver state."""

        handle_present = self._handle is not None
        runtime_valid = handle_present and runtime_generation_matches(self)
        resident = runtime_valid
        stats = self._memory_stats
        components = (
            HardwareMemoryComponent(
                "geometry_build_inputs",
                int(stats["geometry_input_requested_bytes"]),
                True,
                "provider_generation",
                "provider",
                resident=resident,
            ),
            HardwareMemoryComponent(
                "blas_tlas_storage",
                int(stats["acceleration_structure_requested_bytes"]),
                True,
                "provider_generation",
                "provider",
                resident=resident,
            ),
            HardwareMemoryComponent(
                "build_refit_scratch",
                int(stats["build_scratch_requested_bytes"]),
                True,
                "provider_generation",
                "provider",
                resident=resident,
            ),
            HardwareMemoryComponent(
                "pipeline_descriptors_and_driver_state",
                None,
                False,
                "provider_generation",
                "driver",
                resident=resident,
            ),
        )
        return make_memory_report(
            "vulkan_triangle_ray",
            "vulkan",
            components,
            lifecycle_state=(
                "ready"
                if runtime_valid
                else "closed"
                if not handle_present
                else "runtime_invalid"
            ),
            ownership_scope="scene_generation",
        )

    def _graph_provider_memory_report(self):
        return self.memory_report()

    def close(self):
        if self._handle is None:
            return None
        handle = self._handle
        self._handle = None
        if runtime_generation_matches(self):
            self._runtime_prog._destroy_vulkan_triangle_ray_scene(handle)
        return None

    destroy = close

    def __enter__(self):
        self._validate_lifetime()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False


@instrument_hardware_recording("ray.as_build.vulkan")
class VulkanBLASBuildRecording(_GeometryRecording, BackendCommandRecording):
    """One explicit triangle BLAS rebuild with fixed allocation shape."""

    def _export_aot(self, context):
        from ._aot_vulkan_ray import export_blas_build

        return export_blas_build(self, context)

    def __init__(self, blas, *, vertices="vertices", indices="indices"):
        if not isinstance(blas, TriangleBLAS):
            raise TypeError("Vulkan BLAS build recording requires a TriangleBLAS")
        if any(
            not isinstance(name, str) or not name
            for name in (vertices, indices)
        ):
            raise ValueError("Vulkan BLAS binding names must be nonempty strings")
        if vertices == indices:
            raise ValueError("Vulkan BLAS binding names must be unique")
        super().__init__(
            backend="vulkan",
            binding_names=(vertices, indices),
            command_count=1,
            queue="compute",
            stream_binding="runtime_ordered",
            barrier_policy="internal",
            workspace_ownership="provider_generation",
            replay_mode="rerecord",
            no_host_readback=True,
        )
        object.__setattr__(self, "blas", blas)
        object.__setattr__(self, "geometry_owner", blas)
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "indices", indices)
        identify_ray_recording(self, "blas_build", blas._effect_name)

    @property
    def resource_effects(self):
        return (
            ResourceEffect(self.vertices, GraphAccess.READ),
            ResourceEffect(self.indices, GraphAccess.READ),
            static_resource_effect(self.blas._effect_name, GraphAccess.WRITE),
        )

    @property
    def lifetime_leases(self):
        return (self.blas,)

    @property
    def debug_info(self):
        return {
            "kind": "vulkan_triangle_blas_build",
            **({"opaque": False} if not self.blas.opaque else {}),
            **(
                {"opacity_micromap": self.blas._micromap_id}
                if self.blas._micromap_id is not None
                else {}
            ),
            "vertex_count": self.blas.vertex_count,
            "triangle_count": self.blas.triangle_count,
        }

    def validate_graph_lifetime(self):
        self.blas._validate_lifetime()

    def memory_report(self):
        return self.blas.memory_report()

    def _as_graph_native_node(self):
        return native_recording_node(
            self,
            lifetime_leases=lambda item: item.lifetime_leases,
            debug_info=lambda item: item.debug_info,
            publish_time_binding_validation_stable=True,
        )


@instrument_hardware_recording("ray.as_refit.vulkan")
class VulkanBLASRefitRecording(_GeometryRecording, BackendCommandRecording):
    """One vertex-only triangle BLAS update with fixed topology."""

    def _export_aot(self, context):
        from ._aot_vulkan_ray import export_blas_refit

        return export_blas_refit(self, context)

    def __init__(self, blas, *, vertices="vertices"):
        if not isinstance(blas, TriangleBLAS):
            raise TypeError("Vulkan BLAS refit recording requires a TriangleBLAS")
        if not isinstance(vertices, str) or not vertices:
            raise ValueError("Vulkan BLAS binding name must be a nonempty string")
        super().__init__(
            backend="vulkan",
            binding_names=(vertices,),
            command_count=1,
            queue="compute",
            stream_binding="runtime_ordered",
            barrier_policy="internal",
            workspace_ownership="provider_generation",
            replay_mode="rerecord",
            no_host_readback=True,
        )
        object.__setattr__(self, "blas", blas)
        object.__setattr__(self, "geometry_owner", blas)
        object.__setattr__(self, "vertices", vertices)
        identify_ray_recording(self, "blas_refit", blas._effect_name)

    @property
    def resource_effects(self):
        return (
            ResourceEffect(self.vertices, GraphAccess.READ),
            static_resource_effect(self.blas._effect_name, GraphAccess.WRITE),
        )

    @property
    def lifetime_leases(self):
        return (self.blas,)

    @property
    def debug_info(self):
        return {
            "kind": "vulkan_triangle_blas_refit",
            "vertex_count": self.blas.vertex_count,
        }

    def validate_graph_lifetime(self):
        self.blas._validate_lifetime()

    def memory_report(self):
        return self.blas.memory_report()

    def _as_graph_native_node(self):
        return native_recording_node(
            self,
            lifetime_leases=lambda item: item.lifetime_leases,
            debug_info=lambda item: item.debug_info,
            publish_time_binding_validation_stable=True,
        )


class _VulkanBlas:
    graph_runtime_lifetime_check_required = False

    @property
    def closed(self):
        return self._handle is None

    def _validate_runtime_identity(self):
        validate_runtime_generation(
            self,
            f"{type(self).__name__} belongs to a previous Taichi runtime generation",
        )

    def _validate_lifetime(self):
        if self._handle is None:
            raise TaichiRuntimeError(f"{type(self).__name__} has been closed")
        self._validate_runtime_identity()

    def validate_graph_lifetime(self):
        self._validate_lifetime()

    def memory_report(self):
        return _independent_ray_memory_report(
            self,
            provider=self._provider,
            geometry_name="geometry_build_inputs",
            storage_name="blas_storage",
        )

    def _graph_provider_memory_report(self):
        return self.memory_report()

    def close(self):
        if self._handle is None:
            return None
        handle = self._handle
        self._handle = None
        if runtime_generation_matches(self):
            self._runtime_prog._destroy_vulkan_ray_resource(handle)
        return None

    destroy = close

    def __enter__(self):
        self._validate_lifetime()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False


class AabbBLAS(_VulkanBlas):
    """Procedural AABBs for programmable Vulkan ray queries.

    Bounds are packed float32 (minX, minY, minZ, maxX, maxY, maxZ).
    The caller supplies finite ordered bounds; values stay device resident.
    After changing bounds, update each parent TLAS before tracing.
    """

    _provider = "vulkan_aabb_blas"

    def __init__(self, bounds):
        program = _require_vulkan_as_runtime("AabbBLAS")
        data, count = _ray_storage(bounds, 6, (f32,), "bounds")
        self._runtime_prog = program
        self._runtime_generation = int(impl.runtime_generation())
        self._ray_retainers = weakref.WeakSet()
        self._box_count = count
        self._definition = NativeDefinition("vulkan_ray", "aabb_blas", dict(box_count=count))
        self._effect_name = RayResourceIdentity(self._provider, box_count=count)
        self._handle = program._vulkan_aabb_blas_build(data.descriptor, count, 0, False)
        try:
            self._memory_stats = dict(program._vulkan_ray_resource_memory_stats(self._handle))
        except Exception:
            self.close()
            raise

    @property
    def box_count(self):
        return self._box_count

    def _update(self, bounds, refit):
        self._validate_lifetime()
        data, count = _ray_storage(bounds, 6, (f32,), "bounds")
        if count != self.box_count:
            raise ValueError("AabbBLAS updates require the original box count")
        self._runtime_prog._vulkan_aabb_blas_build(data.descriptor, count, self._handle, refit)
        return self

    def build(self, bounds):
        return self._update(bounds, False)

    def refit(self, bounds):
        return self._update(bounds, True)


class TriangleBLAS(_VulkanBlas):
    """Independent fixed-topology Vulkan triangle BLAS resource.

    With no micromap, geometry is opaque by default. ``opaque=False`` lets
    filtered queries using ``respect_opacity=True`` evaluate its candidates.
    A micromap supplies its own classification and cannot use ``opaque=True``.
    Topology and opacity are fixed; vertex positions can be refitted.
    """

    _provider = "vulkan_triangle_blas"

    def __init__(self, vertices, indices, *, opacity_micromap=None, opaque=None):
        program = _require_vulkan_as_runtime("TriangleBLAS")
        vertex_count = _ray_storage(vertices, 3, (f32,), "vertices")[1]
        triangle_count = _ray_storage(indices, 3, (i32,), "indices")[1]
        self._runtime_prog = program
        self._runtime_generation = int(impl.runtime_generation())
        self._micromap_memory = None
        self._micromap_id = None
        self._ray_retainers = weakref.WeakSet()
        if opaque is not None and not isinstance(opaque, bool):
            raise TypeError("opaque must be a bool or None")
        if opacity_micromap is not None and opaque is True:
            raise ValueError(
                "An OMM BLAS must use its micromap opacity, not opaque=True"
            )
        self._definition = NativeDefinition(
            "vulkan_ray",
            "triangle_blas",
            dict(
                vertex_count=vertex_count,
                triangle_count=triangle_count,
                opaque=opacity_micromap is None and opaque is not False,
            ),
        )
        if opacity_micromap is None:
            if self.opaque:
                self._handle = int(
                    program._create_vulkan_triangle_blas_resource(self.vertex_count, self.triangle_count)
                )
            else:
                create = getattr(
                    program, "_create_vulkan_triangle_blas_resource_with_opacity", None
                )
                if create is None:
                    raise TaichiRuntimeError(
                        "The installed runtime does not support nonopaque Vulkan BLAS"
                    )
                self._handle = int(create(self.vertex_count, self.triangle_count, self.opaque))
        else:
            from taichi_forge.hardware._vulkan_micromap import VulkanOpacityMicromap

            if not isinstance(opacity_micromap, VulkanOpacityMicromap):
                raise TypeError("opacity_micromap must be a VulkanOpacityMicromap")
            if opacity_micromap.triangle_count != triangle_count:
                raise ValueError("Vulkan micromap triangle count must match the BLAS")
            create = getattr(
                program, "_create_vulkan_triangle_blas_micromap_resource", None
            )
            if create is None:
                raise TaichiRuntimeError(
                    "The installed runtime does not support Vulkan micromap import"
                )
            self._handle, self._micromap_memory = create(
                self.vertex_count,
                self.triangle_count,
                opacity_micromap.data,
                opacity_micromap.descriptors,
                opacity_micromap.triangle_indices or b"",
                opacity_micromap.triangle_indices is not None,
            )
            self._micromap_id = opacity_micromap.fingerprint
        self._effect_name = RayResourceIdentity(
            "vulkan_triangle_blas",
            vertex_count=vertex_count,
            triangle_count=triangle_count,
            opaque=self.opaque,
            micromap_asset=self._micromap_id,
        )
        try:
            self._memory_stats = dict(
                program._vulkan_ray_resource_memory_stats(self._handle)
            )
            self.build(vertices, indices)
        except Exception:
            self.close()
            raise

    @property
    def vertex_count(self):
        return self._definition.parameters["vertex_count"]

    @property
    def triangle_count(self):
        return self._definition.parameters["triangle_count"]

    @property
    def opaque(self):
        return self._definition.parameters["opaque"]


    def record_build(self, *, vertices="vertices", indices="indices"):
        self._validate_lifetime()
        return VulkanBLASBuildRecording(self, vertices=vertices, indices=indices)

    def build(self, vertices, indices):
        self.record_build().execute({"vertices": vertices, "indices": indices})
        return self

    def record_refit(self, *, vertices="vertices"):
        self._validate_lifetime()
        return VulkanBLASRefitRecording(self, vertices=vertices)

    def refit(self, vertices):
        self.record_refit().execute({"vertices": vertices})
        return self



_IDENTITY_TRANSFORM_3X4 = (
    1.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
)


def _normalize_transform(transform):
    try:
        values = tuple(transform)
    except TypeError as exc:
        raise TypeError("Vulkan ray instance transform must be iterable") from exc
    if len(values) == 3 and all(hasattr(row, "__iter__") for row in values):
        values = tuple(value for row in values for value in row)
    if len(values) != 12:
        raise ValueError(
            "Vulkan ray instance transform must be a row-major 3x4 matrix"
        )
    try:
        values = tuple(float(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise TypeError("Vulkan ray instance transform must be numeric") from exc
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Vulkan ray instance transform must be finite")
    return values


@dataclass(frozen=True)
class RayInstance:
    """One low-level TLAS instance descriptor with a fixed BLAS reference."""

    blas: TriangleBLAS | AabbBLAS
    transform: tuple = _IDENTITY_TRANSFORM_3X4
    mask: int = 0xFF
    custom_index: int = 0
    sbt_record_offset: int = 0

    def __post_init__(self):
        if not isinstance(self.blas, _VulkanBlas):
            raise TypeError("Vulkan ray instance blas must be a TriangleBLAS or AabbBLAS")
        if isinstance(self.mask, bool) or not isinstance(self.mask, int):
            raise TypeError("Vulkan ray instance mask must be an integer")
        if self.mask < 0 or self.mask > 0xFF:
            raise ValueError("Vulkan ray instance mask must be in [0, 255]")
        if isinstance(self.custom_index, bool) or not isinstance(
            self.custom_index, int
        ):
            raise TypeError("Vulkan ray instance custom_index must be an integer")
        if self.custom_index < 0 or self.custom_index > 0xFFFFFF:
            raise ValueError(
                "Vulkan ray instance custom_index must be in [0, 16777215]"
            )
        if isinstance(self.sbt_record_offset, bool) or not isinstance(self.sbt_record_offset, int):
            raise TypeError("Vulkan ray instance sbt_record_offset must be an integer")
        if not 0 <= self.sbt_record_offset <= 0xFFFFFF:
            raise ValueError("Vulkan ray instance sbt_record_offset must fit in 24 bits")
        object.__setattr__(self, "transform", _normalize_transform(self.transform))

    def _to_core(self):
        result = _ti_core.VulkanRayInstanceInfo()
        result.transform = self.transform
        result.mask = self.mask
        result.custom_index = self.custom_index
        return result


class _VulkanTLASRecording(BackendCommandRecording):
    def __init__(self, tlas, instances, *, update):
        if not isinstance(tlas, InstanceTLAS):
            raise TypeError("Vulkan TLAS recording requires an InstanceTLAS")
        normalized = tlas._normalize_instances(instances, require_live=False)
        super().__init__(
            backend="vulkan",
            binding_names=(),
            command_count=1,
            queue="compute",
            stream_binding="runtime_ordered",
            barrier_policy="internal",
            workspace_ownership="provider_generation",
            replay_mode="rerecord",
            no_host_readback=True,
        )
        object.__setattr__(self, "tlas", tlas)
        object.__setattr__(self, "instances", normalized)
        object.__setattr__(self, "update", bool(update))
        identify_ray_recording(
            self, "tlas_refit" if update else "tlas_build", tlas._effect_name,
            instances=tuple((item.transform, item.mask, item.custom_index) for item in normalized),
            **({"sbt_record_offsets": tlas.sbt_record_offsets} if any(tlas.sbt_record_offsets) else {}),
        )

    @property
    def resource_effects(self):
        effects = [
            static_resource_effect(instance.blas._effect_name, GraphAccess.READ)
            for instance in self.instances
        ]
        effects.append(
            static_resource_effect(self.tlas._effect_name, GraphAccess.WRITE)
        )
        return tuple(effects)

    @property
    def lifetime_leases(self):
        return (self.tlas,)

    @property
    def debug_info(self):
        return {
            "kind": (
                "vulkan_instance_tlas_refit"
                if self.update
                else "vulkan_instance_tlas_build"
            ),
            "instance_count": len(self.instances),
            "topology_fixed": True,
        }

    def execute(self, bindings):
        validate_exact_bindings(self, bindings, "Vulkan TLAS build")
        self.validate_graph_lifetime()
        with hardware_failure_phase("provider_execution_failure"):
            self.tlas._execute_build(self.instances, update=self.update)

    def validate_graph_bindings(self, bindings):
        # There are no invocation bindings: instance metadata is captured by this
        # immutable recording. Native handle lookup still owns retirement.
        self.tlas._validate_topology(self.instances)

    def validate_graph_lifetime(self):
        self.tlas._validate_lifetime()
        self.tlas._validate_topology(self.instances)

    def memory_report(self):
        return self.tlas.memory_report()

    def _as_graph_native_node(self):
        return native_recording_node(
            self,
            lifetime_leases=lambda item: item.lifetime_leases,
            debug_info=lambda item: item.debug_info,
            publish_time_binding_validation_stable=True,
        )


@instrument_hardware_recording("ray.as_build.vulkan")
class VulkanTLASBuildRecording(_VulkanTLASRecording):
    """One explicit TLAS rebuild with captured instance descriptors."""

    def _export_aot(self, context):
        from ._aot_vulkan_ray import export_instance_update

        return export_instance_update(self, context)

    def __init__(self, tlas, instances):
        super().__init__(tlas, instances, update=False)


@instrument_hardware_recording("ray.as_refit.vulkan")
class VulkanTLASRefitRecording(_VulkanTLASRecording):
    """One TLAS update with fixed BLAS order and captured descriptors."""

    def _export_aot(self, context):
        from ._aot_vulkan_ray import export_instance_update

        return export_instance_update(self, context)

    def __init__(self, tlas, instances):
        super().__init__(tlas, instances, update=True)


@instrument_hardware_recording("ray.as_refit.vulkan")
class VulkanTLASTransformRecording(BackendCommandRecording):
    """Pack device transforms and refit a TLAS with fixed instance topology."""

    def _export_aot(self, context):
        from ._aot_vulkan_ray import export_instance_transforms

        return export_instance_transforms(self, context)

    def _capture_component(self, capture):
        from ._component_ray import capture_instance_transforms

        return capture_instance_transforms(self, capture)

    def __init__(self, tlas, *, transforms="transforms", scene=None):
        if not isinstance(tlas, InstanceTLAS):
            raise TypeError("Vulkan TLAS transform recording requires an InstanceTLAS")
        if not isinstance(transforms, str) or not transforms:
            raise ValueError("Vulkan TLAS transform binding must be a nonempty string")
        if scene is not None and (not isinstance(scene, str) or not scene or "\0" in scene or scene == transforms):
            raise ValueError("Vulkan TLAS scene binding must be a distinct nonempty name")
        super().__init__(
            backend="vulkan",
            binding_names=(transforms,) if scene is None else (transforms, scene),
            command_count=2,
            queue="compute",
            stream_binding="runtime_ordered",
            barrier_policy="internal",
            workspace_ownership="provider_generation",
            replay_mode="rerecord",
            no_host_readback=True,
        )
        object.__setattr__(self, "tlas", tlas)
        object.__setattr__(self, "transforms", transforms)
        object.__setattr__(self, "scene_binding", scene)
        identify_ray_recording(self, "tlas_device_refit", tlas._effect_name)
        object.__setattr__(
            self,
            "_effects",
            (
                ResourceEffect(transforms, GraphAccess.READ),
                *(
                    static_resource_effect(blas._effect_name, GraphAccess.READ)
                    for blas in dict.fromkeys(tlas._topology)
                ),
                (static_resource_effect(tlas._effect_name, GraphAccess.WRITE) if scene is None
                 else ResourceEffect(scene, GraphAccess.WRITE)),
            ),
        )

    @property
    def resource_effects(self):
        return self._effects

    def _binding_description(self, bindings):
        if self.scene_binding is not None and bindings.get(self.scene_binding) is not self.tlas:
            raise TaichiRuntimeError("Vulkan refit scene binding must reference this recording's TLAS owner")
        description = describe_storage(bindings[self.transforms])
        if not description.supported:
            raise TaichiRuntimeError(
                "Vulkan TLAS transforms require describable dense storage: "
                f"{description.failure_reason}"
            )
        descriptor = description.descriptor
        if descriptor.scalar_type != f32:
            raise TaichiRuntimeError("Vulkan TLAS transforms require dtype f32")
        shape = tuple(descriptor.index_shape)
        element = tuple(descriptor.element_shape)
        count = self.tlas.instance_count
        if not (
            (element == () and shape in ((count, 3, 4), (count, 12)))
            or (element == (3, 4) and shape == (count,))
        ):
            raise TaichiRuntimeError(
                "Vulkan TLAS transforms require scalar shape (N, 3, 4) or "
                "(N, 12), or AOS matrix-3x4 shape (N,), with N equal to the "
                "fixed instance count"
            )
        return description

    def validate_graph_bindings(self, bindings):
        self._binding_description(bindings)

    def validate_graph_lifetime(self):
        self.tlas._validate_lifetime()

    def _prepare_packet(self, bindings):
        validate_exact_bindings(self, bindings, "Vulkan TLAS transforms")
        self.validate_graph_lifetime()
        description = self._binding_description(bindings)
        command = self.tlas._runtime_prog._prepare_vulkan_tlas_transforms(
            self.tlas._handle, description.descriptor, self.tlas.instance_count
        )
        value = bindings[self.transforms]
        return _PreparedRayCommand(
            command,
            (value, description, *((value.arr,) if isinstance(value, Ndarray) else ())),
        )

    def prepare_graph_execute(self, bindings):
        return partial(self.execute, self._prepare_packet(bindings))

    def execute(self, bindings):
        packet = (
            bindings
            if isinstance(bindings, _PreparedRayCommand)
            else self._prepare_packet(bindings)
        )
        with hardware_failure_phase("provider_execution_failure"):
            return self.tlas._runtime_prog._execute_vulkan_tlas_transforms(
                packet.command
            )

    def memory_report(self):
        return self.tlas.memory_report()

    def _as_graph_native_node(self):
        return native_recording_node(
            self,
            runtime_bindings=lambda item: ((item.transforms, "ndarray"),) + (
                ((item.scene_binding, "acceleration_structure"),) if item.scene_binding is not None else ()),
            lifetime_leases=lambda item: (item.tlas,),
            debug_info=lambda item: {
                "kind": "vulkan_instance_tlas_device_transforms",
                "instance_count": item.tlas.instance_count,
                "topology_fixed": True,
                "transform_layout": "row_major_f32_3x4",
                "instance_packing": "device",
            },
            publish_time_binding_validation_stable=True,
        )


@dataclass(frozen=True)
class _KernelAccelerationStructureDescriptor:
    """Generation-qualified internal contract for a kernel-visible TLAS.

    This descriptor deliberately carries no query operations and remains a
    private resource/lifetime binding contract.  Kernel code sees only the
    typed, non-escaping acceleration-structure accessor.
    """

    owner: object
    runtime_generation: int
    handle: int
    instance_count: int
    effect_name: object

    @property
    def resource_effects(self):
        return (static_resource_effect(self.effect_name, GraphAccess.READ),)

    def validate_lifetime(self):
        self.owner._validate_lifetime()
        if (
            int(self.owner._runtime_generation) != self.runtime_generation
            or int(self.owner._handle) != self.handle
        ):
            raise TaichiRuntimeError(
                "Vulkan kernel acceleration-structure descriptor is stale"
            )


class InstanceTLAS(_TypedRayScene, _AccelerationStructureResource):
    """Independent Vulkan TLAS with fixed BLAS topology and mutable metadata."""

    def __init__(self, instances):
        program = _require_vulkan_as_runtime("InstanceTLAS")
        self._runtime_prog = program
        self._runtime_generation = int(impl.runtime_generation())
        normalized = self._normalize_instances(instances, require_live=True)
        self._topology = tuple(instance.blas for instance in normalized)
        self._procedural_geometry = any(isinstance(blas, AabbBLAS) for blas in self._topology)
        self._instances = normalized
        offsets = tuple(instance.sbt_record_offset for instance in normalized)
        self._definition = NativeDefinition(
            "vulkan_ray",
            "instance_tlas",
            dict(instance_count=len(normalized), **(dict(sbt_record_offsets=offsets) if any(offsets) else {})),
        )
        self._sbt_record_offsets = self._definition.parameters.get("sbt_record_offsets", (0,) * len(normalized))
        self._handle = int(
            program._create_vulkan_instance_tlas_resource_with_sbt(
                [blas._handle for blas in self._topology], self._sbt_record_offsets
            )
        )
        self._effect_name = RayResourceIdentity(
            "vulkan_instance_tlas", children=tuple(blas._effect_name for blas in self._topology),
            **({"sbt_record_offsets": self._sbt_record_offsets} if any(self._sbt_record_offsets) else {}),
        )
        self._scene_kind = "independent_instance_tlas"
        try:
            self._memory_stats = dict(
                program._vulkan_ray_resource_memory_stats(self._handle)
            )
            self.build(normalized)
            for blas in dict.fromkeys(self._topology):
                blas._ray_retainers.add(self)
        except Exception:
            self.close()
            raise

    @property
    def closed(self):
        return self._handle is None

    @property
    def instance_count(self):
        return self._definition.parameters["instance_count"]

    @property
    def sbt_record_offsets(self):
        """Frozen per-instance offsets in hit records, not bytes or custom IDs.

        Native Vulkan ray programs interpret these offsets with their declared
        ray-type/geometry stride. Inline and batch ray queries ignore the SBT.
        Host and device refits preserve the mapping; use a new TLAS to change it.
        """
        return self._sbt_record_offsets

    def _normalize_instances(self, instances, *, require_live):
        try:
            normalized = tuple(instances)
        except TypeError as exc:
            raise TypeError("Vulkan TLAS instances must be iterable") from exc
        if not normalized:
            raise ValueError("Vulkan TLAS requires at least one RayInstance")
        for instance in normalized:
            if not isinstance(instance, RayInstance):
                raise TypeError("Vulkan TLAS entries must be RayInstance objects")
            if require_live:
                instance.blas._validate_lifetime()
            else:
                instance.blas._validate_runtime_identity()
            if instance.blas._runtime_prog is not self._runtime_prog:
                raise TaichiRuntimeError(
                    "Vulkan TLAS and all BLAS resources must share one runtime"
                )
        return normalized

    def _validate_topology(self, instances):
        if len(instances) != len(self._topology) or any(
            instance.blas is not expected or instance.sbt_record_offset != offset
            for instance, expected, offset in zip(instances, self._topology, self._sbt_record_offsets)
        ):
            raise TaichiRuntimeError(
                "Vulkan TLAS build/refit must preserve BLAS count and order and SBT record offsets"
            )

    def record_build(self, instances=None):
        self._validate_lifetime()
        return VulkanTLASBuildRecording(
            self, self._instances if instances is None else instances
        )

    def build(self, instances=None):
        recording = self.record_build(instances)
        recording.execute({})
        self._instances = recording.instances
        return self

    def record_refit(self, instances=None):
        self._validate_lifetime()
        return VulkanTLASRefitRecording(
            self, self._instances if instances is None else instances
        )

    def refit(self, instances=None):
        recording = self.record_refit(instances)
        recording.execute({})
        self._instances = recording.instances
        return self

    def record_refit_transforms(self, *, transforms="transforms", scene=None):
        """Record device transform packing followed by a fixed-topology refit.

        The binding accepts compact f32 scalar ``(N, 3, 4)`` / ``(N, 12)``
        storage or AOS matrix-3x4 ``(N,)`` storage, including dense fields and
        managed subrange views. N must equal :attr:`instance_count`.
        Matrices are row-major affine transforms. Producers must supply finite
        values and an invertible upper 3x3; values are not read back or scanned.

        BLAS references, order, SBT record offsets, masks and custom indices remain those of the
        preceding build/refit. Only the transform words of the retained Vulkan
        instance descriptors are overwritten. Packing and AS scratch belong to
        the existing TLAS; transform storage remains caller-owned. Host
        :meth:`build` and :meth:`refit` still use captured RayInstance values;
        they do not retrieve these device transforms.

        Optional ``scene`` names the same TLAS as an explicit Graph parameter.
        Normal execution validates that alias. Component export can then retain
        this resource port without capturing geometry or the producer owner;
        consumer preparation validates its own TLAS and transform extent.
        """
        self._validate_lifetime()
        return VulkanTLASTransformRecording(self, transforms=transforms, scene=scene)

    def refit_transforms(self, transforms):
        """Update transforms from managed device storage without host readback."""
        self.record_refit_transforms().execute({"transforms": transforms})
        return self

    def record(self, ray_count, *, rays="rays", hits="hits"):
        self._validate_lifetime()
        return VulkanRayQueryRecording(
            self, ray_count, rays=rays, hits=hits
        )

    def trace(self, rays, hits):
        ray_count = _ray_storage(rays, 8, (f32,), "rays")[1]
        recording = self.record(ray_count)
        recording.execute({"rays": rays, "hits": hits})
        return hits

    def _kernel_resource_descriptor(self):
        if self._procedural_geometry:
            raise TaichiRuntimeError("AABB candidates require a programmable Vulkan ray query")
        self._validate_lifetime()
        properties = dict(
            self._runtime_prog._vulkan_ray_kernel_resource_properties(
                self._handle
            )
        )
        if not (
            properties.get("top_level") == 1
            and properties.get("read_only") == 1
            and properties.get("exact_generation") == 1
            and properties.get("instance_count") == self.instance_count
        ):
            raise TaichiRuntimeError(
                "Vulkan kernel acceleration-structure contract is inconsistent"
            )
        return _KernelAccelerationStructureDescriptor(
            owner=self,
            runtime_generation=self._runtime_generation,
            handle=self._handle,
            instance_count=self.instance_count,
            effect_name=self._effect_name,
        )

    def _execute_build(self, instances, *, update):
        self._validate_lifetime()
        self._validate_topology(instances)
        self._runtime_prog._vulkan_instance_tlas_build(
            self._handle,
            [instance._to_core() for instance in instances],
            bool(update),
        )

    def _validate_lifetime(self):
        if self._handle is None:
            raise TaichiRuntimeError("InstanceTLAS has been closed")
        validate_runtime_generation(
            self,
            "InstanceTLAS belongs to a previous Taichi runtime generation",
        )

    def validate_graph_lifetime(self):
        self._validate_lifetime()

    def memory_report(self):
        """Include each retained BLAS once; use Graph reports across shared scenes."""
        return aggregate_ray_memory(self)

    def _graph_provider_memory_dependencies(self):
        return tuple(dict.fromkeys(self._topology)) if ray_resource_resident(self) else ()

    def _graph_provider_memory_report(self):
        return _independent_ray_memory_report(
            self,
            provider="vulkan_instance_tlas",
            geometry_name="instance_build_inputs",
            storage_name="tlas_storage",
        )

    def close(self):
        if self._handle is None:
            return None
        handle = self._handle
        self._handle = None
        if runtime_generation_matches(self):
            self._runtime_prog._destroy_vulkan_ray_resource(handle)
        return None

    destroy = close

    def __enter__(self):
        self._validate_lifetime()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False


def _require_vulkan_as_runtime(resource_name):
    program = impl.get_runtime().prog
    if program is None:
        raise TaichiRuntimeError(
            f"{resource_name} requires an initialized Taichi runtime"
        )
    if active_backend() != "vulkan":
        raise TaichiRuntimeError(
            f"{resource_name} requires the Vulkan backend; the active backend "
            f"is {active_backend()}"
        )
    if not program.vulkan_acceleration_structure_available():
        raise TaichiRuntimeError(
            f"{resource_name} requires VK_KHR_acceleration_structure and "
            "buffer device addresses"
        )
    return program


def _independent_ray_memory_report(resource, *, provider, geometry_name, storage_name):
    handle_present = resource._handle is not None
    runtime_valid = ray_resource_resident(resource)
    stats = resource._memory_stats
    micromap = getattr(resource, "_micromap_memory", None)
    components = (
        HardwareMemoryComponent(
            geometry_name,
            int(stats["geometry_input_requested_bytes"])
            - (micromap[1] if micromap else 0),
            True,
            "provider_generation",
            "provider",
            resident=runtime_valid,
        ),
        HardwareMemoryComponent(
            storage_name,
            int(stats["acceleration_structure_requested_bytes"])
            - (micromap[0] if micromap else 0),
            True,
            "provider_generation",
            "provider",
            resident=runtime_valid,
        ),
        HardwareMemoryComponent(
            "build_refit_scratch",
            int(stats["build_scratch_requested_bytes"]),
            True,
            "provider_generation",
            "provider",
            resident=runtime_valid,
        ),
        HardwareMemoryComponent(
            "pipeline_descriptors_and_driver_state",
            None,
            False,
            "provider_generation",
            "driver",
            resident=runtime_valid,
        ),
    )
    if micromap:
        components += tuple(
            HardwareMemoryComponent(
                name,
                int(size),
                True,
                lifetime,
                "provider",
                resident=runtime_valid if i < 2 else False,
                reusable=i < 2,
            )
            for i, (name, size, lifetime) in enumerate(
                (
                    ("opacity_micromap_storage", micromap[0], "provider_generation"),
                    ("opacity_micromap_indices", micromap[1], "provider_generation"),
                    ("opacity_micromap_import_temporary", micromap[2], "invocation"),
                )
            )
        )
    return make_memory_report(
        provider,
        "vulkan",
        components,
        lifecycle_state=(
            "closed" if not handle_present else "ready" if runtime_valid else "runtime_invalid"
        ),
        ownership_scope="resource_generation_including_retained_references; pending command retirement is not observed",
    )


def is_opacity_micromap_available():
    """Cold capability query; never loads an external baker or builds an AS."""
    program = impl.get_runtime().prog
    return bool(
        program is not None
        and active_backend() == "vulkan"
        and program._vulkan_ray_query_properties().get("opacity_micromap", False)
    )


def is_available():
    """Return whether the active runtime supports the complete Vulkan slice."""

    program = impl.get_runtime().prog
    return bool(
        program is not None
        and active_backend() == "vulkan"
        and program.vulkan_ray_query_available()
    )


__all__ = [
    "is_opacity_micromap_available",
    "InstanceTLAS",
    "RayInstance",
    "TriangleBLAS",
    "TriangleScene",
    "VulkanBLASBuildRecording",
    "VulkanBLASRefitRecording",
    "VulkanRayQueryRecording",
    "VulkanRayRefitRecording",
    "VulkanTLASBuildRecording",
    "VulkanTLASRefitRecording",
    "VulkanTLASTransformRecording",
    "is_available",
]
