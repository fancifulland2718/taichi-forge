"""Bounded dispatch policies, packet kernels and extent contracts."""

import itertools
import os
import numpy as np
from dataclasses import dataclass, replace
from typing import Optional, Tuple
from taichi_forge._lib import core as _ti_core
from taichi_forge._contracts import DYNAMIC_WORK_SCHEMA_VERSION
from taichi_forge.lang import impl, kernel_impl, ops
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.types import ndarray_type
from taichi_forge.types.annotations import template
from taichi_forge.types.primitive_types import i32, u32
from ._arguments import ArgKind
from ._dispatch_ir import _compiled_dispatch_ir_nodes, _dispatch_ir_node
from taichi_forge.graph._execution._storage import _GraphInternalNdarraySpec


@kernel_impl.kernel
def _prepare_bounded_dispatch_packet(
    extent_state: ndarray_type.ndarray(dtype=i32, ndim=1),
    packet: ndarray_type.ndarray(dtype=u32, ndim=1),
    capacity: i32,
    block_dim: i32,
):
    # Keep the extent load inside the range task.  A scalar statement before
    # the loop would introduce an unnecessary serial offload.
    for _ in range(1):
        raw_count = extent_state[0]
        count = raw_count
        if count < 0:
            count = 0
            extent_state[1] = 1
        elif count > capacity:
            count = capacity
            extent_state[1] = 1
        extent_state[0] = count
        packet[0] = ops.cast(count // block_dim, u32) + ops.cast(
            count % block_dim != 0, u32
        )
        packet[1] = 1
        packet[2] = 1


def _vulkan_max_compute_work_group_count_x():
    program = impl.get_runtime().prog
    query = getattr(program, "_vulkan_max_compute_work_group_count_x", None)
    if not callable(query):
        raise TaichiRuntimeError(
            "Vulkan indirect dispatch cannot prove the active device compute "
            "work-group limit"
        )
    try:
        maximum = int(query())
    except Exception as exc:
        raise TaichiRuntimeError(
            "Vulkan indirect dispatch could not query the active device compute "
            "work-group limit"
        ) from exc
    if maximum <= 0:
        raise TaichiRuntimeError(
            "Vulkan indirect dispatch received an invalid active-device "
            "compute work-group limit"
        )
    return maximum


def _validate_vulkan_indirect_grid_capacity(capacity, block_dim):
    grid_x = capacity // block_dim + int(capacity % block_dim != 0)
    maximum = _vulkan_max_compute_work_group_count_x()
    if grid_x > maximum:
        raise TaichiRuntimeError(
            "Vulkan indirect dispatch capacity requires "
            f"{grid_x} work groups on x, exceeding the active device limit "
            f"of {maximum}"
        )


@kernel_impl.func
def _prepare_ordered_segment_state_body(
    offsets: ndarray_type.ndarray(dtype=i32, ndim=1),
    extent_state: ndarray_type.ndarray(dtype=i32, ndim=1),
    segment_state: ndarray_type.ndarray(dtype=i32, ndim=1),
    segment_index: i32,
    segment_count: i32,
    capacity: i32,
):
    if segment_index == 0:
        segment_state[4] = 0
    raw_count = extent_state[0]
    count = raw_count
    if count < 0:
        count = 0
        extent_state[1] = 1
    elif count > capacity:
        count = capacity
        extent_state[1] = 1
    extent_state[0] = count

    raw_begin = offsets[segment_index]
    raw_end = offsets[segment_index + 1]
    begin = raw_begin
    end = raw_end
    invalid = raw_begin < 0 or raw_end < raw_begin or raw_end > count
    if segment_index == 0 and raw_begin != 0:
        invalid = True
    if segment_index + 1 == segment_count and raw_end != count:
        invalid = True
    if begin < 0:
        begin = 0
    if begin > count:
        begin = count
    if end < begin:
        end = begin
    if end > count:
        end = count
    if invalid:
        segment_state[4] = 1

    segment_state[0] = begin
    segment_state[1] = end
    segment_state[2] = segment_index
    segment_state[3] = segment_count


@kernel_impl.kernel
def _prepare_ordered_segment_dispatch(
    offsets: ndarray_type.ndarray(dtype=i32, ndim=1),
    extent_state: ndarray_type.ndarray(dtype=i32, ndim=1),
    packet: ndarray_type.ndarray(dtype=u32, ndim=1),
    segment_state: ndarray_type.ndarray(dtype=i32, ndim=1),
    segment_index: i32,
    segment_count: i32,
    capacity: i32,
    block_dim: i32,
):
    for _ in range(1):
        _prepare_ordered_segment_state_body(
            offsets,
            extent_state,
            segment_state,
            segment_index,
            segment_count,
            capacity,
        )
        begin = segment_state[0]
        end = segment_state[1]
        segment_length = end - begin
        packet[0] = ops.cast(segment_length // block_dim, u32) + ops.cast(
            segment_length % block_dim != 0, u32
        )
        packet[1] = 1
        packet[2] = 1


@kernel_impl.kernel
def _prepare_ordered_segment_state(
    offsets: ndarray_type.ndarray(dtype=i32, ndim=1),
    extent_state: ndarray_type.ndarray(dtype=i32, ndim=1),
    segment_state: ndarray_type.ndarray(dtype=i32, ndim=1),
    segment_index: i32,
    segment_count: i32,
    capacity: i32,
):
    for _ in range(1):
        _prepare_ordered_segment_state_body(
            offsets,
            extent_state,
            segment_state,
            segment_index,
            segment_count,
            capacity,
        )


@kernel_impl.func
def segmented_dispatch_begin(state: template()):
    """Return the current ordered segment's inclusive begin index."""

    return state[0]


@kernel_impl.func
def segmented_dispatch_end(state: template()):
    """Return the current ordered segment's exclusive end index."""

    return state[1]


@kernel_impl.func
def segmented_dispatch_index(state: template()):
    """Return the current ordered segment index."""

    return state[2]


@kernel_impl.func
def segmented_dispatch_count(state: template()):
    """Return the current ordered segment's bounded item count."""

    return state[1] - state[0]


@dataclass(frozen=True)
class BoundedDispatchCapabilities:
    """Backend-honest lowering guarantees for one bounded dispatch."""

    schema_version: int
    backend: str
    requested_route: str
    route: str
    minimum_driver_api_version: Optional[int]
    driver_api_version: Optional[int]
    driver_version_eligible: bool
    required_symbols_loaded: bool
    device_update_ptx_linked: bool
    setup_probe_passed: bool
    device_known_count: bool
    no_host_readback: bool
    logical_iteration_exact: bool
    physical_launch_kind: str
    exact_grid: bool
    execution_semantics: str
    range_mapping: str
    masked_capacity: bool
    zero_count_command_skip: bool
    ordered_segments: bool
    global_segment_order: bool
    producer_owned_launch_state: bool
    producer_owned_launch_state_supported: bool
    preparation_dispatches: int
    baseline_capacity_grid: bool
    capacity: int
    block_dim: Optional[int]
    fallback_reason: str
    reason: str
    publication_contract: str = "device_extent"
    publication_reuse: str = "backend_owned"
    static_admission: str = "explicit_route"
    static_admission_reason: str = "none"
    physical_observation: str = "execution_stats_opt_in"
    physical_grid_policy: str = "auto"


@dataclass(frozen=True)
class BoundedDispatchSnapshot:
    """Explicit host observation of one bounded dispatch."""

    capabilities: BoundedDispatchCapabilities
    useful_count: int
    capacity: int
    executed_count: int
    skipped_count: int
    encoded_lanes: int
    overflow: bool


@dataclass
class _ActiveBoundedPublication:
    """One builder-local physical publication and its consumer ownership.

    This is deliberately not part of the public Graph ABI.  It binds the
    backend packet to the semantic extent/block contract that produced it and
    prevents a packet from being reused after an intervening action has made
    the reaching publication ambiguous.
    """

    key: tuple
    packet_arg: object
    packet: object
    packet_claimed: bool = False


@dataclass(frozen=True)
class OrderedSegmentDispatchSnapshot:
    """One ordered segment from an opt-in dispatch observation."""

    segment: int
    begin: int
    end: int
    useful_count: int
    executed_count: int
    skipped_count: int
    encoded_lanes: int
    invalid_offsets: bool


@dataclass(frozen=True)
class OrderedSegmentedDispatchSnapshot:
    """Explicit host observation of an ordered segmented dispatch."""

    capabilities: BoundedDispatchCapabilities
    useful_count: int
    capacity: int
    executed_count: int
    skipped_count: int
    encoded_lanes: int
    overflow: bool
    segments: Tuple[OrderedSegmentDispatchSnapshot, ...]

_bounded_dispatch_ids = itertools.count(1)


def _normalize_bounded_physical_grid_policy(value):
    if not isinstance(value, str):
        raise TypeError("bounded dispatch physical_grid must be a string")
    policy = value.strip().lower()
    aliases = {
        "auto": "auto",
        "extent": "extent",
        "capacity": "capacity",
    }
    if policy not in aliases:
        raise ValueError(
            "bounded dispatch physical_grid must be one of "
            f"{'|'.join(aliases)}, got {value!r}"
        )
    return aliases[policy]


def _bounded_route_request(backend, physical_grid="auto", requested=None):
    physical_grid = _normalize_bounded_physical_grid_policy(physical_grid)
    if physical_grid == "extent":
        if backend == "cuda":
            return "device_update"
        if backend == "cpu":
            return "exact_scheduler"
        return "not_applicable"
    if physical_grid == "capacity":
        return "masked_capacity"
    if backend == "cuda":
        env_name = "TI_CUDA_BOUNDED_DISPATCH_MODE"
        default = "auto"
        aliases = {
            "auto": "auto",
            "device_update": "device_update",
            "masked_capacity": "masked_capacity",
        }
    elif backend == "cpu":
        env_name = "TI_CPU_BOUNDED_DISPATCH_MODE"
        default = "auto"
        aliases = {
            "auto": "auto",
            "exact_scheduler": "exact_scheduler",
            "masked_capacity": "masked_capacity",
        }
    else:
        return "not_applicable"
    if requested is None:
        requested = os.environ.get(env_name, default).strip().lower()
    elif not isinstance(requested, str):
        raise TypeError("bounded route request must be a string")
    else:
        requested = requested.strip().lower()

    if requested not in aliases:
        choices = "|".join(aliases)
        raise TaichiRuntimeError(
            f"{env_name} must be one of {choices}, got {requested!r}"
        )
    return aliases[requested]


def _cuda_bounded_update_policy(requested=None):
    if requested is None:
        requested = (
            os.environ.get("TI_GRAPH_CUDA_BOUNDED_UPDATE_POLICY", "auto")
            .strip()
            .lower()
        )
    elif not isinstance(requested, str):
        raise TypeError("CUDA bounded update policy must be a string")
    else:
        requested = requested.strip().lower()

    aliases = {
        "auto": "grouped_stateful",
        "per_node": "per_node",
        "grouped_stateful": "grouped_stateful",
    }
    if requested not in aliases:
        raise TaichiRuntimeError(
            "TI_GRAPH_CUDA_BOUNDED_UPDATE_POLICY must be one of "
            f"{'|'.join(aliases)}, got {requested!r}"
        )
    return requested, aliases[requested]


def _cuda_nested_device_update_available():
    capabilities = dict(_ti_core.cuda_bounded_dispatch_probe())
    return bool(capabilities.get("exact_device_grid_available", False))


def _vulkan_bounded_packet_policy():
    requested = (
        os.environ.get("TI_GRAPH_VULKAN_BOUNDED_PACKET_POLICY", "auto").strip().lower()
    )
    aliases = {
        "auto": "reuse_consecutive",
        "reuse_consecutive": "reuse_consecutive",
        "per_consumer": "per_consumer",
    }
    if requested not in aliases:
        raise TaichiRuntimeError(
            "TI_GRAPH_VULKAN_BOUNDED_PACKET_POLICY must be one of "
            f"{'|'.join(aliases)}, got {requested!r}"
        )
    return requested, aliases[requested]


def _bounded_route(
    backend,
    ordered,
    physical_grid="auto",
    *,
    requested_route=None,
    requested_update_policy=None,
):
    physical_grid = _normalize_bounded_physical_grid_policy(physical_grid)
    requested_route = _bounded_route_request(
        backend,
        physical_grid,
        requested=requested_route,
    )
    if backend == "vulkan":
        if requested_route == "masked_capacity":
            return BoundedDispatchCapabilities(
                schema_version=5,
                backend=backend,
                requested_route=requested_route,
                route="masked_capacity",
                minimum_driver_api_version=None,
                driver_api_version=None,
                driver_version_eligible=True,
                required_symbols_loaded=True,
                device_update_ptx_linked=False,
                setup_probe_passed=True,
                device_known_count=True,
                no_host_readback=True,
                logical_iteration_exact=False,
                physical_launch_kind="fixed_capacity_grid_stride",
                exact_grid=False,
                execution_semantics="masked_capacity",
                range_mapping="grid_stride",
                masked_capacity=True,
                zero_count_command_skip=False,
                ordered_segments=ordered,
                global_segment_order=ordered,
                producer_owned_launch_state=False,
                producer_owned_launch_state_supported=False,
                preparation_dispatches=0,
                baseline_capacity_grid=True,
                capacity=0,
                block_dim=None,
                fallback_reason="forced_capacity_policy",
                reason=(
                    "Vulkan uses a fixed-capacity grid as explicitly requested "
                    "by this dispatch"
                ),
                physical_grid_policy=physical_grid,
            )
        return BoundedDispatchCapabilities(
            schema_version=5,
            backend=backend,
            requested_route=requested_route,
            route="exact_indirect",
            minimum_driver_api_version=None,
            driver_api_version=None,
            driver_version_eligible=True,
            required_symbols_loaded=True,
            device_update_ptx_linked=False,
            setup_probe_passed=True,
            device_known_count=True,
            no_host_readback=True,
            logical_iteration_exact=True,
            physical_launch_kind="indirect_one_to_one",
            exact_grid=True,
            execution_semantics="exact_device_grid",
            range_mapping="one_to_one",
            masked_capacity=False,
            zero_count_command_skip=True,
            ordered_segments=ordered,
            global_segment_order=ordered,
            producer_owned_launch_state=False,
            producer_owned_launch_state_supported=True,
            preparation_dispatches=1,
            baseline_capacity_grid=False,
            capacity=0,
            block_dim=None,
            fallback_reason="none",
            reason="Vulkan dispatchIndirect consumes a device-written grid packet",
            physical_grid_policy=physical_grid,
        )
    if backend == "cuda":
        update_policy = None
        if requested_route == "device_update":
            _, update_policy = _cuda_bounded_update_policy(requested_update_policy)
        cuda_capabilities = dict(
            (
                _ti_core.cuda_bounded_dispatch_probe()
                if requested_route == "device_update"
                else _ti_core.cuda_bounded_dispatch_capabilities()
            )
        )
        driver_api_version = cuda_capabilities["driver_api_version"]
        driver_version_eligible = bool(cuda_capabilities["driver_version_eligible"])
        required_symbols_loaded = bool(cuda_capabilities["required_symbols_loaded"])
        device_update_ptx_linked = bool(cuda_capabilities["device_update_ptx_linked"])
        setup_probe_passed = bool(cuda_capabilities["setup_probe_passed"])
        if requested_route == "device_update":
            if not cuda_capabilities["exact_device_grid_available"]:
                raise TaichiRuntimeError(
                    "CUDA bounded device_update is unavailable: "
                    f"{cuda_capabilities['unavailable_reason']}"
                )
            return BoundedDispatchCapabilities(
                schema_version=5,
                backend=backend,
                requested_route=requested_route,
                route="adaptive_device_grid_update",
                minimum_driver_api_version=12040,
                driver_api_version=driver_api_version,
                driver_version_eligible=driver_version_eligible,
                required_symbols_loaded=required_symbols_loaded,
                device_update_ptx_linked=device_update_ptx_linked,
                setup_probe_passed=setup_probe_passed,
                device_known_count=True,
                no_host_readback=True,
                logical_iteration_exact=True,
                physical_launch_kind="adaptive_saturated_grid_stride",
                exact_grid=False,
                execution_semantics="exact_device_range",
                range_mapping="device_bounded_grid_stride",
                masked_capacity=False,
                zero_count_command_skip=True,
                ordered_segments=False,
                global_segment_order=False,
                producer_owned_launch_state=False,
                producer_owned_launch_state_supported=False,
                preparation_dispatches=1,
                baseline_capacity_grid=True,
                capacity=0,
                block_dim=None,
                fallback_reason="none",
                reason=(
                    "CUDA loads the logical range end from DeviceExtent and "
                    "uses a saturation-capped device update only to reduce "
                    "physical launch work; the selected update policy is "
                    f"{update_policy}"
                ),
                physical_grid_policy=physical_grid,
            )
        if requested_route == "auto" and not ordered:
            return BoundedDispatchCapabilities(
                schema_version=5,
                backend=backend,
                requested_route=requested_route,
                route="device_bounded_grid_stride",
                minimum_driver_api_version=None,
                driver_api_version=driver_api_version,
                driver_version_eligible=True,
                required_symbols_loaded=True,
                device_update_ptx_linked=device_update_ptx_linked,
                setup_probe_passed=True,
                device_known_count=True,
                no_host_readback=True,
                logical_iteration_exact=True,
                physical_launch_kind="saturated_grid_stride",
                exact_grid=False,
                execution_semantics="exact_device_range",
                range_mapping="device_bounded_grid_stride",
                masked_capacity=False,
                zero_count_command_skip=False,
                ordered_segments=False,
                global_segment_order=False,
                producer_owned_launch_state=False,
                producer_owned_launch_state_supported=False,
                preparation_dispatches=0,
                baseline_capacity_grid=True,
                capacity=0,
                block_dim=None,
                fallback_reason="none",
                reason=(
                    "CUDA uses its ordinary saturation-capped grid-stride "
                    "scheduler and loads the exact logical range end from "
                    "DeviceExtent without host readback"
                ),
                physical_grid_policy=physical_grid,
            )
        return BoundedDispatchCapabilities(
            schema_version=5,
            backend=backend,
            requested_route=requested_route,
            route="masked_capacity",
            minimum_driver_api_version=None,
            driver_api_version=driver_api_version,
            driver_version_eligible=True,
            required_symbols_loaded=True,
            device_update_ptx_linked=device_update_ptx_linked,
            setup_probe_passed=False,
            device_known_count=True,
            no_host_readback=True,
            logical_iteration_exact=False,
            physical_launch_kind="fixed_capacity_grid_stride",
            exact_grid=False,
            execution_semantics="masked_capacity",
            range_mapping="grid_stride",
            masked_capacity=True,
            zero_count_command_skip=False,
            ordered_segments=False,
            global_segment_order=False,
            producer_owned_launch_state=False,
            producer_owned_launch_state_supported=False,
            preparation_dispatches=0,
            baseline_capacity_grid=True,
            capacity=0,
            block_dim=None,
            fallback_reason=(
                "forced_masked_capacity"
                if requested_route == "masked_capacity"
                else "ordered_segments_device_bounded_range_unavailable"
            ),
            reason=(
                "CUDA uses the fixed-capacity masked route for ordered "
                "segments or as an explicit diagnostic and performance "
                "baseline"
            ),
            physical_grid_policy=physical_grid,
        )
    else:
        driver_api_version = None
        driver_version_eligible = True
        required_symbols_loaded = False
        device_update_ptx_linked = False
        setup_probe_passed = False
        if requested_route == "exact_scheduler" or (
            requested_route == "auto" and not ordered
        ):
            return BoundedDispatchCapabilities(
                schema_version=5,
                backend=backend,
                requested_route=requested_route,
                route="exact_cpu_scheduler",
                minimum_driver_api_version=None,
                driver_api_version=None,
                driver_version_eligible=True,
                required_symbols_loaded=True,
                device_update_ptx_linked=False,
                setup_probe_passed=True,
                device_known_count=True,
                no_host_readback=True,
                logical_iteration_exact=True,
                physical_launch_kind="cpu_dynamic_chunks",
                exact_grid=True,
                execution_semantics="exact_cpu_scheduler",
                range_mapping="cpu_scheduler",
                masked_capacity=False,
                zero_count_command_skip=True,
                ordered_segments=False,
                global_segment_order=False,
                producer_owned_launch_state=False,
                producer_owned_launch_state_supported=False,
                preparation_dispatches=0,
                baseline_capacity_grid=False,
                capacity=0,
                block_dim=None,
                fallback_reason="none",
                reason=(
                    "CPU reads DeviceExtent from the Graph argument buffer "
                    "and submits only the clamped range as adaptive contiguous "
                    "chunks independent of GPU block geometry"
                ),
                physical_grid_policy=physical_grid,
            )
        reason = (
            "CPU uses the cached fixed-capacity range task and masks payload "
            "work from the extent"
        )
        fallback_reason = (
            "forced_masked_capacity"
            if requested_route == "masked_capacity"
            else "ordered_segments_exact_cpu_scheduler_unavailable"
        )
        range_mapping = "cpu_scheduler"
        minimum_driver_api_version = None
    return BoundedDispatchCapabilities(
        schema_version=5,
        backend=backend,
        requested_route=requested_route,
        route="masked_capacity",
        minimum_driver_api_version=minimum_driver_api_version,
        driver_api_version=driver_api_version,
        driver_version_eligible=driver_version_eligible,
        required_symbols_loaded=required_symbols_loaded,
        device_update_ptx_linked=device_update_ptx_linked,
        setup_probe_passed=setup_probe_passed,
        device_known_count=True,
        no_host_readback=True,
        logical_iteration_exact=False,
        physical_launch_kind="fixed_capacity_scheduler",
        exact_grid=False,
        execution_semantics="masked_capacity",
        range_mapping=range_mapping,
        masked_capacity=True,
        zero_count_command_skip=False,
        ordered_segments=ordered,
        global_segment_order=ordered,
        producer_owned_launch_state=False,
        producer_owned_launch_state_supported=False,
        preparation_dispatches=0,
        baseline_capacity_grid=True,
        capacity=0,
        block_dim=None,
        fallback_reason=fallback_reason,
        reason=reason,
        physical_grid_policy=physical_grid,
    )


class _DeviceExtentGraphContract:
    """One deduplicated runtime binding contract per symbolic extent.

    The contract owns no device storage. It replaces per-consumer observation
    handles in Graph lifetime validation and deliberately has no
    ``bind_graph_arguments`` hook, so a replay validates the extent once.
    """

    # DeviceExtent capacity, runtime generation, allocation identity, and an
    # optional producer-owned identity are immutable for one published
    # BindingVersion.  Publication validates all of them and the version keeps
    # the DeviceExtent plus its flattened runtime allocation alive.  Graph and
    # BindingVersion generation checks reject ti.reset() before replay, so a
    # second Python lifetime scan would only repeat fixed work.  Raw mappings
    # still enter validate_graph_bindings() for every invocation.
    graph_runtime_lifetime_check_required = False
    graph_publish_time_binding_validation_stable = True

    def _export_aot_bindings(self, context):
        from taichi_forge.graph._lowering.bounded import extent_contract

        extent_contract(self, context)

    def __init__(self, extent_name, capacity):
        self.extent_name = extent_name
        self.capacity = int(capacity)
        self._expected_extent = None
        self._runtime_generation = int(impl.runtime_generation())
        self._runtime_program = impl.get_runtime().prog

    def require_identity(self, extent):
        from taichi_forge.lang.device_extent import DeviceExtent

        if not isinstance(extent, DeviceExtent):
            raise TypeError("Bounded extent identity must be a DeviceExtent")
        extent._validate_current()
        if extent.capacity != self.capacity:
            raise ValueError("Bounded extent identity capacity mismatch")
        if self._expected_extent is None:
            self._expected_extent = extent
        elif self._expected_extent is not extent:
            raise TaichiRuntimeError(
                "One symbolic bounded extent cannot require multiple owner identities"
            )

    def validate_graph_lifetime(self):
        if (
            impl.runtime_generation() != self._runtime_generation
            or impl.get_runtime().prog is not self._runtime_program
        ):
            raise TaichiRuntimeError(
                "Bounded extent contract belongs to a stale Taichi runtime"
            )
        if self._expected_extent is not None:
            self._expected_extent._validate_current()

    def validate_graph_bindings(self, args):
        from taichi_forge.lang.device_extent import DeviceExtent

        self.validate_graph_lifetime()
        value = args[self.extent_name]
        if not isinstance(value, DeviceExtent):
            raise TaichiRuntimeError(
                "Bounded dispatch extent must be the DeviceExtent whose capacity "
                "was used to compile this Graph"
            )
        value._validate_current()
        if value.capacity != self.capacity:
            raise TaichiRuntimeError(
                "Bounded dispatch DeviceExtent capacity does not match "
                f"the compiled capacity {self.capacity}"
            )
        if self._expected_extent is not None and value is not self._expected_extent:
            raise TaichiRuntimeError(
                "Producer-owned bounded state requires its bound DeviceExtent"
            )


class _OrderedOffsetsGraphContract:
    """Deduplicated shape/type contract for ordered-segment offsets."""

    # A BindingVersion snapshots the exact offsets ndarray. Its allocation,
    # dtype, and shape cannot change before that version is replaced, while
    # the offset contents intentionally remain dynamic device data. Validate
    # the immutable ABI once when publishing the version instead of scanning
    # it again before every replay.
    graph_publish_time_binding_validation_stable = True

    def _export_aot_bindings(self, context):
        from taichi_forge.graph._lowering.bounded import offsets_contract

        offsets_contract(self, context)

    def __init__(self, offsets_name, segment_count):
        self.offsets_name = offsets_name
        self.segment_count = int(segment_count)

    def validate_graph_bindings(self, args):
        offsets = args[self.offsets_name]
        if not isinstance(offsets, ScalarNdarray):
            raise TaichiRuntimeError(
                "Ordered segmented dispatch offsets must be a scalar i32 ndarray"
            )
        if offsets.dtype != i32 or tuple(offsets.shape) != (self.segment_count + 1,):
            raise TaichiRuntimeError(
                "Ordered segmented dispatch offsets must contain "
                f"{self.segment_count + 1} i32 values"
            )


class BoundedDispatchHandle:
    """Definition and opt-in observation handle returned by GraphBuilder."""

    _SEGMENT_STATE_SIZE = 5

    def __init__(
        self,
        *,
        extent_name,
        capacity,
        block_dim,
        backend,
        ordered=False,
        offsets_name=None,
        segment_count=0,
        packet=None,
        segment_state=None,
        launch_state=None,
        preparation_dispatches=None,
        packet_allocation_owner=True,
        capabilities=None,
        publication_reuse=None,
    ):
        self.extent_name = extent_name
        self.offsets_name = offsets_name
        self.capacity = int(capacity)
        self.block_dim = None if block_dim is None else int(block_dim)
        self.segment_count = int(segment_count)
        self._ordered = bool(ordered)
        self._packet = packet
        self._segment_state = segment_state
        self._launch_state = launch_state
        self._packet_allocation_owner = bool(packet_allocation_owner)
        self._runtime_generation = int(impl.runtime_generation())
        self._runtime_program = impl.get_runtime().prog
        base = (
            _bounded_route(backend, self._ordered)
            if capabilities is None
            else capabilities
        )
        if preparation_dispatches is None:
            preparation_dispatches = (
                0
                if launch_state is not None and backend == "vulkan"
                else base.preparation_dispatches
            )
        preparation_dispatches = int(preparation_dispatches)
        if preparation_dispatches < 0:
            raise ValueError("preparation dispatch count must be nonnegative")
        if publication_reuse is None:
            publication_reuse = (
                "consecutive_packet"
                if backend == "vulkan" and preparation_dispatches == 0
                else (
                    "grouped_stateful"
                    if backend == "cuda"
                    and base.route == "adaptive_device_grid_update"
                    and _cuda_bounded_update_policy()[1] == "grouped_stateful"
                    else "per_consumer"
                )
            )

        if publication_reuse not in (
            "consecutive_packet",
            "grouped_stateful",
            "per_consumer",
        ):
            raise ValueError("bounded publication reuse policy is invalid")

        self._capabilities = replace(
            base,
            capacity=self.capacity,
            block_dim=self.block_dim,
            producer_owned_launch_state=launch_state is not None,
            preparation_dispatches=preparation_dispatches,
            publication_reuse=publication_reuse,
            static_admission=(
                "conservative_saturated"
                if backend == "cuda" and base.requested_route == "auto"
                else "explicit_or_backend_native"
            ),
            static_admission_reason=(
                "static topology does not prove sparse updater amortization"
                if backend == "cuda" and base.requested_route == "auto"
                else "none"
            ),
            physical_observation=(
                "execution_stats_opt_in"
                if backend == "cuda"
                else "handle_snapshot_opt_in"
            ),
        )

    @property
    def capabilities(self):
        return self._capabilities

    @property
    def workspace_bytes(self):
        packet_bytes = (
            0
            if (
                self._packet is None
                or self._launch_state is not None
                or not self._packet_allocation_owner
            )
            else getattr(self._packet, "storage_bytes", 3 * 4)
        )
        segment_bytes = (
            0
            if self._segment_state is None
            else getattr(
                self._segment_state,
                "storage_bytes",
                self._SEGMENT_STATE_SIZE * 4,
            )
        )
        return packet_bytes + segment_bytes

    @property
    def workspace_allocation_count(self):
        owns_packet = (
            self._packet is not None
            and self._launch_state is None
            and self._packet_allocation_owner
        )
        return int(owns_packet) + int(self._segment_state is not None)

    def validate_graph_lifetime(self):
        if self._launch_state is not None:
            self._launch_state._validate_current()
        if (
            impl.runtime_generation() != self._runtime_generation
            or impl.get_runtime().prog is not self._runtime_program
        ):
            raise TaichiRuntimeError(
                "Bounded dispatch belongs to a stale Taichi runtime"
            )
        for storage in (self._packet, self._segment_state):
            if (
                storage is not None
                and not isinstance(storage, _GraphInternalNdarraySpec)
                and storage.arr is None
            ):
                raise TaichiRuntimeError(
                    "Bounded dispatch internal storage is no longer available"
                )

    def _validate_extent_value(self, value):
        from taichi_forge.lang.device_extent import DeviceExtent

        if isinstance(value, DeviceExtent):
            value._validate_current()
            if value.capacity != self.capacity:
                raise TaichiRuntimeError(
                    "Bounded dispatch DeviceExtent capacity does not match "
                    f"the compiled capacity {self.capacity}"
                )
            if self._launch_state is not None:
                self._launch_state.validate_extent(value, require_identity=True)
            return value.state
        raise TaichiRuntimeError(
            "Bounded dispatch extent must be the DeviceExtent whose capacity "
            "was used to compile this Graph"
        )

    def validate_graph_bindings(self, args):
        self.validate_graph_lifetime()
        self._validate_extent_value(args[self.extent_name])
        if not self._ordered:
            return
        offsets = args[self.offsets_name]
        if not isinstance(offsets, ScalarNdarray):
            raise TaichiRuntimeError(
                "Ordered segmented dispatch offsets must be a scalar i32 ndarray"
            )
        if offsets.dtype != i32 or tuple(offsets.shape) != (self.segment_count + 1,):
            raise TaichiRuntimeError(
                "Ordered segmented dispatch offsets must contain "
                f"{self.segment_count + 1} i32 values"
            )

    def bind_graph_arguments(self, args):
        # _GraphRunContext flattens DeviceExtent directly to its stable state.
        # Avoid cloning the argument dict on every replay.
        self._validate_extent_value(args[self.extent_name])
        return {}

    def _execution_counts(self, useful):
        if self._capabilities.logical_iteration_exact:
            if self._capabilities.physical_launch_kind != "indirect_one_to_one":
                # CPU dynamic chunks and CUDA device-bounded grid-stride both
                # enter the payload body exactly once for [0, useful). Their
                # worker/thread envelope is deliberately separate from this
                # logical execution accounting.
                return useful, useful
            if self.block_dim is None:
                return useful, useful
            encoded = (
                0
                if useful == 0
                else ((useful + self.block_dim - 1) // self.block_dim) * self.block_dim
            )
            executed = min(self.capacity, encoded)
        else:
            encoded = self.capacity
            executed = self.capacity
        return executed, encoded

    def snapshot(self, extent, offsets=None):
        """Synchronize and materialize useful/executed/masked work."""

        from taichi_forge.lang.device_extent import DeviceExtent

        if not isinstance(extent, DeviceExtent):
            raise TypeError("BoundedDispatchHandle.snapshot() expects DeviceExtent")
        self._validate_extent_value(extent)
        extent_snapshot = extent.snapshot()
        if not self._ordered:
            if offsets is not None:
                raise TypeError("Non-segmented bounded dispatch has no offsets")
            executed, encoded = self._execution_counts(extent_snapshot.count)
            return BoundedDispatchSnapshot(
                capabilities=self._capabilities,
                useful_count=extent_snapshot.count,
                capacity=self.capacity,
                executed_count=executed,
                skipped_count=max(0, executed - extent_snapshot.count),
                encoded_lanes=encoded,
                overflow=extent_snapshot.overflow,
            )

        if not isinstance(offsets, ScalarNdarray):
            raise TypeError(
                "Ordered segmented dispatch snapshot requires its offsets ndarray"
            )
        self.validate_graph_bindings(
            {self.extent_name: extent, self.offsets_name: offsets}
        )
        values = offsets.to_numpy().astype(np.int64, copy=False)
        active = extent_snapshot.count
        segments = []
        total_executed = 0
        total_encoded = 0
        invalid_any = False
        for segment in range(self.segment_count):
            raw_begin = int(values[segment])
            raw_end = int(values[segment + 1])
            invalid = raw_begin < 0 or raw_end < raw_begin or raw_end > active
            if segment == 0 and raw_begin != 0:
                invalid = True
            if segment + 1 == self.segment_count and raw_end != active:
                invalid = True
            begin = min(max(raw_begin, 0), active)
            end = min(max(raw_end, begin), active)
            useful = end - begin
            executed, encoded = self._execution_counts(useful)
            segments.append(
                OrderedSegmentDispatchSnapshot(
                    segment=segment,
                    begin=begin,
                    end=end,
                    useful_count=useful,
                    executed_count=executed,
                    skipped_count=max(0, executed - useful),
                    encoded_lanes=encoded,
                    invalid_offsets=invalid,
                )
            )
            total_executed += executed
            total_encoded += encoded
            invalid_any = invalid_any or invalid
        total_useful = sum(segment.useful_count for segment in segments)
        return OrderedSegmentedDispatchSnapshot(
            capabilities=self._capabilities,
            useful_count=total_useful,
            capacity=self.capacity,
            executed_count=total_executed,
            skipped_count=max(0, total_executed - total_useful),
            encoded_lanes=total_encoded,
            overflow=extent_snapshot.overflow or invalid_any,
            segments=tuple(segments),
        )


class HostBoundedDispatchHandle:
    """Host-known exact range binding with capacity clamping."""

    def __init__(self, *, count_name, capacity, block_dim, backend):
        self.count_name = count_name
        self.capacity = int(capacity)
        self.block_dim = None if block_dim is None else int(block_dim)
        self._runtime_generation = int(impl.runtime_generation())
        self._runtime_program = impl.get_runtime().prog
        self._capabilities = BoundedDispatchCapabilities(
            schema_version=5,
            backend=backend,
            requested_route="host_known",
            route="exact_host_range",
            minimum_driver_api_version=None,
            driver_api_version=(
                _ti_core.cuda_driver_api_version() if backend == "cuda" else None
            ),
            driver_version_eligible=True,
            required_symbols_loaded=True,
            device_update_ptx_linked=False,
            setup_probe_passed=True,
            device_known_count=False,
            no_host_readback=True,
            logical_iteration_exact=True,
            physical_launch_kind=(
                "cpu_dynamic_range" if backend == "cpu" else "host_sized_grid_stride"
            ),
            exact_grid=True,
            execution_semantics="exact_host_range",
            range_mapping=("cpu_scheduler" if backend == "cpu" else "grid_stride"),
            masked_capacity=False,
            zero_count_command_skip=False,
            ordered_segments=False,
            global_segment_order=False,
            producer_owned_launch_state=False,
            producer_owned_launch_state_supported=False,
            preparation_dispatches=0,
            baseline_capacity_grid=False,
            capacity=self.capacity,
            block_dim=self.block_dim,
            fallback_reason="none",
            reason=(
                "the compiler proved that the payload range is driven by the "
                "host scalar count argument; the backend may retain scalar-range "
                "setup work when the bounded count is zero"
            ),
        )

    @property
    def capabilities(self):
        return self._capabilities

    @property
    def workspace_bytes(self):
        return 0

    @property
    def workspace_allocation_count(self):
        return 0

    def validate_graph_lifetime(self):
        if (
            impl.runtime_generation() != self._runtime_generation
            or impl.get_runtime().prog is not self._runtime_program
        ):
            raise TaichiRuntimeError(
                "Host bounded dispatch belongs to a stale Taichi runtime"
            )

    @staticmethod
    def _host_count(value):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TaichiRuntimeError(
                "host-known bounded dispatch count must be an integer"
            )
        value = int(value)
        if not -0x80000000 <= value <= 0x7FFFFFFF:
            raise TaichiRuntimeError(
                "host-known bounded dispatch count must fit signed i32"
            )
        return value

    def validate_graph_bindings(self, args):
        self.validate_graph_lifetime()
        self._host_count(args[self.count_name])

    def bind_graph_arguments(self, args):
        raw = self._host_count(args[self.count_name])
        bounded = min(max(raw, 0), self.capacity)
        if bounded == raw and type(args[self.count_name]) is int:
            return {}
        return {self.count_name: bounded}

    def _export_aot_bindings(self, context):
        from taichi_forge.graph._lowering.bounded import host_count_contract

        host_count_contract(self, context)

    def snapshot(self, count):
        """Return a host-only report; no synchronization is required."""

        raw = self._host_count(count)
        useful = min(max(raw, 0), self.capacity)
        encoded = useful
        if self.block_dim is not None and useful:
            encoded = ((useful + self.block_dim - 1) // self.block_dim) * self.block_dim
        return BoundedDispatchSnapshot(
            capabilities=self._capabilities,
            useful_count=useful,
            capacity=self.capacity,
            executed_count=useful,
            skipped_count=0,
            encoded_lanes=encoded,
            overflow=raw != useful,
        )


def _backend_name(arch):
    if arch in ("x64", "arm64"):
        return "cpu"
    return arch


def bounded_dispatch_capabilities(physical_grid="auto"):
    """Return one physical-grid policy's device-known dispatch contract."""

    physical_grid = _normalize_bounded_physical_grid_policy(physical_grid)
    backend = _backend_name(_ti_core.arch_name(impl.current_cfg().arch))
    if backend not in ("cpu", "cuda", "vulkan"):
        return {
            "schema_version": DYNAMIC_WORK_SCHEMA_VERSION,
            "backend": backend,
            "available": False,
            "requested_route": "not_applicable",
            "selected_route": "unsupported",
            "route": "unsupported",
            "host_known_route": "unsupported",
            "minimum_driver_api_version": None,
            "driver_api_version": None,
            "driver_version_eligible": False,
            "required_symbols_loaded": False,
            "device_update_ptx_linked": False,
            "setup_probe_passed": False,
            "device_known_count": False,
            "no_host_readback": False,
            "logical_iteration_exact": False,
            "physical_launch_kind": "unsupported",
            "exact_grid": False,
            "exact_physical_grid": False,
            "execution_semantics": "unsupported",
            "range_mapping": "unsupported",
            "masked_capacity": False,
            "zero_count_command_skip": False,
            "ordered_segments": False,
            "global_segment_order": False,
            "producer_owned_launch_state_supported": False,
            "producer_packet_consumed": False,
            "producer_update_policy_requested": "not_applicable",
            "producer_update_policy": "not_applicable",
            "grouped_updates_supported": False,
            "forge_producer_fusion_supported": False,
            "default_preparation_dispatches": 0,
            "updater_dispatches": 0,
            "baseline_capacity_grid": False,
            "fallback_reason": "backend_not_qualified",
            "reason": "backend is not qualified for bounded dispatch",
            "publication_contract": "unavailable",
            "publication_reuse": "unavailable",
            "static_admission": "unsupported",
            "static_admission_reason": "backend_not_qualified",
            "physical_observation": "unavailable",
            "physical_grid_policy": physical_grid,
            "supported_physical_grid_policies": (),
        }
    # Report the default single bounded-dispatch route. Ordered segmented
    # dispatch has its own per-operation lowering and may conservatively fall
    # back when that selected exact route cannot preserve global segment order.
    capabilities = _bounded_route(backend, False, physical_grid=physical_grid)
    if backend == "cuda":
        update_policy_requested, update_policy = _cuda_bounded_update_policy()
    else:
        update_policy_requested = "not_applicable"
        update_policy = "not_applicable"
    if backend == "cuda" and capabilities.requested_route == "auto":
        static_admission = "conservative_saturated"
        static_admission_reason = (
            "static topology does not prove sparse updater amortization"
        )
    else:
        static_admission = "explicit_or_backend_native"
        static_admission_reason = "none"
    publication_reuse = (
        "consecutive_packet"
        if backend == "vulkan"
        else (
            update_policy
            if backend == "cuda" and capabilities.route == "adaptive_device_grid_update"
            else "per_consumer"
        )
    )
    return {
        "schema_version": capabilities.schema_version,
        "backend": backend,
        "available": True,
        "requested_route": capabilities.requested_route,
        "selected_route": capabilities.route,
        "route": capabilities.route,
        "host_known_route": "exact_host_range",
        "minimum_driver_api_version": capabilities.minimum_driver_api_version,
        "driver_api_version": capabilities.driver_api_version,
        "driver_version_eligible": capabilities.driver_version_eligible,
        "required_symbols_loaded": capabilities.required_symbols_loaded,
        "device_update_ptx_linked": capabilities.device_update_ptx_linked,
        "setup_probe_passed": capabilities.setup_probe_passed,
        "device_known_count": capabilities.device_known_count,
        "no_host_readback": capabilities.no_host_readback,
        "logical_iteration_exact": capabilities.logical_iteration_exact,
        "physical_launch_kind": capabilities.physical_launch_kind,
        "exact_grid": capabilities.exact_grid,
        "exact_physical_grid": capabilities.exact_grid,
        "execution_semantics": capabilities.execution_semantics,
        "range_mapping": capabilities.range_mapping,
        "masked_capacity": capabilities.masked_capacity,
        "zero_count_command_skip": capabilities.zero_count_command_skip,
        "ordered_segments": capabilities.ordered_segments,
        "global_segment_order": capabilities.global_segment_order,
        "producer_owned_launch_state_supported": (
            capabilities.producer_owned_launch_state_supported
        ),
        "producer_packet_consumed": backend == "vulkan",
        "producer_update_policy_requested": update_policy_requested,
        "producer_update_policy": update_policy,
        "grouped_updates_supported": (
            backend == "cuda" and capabilities.route == "adaptive_device_grid_update"
        ),
        "forge_producer_fusion_supported": backend == "vulkan",
        "default_preparation_dispatches": capabilities.preparation_dispatches,
        "updater_dispatches": capabilities.preparation_dispatches,
        "baseline_capacity_grid": capabilities.baseline_capacity_grid,
        "fallback_reason": capabilities.fallback_reason,
        "reason": capabilities.reason,
        "publication_contract": "device_extent",
        "publication_reuse": publication_reuse,
        "static_admission": static_admission,
        "static_admission_reason": static_admission_reason,
        "physical_observation": (
            "execution_stats_opt_in" if backend == "cuda" else "handle_snapshot_opt_in"
        ),
        "physical_grid_policy": capabilities.physical_grid_policy,
        "supported_physical_grid_policies": (
            "auto",
            "extent",
            "capacity",
        ),
    }


def _require_bounded_symbolic_ndarray(value, role, dtype):
    if getattr(value, "tag", None) != ArgKind.NDARRAY:
        raise TaichiRuntimeError(
            f"Graph bounded dispatch {role} must be a symbolic ndarray argument"
        )
    if value.dtype() != dtype or value.field_dim != 1 or value.element_shape:
        raise TaichiRuntimeError(
            f"Graph bounded dispatch {role} must be a one-dimensional scalar "
            f"{dtype} ndarray argument"
        )
    return value


def _bounded_kernel_geometry(
    kernel_cpp,
    backend,
    *,
    allow_range_setup=False,
    require_one_to_one=False,
):
    raw = tuple(impl.get_runtime().prog._kernel_task_manifest(kernel_cpp))
    range_tasks = tuple(item for item in raw if item["task_type"] == "range_for")
    setup_tasks = tuple(item for item in raw if item["task_type"] == "serial")
    valid_setup = allow_range_setup and len(setup_tasks) == len(raw) - 1
    if len(range_tasks) != 1 or not (len(raw) == 1 or valid_setup):
        expected = (
            "range task with only scalar-range setup offloads"
            if allow_range_setup
            else "range task without serial offloads"
        )
        raise TaichiRuntimeError(
            "Graph bounded dispatch payload must compile to one parallel "
            + expected
            + "; got "
            + ", ".join(str(item["task_type"]) for item in raw)
        )
    selected = range_tasks[0]["selected_block_size"]
    if require_one_to_one and not allow_range_setup:
        required_mappings = (
            ("one_to_one", "device_bounded_grid_stride")
            if backend == "cuda"
            else ("one_to_one",)
        )
        if range_tasks[0].get("range_mapping") not in required_mappings:
            raise TaichiRuntimeError(
                f"{backend.upper()} bounded dispatch payload did not compile with "
                "the required backend-specialized range mapping"
            )
    if backend in ("cuda", "vulkan"):
        if selected is None or int(selected) <= 0:
            raise TaichiRuntimeError(
                "Graph bounded dispatch backend did not expose a selected block size"
            )
        return int(selected)
    return None


def _verify_bounded_host_range(kernel_cpp, args, count_arg):
    probe = _ti_core.GraphBuilder()
    probe.dispatch(kernel_cpp, args, "")
    compiled = probe.compile()
    fallback = _dispatch_ir_node(kernel_cpp, args)
    nodes = _compiled_dispatch_ir_nodes(compiled, (fallback,))
    expected = f"scalar_argument:{count_arg.name}"
    if len(nodes) != 1 or nodes[0].iteration_domain != expected:
        raise TaichiRuntimeError(
            "host-known bounded dispatch requires the payload's sole range "
            f"domain to be the scalar argument {count_arg.name!r}"
        )


def _bounded_launch_policy(block_dim, block_mode, backend):
    from taichi_forge.lang.task_launch import TaskLaunchPolicy

    if block_mode not in ("hint", "require"):
        raise ValueError("bounded dispatch block_mode must be hint or require")
    if block_dim is None or backend == "cpu":
        return TaskLaunchPolicy.auto()
    return TaskLaunchPolicy.block(block_dim, mode=block_mode)
