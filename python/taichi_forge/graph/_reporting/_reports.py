"""Graph execution counters, replay attribution and cost reports."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Optional, Tuple, Union
from taichi_forge.graph._ir import ParallelBranchSummary, ParallelEffectDependency
from taichi_forge.graph._construction._dispatch import _backend_name


@dataclass(frozen=True)
class GraphExecutionCounters:
    """Detailed backend counters captured after diagnostics are enabled."""

    attempts: int
    ordinary_fallbacks: int
    capture_attempts: int
    captures: int
    exact_replays: int
    patched_replays: int
    masked_captures: int
    masked_replays: int
    masked_patched_replays: int
    recaptures: int
    records: int
    replays: int
    structural_fallbacks: int
    transient_failures: int
    retry_backoff_fallbacks: int
    replay_slot_saturation_fallbacks: int
    capture_exceptions: int
    zero_arg_captures: int
    asynchronous_control_updates: int
    deferred_replay_waits: int
    peak_deferred_replay_batches: int


@dataclass(frozen=True)
class GraphReplayAttribution:
    """Opt-in host-side costs for one cached CGraph segment.

    Calling :meth:`Graph.execution_stats` enables collection for later
    replays. Nanosecond counters are cumulative. GPU payload execution is
    asynchronous and excluded; CPU ``backend_ns`` includes synchronous kernel
    execution.
    """

    enabled: bool
    calls: int
    total_ns: int
    snode_guard_wait_ns: int
    resource_guard_wait_ns: int
    cuda_submission_wait_ns: int
    cache_wait_ns: int
    binding_plan_ns: int
    resource_retain_ns: int
    snode_validation_ns: int
    backend_ns: int
    signature_ns: int
    binding_plan_hits: int
    binding_plan_misses: int
    signature_fast_hits: int
    signature_fast_misses: int
    snode_guard_acquisitions: int
    snode_guard_elisions: int

_REPLAY_ATTRIBUTION_FIELDS = (
    "calls",
    "total_ns",
    "snode_guard_wait_ns",
    "resource_guard_wait_ns",
    "cuda_submission_wait_ns",
    "cache_wait_ns",
    "binding_plan_ns",
    "resource_retain_ns",
    "snode_validation_ns",
    "backend_ns",
    "signature_ns",
    "binding_plan_hits",
    "binding_plan_misses",
    "signature_fast_hits",
    "signature_fast_misses",
    "snode_guard_acquisitions",
    "snode_guard_elisions",
)


def _replay_attribution(stats, *, enabled=False):
    return GraphReplayAttribution(
        enabled=bool(stats.get("replay_attribution_enabled", enabled)),
        **{
            name: int(stats.get(f"replay_{name}", 0))
            for name in _REPLAY_ATTRIBUTION_FIELDS
        },
    )


@dataclass(frozen=True)
class GraphExecutionSegmentReport:
    """Read-only execution snapshot for one CGraph or native segment."""

    node_index: int
    kind: str
    dispatch_count: int
    compiled_task_count: Optional[int]
    runtime_arg_count: int
    static_dependency_count: int
    static_layout_fingerprint: str
    backend: str
    last_path: str
    fallback_reason: str
    backend_graph_path: bool
    backend_replay_path: bool
    zero_arg_eligible: bool
    persistent_argument_bytes: int
    persistent_bounded_control_bytes: int
    bounded_update_groups: int
    bounded_updater_dispatches: int
    bounded_grouped_payloads: int
    bounded_producer_fused_groups: int
    bounded_payloads: int
    bounded_last_useful_lanes: int
    bounded_last_physical_blocks: int
    bounded_last_physical_threads: int
    bounded_last_baseline_blocks: int
    bounded_last_zero_payloads: int
    bounded_physical_observation_available: bool
    bounded_update_replays: int
    bounded_update_state_changes: int
    bounded_update_cache_hits: int
    bounded_node_api_calls: int
    bounded_max_group_size: int
    last_driver_error: int
    retry_backoff_remaining: int
    consecutive_transient_failures: int
    counters_complete: bool
    counters: GraphExecutionCounters
    replay_attribution: GraphReplayAttribution


@dataclass(frozen=True)
class GraphMemoryReport:
    """Known Graph-owned memory; driver-internal memory remains unknown.

    Deferred host upload copies are separate from persistent backend storage.
    Their byte count is a retained snapshot, not cumulative transfer volume or
    total host memory. None denotes a native build without separate accounting.
    """

    persistent_argument_bytes: int
    persistent_bounded_control_bytes: int
    persistent_observation_bytes: int
    persistent_temporary_bytes: int
    persistent_bytes: int
    transient_temporary_bytes: int
    planned_temporary_bytes: int
    temporary_reuse_bytes: int
    opaque_temporary_bytes: int
    temporary_plan_materialized: bool
    temporary_arena_capacity: int
    temporary_arena_slots: int
    temporary_arena_allocations: int
    temporary_arena_reuses: int
    temporary_arena_waits: int
    observation_arena_capacity: int
    observation_arena_slots: int
    observation_arena_allocations: int
    observation_arena_reuses: int
    observation_arena_waits: int
    observation_materializations: int
    observation_host_readback_bytes: int
    observation_readback_mode: str
    observation_completion_attached: bool
    persistent_telemetry_bytes: int
    telemetry_arena_capacity: int
    telemetry_arena_slots: int
    telemetry_arena_allocations: int
    telemetry_arena_reuses: int
    telemetry_arena_waits: int
    telemetry_materializations: int
    telemetry_host_readback_bytes: int
    persistent_internal_storage_bytes: int
    internal_storage_exclusive: bool
    internal_storage_waits: int
    internal_storage_reuses: int
    workspace_lane_capacity: int
    workspace_lanes_materialized: int
    workspace_lanes_busy: int
    workspace_lane_acquisitions: int
    workspace_lane_waits: int
    workspace_lane_saturation_errors: int
    workspace_lane_saturation_policy: str
    provider_generation_report_count: int
    provider_generation_known_resident_requested_bytes: int
    provider_generation_known_capacity_requested_bytes: int
    provider_generation_requested_bytes_complete: bool
    provider_generation_opaque_component_count: int
    opaque_driver_bytes: Optional[int]
    deferred_host_argument_bytes: Optional[int] = None


@dataclass(frozen=True)
class GraphExecutionReport:
    """Stable, immutable snapshot returned by Graph.execution_stats().

    Inspection is side-effect free: it never enables clocks, counters, labels,
    or backend instrumentation for later production replay. Detailed dynamic
    measurements belong to explicit submission telemetry; this report exposes
    the execution plan, cold-path state that is already available, and the
    known resource footprint.
    """

    schema_version: int
    arch: str
    lifecycle_state: str
    node_count: int
    cgraph_segment_count: int
    native_node_count: int
    observation_node_count: int
    dispatch_count: int
    compiled_task_count: Optional[int]
    runtime_arg_count: int
    static_dependency_count: int
    static_layout_fingerprint: str
    execution_path: str
    fallback_reason: str
    backend_graph_segments: int
    backend_replay_segments: int
    ordinary_fallback_segments: int
    counters_complete: bool
    segments: Tuple[GraphExecutionSegmentReport, ...]
    memory: GraphMemoryReport
    provider_memory: Tuple[object, ...]
    storage_pools: Tuple[object, ...] = ()


@dataclass(frozen=True)
class GraphWhileReport:
    """Last execution of one structured Graph while region."""

    name: str
    backend: str
    lowering: str
    max_iterations: int
    logical_iterations: int
    executed_iterations: int
    overshoot_iterations: int
    observation_boundaries: Tuple[int, ...]
    predicate_values: Tuple[int, ...]
    counter_values: Tuple[int, ...]
    status_resource: Optional[str]
    status_values: Tuple[int, ...]
    chunk_sizes: Tuple[int, ...]
    observation_batches: int
    observation_scalar_count: int
    device_to_host_bytes: int
    initial_counter: Optional[int]
    final_counter: Optional[int]
    initial_status: Optional[int]
    final_status: Optional[int]
    native_upgrade_eligible: bool
    native_upgrade_reason: str
    persistent_staging_bytes: int
    staging_allocations: int
    staging_reuses: int
    packed_observation_batches: int
    direct_observation_batches: int
    staging_fallback_batches: int
    packed_observation_bytes: int
    condition_dispatch_count: int
    body_dispatch_count: int
    control_inputs: Tuple[str, ...]
    carried_state: Tuple[str, ...]
    indirect_dispatch_count: int = 0
    controller_dispatch_count: int = 0
    controller_invocation_count: int = 0
    logical_body_dispatch_count: int = 0
    zero_dispatch_count: int = 0
    control_arena_bytes: int = 0
    region_path: str = ""
    structured_depth: int = 1
    nested_region_path: str = ""
    nested_logical_iterations: Tuple[int, ...] = ()
    nested_encoded_iterations: Tuple[int, ...] = ()
    encoded_iterations: int = 0
    masked_iterations: int = 0


@dataclass(frozen=True)
class GraphBranchReport:
    """Last execution of one structured Graph if/switch region."""

    name: str
    backend: str
    kind: str
    lowering: str
    selector_resource: str
    selector_value: int
    selected_branch: str
    observation_scalar_count: int
    device_to_host_bytes: int
    condition_dispatch_count: int
    branch_dispatch_count: int
    control_inputs: Tuple[str, ...]
    region_path: str = ""
    structured_depth: int = 1
    encoded_dispatch_count: int = 0
    masked_dispatch_count: int = 0


@dataclass(frozen=True)
class GraphControlFlowInvocation:
    """One dynamically addressed structured-control invocation."""

    sequence: int
    definition_path: str
    invocation_path: str
    parent_iteration: Optional[int]
    report: Union[GraphWhileReport, GraphBranchReport]


@dataclass(frozen=True)
class GraphControlFlowTrace:
    """Immutable opt-in trace returned by ``Graph.run(trace=True)``."""

    schema_version: int
    invocations: Tuple[GraphControlFlowInvocation, ...]


@dataclass(frozen=True)
class ParallelStorageFact:
    resource: str
    supported: bool
    owner_status: str
    failure_reason: str
    source_kind: str
    owner_kind: str
    program_domain: Optional[int]
    resource_identity: Optional[Tuple[object, ...]]
    tree_identity: Optional[Tuple[object, ...]]
    byte_offset: Optional[int]
    byte_begin: Optional[int]
    byte_end: Optional[int]
    compact_contiguous: Optional[bool]
    index_shape: Tuple[int, ...]
    index_strides_bytes: Tuple[int, ...]
    element_shape: Tuple[int, ...]
    scalar_count: Optional[int]
    record_stride: Optional[int]

    def to_dict(self):
        return self.__dict__.copy()


@dataclass(frozen=True)
class ParallelRuntimeAliasFact:
    left_branch: int
    right_branch: int
    left_resource: str
    right_resource: str
    result: str
    dependencies: Tuple[str, ...]

    def to_dict(self):
        return self.__dict__.copy()


@dataclass(frozen=True)
class ParallelCandidateReport:
    """Read-only safety and memory report for a possible fork/join region."""

    schema_version: int
    analysis_only: bool
    execution_changed: bool
    selection_domain: str
    branch_node_indices: Tuple[Tuple[int, ...], ...]
    decision: str
    safe: Optional[bool]
    runtime_binding_provided: bool
    runtime_generation: Optional[int]
    backend: Optional[str]
    branches: Tuple[ParallelBranchSummary, ...]
    conflicts: Tuple[ParallelEffectDependency, ...]
    unresolved_aliases: Tuple[ParallelEffectDependency, ...]
    runtime_aliases: Tuple[ParallelRuntimeAliasFact, ...]
    storage: Tuple[ParallelStorageFact, ...]
    blockers: Tuple[str, ...]
    sequential_fallback_peak_bytes: int
    parallel_branch_temporary_bytes: int
    parallel_peak_bytes: int
    memory_overhead_vs_sequential: int
    partial_output_bytes: int

    def to_dict(self):
        return {
            **self.__dict__,
            "branches": tuple(item.to_dict() for item in self.branches),
            "conflicts": tuple(item.to_dict() for item in self.conflicts),
            "unresolved_aliases": tuple(
                item.to_dict() for item in self.unresolved_aliases
            ),
            "runtime_aliases": tuple(item.to_dict() for item in self.runtime_aliases),
            "storage": tuple(item.to_dict() for item in self.storage),
        }

_COUNTER_FIELDS = (
    "attempts",
    "ordinary_fallbacks",
    "capture_attempts",
    "captures",
    "exact_replays",
    "patched_replays",
    "masked_captures",
    "masked_replays",
    "masked_patched_replays",
    "recaptures",
    "records",
    "replays",
    "structural_fallbacks",
    "transient_failures",
    "retry_backoff_fallbacks",
    "replay_slot_saturation_fallbacks",
    "capture_exceptions",
    "zero_arg_captures",
    "asynchronous_control_updates",
    "deferred_replay_waits",
    "peak_deferred_replay_batches",
)

_BACKEND_GRAPH_PATHS = frozenset(
    (
        "cuda_prepared_binding_plan",
        "cuda_capture",
        "cuda_exact_replay",
        "cuda_patched_replay",
        "cuda_masked_capture",
        "cuda_masked_replay",
        "cuda_masked_patched_replay",
        "cuda_device_update_nested_capture",
        "cuda_device_update_nested_replay",
        "cuda_device_update_nested_patched_replay",
        "cuda_conditional_nested_capture",
        "cuda_conditional_nested_replay",
        "cuda_conditional_nested_patched_replay",
        "vulkan_record",
        "vulkan_replay",
        "vulkan_patched_replay",
    )
)

_BACKEND_REPLAY_PATHS = frozenset(
    (
        "cuda_prepared_binding_plan",
        "cuda_exact_replay",
        "cuda_patched_replay",
        "cuda_masked_replay",
        "cuda_masked_patched_replay",
        "cuda_device_update_nested_replay",
        "cuda_device_update_nested_patched_replay",
        "cuda_conditional_nested_replay",
        "cuda_conditional_nested_patched_replay",
        "vulkan_replay",
        "vulkan_patched_replay",
    )
)


def _combine_layout_fingerprints(fingerprints):
    # FNV-1a over sorted fixed-width values. Tree identity and addresses are
    # deliberately absent, so equal layouts produce equal report values.
    value = 14695981039346656037
    prime = 1099511628211
    ordered = sorted(int(item) for item in fingerprints)
    for item in (len(ordered), *ordered):
        for shift in range(0, 64, 8):
            value ^= (item >> shift) & 0xFF
            value = (value * prime) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def _empty_backend_stats():
    stats = {name: 0 for name in _COUNTER_FIELDS}
    stats.update(
        {
            "backend": "none",
            "last_path": "none",
            "last_fallback_reason": "none",
            "zero_arg_eligible": False,
            "known_persistent_argument_bytes": 0,
            "known_deferred_host_argument_bytes": 0,
            "known_bounded_control_bytes": 0,
            "known_bounded_update_groups": 0,
            "known_bounded_updater_dispatches": 0,
            "known_bounded_grouped_payloads": 0,
            "known_bounded_producer_fused_groups": 0,
            "known_bounded_payloads": 0,
            "last_bounded_useful_lanes": 0,
            "last_bounded_physical_blocks": 0,
            "last_bounded_physical_threads": 0,
            "last_bounded_baseline_blocks": 0,
            "last_bounded_zero_payloads": 0,
            "bounded_physical_observation_available": False,
            "known_compiled_tasks": 0,
            "known_compiled_dispatches": 0,
            "last_driver_error": 0,
            "retry_backoff_remaining": 0,
            "consecutive_transient_failures": 0,
            "diagnostics_previously_enabled": False,
            "diagnostics_counters_complete": True,
        }
    )
    return stats


def _flatten_backend_stats(stats):
    for value in stats:
        if isinstance(value, Mapping):
            yield value
        elif isinstance(value, (tuple, list)):
            yield from _flatten_backend_stats(value)


def _execution_report(
    definition,
    arch,
    lifecycle_state,
    instance_kind,
    backend_stats,
    observation_staging_bytes=0,
    temporary_memory_plan=None,
    temporary_arena_stats=None,
    observation_arena_stats=None,
    telemetry_arena_stats=None,
    internal_storage_stats=None,
    provider_memory=(),
    storage_pools=(),
    submitted_device_control=False,
):
    flat_backend_stats = tuple(_flatten_backend_stats(backend_stats))
    segments = []
    stats_cursor = 0
    for index, node in enumerate(definition["nodes"]):
        kind = node["kind"]
        if kind != "cgraph":
            path = (
                "unavailable"
                if lifecycle_state != "ready"
                else (
                    ("snapshot_skipped" if node.get("skipped") else "asynchronous_snapshot")
                    if kind == "observation"
                    else (
                        # A successful GPU submit required every control
                        # child to use a device route. The container itself
                        # does not imply a single replay or a host decision.
                        "portable_host_control"
                        if kind == "structured_sequence" and not submitted_device_control
                        else (
                            "native_replay"
                            if instance_kind
                            in ("cuda_native_replay", "cpu_native_replay")
                            else "native_dispatch"
                        )
                    )
                )
            )
            if lifecycle_state == "ready" and kind in ("while", "structured_sequence"):
                path = node.get("control_path", path)
            segments.append(
                GraphExecutionSegmentReport(
                    node_index=index,
                    kind=kind,
                    dispatch_count=node["dispatch_count"],
                    compiled_task_count=None,
                    runtime_arg_count=node["runtime_arg_count"],
                    static_dependency_count=0,
                    static_layout_fingerprint=_combine_layout_fingerprints(()),
                    backend=_backend_name(arch),
                    last_path=path,
                    fallback_reason=(
                        lifecycle_state if lifecycle_state != "ready" else "none"
                    ),
                    backend_graph_path=path in _BACKEND_GRAPH_PATHS,
                    backend_replay_path=path in _BACKEND_REPLAY_PATHS,
                    zero_arg_eligible=False,
                    persistent_argument_bytes=0,
                    persistent_bounded_control_bytes=0,
                    bounded_update_groups=0,
                    bounded_updater_dispatches=0,
                    bounded_grouped_payloads=0,
                    bounded_producer_fused_groups=0,
                    bounded_payloads=0,
                    bounded_last_useful_lanes=0,
                    bounded_last_physical_blocks=0,
                    bounded_last_physical_threads=0,
                    bounded_last_baseline_blocks=0,
                    bounded_last_zero_payloads=0,
                    bounded_physical_observation_available=False,
                    bounded_update_replays=0,
                    bounded_update_state_changes=0,
                    bounded_update_cache_hits=0,
                    bounded_node_api_calls=0,
                    bounded_max_group_size=0,
                    last_driver_error=0,
                    retry_backoff_remaining=0,
                    consecutive_transient_failures=0,
                    counters_complete=True,
                    counters=GraphExecutionCounters(
                        **{name: 0 for name in _COUNTER_FIELDS}
                    ),
                    replay_attribution=_replay_attribution({}, enabled=False),
                )
            )
            continue

        stats = (
            flat_backend_stats[stats_cursor]
            if stats_cursor < len(flat_backend_stats)
            else _empty_backend_stats()
        )
        stats_cursor += 1
        known_dispatches = int(stats.get("known_compiled_dispatches", 0))
        expected_dispatches = stats.get(
            "variant_physical_dispatches",
            node.get("physical_dispatch_count", node["dispatch_count"]),
        )
        tasks = (
            int(stats.get("known_compiled_tasks", 0))
            if known_dispatches == expected_dispatches
            else None
        )
        backend = stats.get("backend", "none")
        if backend == "none":
            backend = _backend_name(arch)
        path = stats.get("last_path", "none")
        if path == "snapshot_skipped":
            tasks = 0
        if lifecycle_state != "ready":
            path = "unavailable"
        elif path == "none" and tasks is not None:
            path = "ordinary"
        elif path == "none":
            path = "not_run"
        fallback_reason = stats.get("last_fallback_reason", "none")
        if lifecycle_state != "ready":
            fallback_reason = lifecycle_state
        gpu_backend = backend in ("cuda", "vulkan")
        counters_complete = not gpu_backend or bool(
            stats.get("diagnostics_counters_complete", True)
        )
        segments.append(
            GraphExecutionSegmentReport(
                node_index=index,
                kind=kind,
                dispatch_count=node["dispatch_count"],
                compiled_task_count=tasks,
                runtime_arg_count=node["runtime_arg_count"],
                static_dependency_count=len(node["dependency_info"]),
                static_layout_fingerprint=_combine_layout_fingerprints(
                    dependency[2] for dependency in node["dependency_info"]
                ),
                backend=backend,
                last_path=path,
                fallback_reason=fallback_reason,
                backend_graph_path=path in _BACKEND_GRAPH_PATHS,
                backend_replay_path=path in _BACKEND_REPLAY_PATHS,
                zero_arg_eligible=bool(stats.get("zero_arg_eligible", False)),
                persistent_argument_bytes=int(
                    stats.get("known_persistent_argument_bytes", 0)
                ),
                persistent_bounded_control_bytes=int(
                    stats.get("known_bounded_control_bytes", 0)
                ),
                bounded_update_groups=int(stats.get("known_bounded_update_groups", 0)),
                bounded_updater_dispatches=int(
                    stats.get("known_bounded_updater_dispatches", 0)
                ),
                bounded_grouped_payloads=int(
                    stats.get("known_bounded_grouped_payloads", 0)
                ),
                bounded_producer_fused_groups=int(
                    stats.get("known_bounded_producer_fused_groups", 0)
                ),
                bounded_payloads=int(stats.get("known_bounded_payloads", 0)),
                bounded_last_useful_lanes=int(
                    stats.get("last_bounded_useful_lanes", 0)
                ),
                bounded_last_physical_blocks=int(
                    stats.get("last_bounded_physical_blocks", 0)
                ),
                bounded_last_physical_threads=int(
                    stats.get("last_bounded_physical_threads", 0)
                ),
                bounded_last_baseline_blocks=int(
                    stats.get("last_bounded_baseline_blocks", 0)
                ),
                bounded_last_zero_payloads=int(
                    stats.get("last_bounded_zero_payloads", 0)
                ),
                bounded_physical_observation_available=bool(
                    stats.get("bounded_physical_observation_available", False)
                ),
                bounded_update_replays=int(stats.get("bounded_update_replays", 0)),
                bounded_update_state_changes=int(
                    stats.get("bounded_update_state_changes", 0)
                ),
                bounded_update_cache_hits=int(
                    stats.get("bounded_update_cache_hits", 0)
                ),
                bounded_node_api_calls=int(stats.get("bounded_node_api_calls", 0)),
                bounded_max_group_size=int(
                    stats.get("known_bounded_max_group_size", 0)
                ),
                last_driver_error=int(stats.get("last_driver_error", 0)),
                retry_backoff_remaining=int(stats.get("retry_backoff_remaining", 0)),
                consecutive_transient_failures=int(
                    stats.get("consecutive_transient_failures", 0)
                ),
                counters_complete=counters_complete,
                counters=GraphExecutionCounters(
                    **{name: int(stats.get(name, 0)) for name in _COUNTER_FIELDS}
                ),
                replay_attribution=_replay_attribution(stats),
            )
        )

    cgraph_segments = tuple(s for s in segments if s.kind == "cgraph")
    task_counts = tuple(s.compiled_task_count for s in cgraph_segments)
    compiled_task_count = (
        sum(task_counts)
        if task_counts and all(value is not None for value in task_counts)
        else None
    )
    path_segments = cgraph_segments or tuple(segments)
    paths = {segment.last_path for segment in path_segments}
    execution_path = (
        lifecycle_state
        if lifecycle_state != "ready"
        else (next(iter(paths)) if len(paths) == 1 else "mixed") if paths else "not_run"
    )
    reasons = {
        segment.fallback_reason
        for segment in segments
        if segment.fallback_reason != "none"
    }
    fallback_reason = (
        "none" if not reasons else next(iter(reasons)) if len(reasons) == 1 else "mixed"
    )
    dependency_info = definition["dependency_info"]
    # Structured nodes own condition/body JIT caches and, on qualified
    # backends, an additional native replay cache. They are intentionally not
    # expanded into public CGraph segments, but their stable argument,
    # control-arena, and observation allocations are still Graph-owned
    # persistent memory. Count every leaf cache once instead of restricting
    # memory accounting to top-level CGraph segments.
    internal_storage_stats = internal_storage_stats or {}
    persistent_argument_bytes = sum(
        int(stats.get("known_persistent_argument_bytes", 0))
        for stats in flat_backend_stats
    ) + int(
        internal_storage_stats.get(
            "reserved_bytes", definition.get("internal_storage_bytes", 0)
        )
    )
    persistent_bounded_control_bytes = sum(
        int(stats.get("known_bounded_control_bytes", 0)) for stats in flat_backend_stats
    )
    host_argument_snapshots = tuple(
        stats.get("known_deferred_host_argument_bytes") for stats in flat_backend_stats
    )
    temporary_memory_plan = temporary_memory_plan or {}
    temporary_arena_stats = temporary_arena_stats or {}
    observation_arena_stats = observation_arena_stats or {}
    telemetry_arena_stats = telemetry_arena_stats or {}
    temporary_plan_materialized = bool(temporary_arena_stats.get("materialized", False))
    planned_temporary_bytes = int(temporary_memory_plan.get("planned_peak_bytes", 0))
    persistent_temporary_bytes = int(temporary_arena_stats.get("reserved_bytes", 0))
    persistent_observation_bytes = int(observation_staging_bytes) + int(
        observation_arena_stats.get("reserved_bytes", 0)
    )
    persistent_telemetry_bytes = int(telemetry_arena_stats.get("reserved_bytes", 0))
    provider_memory = tuple(provider_memory)
    memory = GraphMemoryReport(
        persistent_argument_bytes=persistent_argument_bytes,
        persistent_bounded_control_bytes=persistent_bounded_control_bytes,
        persistent_observation_bytes=persistent_observation_bytes,
        persistent_temporary_bytes=persistent_temporary_bytes,
        persistent_bytes=(
            persistent_argument_bytes
            + persistent_observation_bytes
            + persistent_temporary_bytes
            + persistent_telemetry_bytes
        ),
        transient_temporary_bytes=(
            planned_temporary_bytes if temporary_plan_materialized else 0
        ),
        planned_temporary_bytes=planned_temporary_bytes,
        temporary_reuse_bytes=int(temporary_memory_plan.get("reused_bytes", 0)),
        opaque_temporary_bytes=int(temporary_memory_plan.get("opaque_bytes", 0)),
        temporary_plan_materialized=temporary_plan_materialized,
        temporary_arena_capacity=int(temporary_arena_stats.get("capacity", 0)),
        temporary_arena_slots=int(temporary_arena_stats.get("slots", 0)),
        temporary_arena_allocations=int(temporary_arena_stats.get("allocations", 0)),
        temporary_arena_reuses=int(temporary_arena_stats.get("reuses", 0)),
        temporary_arena_waits=int(temporary_arena_stats.get("waits", 0)),
        observation_arena_capacity=int(observation_arena_stats.get("capacity", 0)),
        observation_arena_slots=int(observation_arena_stats.get("slots", 0)),
        observation_arena_allocations=int(
            observation_arena_stats.get("allocations", 0)
        ),
        observation_arena_reuses=int(observation_arena_stats.get("reuses", 0)),
        observation_arena_waits=int(observation_arena_stats.get("waits", 0)),
        observation_materializations=int(
            observation_arena_stats.get("materializations", 0)
        ),
        observation_host_readback_bytes=int(
            observation_arena_stats.get("host_readback_bytes", 0)
        ),
        observation_readback_mode=str(
            observation_arena_stats.get("readback_mode", "unavailable")
        ),
        observation_completion_attached=(
            str(observation_arena_stats.get("readback_mode", "")).startswith(
                "completion_attached_"
            )
        ),
        persistent_telemetry_bytes=persistent_telemetry_bytes,
        telemetry_arena_capacity=int(telemetry_arena_stats.get("capacity", 0)),
        telemetry_arena_slots=int(telemetry_arena_stats.get("slots", 0)),
        telemetry_arena_allocations=int(telemetry_arena_stats.get("allocations", 0)),
        telemetry_arena_reuses=int(telemetry_arena_stats.get("reuses", 0)),
        telemetry_arena_waits=int(telemetry_arena_stats.get("waits", 0)),
        telemetry_materializations=int(
            telemetry_arena_stats.get("materializations", 0)
        ),
        telemetry_host_readback_bytes=int(
            telemetry_arena_stats.get("host_readback_bytes", 0)
        ),
        persistent_internal_storage_bytes=int(
            internal_storage_stats.get("reserved_bytes", 0)
        ),
        internal_storage_exclusive=bool(internal_storage_stats.get("exclusive", False)),
        internal_storage_waits=int(internal_storage_stats.get("waits", 0)),
        internal_storage_reuses=int(internal_storage_stats.get("reuses", 0)),
        workspace_lane_capacity=int(internal_storage_stats.get("lane_capacity", 1)),
        workspace_lanes_materialized=int(
            internal_storage_stats.get("lanes_materialized", 1)
        ),
        workspace_lanes_busy=int(internal_storage_stats.get("lanes_busy", 0)),
        workspace_lane_acquisitions=int(
            internal_storage_stats.get("lane_acquisitions", 0)
        ),
        workspace_lane_waits=int(internal_storage_stats.get("lane_waits", 0)),
        workspace_lane_saturation_errors=int(
            internal_storage_stats.get("lane_saturation_errors", 0)
        ),
        workspace_lane_saturation_policy=str(
            internal_storage_stats.get("lane_saturation_policy", "wait")
        ),
        provider_generation_report_count=len(provider_memory),
        provider_generation_known_resident_requested_bytes=sum(
            report.known_resident_requested_bytes for report in provider_memory
        ),
        provider_generation_known_capacity_requested_bytes=sum(
            report.known_capacity_requested_bytes for report in provider_memory
        ),
        provider_generation_requested_bytes_complete=all(
            report.resident_requested_bytes_complete for report in provider_memory
        ),
        provider_generation_opaque_component_count=sum(
            report.opaque_component_count for report in provider_memory
        ),
        opaque_driver_bytes=None,
        deferred_host_argument_bytes=(
            sum(int(value) for value in host_argument_snapshots)
            if all(value is not None for value in host_argument_snapshots)
            else None
        ),
    )
    return GraphExecutionReport(
        schema_version=7,
        arch=arch,
        lifecycle_state=lifecycle_state,
        node_count=len(segments),
        cgraph_segment_count=len(cgraph_segments),
        native_node_count=definition["native_count"],
        observation_node_count=definition.get("observation_count", 0),
        dispatch_count=definition["dispatch_count"],
        compiled_task_count=compiled_task_count,
        runtime_arg_count=definition["runtime_arg_count"],
        static_dependency_count=len(dependency_info),
        static_layout_fingerprint=_combine_layout_fingerprints(
            dependency[2] for dependency in dependency_info
        ),
        execution_path=execution_path,
        fallback_reason=fallback_reason,
        backend_graph_segments=sum(
            segment.backend_graph_path for segment in cgraph_segments
        ),
        backend_replay_segments=sum(
            segment.backend_replay_path for segment in cgraph_segments
        ),
        ordinary_fallback_segments=sum(
            segment.last_path in ("ordinary", "ordinary_fallback")
            for segment in cgraph_segments
        ),
        counters_complete=all(segment.counters_complete for segment in segments),
        segments=tuple(segments),
        memory=memory,
        provider_memory=provider_memory,
        storage_pools=tuple(storage_pools),
    )
