"""Submitted pipeline, dispatch and queue reports."""

from dataclasses import dataclass
from typing import Optional, Tuple
from taichi_forge._contracts import GRAPH_PIPELINE_SCHEMA_VERSION
from taichi_forge.graph._native import NativeActionManifest


@dataclass(frozen=True)
class GraphSubmissionRegionTelemetry:
    """One structured while region from an opt-in asynchronous submission."""

    name: str
    path_id: str
    backend: str
    lowering: str
    control_depth: int
    max_iterations: int
    logical_invocations: int
    logical_iterations: int
    encoded_iterations: int
    masked_iterations: int
    chunk_sizes: Tuple[int, ...]
    chunk_strategies: Tuple[str, ...]
    active_chunk_count: int
    coarse_skipped_chunk_count: int
    initial_counter: int
    final_counter: int
    terminal_predicate: int
    initial_status: Optional[int]
    final_status: Optional[int]
    host_enqueue_ns: int
    gpu_duration_ns: Optional[int]
    gpu_timestamp_exact: bool
    gpu_measurement_path_changed: bool
    gpu_queue_or_stream_id: str
    gpu_timestamp_status: str


@dataclass(frozen=True)
class GraphSubmissionQueueTelemetry:
    """Queue counters attributed to the host transaction window."""

    available: bool
    scope: str
    exact: bool
    queue_submit_calls: int
    submitted_command_buffers: int
    batched_queue_submit_calls: int
    batched_command_buffers: int


@dataclass(frozen=True)
class GraphSubmissionExecutionTelemetry:
    """Submission taxonomy for one ticket, without backend overclaiming."""

    logical_graph_invocations: int
    logical_region_definitions: int
    logical_region_invocations: int
    kernel_submissions: int
    native_submissions: int
    backend_graph_launches: int
    backend_graph_launches_exact: bool
    stream_graph_enqueue_calls: Optional[int]
    stream_graph_enqueue_exact: bool
    physical_queue_submissions: Optional[int]
    physical_queue_submissions_exact: bool
    physical_queue_scope: str


def _materialize_graph_submission_execution_telemetry(
    *, backend, regions, queue, submission_statistics
):
    statistics = submission_statistics or {}
    submission_statistics_exact = bool(statistics.get("_exact", True))
    backend_launches = int(statistics.get("backend_graph_launches", 0))
    logical_graph_invocations = int(statistics.get("graph_submissions", 0))
    # A region snapshot represents one invocation of a top-level structured
    # region. Nested child invocation multiplicity is populated by the nested
    # lowering when it expands child snapshots.
    logical_region_invocations = sum(
        int(getattr(region, "logical_invocations", 1)) for region in regions
    )
    if backend == "cuda":
        stream_graph_enqueue_calls = backend_launches
        stream_graph_enqueue_exact = True
    else:
        stream_graph_enqueue_calls = None
        stream_graph_enqueue_exact = False
    physical_queue_submissions = (
        int(queue.queue_submit_calls) if queue.available else None
    )
    return GraphSubmissionExecutionTelemetry(
        logical_graph_invocations=logical_graph_invocations,
        logical_region_definitions=len(regions),
        logical_region_invocations=logical_region_invocations,
        kernel_submissions=int(statistics.get("kernel_submissions", 0)),
        native_submissions=int(statistics.get("native_submissions", 0)),
        backend_graph_launches=backend_launches,
        backend_graph_launches_exact=submission_statistics_exact,
        stream_graph_enqueue_calls=stream_graph_enqueue_calls,
        stream_graph_enqueue_exact=(
            stream_graph_enqueue_exact and submission_statistics_exact
        ),
        physical_queue_submissions=physical_queue_submissions,
        physical_queue_submissions_exact=bool(queue.available and queue.exact),
        physical_queue_scope=str(queue.scope),
    )


@dataclass(frozen=True)
class GraphPipelineBoundedDispatchReport:
    """Ticket-owned work and launch contract for one bounded dispatch."""

    logical_dispatch_index: int
    physical_dispatch_index: Optional[int]
    label: str
    count_source: str
    count_name: str
    capacity: int
    block_dim: Optional[int]
    ordered: bool
    segment_index: Optional[int]
    segment_count: int
    source_count: Optional[int]
    useful_count: Optional[int]
    executed_count: Optional[int]
    skipped_count: Optional[int]
    encoded_lanes: Optional[int]
    overflow: Optional[bool]
    selected_route: str
    execution_semantics: str
    physical_launch_kind: str
    logical_iteration_exact: bool
    snapshot_status: str


@dataclass(frozen=True)
class GraphPipelineStageReport:
    """One post-optimization execution stage in a ticket-owned report."""

    stage_index: int
    path_id: str
    name: str
    kind: str
    region_kind: str
    dispatch_count: int
    physical_dispatch_count: int
    runtime_arg_names: Tuple[str, ...]
    source_native_count: int
    native_action_count: int
    recordable_native_action_count: int
    opaque_native_action_count: int
    native_backend_eligible: Optional[bool]
    effect_count: int
    declared_temporary_bytes: int
    synchronization: bool
    opaque: bool
    native_actions: Tuple[NativeActionManifest, ...]
    task_mapping_status: str
    bounded_mapping_status: str
    tasks: Tuple["GraphTaskManifest", ...]
    bounded_dispatches: Tuple[GraphPipelineBoundedDispatchReport, ...]
    gpu_duration_ns: Optional[int]
    gpu_timestamp_scope: str
    gpu_timestamp_exact: bool
    gpu_measurement_path_changed: bool
    gpu_queue_or_stream_id: str
    gpu_timestamp_status: str


@dataclass(frozen=True)
class GraphPipelineReport:
    """Immutable post-optimization pipeline snapshot owned by one ticket."""

    schema_version: int
    selection_domain: str
    backend: str
    sequence: int
    stage_count: int
    dispatch_count: int
    physical_dispatch_count: int
    task_count: int
    bounded_dispatch_count: int
    native_action_count: int
    recordable_native_action_count: int
    opaque_native_action_count: int
    declared_temporary_bytes: int
    host_submit_ns: int
    gpu_duration_ns: Optional[int]
    gpu_timestamp_scope: str
    gpu_timestamp_exact: bool
    gpu_measurement_path_changed: bool
    gpu_queue_or_stream_id: str
    gpu_timestamp_status: str
    stages: Tuple[GraphPipelineStageReport, ...]


@dataclass(frozen=True)
class GraphSubmissionTelemetry:
    """Immutable ticket-level structured submission telemetry."""

    schema_version: int
    backend: str
    sequence: int
    regions: Tuple[GraphSubmissionRegionTelemetry, ...]
    queue: GraphSubmissionQueueTelemetry
    execution: GraphSubmissionExecutionTelemetry
    host_submit_ns: int
    device_snapshot_bytes: int
    host_readback_bytes: int
    gpu_duration_ns: Optional[int]
    gpu_timestamp_scope: str
    gpu_timestamp_exact: bool
    gpu_measurement_path_changed: bool
    gpu_queue_or_stream_id: str
    gpu_timestamp_resource_bytes: int
    gpu_timestamp_resource_bytes_known: bool
    gpu_timestamp_status: str
    pipeline: GraphPipelineReport


def _bounded_pipeline_route(domain, backend):
    if domain.count_source == "host_scalar":
        return (
            "exact_host_range",
            "exact_host_range",
            "cpu_dynamic_range" if backend == "cpu" else "host_sized_grid_stride",
            True,
        )
    requirement = domain.physical_grid_requirement
    if backend == "vulkan" and requirement != "fixed_capacity":
        return (
            "exact_indirect",
            "exact_device_grid",
            "indirect_one_to_one",
            True,
        )
    if backend == "cuda":
        if requirement == "adaptive_grid":
            return (
                "adaptive_device_grid_update",
                "exact_device_range",
                "adaptive_saturated_grid_stride",
                True,
            )
        if requirement == "logical_exact":
            return (
                "device_bounded_grid_stride",
                "exact_device_range",
                "saturated_grid_stride",
                True,
            )
        return (
            "masked_capacity",
            "masked_capacity",
            "fixed_capacity_grid_stride",
            False,
        )
    if requirement == "require_exact":
        return (
            "exact_cpu_scheduler",
            "exact_cpu_scheduler",
            "cpu_dynamic_chunks",
            True,
        )
    return (
        "masked_capacity",
        "masked_capacity",
        "fixed_capacity_scheduler",
        False,
    )


def _materialize_bounded_pipeline_dispatch(item, *, backend, snapshot):
    domain = item["domain"]
    route, semantics, launch_kind, logical_exact = _bounded_pipeline_route(
        domain, backend
    )
    source_count = None if snapshot is None else int(snapshot["source_count"])
    overflow = None if snapshot is None else bool(snapshot["overflow"])
    useful = executed = skipped = encoded = None
    snapshot_status = "unavailable" if snapshot is None else snapshot["snapshot_status"]
    if snapshot is not None and domain.ordered:
        # The extent is a reliable aggregate source count, but per-segment
        # useful work also depends on offsets. Do not manufacture a segment
        # value from the aggregate ticket snapshot.
        snapshot_status = "ordered_extent_only"
    elif snapshot is not None:
        useful = min(max(source_count, 0), domain.capacity)
        overflow = bool(overflow or source_count != useful)
        if domain.count_source == "host_scalar":
            executed = useful
            encoded = useful
            if domain.block_dim is not None and useful:
                encoded = (
                    (useful + domain.block_dim - 1) // domain.block_dim
                ) * domain.block_dim
        elif logical_exact and launch_kind == "indirect_one_to_one":
            encoded = useful
            if domain.block_dim is not None and useful:
                encoded = (
                    (useful + domain.block_dim - 1) // domain.block_dim
                ) * domain.block_dim
            executed = min(domain.capacity, encoded)
        elif logical_exact:
            executed = useful
            encoded = useful
        else:
            executed = domain.capacity
            encoded = domain.capacity
        skipped = max(0, executed - useful)
    return GraphPipelineBoundedDispatchReport(
        logical_dispatch_index=int(item["logical_dispatch_index"]),
        physical_dispatch_index=item["physical_dispatch_index"],
        label=str(item["label"]),
        count_source=domain.count_source,
        count_name=domain.extent,
        capacity=domain.capacity,
        block_dim=domain.block_dim,
        ordered=domain.ordered,
        segment_index=domain.segment_index,
        segment_count=domain.segment_count,
        source_count=source_count,
        useful_count=useful,
        executed_count=executed,
        skipped_count=skipped,
        encoded_lanes=encoded,
        overflow=overflow,
        selected_route=route,
        execution_semantics=semantics,
        physical_launch_kind=launch_kind,
        logical_iteration_exact=logical_exact,
        snapshot_status=snapshot_status,
    )


def _materialize_graph_pipeline_report(
    definition,
    *,
    backend,
    sequence,
    host_submit_ns,
    gpu_timing,
    gpu_region_timings,
    bounded_snapshots,
):
    regions = {str(item["path_id"]): item for item in gpu_region_timings}
    stages = []
    for item in definition:
        actions = tuple(item["native_actions"])
        tasks = tuple(item["tasks"])
        bounded_dispatches = tuple(
            _materialize_bounded_pipeline_dispatch(
                dispatch,
                backend=backend,
                snapshot=bounded_snapshots.get(dispatch["snapshot_key"]),
            )
            for dispatch in item["bounded_dispatches"]
        )
        region = regions.get(str(item["path_id"]))
        region_available = bool(region is not None and region["available"])
        declared_temporary_bytes = sum(
            temporary.bytes for action in actions for temporary in action.temporaries
        )
        stages.append(
            GraphPipelineStageReport(
                stage_index=int(item["stage_index"]),
                path_id=str(item["path_id"]),
                name=str(item["name"]),
                kind=str(item["kind"]),
                region_kind=str(item["region_kind"]),
                dispatch_count=int(item["dispatch_count"]),
                physical_dispatch_count=int(item["physical_dispatch_count"]),
                runtime_arg_names=tuple(item["runtime_arg_names"]),
                source_native_count=int(item["source_native_count"]),
                native_action_count=len(actions),
                recordable_native_action_count=sum(
                    bool(action.recordable) for action in actions
                ),
                opaque_native_action_count=sum(
                    bool(action.opaque) for action in actions
                ),
                native_backend_eligible=(
                    all(
                        action.recordable and backend in action.backends
                        for action in actions
                    )
                    if actions
                    else None
                ),
                effect_count=sum(len(action.effects) for action in actions),
                declared_temporary_bytes=declared_temporary_bytes,
                synchronization=bool(item["synchronization"]),
                opaque=bool(item["opaque"]),
                native_actions=actions,
                task_mapping_status=str(item["task_mapping_status"]),
                bounded_mapping_status=str(item["bounded_mapping_status"]),
                tasks=tasks,
                bounded_dispatches=bounded_dispatches,
                gpu_duration_ns=(
                    int(region["duration_ns"]) if region_available else None
                ),
                gpu_timestamp_scope=(
                    (
                        "execution_stage"
                        if item["kind"] in ("cgraph", "native", "observation")
                        else "structured_region"
                    )
                    if region_available
                    else "unavailable"
                ),
                gpu_timestamp_exact=(
                    bool(region["exact"]) if region is not None else False
                ),
                gpu_measurement_path_changed=(
                    bool(region["measurement_path_changed"])
                    if region is not None
                    else False
                ),
                gpu_queue_or_stream_id=(
                    f"{backend}:{int(region['stream_id'])}"
                    if region is not None
                    else f"{backend}:0"
                ),
                gpu_timestamp_status=(
                    str(region["status"]) if region is not None else "unavailable"
                ),
            )
        )
    gpu_available = bool(gpu_timing["available"])
    return GraphPipelineReport(
        schema_version=GRAPH_PIPELINE_SCHEMA_VERSION,
        selection_domain="post_optimization_execution_root",
        backend=backend,
        sequence=int(sequence),
        stage_count=len(stages),
        dispatch_count=sum(stage.dispatch_count for stage in stages),
        physical_dispatch_count=sum(stage.physical_dispatch_count for stage in stages),
        task_count=sum(len(stage.tasks) for stage in stages),
        bounded_dispatch_count=sum(len(stage.bounded_dispatches) for stage in stages),
        native_action_count=sum(stage.native_action_count for stage in stages),
        recordable_native_action_count=sum(
            stage.recordable_native_action_count for stage in stages
        ),
        opaque_native_action_count=sum(
            stage.opaque_native_action_count for stage in stages
        ),
        declared_temporary_bytes=sum(
            stage.declared_temporary_bytes for stage in stages
        ),
        host_submit_ns=int(host_submit_ns),
        gpu_duration_ns=(int(gpu_timing["duration_ns"]) if gpu_available else None),
        gpu_timestamp_scope=(
            "unavailable"
            if gpu_timing["status"] == "disabled_by_mode"
            else "whole_ticket"
        ),
        gpu_timestamp_exact=bool(gpu_timing["exact"]),
        gpu_measurement_path_changed=bool(gpu_timing["measurement_path_changed"]),
        gpu_queue_or_stream_id=f"{backend}:{int(gpu_timing['stream_id'])}",
        gpu_timestamp_status=str(gpu_timing["status"]),
        stages=tuple(stages),
    )
