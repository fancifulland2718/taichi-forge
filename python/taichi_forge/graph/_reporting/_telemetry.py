"""Submission telemetry storage, leases and per-region recorders."""

import os
import threading
import time
import numpy as np
from dataclasses import replace
from taichi_forge._lib import core as _ti_core
from taichi_forge.lang import impl, kernel_impl
from taichi_forge.lang._ndarray import Ndarray, ScalarNdarray
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.lang.util import to_numpy_type
from taichi_forge.types import ndarray_type
from taichi_forge.types.primitive_types import i32
from taichi_forge.graph._control_flow._control import _CompiledWhileGraphNode, _vulkan_compound_strategy_codes
from taichi_forge.graph._construction._dispatch import HostBoundedDispatchHandle, _backend_name
from ._pipeline_reports import (
    GraphSubmissionQueueTelemetry,
    GraphSubmissionRegionTelemetry,
    GraphSubmissionTelemetry,
    _materialize_graph_pipeline_report,
    _materialize_graph_submission_execution_telemetry,
)
from ._reports import GraphControlFlowInvocation, GraphControlFlowTrace
from taichi_forge.graph._execution._storage import _graph_slot_capacity


@kernel_impl.kernel
def _pack_structured_submission_telemetry(
    predicate: ndarray_type.ndarray(dtype=i32),
    counter: ndarray_type.ndarray(dtype=i32),
    status: ndarray_type.ndarray(dtype=i32),
    destination: ndarray_type.ndarray(dtype=i32, ndim=1),
    offset: i32,
):
    # Structured control accepts one scalar at any index rank. Keep all three
    # loads in the same task without flattening/copying the caller's arrays.
    destination[offset] = predicate[impl.static([0] * len(predicate.shape))]
    destination[offset + 1] = counter[impl.static([0] * len(counter.shape))]
    destination[offset + 2] = status[impl.static([0] * len(status.shape))]


@kernel_impl.kernel
def _pack_predicate_telemetry(
    predicate: ndarray_type.ndarray(dtype=i32),
    status: ndarray_type.ndarray(dtype=i32),
    destination: ndarray_type.ndarray(dtype=i32, ndim=1),
    offset: i32,
    begin: i32,
):
    destination[offset] = predicate[impl.static([0] * len(predicate.shape))]
    destination[offset + 2] = status[impl.static([0] * len(status.shape))]
    if begin:
        # Initialize both counter words. The gated body writes directly
        # into this ticket's final word, including across Vulkan chunks.
        destination[offset + 1] = 0
        destination[offset + 4] = 0


@kernel_impl.kernel
def _pack_bounded_pipeline_telemetry(
    extent_state: ndarray_type.ndarray(dtype=i32, ndim=1),
    destination: ndarray_type.ndarray(dtype=i32, ndim=1),
    offset: i32,
):
    # This is an opt-in ticket tail snapshot. Keep the two loads in one range
    # task so CUDA/Vulkan do not acquire a host-visible scalar or add separate
    # serial offloads to the payload Graph.
    for _ in range(1):
        destination[offset] = extent_state[0]
        destination[offset + 1] = extent_state[1]


def _queue_submission_snapshot():
    if impl.current_cfg().arch != _ti_core.Arch.vulkan:
        return None
    result = impl.get_runtime().prog._debug_vulkan_queue_submission_stats()
    if not result.get("supported", False):
        return None
    return {
        name: int(result[name])
        for name in (
            "queue_submit_calls",
            "submitted_command_buffers",
            "batched_queue_submit_calls",
            "batched_command_buffers",
        )
    }


def _queue_submission_delta(before, after):
    if before is None or after is None:
        return GraphSubmissionQueueTelemetry(
            available=False,
            scope="unavailable",
            exact=False,
            queue_submit_calls=0,
            submitted_command_buffers=0,
            batched_queue_submit_calls=0,
            batched_command_buffers=0,
        )
    return GraphSubmissionQueueTelemetry(
        available=True,
        scope="vulkan_device_transaction_window",
        # These counters are device-wide. The Graph transaction serializes the
        # runtime compute stream, but external graphics/interop producers may
        # still submit in the same host window, so do not overclaim attribution.
        exact=False,
        **{name: max(0, int(after[name]) - int(before[name])) for name in before},
    )


def _normalize_submission_telemetry_mode(telemetry, owner="Graph.submit()"):
    """Normalize the backwards-compatible submission telemetry contract."""

    if telemetry is False:
        return False
    if telemetry is True or telemetry == "timestamps":
        return "timestamps"
    if telemetry == "summary":
        return "summary"
    raise TaichiRuntimeError(
        f"{owner} telemetry must be False, True, 'summary', or 'timestamps'"
    )


def _structured_submission_metadata(node):
    arch = impl.current_cfg().arch
    backend = _backend_name(_ti_core.arch_name(arch))
    if arch == _ti_core.Arch.vulkan:
        chunk_sizes = tuple(
            min(node.compound_chunk_limit, node.max_iterations - offset)
            for offset in range(0, node.max_iterations, node.compound_chunk_limit)
        )
        strategy_codes = (
            _vulkan_compound_strategy_codes(
                len(chunk_sizes), node.vulkan_first_chunk_strategy
            )
            if chunk_sizes
            else ()
        )
        strategy_names = {
            1: "compact",
            2: "chained",
            3: "conditional",
            4: "coarse_conditional",
        }
        chunk_strategies = tuple(strategy_names[int(code)] for code in strategy_codes)
        lowering = "vulkan_compound_masked"
    elif arch == _ti_core.Arch.cuda:
        chunk_sizes = (node.max_iterations,) if node.max_iterations else ()
        lowering = node._cuda_control_lowering
        chunk_strategies = (lowering,) if node.max_iterations else ()
    else:
        chunk_sizes = (node.max_iterations,) if node.max_iterations else ()
        chunk_strategies = ("portable",) if node.max_iterations else ()
        lowering = "portable"
    return {
        "name": node.name,
        "path_id": node.region_path,
        "control_depth": node.control_depth,
        "repeated_by_parent": node._repeated_by_parent,
        "backend": backend,
        "lowering": lowering,
        "max_iterations": node.max_iterations,
        "chunk_sizes": chunk_sizes,
        "chunk_strategies": chunk_strategies,
        "has_status": node.status is not None,
    }


def _submission_telemetry_region_nodes(node):
    result = []

    def visit(current):
        if isinstance(current, _CompiledWhileGraphNode):
            result.append(current)
        for _, children in getattr(current, "_definition_children", ()):
            for child in children:
                visit(child)

    visit(node)
    return tuple(result)


class _GraphStructuredTelemetryState:
    def __init__(self, arena, slot, sequence, mode):
        self._arena = arena
        self._slot = slot
        self._sequence = sequence
        self._completion = None
        self._queue = None
        self._submission_statistics = None
        self._host_submit_ns = 0
        self._mode = mode
        self._result = None
        self._discarded = False
        self._released = False
        self._lock = threading.Lock()

    @property
    def sequence(self):
        return self._sequence

    @property
    def recorder(self):
        return self._slot["recorder"]

    def attach(self, completion, queue, host_submit_ns, submission_statistics):
        with self._lock:
            if self._released:
                raise TaichiRuntimeError(
                    "Cannot attach a completion to a released Graph telemetry slot"
                )
            # Keep the completed token as well: short CUDA submissions may be
            # retired by Program's opportunistic collection before Python
            # attaches this slot, but the token still owns the timing sample.
            self._completion = completion
            self._queue = queue
            self._submission_statistics = dict(submission_statistics)
            self._host_submit_ns = int(host_submit_ns)
            self._slot["completion_sequence"] = int(completion.sequence)
        return self

    def _wait_locked(self):
        completion = self._completion
        if completion is None:
            return
        if not completion.done():
            self._arena._record_wait()
            completion.wait()

    def materialize(self):
        release = False
        with self._lock:
            if self._result is not None:
                return self._result
            if self._released:
                raise TaichiRuntimeError("Graph submission telemetry was discarded")
            self._wait_locked()
            result = self._arena._read_slot(
                self._slot,
                self._queue,
                self._host_submit_ns,
                self._completion,
                self._submission_statistics,
                self._mode,
            )
            self._result = result
            self._released = True
            release = True
        if release:
            self._arena._release(self._slot, self)
        return result

    def discard(self):
        release = False
        with self._lock:
            if self._released:
                return
            completion = self._completion
            if completion is None or completion.done():
                self._released = True
                release = True
            else:
                self._discarded = True
        if release:
            self._arena._release(self._slot, self)

    def make_reusable(self):
        release = False
        with self._lock:
            if self._released:
                return
            self._wait_locked()
            if not self._discarded:
                self._result = self._arena._read_slot(
                    self._slot,
                    self._queue,
                    self._host_submit_ns,
                    self._completion,
                    self._submission_statistics,
                    self._mode,
                )
            self._released = True
            release = True
        if release:
            self._arena._release(self._slot, self)


class _GraphStructuredTelemetryRecorder:
    _VALUES_PER_PHASE = 3
    _VALUES_PER_REGION = 6

    def __init__(self, nodes, storage, bounded_sources=()):
        self._nodes = tuple(nodes)
        self._storage = storage
        self._bounded_sources = tuple(bounded_sources)
        self._metadata = [None] * len(self._nodes)
        self._host_started_ns = [0] * len(self._nodes)
        self._host_enqueue_ns = [0] * len(self._nodes)
        self._host_bounded_snapshots = {}
        self._gpu_timing_transaction = None

    @property
    def metadata(self):
        return tuple(self._metadata)

    @property
    def host_enqueue_ns(self):
        return tuple(self._host_enqueue_ns)

    def reset(self):
        self._metadata[:] = [None] * len(self._nodes)
        self._host_started_ns[:] = [0] * len(self._nodes)
        self._host_enqueue_ns[:] = [0] * len(self._nodes)
        self._host_bounded_snapshots.clear()
        self._gpu_timing_transaction = None

    def attach_gpu_timing(self, transaction):
        if self._gpu_timing_transaction is not None:
            raise TaichiRuntimeError(
                "Graph submission telemetry timing is already attached"
            )
        self._gpu_timing_transaction = transaction

    def detach_gpu_timing(self):
        self._gpu_timing_transaction = None

    @staticmethod
    def _control_value(context, name, role):
        value = context.runtime_args()[name]
        if (
            not isinstance(value, Ndarray)
            or value.element_shape
            or any(int(extent) != 1 for extent in value.shape)
            or str(value.dtype) != str(i32)
        ):
            raise TaichiRuntimeError(
                "Graph submission telemetry requires single-element scalar i32 ndarray "
                f"{role} resources"
            )
        return value

    def _capture(self, index, node, context, phase):
        predicate = self._control_value(context, node.predicate, "predicate")
        if node._predicate_submission:
            status = self._control_value(context, node.status, "status") if node.status is not None else predicate
            offset = index * self._VALUES_PER_REGION + phase * self._VALUES_PER_PHASE
            _pack_predicate_telemetry(predicate, status, self._storage, offset, int(phase == 0))
            return
        counter = self._control_value(context, node.counter, "counter")
        status = (
            self._control_value(context, node.status, "status")
            if node.status is not None
            else counter
        )
        offset = index * self._VALUES_PER_REGION + phase * self._VALUES_PER_PHASE
        _pack_structured_submission_telemetry(
            predicate, counter, status, self._storage, offset
        )

    def begin_region(self, index, node, context):
        self._host_started_ns[index] = time.perf_counter_ns()
        self._metadata[index] = _structured_submission_metadata(node)
        self._capture(index, node, context, 0)
        if self._gpu_timing_transaction is not None:
            self._gpu_timing_transaction._begin_gpu_region_timing(
                self._metadata[index]["path_id"]
            )

    def end_region(self, index, node, context):
        if self._gpu_timing_transaction is not None:
            self._gpu_timing_transaction._end_gpu_region_timing(
                self._metadata[index]["path_id"]
            )
        self._capture(index, node, context, 1)
        self._host_enqueue_ns[index] = (
            time.perf_counter_ns() - self._host_started_ns[index]
        )

    def capture_bounded(self, prepared_args, *, public_args=None):
        from taichi_forge.lang.device_extent import DeviceExtent

        device_index = 0
        base_offset = len(self._nodes) * self._VALUES_PER_REGION
        for source in self._bounded_sources:
            key = source["snapshot_key"]
            count_name = source["count_name"]
            # Public host counts retain their pre-clamp observation semantics.
            # Private, temporary, and derived bindings only exist in the
            # prepared invocation used by the executable.
            if public_args is not None and count_name in public_args:
                value = public_args[count_name]
            else:
                value = prepared_args[count_name]
            if source["count_source"] == "host_scalar":
                raw = HostBoundedDispatchHandle._host_count(value)
                self._host_bounded_snapshots[key] = {
                    "source_count": raw,
                    "overflow": raw < 0 or raw > source["capacity"],
                    "snapshot_status": "host_argument",
                }
                continue
            if not isinstance(value, DeviceExtent):
                raise TaichiRuntimeError(
                    "Graph pipeline telemetry requires DeviceExtent values for "
                    "device-count bounded dispatches"
                )
            value._validate_current()
            if value.capacity != source["capacity"]:
                raise TaichiRuntimeError(
                    "Graph pipeline telemetry extent capacity does not match "
                    "the compiled bounded dispatch"
                )
            _pack_bounded_pipeline_telemetry(
                value.state,
                self._storage,
                base_offset + device_index * 2,
            )
            device_index += 1

    def bounded_snapshots(self, values):
        result = dict(self._host_bounded_snapshots)
        device_index = 0
        base_offset = len(self._nodes) * self._VALUES_PER_REGION
        for source in self._bounded_sources:
            if source["count_source"] != "device_extent":
                continue
            offset = base_offset + device_index * 2
            result[source["snapshot_key"]] = {
                "source_count": int(values[offset]),
                "overflow": bool(values[offset + 1]),
                "snapshot_status": "ticket_device_snapshot",
            }
            device_index += 1
        return result


class _GraphStructuredTelemetryLease:
    def __init__(self, state):
        self._state = state
        self.recorder = state.recorder

    def attach(self, completion, queue, host_submit_ns, submission_statistics):
        if self._state is None:
            return None
        state = self._state.attach(
            completion, queue, host_submit_ns, submission_statistics
        )
        self._state = None
        return state

    def cancel(self):
        if self._state is not None:
            self._state.discard()
            self._state = None


class _GraphStructuredTelemetryArena:
    """Bounded opt-in device snapshots for asynchronous Graph submissions."""

    def __init__(self, nodes, pipeline_definition, capacity=None):
        self.nodes = tuple(nodes)
        self._pipeline_definition = pipeline_definition
        self._pipeline_definition_cache = None
        self._bounded_sources_cache = None
        self._snapshots_ready = False
        self.capacity = _graph_slot_capacity(
            capacity
            if capacity is not None
            else os.environ.get("TI_GRAPH_TELEMETRY_SLOTS", "4"),
            "TI_GRAPH_TELEMETRY_SLOTS",
        )
        self._slots = []
        self._next_sequence = 1
        self._allocations = 0
        self._reuses = 0
        self._waits = 0
        self._materializations = 0
        self._host_readback_bytes = 0
        self._lock = threading.Lock()

    def _resolve_pipeline_definition(self):
        if self._pipeline_definition_cache is None:
            self._pipeline_definition_cache = tuple(self._pipeline_definition())
        return self._pipeline_definition_cache

    def _bounded_sources(self):
        if self._bounded_sources_cache is None:
            sources = []
            seen = set()
            for stage in self._resolve_pipeline_definition():
                for item in stage["bounded_dispatches"]:
                    key = item["snapshot_key"]
                    if key in seen:
                        continue
                    seen.add(key)
                    sources.append(
                        {
                            "snapshot_key": key,
                            "count_source": item["count_source"],
                            "count_name": item["count_name"],
                            "capacity": item["capacity"],
                        }
                    )
            self._bounded_sources_cache = tuple(sources)
        return self._bounded_sources_cache

    def _new_slot(self):
        bounded_sources = self._bounded_sources()
        device_bounded_count = sum(
            item["count_source"] == "device_extent" for item in bounded_sources
        )
        value_count = (
            len(self.nodes) * _GraphStructuredTelemetryRecorder._VALUES_PER_REGION
            + device_bounded_count * 2
        )
        storage = ScalarNdarray(i32, (value_count,)) if value_count else None
        slot = {
            "storage": storage,
            "recorder": _GraphStructuredTelemetryRecorder(
                self.nodes, storage, bounded_sources
            ),
            "payload_bytes": value_count * np.dtype(np.int32).itemsize,
            "state": None,
            "completion_sequence": 0,
        }
        self._slots.append(slot)
        self._allocations += 1
        return slot

    def acquire(self, mode):
        while True:
            with self._lock:
                allocated = False
                slot = next(
                    (item for item in self._slots if item["state"] is None),
                    None,
                )
                if slot is None and len(self._slots) < self.capacity:
                    slot = self._new_slot()
                    allocated = True
                if slot is not None:
                    if not allocated:
                        self._reuses += 1
                    slot["recorder"].reset()
                    state = _GraphStructuredTelemetryState(
                        self, slot, self._next_sequence, mode
                    )
                    self._next_sequence += 1
                    slot["state"] = state
                    return _GraphStructuredTelemetryLease(state)
                oldest = min(
                    (item["state"] for item in self._slots),
                    key=lambda state: state.sequence,
                )
            oldest.make_reusable()

    def prepare(self, slots=1):
        """Materialize bounded storage and compile snapshot kernels only."""

        if isinstance(slots, bool) or not isinstance(slots, (int, np.integer)):
            raise TaichiRuntimeError(
                "Graph.prepare_telemetry() slots must be an integer"
            )
        slots = int(slots)
        if slots < 1 or slots > self.capacity:
            raise TaichiRuntimeError(
                "Graph.prepare_telemetry() slots must be between 1 and "
                f"{self.capacity}"
            )
        with self._lock:
            while len(self._slots) < slots:
                self._new_slot()
            destination = next(
                (
                    slot["storage"]
                    for slot in self._slots
                    if slot["storage"] is not None
                ),
                None,
            )

        if destination is not None:
            self.prepare_snapshots(destination)
        return self

    def prepare_snapshots(self, destination, arguments=None):
        # The transaction holds a shared lifecycle guard. A first compilation
        # can retire definitions and must finish before acquiring that guard.
        if self._snapshots_ready or destination is None:
            return
        sources = {}
        for node in self.nodes:
            if node._predicate_submission:
                node.prepare_counted_submission()
                names = (node.predicate, node.status or node.predicate)
            else:
                names = (node.predicate, node.counter, node.status or node.counter)
            if arguments is not None:
                inputs = tuple(arguments[name] for name in names)
            else:
                # Public prewarming has no live inputs. Use the declared
                # ranks, including mixed scalar and singleton controls.
                ranks = {
                    arg.name: arg.field_dim
                    for part in (node._condition, node._chunks.get(1))
                    for dispatch in getattr(part, "recording_dispatches", ())
                    for arg in dispatch.args
                    if arg.name in names
                }
                if not all(name in ranks for name in names):
                    return  # A provider can resolve these at first submit.
                for rank in ranks.values():
                    if rank not in sources:
                        sources[rank] = ScalarNdarray(i32, (1,) * rank)
                inputs = tuple(sources[ranks[name]] for name in names)
            if node._predicate_submission:
                _pack_predicate_telemetry._primal.ensure_compiled(*inputs, destination, 0, 1)
            else:
                _pack_structured_submission_telemetry._primal.ensure_compiled(*inputs, destination, 0)
        if any(item["count_source"] == "device_extent" for item in self._bounded_sources()):
            extent_state = ScalarNdarray(i32, (2,))
            _pack_bounded_pipeline_telemetry._primal.ensure_compiled(
                extent_state, destination, 0
            )
        self._snapshots_ready = True

    def _read_slot(
        self,
        slot,
        queue,
        host_submit_ns,
        completion,
        submission_statistics,
        mode,
    ):
        storage = slot["storage"]
        if storage is None:
            host = np.empty(shape=(0,), dtype=np.int32)
        else:
            host = np.empty(
                shape=storage.arr.total_shape(),
                dtype=to_numpy_type(storage.dtype),
            )
            impl.get_runtime().prog.copy_graph_observations_to_host(
                [storage.arr], [host]
            )
        values = host.reshape(-1)
        recorder = slot["recorder"]
        timing_requested = mode == "timestamps"
        gpu_region_timings = (
            completion._gpu_region_timings()
            if timing_requested and completion is not None
            else []
        )
        gpu_region_timings_by_path = {}
        for timing in gpu_region_timings:
            path_id = str(timing["path_id"])
            if path_id in gpu_region_timings_by_path:
                raise TaichiRuntimeError(
                    "Graph submission telemetry observed duplicate GPU region paths"
                )
            gpu_region_timings_by_path[path_id] = timing
        regions = []
        for index, metadata in enumerate(recorder.metadata):
            if metadata is None:
                raise TaichiRuntimeError(
                    "Graph submission telemetry region was not recorded"
                )
            offset = index * _GraphStructuredTelemetryRecorder._VALUES_PER_REGION
            initial_predicate, initial_counter, initial_status = (
                int(value) for value in values[offset : offset + 3]
            )
            final_predicate, final_counter, final_status = (
                int(value) for value in values[offset + 3 : offset + 6]
            )
            del initial_predicate
            logical = final_counter - initial_counter
            max_iterations = int(metadata["max_iterations"])
            if logical < 0 or logical > max_iterations:
                raise TaichiRuntimeError(
                    "Graph submission telemetry observed an iteration counter "
                    "outside the region budget"
                )
            chunk_sizes = tuple(int(value) for value in metadata["chunk_sizes"])
            chunk_strategies = tuple(metadata["chunk_strategies"])
            if metadata["lowering"] == "cuda_conditional_graph":
                chunk_sizes = (logical,) if logical else ()
                chunk_strategies = ("cuda_conditional_graph",) if logical else ()
            offset_iterations = 0
            active_chunks = 0
            skipped_chunks = 0
            for chunk_size, strategy in zip(chunk_sizes, chunk_strategies):
                if logical > offset_iterations:
                    active_chunks += 1
                elif strategy == "coarse_conditional":
                    skipped_chunks += 1
                offset_iterations += chunk_size
            gpu_region = gpu_region_timings_by_path.get(
                metadata["path_id"],
                {
                    "available": False,
                    "duration_ns": 0,
                    "exact": False,
                    "measurement_path_changed": False,
                    "stream_id": 0,
                    "status": (
                        "unavailable" if timing_requested else "disabled_by_mode"
                    ),
                },
            )
            gpu_region_available = bool(gpu_region["available"])
            control_depth = int(metadata["control_depth"])
            logical_invocations = 1
            if metadata["repeated_by_parent"]:
                parent_regions = tuple(
                    region
                    for region in regions
                    if metadata["path_id"].startswith(region.path_id + "/")
                    and region.control_depth == control_depth - 1
                )
                if len(parent_regions) != 1:
                    raise TaichiRuntimeError(
                        "Graph submission telemetry could not identify the "
                        "unique parent structured region"
                    )
                logical_invocations = parent_regions[0].logical_iterations
            regions.append(
                GraphSubmissionRegionTelemetry(
                    name=metadata["name"],
                    path_id=metadata["path_id"],
                    backend=metadata["backend"],
                    lowering=metadata["lowering"],
                    control_depth=control_depth,
                    max_iterations=max_iterations,
                    logical_invocations=logical_invocations,
                    logical_iterations=logical,
                    encoded_iterations=sum(chunk_sizes),
                    masked_iterations=sum(chunk_sizes) - logical,
                    chunk_sizes=chunk_sizes,
                    chunk_strategies=chunk_strategies,
                    active_chunk_count=active_chunks,
                    coarse_skipped_chunk_count=skipped_chunks,
                    initial_counter=initial_counter,
                    final_counter=final_counter,
                    terminal_predicate=final_predicate,
                    initial_status=(initial_status if metadata["has_status"] else None),
                    final_status=(final_status if metadata["has_status"] else None),
                    host_enqueue_ns=int(recorder.host_enqueue_ns[index]),
                    gpu_duration_ns=(
                        int(gpu_region["duration_ns"]) if gpu_region_available else None
                    ),
                    gpu_timestamp_exact=bool(gpu_region["exact"]),
                    gpu_measurement_path_changed=bool(
                        gpu_region["measurement_path_changed"]
                    ),
                    gpu_queue_or_stream_id=(
                        f"{metadata['backend']}:{int(gpu_region['stream_id'])}"
                    ),
                    gpu_timestamp_status=str(gpu_region["status"]),
                )
            )
        with self._lock:
            self._materializations += 1
            self._host_readback_bytes += int(host.nbytes)
        backend = (
            regions[0].backend
            if regions
            else _backend_name(_ti_core.arch_name(impl.current_cfg().arch))
        )
        gpu_timing = (
            completion._gpu_timing()
            if timing_requested and completion is not None
            else {
                "available": False,
                "duration_ns": 0,
                "exact": False,
                "measurement_path_changed": False,
                "stream_id": 0,
                "driver_owned_bytes": 0,
                "driver_owned_bytes_known": False,
                "status": ("unavailable" if timing_requested else "disabled_by_mode"),
            }
        )
        pipeline = _materialize_graph_pipeline_report(
            self._resolve_pipeline_definition(),
            backend=backend,
            sequence=int(slot["completion_sequence"]),
            host_submit_ns=int(host_submit_ns),
            gpu_timing=gpu_timing,
            gpu_region_timings=gpu_region_timings,
            bounded_snapshots=recorder.bounded_snapshots(values),
        )
        gpu_available = bool(gpu_timing["available"])
        execution = _materialize_graph_submission_execution_telemetry(
            backend=backend,
            regions=regions,
            queue=queue,
            submission_statistics=submission_statistics,
        )
        return GraphSubmissionTelemetry(
            schema_version=5,
            backend=backend,
            sequence=int(slot["completion_sequence"]),
            regions=tuple(regions),
            queue=queue,
            execution=execution,
            host_submit_ns=int(host_submit_ns),
            device_snapshot_bytes=int(host.nbytes),
            host_readback_bytes=int(host.nbytes),
            gpu_duration_ns=(int(gpu_timing["duration_ns"]) if gpu_available else None),
            gpu_timestamp_scope=("whole_ticket" if timing_requested else "unavailable"),
            gpu_timestamp_exact=bool(gpu_timing["exact"]),
            gpu_measurement_path_changed=bool(gpu_timing["measurement_path_changed"]),
            gpu_queue_or_stream_id=f"{backend}:{int(gpu_timing['stream_id'])}",
            gpu_timestamp_resource_bytes=int(gpu_timing["driver_owned_bytes"]),
            gpu_timestamp_resource_bytes_known=bool(
                gpu_timing["driver_owned_bytes_known"]
            ),
            gpu_timestamp_status=str(gpu_timing["status"]),
            pipeline=pipeline,
        )

    def _record_wait(self):
        with self._lock:
            self._waits += 1

    def _release(self, slot, state):
        with self._lock:
            if slot["state"] is state:
                slot["state"] = None

    @property
    def stats(self):
        with self._lock:
            return {
                "materialized": bool(self._slots),
                "capacity": self.capacity if self._slots else 0,
                "slots": len(self._slots),
                "reserved_bytes": sum(slot["payload_bytes"] for slot in self._slots),
                "allocations": self._allocations,
                "reuses": self._reuses,
                "waits": self._waits,
                "materializations": self._materializations,
                "host_readback_bytes": self._host_readback_bytes,
            }


class _ControlFlowTraceFrame:
    __slots__ = (
        "definition_path",
        "entry_index",
        "invocation_path",
        "node",
        "parent_iteration",
        "role_invocations",
        "iteration",
    )

    def __init__(
        self,
        node,
        *,
        definition_path,
        invocation_path,
        parent_iteration,
        entry_index,
    ):
        self.node = node
        self.definition_path = definition_path
        self.invocation_path = invocation_path
        self.parent_iteration = parent_iteration
        self.entry_index = entry_index
        self.iteration = None
        self.role_invocations = {}


class _ControlFlowTraceRecorder:
    """Run-local host trace; no instance is created for default Graph.run()."""

    schema_version = 1

    def __init__(self):
        self._frames = []
        self._entries = []

    @staticmethod
    def _relative_definition_path(parent, node):
        prefix = f"{parent.definition_path}/"
        if node.region_path.startswith(prefix):
            return node.region_path[len(prefix) :]
        return node.region_path

    def begin(self, node):
        definition_path = node.region_path
        parent_iteration = None
        if not self._frames:
            invocation_path = definition_path
        else:
            parent = self._frames[-1]
            relative = self._relative_definition_path(parent, node)
            role, separator, remainder = relative.partition("/")
            if isinstance(parent.node, _CompiledWhileGraphNode):
                if role == "body" and parent.iteration is not None:
                    parent_iteration = parent.iteration
                    prefix = f"{parent.invocation_path}[{parent.iteration}]/body"
                    invocation_path = f"{prefix}/{remainder}" if separator else prefix
                elif role == "condition":
                    call_index = parent.role_invocations.get(relative, 0)
                    parent.role_invocations[relative] = call_index + 1
                    prefix = f"{parent.invocation_path}/condition[{call_index}]"
                    invocation_path = f"{prefix}/{remainder}" if separator else prefix
                else:
                    invocation_path = f"{parent.invocation_path}/{relative}"
            else:
                invocation_path = f"{parent.invocation_path}/{relative}"
        entry_index = len(self._entries)
        self._entries.append(None)
        frame = _ControlFlowTraceFrame(
            node,
            definition_path=definition_path,
            invocation_path=invocation_path,
            parent_iteration=parent_iteration,
            entry_index=entry_index,
        )
        self._frames.append(frame)
        return frame

    def set_iteration(self, node, iteration):
        if not self._frames or self._frames[-1].node is not node:
            raise TaichiRuntimeError(
                "Graph control-flow trace iteration frame is inconsistent"
            )
        self._frames[-1].iteration = iteration

    def end(self, frame, report):
        if not self._frames or self._frames[-1] is not frame:
            raise TaichiRuntimeError("Graph control-flow trace frame is inconsistent")
        self._frames.pop()
        if report is None:
            raise TaichiRuntimeError(
                "Graph control-flow trace invocation did not produce a report"
            )
        dynamic_report = replace(report, region_path=frame.invocation_path)
        self._entries[frame.entry_index] = GraphControlFlowInvocation(
            sequence=frame.entry_index,
            definition_path=frame.definition_path,
            invocation_path=frame.invocation_path,
            parent_iteration=frame.parent_iteration,
            report=dynamic_report,
        )

    def abort(self, frame):
        if self._frames and self._frames[-1] is frame:
            self._frames.pop()

    def finish(self):
        if self._frames or any(entry is None for entry in self._entries):
            raise TaichiRuntimeError("Graph control-flow trace is incomplete")
        return GraphControlFlowTrace(
            schema_version=self.schema_version,
            invocations=tuple(self._entries),
        )
