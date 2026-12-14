"""Public runtime scheduling and observability APIs for Taichi Forge."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Optional

from taichi_forge._lib.utils import (
    configure_startup_profile as _configure_startup_profile,
    startup_profile_raw_snapshot,
)
from taichi_forge.lang import impl
from taichi_forge.lang.exception import TaichiRuntimeError

_RUNTIME_STATISTICS_SCHEMA_VERSION = 3


@dataclass(frozen=True)
class SubmissionStatistics:
    kernel_submissions: int
    graph_submissions: int
    graph_backend_submissions: int
    backend_graph_launches: int
    native_submissions: int
    failed_submissions: int


@dataclass(frozen=True)
class SynchronizationStatistics:
    program_syncs: int
    program_sync_wait_ns: int
    completion_polls: int
    completion_waits: int
    completion_wait_ns: int
    backend_waits: Optional[int]
    backend_wait_ns: Optional[int]
    backend_lock_samples: Optional[int]
    backend_lock_contentions: Optional[int]
    backend_lock_sampled_wait_ns: Optional[int]


@dataclass(frozen=True)
class HostAllocatorStatistics:
    requested_live_bytes: Optional[int]
    peak_requested_live_bytes: Optional[int]
    reserved_bytes: Optional[int]
    committed_bytes: Optional[int]
    capacity_bytes: Optional[int]
    used_bytes: Optional[int]
    available_bytes: Optional[int]
    alignment_waste_bytes: Optional[int]
    unreclaimed_released_bytes: Optional[int]
    wasted_bytes: Optional[int]
    chunk_count: Optional[int]
    slab_chunk_count: Optional[int]
    large_chunk_count: Optional[int]
    exclusive_chunk_count: Optional[int]
    peak_reserved_bytes: Optional[int]
    peak_used_bytes: Optional[int]
    peak_wasted_bytes: Optional[int]
    peak_chunk_count: Optional[int]


@dataclass(frozen=True)
class MemoryStatistics:
    live_resources: int
    retiring_resources: int
    inflight_resources: int
    host_allocator: HostAllocatorStatistics
    host_requested_live_bytes: Optional[int]
    host_raw_bytes: Optional[int]
    host_capacity_bytes: Optional[int]
    device_requested_live_bytes: Optional[int]
    device_raw_bytes: Optional[int]
    device_cached_bytes: Optional[int]
    cuda_mempool_reserved_bytes: Optional[int]
    cuda_mempool_used_bytes: Optional[int]


@dataclass(frozen=True)
class TransferStatistics:
    host_to_device_bytes: int
    device_to_host_bytes: int
    device_to_device_bytes: int
    cuda_vulkan_direct_bytes: int
    cuda_vulkan_fallback_bytes: int


@dataclass(frozen=True)
class GraphStatistics:
    captures: int
    recaptures: int
    replays: int
    ordinary_fallbacks: int
    replay_slot_saturation_fallbacks: int


@dataclass(frozen=True)
class DisplayStatistics:
    accepted_frames: int
    submitted_frames: int
    dropped_frames: int
    accepted_frame_bytes: int


@dataclass(frozen=True)
class RuntimeFault:
    backend: str
    backend_code: int
    sequence: int
    operation: str
    message: str


@dataclass(frozen=True)
class FaultStatistics:
    state: str
    first_fatal_faults: int
    rejected_submissions: int
    first_fault: Optional[RuntimeFault]


@dataclass(frozen=True)
class TraceStatistics:
    recorded_events: int
    dropped_events: int


@dataclass(frozen=True)
class RuntimeStatistics:
    schema_version: int
    backend: str
    program_domain: int
    submission: SubmissionStatistics
    synchronization: SynchronizationStatistics
    memory: MemoryStatistics
    transfer: TransferStatistics
    graph: GraphStatistics
    display: DisplayStatistics
    fault: FaultStatistics
    trace: TraceStatistics


@dataclass(frozen=True)
class RuntimeCapabilities:
    schema_version: int
    backend: str
    program_domain: Optional[int]
    statistics: bool
    statistics_schema_version: Optional[int]
    bounded_trace: bool
    trace_schema_version: Optional[int]
    chrome_trace_export: bool
    backend_wait_telemetry: bool
    backend_lock_telemetry: bool
    device_memory_telemetry: bool
    cuda_mempool_telemetry: bool


@dataclass(frozen=True)
class StartupProfileEvent:
    name: str
    offset_ns: int


@dataclass(frozen=True)
class StartupProfilePhase:
    name: str
    begin_ns: int
    end_ns: int
    duration_ns: int


@dataclass(frozen=True)
class StartupProfile:
    schema_version: int
    enabled: bool
    elapsed_ns: int
    events: tuple
    phases: tuple


@dataclass(frozen=True)
class RuntimeTraceSession:
    program_domain: int
    session: int
    enabled: bool
    max_threads: int
    events_per_thread: int
    event_capacity: int
    allocated_bytes: int
    recorded_events: int
    dropped_events: int


def _require_program(operation: str):
    prog = impl.get_runtime().prog
    if prog is None:
        raise TaichiRuntimeError(f"ti.runtime.{operation}() requires ti.init()")
    return prog


def _require_program_method(prog, name: str, operation: str):
    method = getattr(prog, name, None)
    if method is None:
        raise TaichiRuntimeError(
            f"ti.runtime.{operation}() is unavailable in the installed native "
            "runtime; install matching taichi-forge and taichi-forge-runtime "
            "packages"
        )
    return method


def _runtime_fault(raw):
    if raw is None:
        return None
    return RuntimeFault(
        backend=raw["backend"],
        backend_code=raw["backend_code"],
        sequence=raw["sequence"],
        operation=raw["operation"],
        message=raw["message"],
    )


def _statistics_from_raw(raw) -> RuntimeStatistics:
    schema_version = raw.get("schema_version")
    if schema_version != _RUNTIME_STATISTICS_SCHEMA_VERSION:
        raise TaichiRuntimeError(
            "unsupported runtime statistics schema "
            f"{schema_version!r}; expected "
            f"{_RUNTIME_STATISTICS_SCHEMA_VERSION}. Install matching "
            "taichi-forge and taichi-forge-runtime packages"
        )
    return RuntimeStatistics(
        schema_version=schema_version,
        backend=raw["backend"],
        program_domain=raw["program_domain"],
        submission=SubmissionStatistics(**raw["submission"]),
        synchronization=SynchronizationStatistics(**raw["synchronization"]),
        memory=MemoryStatistics(
            live_resources=raw["memory"]["live_resources"],
            retiring_resources=raw["memory"]["retiring_resources"],
            inflight_resources=raw["memory"]["inflight_resources"],
            host_allocator=HostAllocatorStatistics(
                **raw["memory"]["host_allocator"]
            ),
            host_requested_live_bytes=raw["memory"][
                "host_requested_live_bytes"
            ],
            host_raw_bytes=raw["memory"]["host_raw_bytes"],
            host_capacity_bytes=raw["memory"]["host_capacity_bytes"],
            device_requested_live_bytes=raw["memory"][
                "device_requested_live_bytes"
            ],
            device_raw_bytes=raw["memory"]["device_raw_bytes"],
            device_cached_bytes=raw["memory"]["device_cached_bytes"],
            cuda_mempool_reserved_bytes=raw["memory"][
                "cuda_mempool_reserved_bytes"
            ],
            cuda_mempool_used_bytes=raw["memory"][
                "cuda_mempool_used_bytes"
            ],
        ),
        transfer=TransferStatistics(**raw["transfer"]),
        graph=GraphStatistics(**raw["graph"]),
        display=DisplayStatistics(**raw["display"]),
        fault=FaultStatistics(
            state=raw["fault"]["state"],
            first_fatal_faults=raw["fault"]["first_fatal_faults"],
            rejected_submissions=raw["fault"]["rejected_submissions"],
            first_fault=_runtime_fault(raw["fault"]["first_fault"]),
        ),
        trace=TraceStatistics(**raw["trace"]),
    )


def _trace_session_from_raw(raw) -> RuntimeTraceSession:
    return RuntimeTraceSession(**raw)


def fault_snapshot() -> FaultStatistics:
    """Read immutable first-fault state without device access or submission admission."""
    prog = _require_program("fault_snapshot")
    raw = _require_program_method(prog, "_runtime_fault_snapshot", "fault_snapshot")()
    return FaultStatistics(
        state=raw["state"], first_fatal_faults=raw["first_fatal_faults"],
        rejected_submissions=raw["rejected_submissions"], first_fault=_runtime_fault(raw["first_fault"]),
    )


def trace_tag(text: str) -> int:
    """Return a compact correlation hint for a dispatch label or specialization."""
    if not text:
        return 0
    value = 2166136261
    for byte in text.encode("utf-8"):
        value = ((value ^ byte) * 16777619) & 0xFFFFFFFF
    return value


def _task_facts(task, include_sensitive):
    identity = task.task_id
    key = identity[3:].rsplit(":", 2)[0] if identity.startswith("tf:") else ""
    result = {
        "specialization_tag": trace_tag(key),
        "task_index": task.task_index,
        "task_type": task.task_type,
        "backend": task.backend,
        "static_shared_bytes": task.static_shared_bytes,
        "thread_local_bytes": task.thread_local_bytes,
    }
    if hasattr(task, "dispatch_index"):
        result["dispatch_index"] = task.dispatch_index
        result["label_tag"] = trace_tag(task.dispatch_label)
    if include_sensitive:
        result.update(task_id=identity, name=task.task_name, logical_task_id=task.logical_task_id)
        if hasattr(task, "dispatch_label"):
            result["label"] = task.dispatch_label
    return result


def diagnostic_report(*, tasks=(), ticket=None, error=None, collect_profiler=False, include_sensitive=False):
    """Return a JSON-ready snapshot for sharing. Does not compile or launch tasks.

    Pass a previously obtained kernel or Graph task_manifest. Only explicit
    collect_profiler may wait. A faulted program skips device queries.
    A JIT submission ticket supplies its own domain and sequence without a
    poll. Task manifests supplied by the caller are static evidence only.
    """
    from taichi_forge._lib import core
    from taichi_forge.profiler import kernel_profiler_summary, query_cpu_scheduler_telemetry
    from taichi_forge_runtime._diagnostics import fault_facts, file_facts, runtime_report

    prog = _require_program("diagnostic_report")
    fault = fault_snapshot()
    backend = core.arch_name(impl.current_cfg().arch)
    result = runtime_report(backend, fault, include_sensitive=include_sensitive, error=error)
    domain, sequence = prog._runtime_sequence_snapshot()
    result.update(
        mode="jit",
        program_domain=domain,
        last_allocated_sequence=sequence,
        version=core.get_version_string(),
        build_commit=core.get_commit_hash(),
        llvm=core.get_llvm_target_support(),
        extension_file=file_facts(core.__file__),
        debug=impl.current_cfg().debug,
        profiler_config=prog._kernel_profiler_config(),
        compilation_seconds=prog.get_total_compilation_time(),
        trace=prog._runtime_trace_snapshot(),
        tasks=[_task_facts(task, include_sensitive) for task in tasks],
    )

    def unavailable(key, reason):
        result["unavailable"].append(key)
        result["unavailable_reasons"][key] = reason

    if ticket is not None:
        from taichi_forge.graph import SubmissionTicket

        if isinstance(ticket, SubmissionTicket):
            result["ticket"] = dict(program_domain=ticket.program_domain, sequence=ticket.sequence,
                                    same_program=ticket.program_domain == domain, origin_confirmed=False)
        else:
            unavailable("ticket", "not_a_jit_submission_ticket")
    result["task_evidence"] = "caller_supplied_static_manifest" if result["tasks"] else "none"

    def check_fault(snapshot, remaining):
        if snapshot.state == "healthy":
            return False
        result["fault"] = fault_facts(snapshot, include_sensitive)
        for key in remaining:
            unavailable(key, "runtime_faulted")
        return True

    if check_fault(fault, ("statistics", "device_capabilities", "completions", "profiler")):
        return result
    if collect_profiler:
        try:
            result["profiler"] = kernel_profiler_summary(include_names=include_sensitive)
        except Exception as exc:
            # Never mask the workload exception. The requested wait can be
            # the first observation of a fatal backend error.
            unavailable("profiler", "collection_failed")
            result["profiler_error"] = {"type": type(exc).__name__}
            if include_sensitive:
                result["profiler_error"]["message"] = str(exc)
        if check_fault(fault_snapshot(), ("statistics", "device_capabilities", "completions")):
            return result

    if backend in ("x64", "arm64"):
        try:
            result["cpu_scheduler"] = query_cpu_scheduler_telemetry()
        except (AttributeError, RuntimeError) as exc:
            unavailable("cpu_scheduler", type(exc).__name__)
            if check_fault(fault_snapshot(), ("statistics", "completions")):
                return result
    try:
        if backend == "vulkan":
            import json

            data = json.loads(prog._vulkan_runtime_diagnostics()["device_json"])
            from taichi_forge.tools.vulkan_diagnostics import _primitive_policy

            keys = (
                "device_name", "vendor_id", "device_id", "api_version", "driver_version",
                "subgroup_size", "compute_full_subgroups", "max_shared_memory_bytes",
                "selected_device_index", "selection_reason",
            )
            result["vulkan_primitive_policy"] = _primitive_policy(data)
            result["device_capabilities"] = {key: data.get(key) for key in keys}
            caps = prog.get_device_caps()
            for key in ("spirv_version", "spirv_has_float64", "spirv_has_int64"):
                result["device_capabilities"][key] = caps.get(key)
        elif backend == "cuda":
            result["device_capabilities"] = prog._cuda_device_identity()
    except (AttributeError, RuntimeError, ValueError, KeyError, OSError, TypeError) as exc:
        result.pop("device_capabilities", None)
        unavailable("device_capabilities", type(exc).__name__)
        if check_fault(fault_snapshot(), ("statistics", "completions")):
            return result
    try:
        snapshot = prog._runtime_statistics_snapshot()
        # The separate immutable fault snapshot above controls redaction.
        snapshot.pop("fault", None)
        result["statistics"] = snapshot
    except (AttributeError, RuntimeError) as exc:
        unavailable("statistics", type(exc).__name__)
        if check_fault(fault_snapshot(), ("completions",)):
            return result
    try:
        counts = prog._debug_runtime_completion_stats()
        result["completions"] = {
            key: value for key, value in counts.items()
            if key in ("active", "pending", "failed") or key.startswith("cuda_completion_events_")
        }
    except (AttributeError, RuntimeError) as exc:
        unavailable("completions", type(exc).__name__)
        check_fault(fault_snapshot(), ())
    return result


def submit_pending() -> bool:
    """Offer pending eager Vulkan compute work to the queue before host work.

    Returns True if this call submitted a recorded command list. CPU and
    CUDA return False. If there is no pending list, or another submission
    owns the batch, it returns False. Use ti.sync() or the operation's
    ticket for completion.
    """
    return impl.get_runtime().try_submit_pending()


def stats() -> RuntimeStatistics:
    """Return an immutable snapshot for the active Program generation."""
    prog = _require_program("stats")
    snapshot = _require_program_method(
        prog, "_runtime_statistics_snapshot", "stats"
    )()
    return _statistics_from_raw(snapshot)


def capabilities() -> RuntimeCapabilities:
    """Describe runtime observability supported by the active Program."""
    prog = _require_program("capabilities")
    snapshot_method = getattr(prog, "_runtime_statistics_snapshot", None)
    if snapshot_method is None:
        return RuntimeCapabilities(
            schema_version=1,
            backend=str(impl.current_cfg().arch),
            program_domain=None,
            statistics=False,
            statistics_schema_version=None,
            bounded_trace=False,
            trace_schema_version=None,
            chrome_trace_export=False,
            backend_wait_telemetry=False,
            backend_lock_telemetry=False,
            device_memory_telemetry=False,
            cuda_mempool_telemetry=False,
        )

    raw = snapshot_method()
    synchronization = raw["synchronization"]
    memory = raw["memory"]
    trace_methods = (
        "_runtime_trace_start",
        "_runtime_trace_stop",
        "_runtime_trace_snapshot",
        "_runtime_trace_export",
    )
    bounded_trace = all(getattr(prog, name, None) is not None for name in trace_methods)
    statistics_schema_version = raw.get("schema_version")
    return RuntimeCapabilities(
        schema_version=1,
        backend=raw["backend"],
        program_domain=raw["program_domain"],
        statistics=(
            statistics_schema_version == _RUNTIME_STATISTICS_SCHEMA_VERSION
        ),
        statistics_schema_version=statistics_schema_version,
        bounded_trace=bounded_trace,
        trace_schema_version=1 if bounded_trace else None,
        chrome_trace_export=bounded_trace,
        backend_wait_telemetry=synchronization["backend_waits"] is not None,
        backend_lock_telemetry=(
            synchronization["backend_lock_samples"] is not None
        ),
        device_memory_telemetry=memory["device_raw_bytes"] is not None,
        cuda_mempool_telemetry=(
            memory["cuda_mempool_reserved_bytes"] is not None
        ),
    )


def configure_startup_profile(enabled=True, *, clear=False):
    """Enable or disable import/init profiling outside execution hot paths.

    Enabling here can profile subsequent ``ti.init()`` calls. Set
    ``TI_STARTUP_PROFILE=1`` before importing :mod:`taichi_forge` when native
    loader and Python import attribution is also required.
    """

    return _configure_startup_profile(enabled, clear=clear)


def startup_profile(*, clear=False) -> StartupProfile:
    """Return import and ``ti.init()`` checkpoints without requiring a Program."""

    raw = startup_profile_raw_snapshot(clear=clear)
    events = tuple(
        StartupProfileEvent(name=name, offset_ns=int(offset_ns))
        for name, offset_ns in raw["events"]
    )
    pending = {}
    phases = []
    for event in events:
        if event.name.endswith(".begin"):
            pending.setdefault(event.name[:-6], []).append(event.offset_ns)
        elif event.name.endswith(".end"):
            name = event.name[:-4]
            starts = pending.get(name)
            if starts:
                begin_ns = starts.pop()
                phases.append(
                    StartupProfilePhase(
                        name=name,
                        begin_ns=begin_ns,
                        end_ns=event.offset_ns,
                        duration_ns=max(0, event.offset_ns - begin_ns),
                    )
                )
    return StartupProfile(
        schema_version=1,
        enabled=bool(raw["enabled"]),
        elapsed_ns=int(raw["elapsed_ns"]),
        events=events,
        phases=tuple(phases),
    )


_active_trace_lock = threading.Lock()
_active_trace = None


class RuntimeTrace:
    """One-shot context manager for a bounded Program runtime trace."""

    def __init__(
        self,
        path,
        *,
        max_threads: int = 16,
        events_per_thread: int = 4096,
    ) -> None:
        self.path = os.fsdecode(os.fspath(path))
        self.max_threads = max_threads
        self.events_per_thread = events_per_thread
        self.started: Optional[RuntimeTraceSession] = None
        self.summary: Optional[RuntimeTraceSession] = None
        self.exported = False
        self._prog = None
        self._entered = False
        self._finished = False

    def __enter__(self) -> "RuntimeTrace":
        global _active_trace
        if self._entered or self._finished:
            raise TaichiRuntimeError("a RuntimeTrace context is one-shot")
        prog = _require_program("trace")
        start = _require_program_method(prog, "_runtime_trace_start", "trace")
        with _active_trace_lock:
            if _active_trace is not None:
                raise TaichiRuntimeError(
                    "nested or concurrent runtime traces are unsupported"
                )
            raw = start(self.max_threads, self.events_per_thread)
            try:
                started = _trace_session_from_raw(raw)
            except BaseException:
                stop = getattr(prog, "_runtime_trace_stop", None)
                if stop is not None:
                    try:
                        stop()
                    except BaseException:
                        pass
                raise
            _active_trace = self
        self._prog = prog
        self.started = started
        self._entered = True
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        global _active_trace
        cleanup_error = None
        try:
            stop = _require_program_method(
                self._prog, "_runtime_trace_stop", "trace"
            )
            export = _require_program_method(
                self._prog, "_runtime_trace_export", "trace"
            )
            self.summary = _trace_session_from_raw(stop())
            self.exported = bool(export(self.path))
            if not self.exported:
                raise TaichiRuntimeError(
                    f"unable to export runtime trace to {self.path!r}"
                )
        except BaseException as error:  # Preserve an active workload error.
            cleanup_error = error
        finally:
            with _active_trace_lock:
                if _active_trace is self:
                    _active_trace = None
            self._entered = False
            self._finished = True

        if cleanup_error is not None:
            if exc is not None:
                add_note = getattr(exc, "add_note", None)
                if add_note is not None:
                    add_note(f"runtime trace cleanup also failed: {cleanup_error}")
                return False
            raise cleanup_error
        return False


def trace(
    path,
    *,
    max_threads: int = 16,
    events_per_thread: int = 4096,
) -> RuntimeTrace:
    """Create a bounded runtime trace context for the active Program."""
    return RuntimeTrace(
        path,
        max_threads=max_threads,
        events_per_thread=events_per_thread,
    )


__all__ = [
    "DisplayStatistics",
    "FaultStatistics",
    "GraphStatistics",
    "HostAllocatorStatistics",
    "MemoryStatistics",
    "RuntimeCapabilities",
    "RuntimeFault",
    "RuntimeStatistics",
    "RuntimeTrace",
    "RuntimeTraceSession",
    "StartupProfile",
    "StartupProfileEvent",
    "StartupProfilePhase",
    "SubmissionStatistics",
    "SynchronizationStatistics",
    "TraceStatistics",
    "TransferStatistics",
    "capabilities",
    "diagnostic_report",
    "trace_tag",
    "configure_startup_profile",
    "fault_snapshot",
    "stats",
    "startup_profile",
    "submit_pending",
    "trace",
]
