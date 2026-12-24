"""Structured control and dynamic work capability queries."""

import os
from taichi_forge._lib import core as _ti_core
from taichi_forge._contracts import DYNAMIC_WORK_SCHEMA_VERSION, STRUCTURED_CONTROL_SCHEMA_VERSION
from taichi_forge.lang import impl
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.graph._construction._dispatch import _backend_name, _cuda_nested_device_update_available, bounded_dispatch_capabilities
from taichi_forge.graph._execution._observations import _observation_readback_mode

_CUDA_NESTED_DEVICE_UPDATE_ROUTE = "cuda_device_node_update"

_CUDA_NESTED_MASKED_ROUTE = "cuda_masked_bounded_graph"

_CUDA_NESTED_CONDITIONAL_ROUTE = "cuda_conditional_nested_graph"


def _cuda_structured_control_routes(capabilities=None):
    """Return available CUDA control routes in ordinary auto-policy order."""

    if capabilities is None:
        capabilities = dict(_ti_core.cuda_conditional_graph_capabilities())
    exact = bool(
        capabilities.get(
            "general_graph_exact_control_available",
            capabilities.get("driver_version_eligible", False)
            and capabilities.get("conditional_graph_symbols_loaded", False)
            and capabilities.get("general_device_setter_lowering_compiled", False),
        )
    )
    masked = bool(capabilities.get("internal_masked_graph_available", False))
    return (
        *(("cuda_conditional_graph",) if exact else ()),
        *(("cuda_masked_bounded_graph",) if masked else ()),
    )


def _cuda_structured_control_lowering(capabilities=None, requested_recipe=None):
    """Select one stable CUDA control route for a compiled Graph node."""

    routes = _cuda_structured_control_routes(capabilities)
    requested = "auto" if requested_recipe is None else requested_recipe
    if requested in (
        "cuda_nested_device_update",
        "cuda_nested_masked_bounded",
        "cuda_nested_conditional",
    ):
        requested = "auto"
    if requested != "auto":
        if requested not in routes:
            raise TaichiRuntimeError(
                f"requested internal structured-control recipe {requested!r} "
                "is unavailable on this CUDA runtime"
            )
        return requested
    if (
        os.environ.get("TI_GRAPH_CUDA_FORCE_MASKED_CONTROL", "0") == "1"
        and "cuda_masked_bounded_graph" in routes
    ):
        return "cuda_masked_bounded_graph"
    if routes:
        return routes[0]
    return None


def _cuda_nested_structured_control_routes():
    """Return independently deployable depth-2 routes, preserving auto order."""

    device_update = _cuda_nested_device_update_available()
    flat_capabilities = dict(_ti_core.cuda_conditional_graph_capabilities())
    masked = bool(flat_capabilities.get("internal_masked_graph_available", False))
    return (
        *((_CUDA_NESTED_DEVICE_UPDATE_ROUTE,) if device_update else ()),
        *((_CUDA_NESTED_MASKED_ROUTE,) if masked else ()),
        *(
            (_CUDA_NESTED_CONDITIONAL_ROUTE,)
            if flat_capabilities.get("nested_conditional_graph_available", False)
            else ()
        ),
    )


def _cuda_nested_structured_control_lowering(requested_recipe=None):
    """Freeze one depth-2 CUDA physical route during Graph construction."""

    routes = _cuda_nested_structured_control_routes()
    requested = "auto" if requested_recipe is None else requested_recipe
    explicit = {
        "cuda_nested_device_update": _CUDA_NESTED_DEVICE_UPDATE_ROUTE,
        "cuda_nested_masked_bounded": _CUDA_NESTED_MASKED_ROUTE,
        "cuda_nested_conditional": _CUDA_NESTED_CONDITIONAL_ROUTE,
        # Preserve the older internal masked override for nested Graphs built
        # under the flat-control worker overlay.
        "cuda_masked_bounded_graph": _CUDA_NESTED_MASKED_ROUTE,
    }.get(requested)
    if explicit is not None:
        if explicit not in routes:
            raise TaichiRuntimeError(
                f"requested internal nested structured-control recipe "
                f"{requested!r} is unavailable on this CUDA runtime"
            )
        return explicit
    if (
        os.environ.get("TI_GRAPH_CUDA_FORCE_MASKED_CONTROL", "0") == "1"
        and _CUDA_NESTED_MASKED_ROUTE in routes
    ):
        return _CUDA_NESTED_MASKED_ROUTE
    legacy_routes = tuple(
        route for route in routes if route != _CUDA_NESTED_CONDITIONAL_ROUTE
    )
    if legacy_routes:
        return legacy_routes[0]
    # The legacy nested runtime always attempted its masked fallback when the
    # setup probe could not establish exact device update. Keep that runtime
    # behavior for ordinary auto Graphs; strict CompileIQ eligibility below
    # only advertises independently reported routes.
    return _CUDA_NESTED_MASKED_ROUTE


def structured_control_capabilities():
    """Return the qualified structured-control lowering for this runtime.

    Schema v4 separates compilation, backend qualification, and the complete
    Graph runtime path. Vulkan bounded while regions expose chained and compact
    indirect masking plus bounded asynchronous chunk replay. Automatic
    lowering uses compact masking for the first chunk and, when qualified,
    coarse conditional rendering for later chunks. Vulkan native-required
    while sequences support one asynchronous compound transaction with
    bounded pre-enqueued chunks; branch regions and exact dynamic termination
    remain separate capabilities.
    """
    arch = impl.current_cfg().arch
    backend = _backend_name(_ti_core.arch_name(arch))
    cuda = None
    native = False
    branch_native = False
    structured_submit = False
    primitive = "none"
    rhi_primitive_compiled = False
    rhi_primitive_qualified = False
    runtime_path_compiled = False
    runtime_path_qualified = False
    skip_strategy = "none"
    stops_command_issue_after_exit = False
    exact_dynamic_termination = False
    max_encoded_dispatches = 0
    chunked_runtime_qualified = False
    chunk_iteration_limit = 0
    replay_slot_count = 0
    structured_submit_reason = "native_structured_submission_unavailable"
    compound_structured_submit = False
    compound_max_chunks_per_region = 0
    compound_max_iterations_per_region = 0
    compound_terminal_observation = "unavailable"
    queue_submit_coalescing = False
    compound_per_region_chunk_size = False
    compound_chunk_size_limit = 0
    compound_first_chunk_strategies = ()
    compound_default_first_chunk_strategy = "unavailable"
    submission_ticket_region_telemetry = False
    submission_ticket_queue_telemetry = "unavailable"
    submission_ticket_gpu_timestamps = "unavailable"
    conditional_rendering_available = False
    conditional_rendering_qualified = False
    coarse_conditional_available = False
    coarse_conditional_qualified = False
    compound_tail_strategy = "none"
    queue_submit_policy = "backend_default"
    parallel_indirect_dispatch = False
    parallel_indirect_dispatch_reason = "native_vulkan_graph_replay_unavailable"
    compound_single_preparation = False
    structured_barrier_policy = "unavailable"
    nested_native_compiled = bool(
        (
            arch == _ti_core.Arch.cuda
            and hasattr(
                _ti_core.CompiledGraph,
                "jit_submit_bounded_cuda_nested_sequence_cached",
            )
        )
        or (
            arch == _ti_core.Arch.vulkan
            and hasattr(
                _ti_core.CompiledGraph,
                "jit_run_bounded_vulkan_nested_sequence_cached",
            )
        )
    )
    nested_native = False
    nested_cuda_device_update_candidate = False
    nested_cuda_device_update_qualified = False
    nested_cuda_device_update_forced_off = False
    nested_async_route = "unavailable"
    if arch == _ti_core.Arch.cuda:
        cuda = dict(_ti_core.cuda_conditional_graph_capabilities())
        exact_compiled = bool(
            cuda.get("general_device_setter_lowering_compiled", False)
        )
        masked_compiled = bool(cuda.get("internal_masked_latch_compiled", False))
        exact_native = bool(
            cuda.get(
                "general_graph_exact_control_available",
                cuda.get("driver_version_eligible", False)
                and cuda.get("conditional_graph_symbols_loaded", False)
                and exact_compiled,
            )
        )
        masked_native = bool(cuda.get("internal_masked_graph_available", False))
        native = exact_native or masked_native
        primitive = (
            _cuda_structured_control_lowering(cuda) or "none" if native else "none"
        )
        using_exact = primitive == "cuda_conditional_graph"
        rhi_primitive_compiled = exact_compiled or masked_compiled
        rhi_primitive_qualified = native
        runtime_path_compiled = rhi_primitive_compiled
        runtime_path_qualified = native
        branch_native = native
        structured_submit = native
        compound_structured_submit = native
        compound_terminal_observation = "submission_ticket" if native else "unavailable"
        submission_ticket_region_telemetry = native
        submission_ticket_gpu_timestamps = (
            "opt_in_whole_ticket_and_region" if native else "unavailable"
        )
        structured_submit_reason = (
            "none" if native else "cuda_device_control_unavailable"
        )
        skip_strategy = primitive
        stops_command_issue_after_exit = using_exact
        exact_dynamic_termination = using_exact
        max_encoded_dispatches = None if primitive == "cuda_masked_bounded_graph" else 0
        nested_native = bool(native and nested_native_compiled)
        nested_cuda_device_update_forced_off = (
            os.environ.get("TI_GRAPH_CUDA_FORCE_MASKED_CONTROL", "0") == "1"
        )
        nested_update = dict(_ti_core.cuda_bounded_dispatch_capabilities())
        nested_cuda_device_update_candidate = bool(
            not nested_cuda_device_update_forced_off
            and nested_update.get("driver_version_eligible", False)
            and nested_update.get("required_symbols_loaded", False)
            and nested_update.get("device_update_ptx_compiled", False)
        )
        nested_cuda_device_update_qualified = bool(
            nested_cuda_device_update_candidate
            and nested_update.get("setup_probe_passed", False)
        )
        if nested_native:
            if nested_cuda_device_update_qualified:
                nested_async_route = "cuda_device_node_update"
            elif nested_cuda_device_update_candidate:
                nested_async_route = (
                    "cuda_device_node_update_probe_then_masked_fallback"
                )
            else:
                nested_async_route = "cuda_masked_bounded_graph"
        if native:
            reason = "none"
        elif not exact_compiled and not masked_compiled:
            reason = "cuda_device_control_lowering_not_compiled"
        elif not cuda.get("ordinary_graph_symbols_loaded", False):
            reason = "cuda_graph_capture_symbols_not_loaded"
        else:
            reason = "cuda_device_control_unavailable"
    elif arch == _ti_core.Arch.vulkan:
        conditional_rendering_available = bool(
            impl.get_runtime().prog._vulkan_conditional_rendering_available()
        )
        coarse_conditional_available = conditional_rendering_available
        vulkan_runtime_mode_qualified = bool(
            not impl.current_cfg().kernel_profiler
            and not impl.current_cfg().vulkan_dispatch_cache
        )
        native = vulkan_runtime_mode_qualified
        branch_native = native
        primitive = "vulkan_dispatch_indirect"
        rhi_primitive_compiled = True
        rhi_primitive_qualified = True
        runtime_path_compiled = True
        runtime_path_qualified = vulkan_runtime_mode_qualified
        coarse_conditional_qualified = bool(native and coarse_conditional_available)
        skip_strategy = (
            "auto_compact_with_coarse_conditional_tail"
            if coarse_conditional_qualified
            else "compact_indirect"
        )
        compound_tail_strategy = (
            "coarse_conditional" if coarse_conditional_qualified else "compact_indirect"
        )
        max_encoded_dispatches = 4096
        chunked_runtime_qualified = vulkan_runtime_mode_qualified
        chunk_iteration_limit = 64
        replay_slot_count = 8
        structured_submit = native
        compound_structured_submit = native
        compound_max_chunks_per_region = 8
        compound_max_iterations_per_region = 512
        compound_terminal_observation = "submission_ticket" if native else "unavailable"
        submission_ticket_region_telemetry = native
        submission_ticket_gpu_timestamps = (
            "opt_in_whole_ticket_and_region_runtime_probe" if native else "unavailable"
        )
        submission_ticket_queue_telemetry = (
            "device_transaction_window" if native else "unavailable"
        )
        queue_submit_coalescing = native
        compound_per_region_chunk_size = native
        compound_chunk_size_limit = 64
        compound_first_chunk_strategies = (
            "compact",
            *(("coarse_conditional",) if coarse_conditional_qualified else ()),
        )
        compound_default_first_chunk_strategy = "compact"
        queue_submit_policy = (
            "transaction_batch_plus_completion_fence" if native else "backend_default"
        )
        structured_submit_reason = (
            "none" if native else "vulkan_runtime_mode_disables_graph_replay"
        )
        parallel_indirect_dispatch = native
        parallel_indirect_dispatch_reason = (
            "none" if native else "vulkan_runtime_mode_disables_graph_replay"
        )
        compound_single_preparation = native
        structured_barrier_policy = (
            "effect_planned_with_controller_boundaries" if native else "unavailable"
        )
        nested_native = bool(
            native and conditional_rendering_available and nested_native_compiled
        )
        if nested_native:
            nested_async_route = "vulkan_conditional_replay"
        reason = structured_submit_reason
    else:
        reason = "device_control_is_gpu_only"
    portable_while = (
        "cpu_exact_host_loop" if backend == "cpu" else "portable_exact_or_masked_replay"
    )
    return {
        "schema_version": STRUCTURED_CONTROL_SCHEMA_VERSION,
        "backend": backend,
        "portable": {
            "while": portable_while,
            "if": "host_selected_exact_branch",
            "switch": "host_selected_exact_branch",
            "nested_structured_control": True,
            "max_structured_depth": 2,
            "nested_lowering": "portable_parent_with_qualified_native_leaf_upgrade",
        },
        "nested_structured_control": True,
        "max_structured_depth": 2,
        "nested_native_lowering": nested_native,
        "device_control": {
            "while": native,
            "if": branch_native,
            "switch": branch_native,
            "nested_structured_control": True,
            "max_structured_depth": 2,
            "nested_exact_portable": True,
            "nested_native_lowering": nested_native,
            "nested_native_lowering_compiled": nested_native_compiled,
            "nested_native_kinds": (("while_while",) if nested_native else ()),
            "nested_native_outer_iteration_limit": (
                ((1 << 63) - 1 if backend == "cuda" else (1 << 32) - 1) if nested_native else 0
            ),
            "nested_native_inner_iteration_limit": (
                ((1 << 63) - 1 if backend == "cuda" else (1 << 32) - 1) if nested_native else 0
            ),
            # Dynamic storage and backend representation determine capacity.
            "nested_native_max_ordered_inner_regions": (None if nested_native else 0),
            "nested_native_max_encoded_actions": (
                None if nested_native else 0
            ),
            # These scalar limits describe expanded command routes. Compact
            # conditional control owns one copy per static region, not budget.
            "nested_native_limits_scope": "expanded_commands",
            "nested_cuda_conditional_limits": (
                {
                    "max_iterations": (1 << 63) - 1,
                    "max_ordered_inner_regions": None,
                    "max_static_dispatches": None,
                    "expands_iterations": False,
                }
                if backend == "cuda"
                and cuda.get("nested_conditional_graph_available", False)
                else None
            ),
            "nested_native_stop_telemetry": nested_native,
            "nested_async_route": (
                nested_async_route if nested_native else "unavailable"
            ),
            "nested_cuda_device_update_candidate": (
                nested_cuda_device_update_candidate
            ),
            "nested_cuda_device_update_qualified": (
                nested_cuda_device_update_qualified
            ),
            "nested_cuda_device_update_forced_off": (
                nested_cuda_device_update_forced_off
            ),
            "nested_cuda_fallback_route": (
                "cuda_masked_bounded_graph"
                if nested_native and arch == _ti_core.Arch.cuda
                else "unavailable"
            ),
            "nested_exact_dynamic_termination": False,
            "nested_no_host_readback": nested_native,
            "nested_submit_stop_observation": (
                "device_terminal_packet_or_outer_suffix_trace"
                if nested_native
                else "unavailable"
            ),
            "nested_trace_uses_portable_execution": True,
            "nested_leaf_native_upgrade": native,
            "nested_leaf_native_kinds": (
                ("while", "if", "switch")
                if arch == _ti_core.Arch.cuda and native
                else (("while",) if arch == _ti_core.Arch.vulkan and native else ())
            ),
            "native_max_structured_depth": (
                2 if nested_native else (1 if native else 0)
            ),
            "nested_async_submit": nested_native,
            "structured_submit": structured_submit,
            "structured_submit_reason": structured_submit_reason,
            "parallel_indirect_dispatch": parallel_indirect_dispatch,
            "parallel_indirect_dispatch_reason": (parallel_indirect_dispatch_reason),
            "compound_single_preparation": compound_single_preparation,
            "structured_barrier_policy": structured_barrier_policy,
            "compound_structured_submit": compound_structured_submit,
            "compound_max_chunks_per_region": (compound_max_chunks_per_region),
            "compound_max_iterations_per_region": (compound_max_iterations_per_region),
            "compound_terminal_observation": (compound_terminal_observation),
            "queue_submit_coalescing": queue_submit_coalescing,
            "queue_submit_policy": queue_submit_policy,
            "compound_tail_strategy": compound_tail_strategy,
            "compound_per_region_chunk_size": compound_per_region_chunk_size,
            "compound_chunk_size_limit": compound_chunk_size_limit,
            "compound_first_chunk_strategies": compound_first_chunk_strategies,
            "compound_default_first_chunk_strategy": (
                compound_default_first_chunk_strategy
            ),
            "submission_ticket_region_telemetry": (submission_ticket_region_telemetry),
            "submission_ticket_queue_telemetry": (submission_ticket_queue_telemetry),
            "submission_ticket_gpu_timestamps": (submission_ticket_gpu_timestamps),
            "logical_termination_exact": native,
            "device_controlled_masking": native,
            "per_iteration_host_observation": False,
            "stops_command_issue_after_exit": stops_command_issue_after_exit,
            "exact_dynamic_termination": exact_dynamic_termination,
            "exact_conditional_graph": (
                arch == _ti_core.Arch.cuda and primitive == "cuda_conditional_graph"
            ),
            "bounded_masked_graph": (
                arch == _ti_core.Arch.cuda and primitive == "cuda_masked_bounded_graph"
            ),
            "primitive": primitive,
            "skip_strategy": skip_strategy,
            "rhi_primitive_compiled": rhi_primitive_compiled,
            "rhi_primitive_qualified": rhi_primitive_qualified,
            "runtime_path_compiled": runtime_path_compiled,
            "runtime_path_qualified": runtime_path_qualified,
            "conditional_rendering_available": conditional_rendering_available,
            "conditional_rendering_qualified": conditional_rendering_qualified,
            "coarse_conditional_available": coarse_conditional_available,
            "coarse_conditional_qualified": coarse_conditional_qualified,
            "max_encoded_dispatches": max_encoded_dispatches,
            "chunked_runtime_qualified": chunked_runtime_qualified,
            "chunk_iteration_limit": chunk_iteration_limit,
            "replay_slot_count": replay_slot_count,
            "available_strategies": (
                (
                    "chained_indirect",
                    "compact_indirect",
                    *(("conditional",) if conditional_rendering_available else ()),
                    *(("coarse_conditional",) if coarse_conditional_available else ()),
                )
                if arch == _ti_core.Arch.vulkan
                else ()
            ),
            "qualified_strategies": (
                (
                    "compact_indirect",
                    *(("coarse_conditional",) if coarse_conditional_qualified else ()),
                )
                if arch == _ti_core.Arch.vulkan and native
                else ()
            ),
            "chained_runtime_qualified": False,
            "chained_max_encoded_dispatches": (
                256 if arch == _ti_core.Arch.vulkan else 0
            ),
            "max_control_bytes_per_slot": (
                64 * 1024 if arch == _ti_core.Arch.vulkan else 0
            ),
            "unsupported_reason": reason,
        },
        "cuda_conditional_graph": cuda,
    }


def dynamic_work_capabilities():
    """Return one backend-honest view of dynamic launch and iteration.

    Device-count dispatch and structured iteration are deliberately separate
    axes.  CUDA conditional Graph can stop an iterative command stream exactly
    without providing CUDA indirect grid launch; conversely Vulkan can consume
    an exact indirect grid while a bounded structured loop still encodes a
    masked command budget.
    """

    bounded = bounded_dispatch_capabilities()
    structured = structured_control_capabilities()
    control = structured["device_control"]
    if control["exact_dynamic_termination"]:
        iteration_semantics = "exact_dynamic_termination"
    elif control["runtime_path_qualified"]:
        iteration_semantics = "bounded_masked_encoding"
    else:
        iteration_semantics = "portable_host_control"
    ticket_observation = structured["backend"] in ("cpu", "cuda", "vulkan")
    observation_readback_mode = _observation_readback_mode()
    completion_attached = observation_readback_mode.startswith("completion_attached_")
    return {
        "schema_version": DYNAMIC_WORK_SCHEMA_VERSION,
        "backend": structured["backend"],
        "count_contract": {
            "owner": "DeviceExtent",
            "state_words": 2,
            "fixed_capacity": True,
            "device_published_count": True,
            "sticky_overflow": True,
            "runtime_generation_qualified": True,
            "replay_host_readback": False,
        },
        "bounded_dispatch": {
            "available": bounded["available"],
            "requested_route": bounded["requested_route"],
            "selected_route": bounded["selected_route"],
            "route": bounded["route"],
            "minimum_driver_api_version": bounded["minimum_driver_api_version"],
            "driver_api_version": bounded["driver_api_version"],
            "driver_version_eligible": bounded["driver_version_eligible"],
            "required_symbols_loaded": bounded["required_symbols_loaded"],
            "device_update_ptx_linked": bounded["device_update_ptx_linked"],
            "setup_probe_passed": bounded["setup_probe_passed"],
            "execution_semantics": bounded["execution_semantics"],
            "range_mapping": bounded["range_mapping"],
            "device_known_count": bounded["device_known_count"],
            "no_host_readback": bounded["no_host_readback"],
            "logical_iteration_exact": bounded["logical_iteration_exact"],
            "physical_launch_kind": bounded["physical_launch_kind"],
            "exact_physical_grid": bounded["exact_grid"],
            "masked_capacity": bounded["masked_capacity"],
            "zero_count_command_skip": bounded["zero_count_command_skip"],
            "producer_owned_launch_state": bounded[
                "producer_owned_launch_state_supported"
            ],
            "producer_packet_consumed": bounded["producer_packet_consumed"],
            "producer_update_policy_requested": bounded[
                "producer_update_policy_requested"
            ],
            "producer_update_policy": bounded["producer_update_policy"],
            "grouped_updates_supported": bounded["grouped_updates_supported"],
            "forge_producer_fusion_supported": bounded[
                "forge_producer_fusion_supported"
            ],
            "default_preparation_dispatches": bounded["default_preparation_dispatches"],
            "updater_dispatches": bounded["updater_dispatches"],
            "baseline_capacity_grid": bounded["baseline_capacity_grid"],
            "fallback_reason": bounded["fallback_reason"],
            "publication_contract": bounded["publication_contract"],
            "publication_reuse": bounded["publication_reuse"],
            "static_admission": bounded["static_admission"],
            "static_admission_reason": bounded["static_admission_reason"],
            "physical_observation": bounded["physical_observation"],
            "accounting_fields": (
                "useful_count",
                "capacity",
                "executed_count",
                "skipped_count",
                "encoded_lanes",
                "overflow",
                "physical_blocks",
                "physical_threads",
            ),
        },
        "structured_iteration": {
            "available": control["runtime_path_qualified"],
            "route": control["primitive"],
            "execution_semantics": iteration_semantics,
            "logical_termination_exact": control["logical_termination_exact"],
            "command_termination_exact": control["exact_dynamic_termination"],
            "stops_command_issue_after_exit": control["stops_command_issue_after_exit"],
            "bounded_masked_encoding": control["bounded_masked_graph"]
            or (
                structured["backend"] == "vulkan" and control["runtime_path_qualified"]
            ),
            "max_encoded_dispatches": control["max_encoded_dispatches"],
        },
        "worklist": {
            "available": bounded["available"],
            "fixed_capacity": True,
            "front_back_storage": True,
            "device_atomic_append": True,
            "atomic_append_finalize_required": True,
            "capacity_mismatch_fail_closed": True,
            "atomic_append_order": "unspecified",
            "concurrent_producer_contract": "single_writer_per_transition",
            "stable_selection": True,
            "deterministic_keyed_claim": True,
            "claim_order": "key_priority_ordinal",
            "claim_parallelism": "one_winner_scan_per_key",
            "recordable_sequence": True,
            "no_replay_allocation": True,
            "no_replay_host_readback": True,
            "performance_crossover": "workload_dependent",
            "physical_launch_semantics": bounded["execution_semantics"],
            "counter_fields": (
                "generated",
                "accepted",
                "rejected",
                "conflicts",
                "winners",
                "overflow",
            ),
        },
        "observation": {
            "submission_ticket": ticket_observation,
            "completion_attached": completion_attached,
            "readback_mode": observation_readback_mode,
            "per_iteration_host_observation": False,
            "worklist_counters": ticket_observation,
            "fallback_reason": (
                "none" if completion_attached else "disabled_or_backend_unqualified"
            ),
        },
    }
