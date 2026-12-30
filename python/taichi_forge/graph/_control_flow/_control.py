"""Structured region compilation, execution and branch selection."""

import os
import numpy as np
from dataclasses import dataclass, replace
from taichi_forge._lib import core as _ti_core
from taichi_forge.graph._array_extent import private_array_shape
from taichi_forge.lang import impl, kernel_impl, ops
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.types import ndarray_type
from taichi_forge.types.annotations import template
from taichi_forge.types.primitive_types import i32, u32
from taichi_forge.graph._native import compile_native_graph_node
from taichi_forge.graph._ir import (
    BoundedDomain,
    IfRegion,
    InternalNdarrayRequirement,
    SequentialRegion,
    SwitchRegion,
    WhileRegion,
)
from taichi_forge.graph._construction._arguments import Arg, ArgKind, _runtime_arg_names, flatten_args
from ._capabilities import (
    _CUDA_NESTED_CONDITIONAL_ROUTE,
    _CUDA_NESTED_DEVICE_UPDATE_ROUTE,
    _CUDA_NESTED_MASKED_ROUTE,
    _cuda_nested_structured_control_lowering,
    _cuda_structured_control_lowering,
)
from taichi_forge.graph._construction._dispatch import (
    _backend_name,
    _bounded_kernel_geometry,
    _bounded_launch_policy,
    _bounded_route,
    _require_bounded_symbolic_ndarray,
)
from taichi_forge.graph._construction._dispatch_ir import _dispatch_ir_node, _new_runtime_graph_builder, _normalize_dispatch_label, gen_cpp_kernel
from taichi_forge.graph._construction._recording import (
    _deduplicate_temporary_actions,
    _merge_derived_runtime_arg_names,
    _merge_fixed_runtime_args,
    _merge_temporary_actions,
    _native_action_manifests_for_node,
    _plain_snapshot_segment,
    _record_backend_dispatch,
    _recordable_backend_dispatches,
)
from taichi_forge.graph._reporting._reports import GraphBranchReport, GraphWhileReport
from taichi_forge.graph._execution._runtime_nodes import (
    _CompiledCGraphNode,
    _CompiledNativeGraphNode,
    _GraphRunContext,
    _RecordingDispatch,
    _recordable_cuda_capture,
)


@kernel_impl.kernel
def _count_graph_iteration(destination: ndarray_type.ndarray(dtype=i32, ndim=1), index: i32):
    destination[index] += 1


def _control_scalar_values(values, names, *, use_transfer_planner):
    # The final prepared-frame preflight proves every source is one canonical
    # scalar i32 ndarray before any condition dispatch. Portable observation
    # therefore only performs the dynamic device read; repeating owner, dtype,
    # and shape validation in every loop/branch observation is redundant.
    program = impl.get_runtime().prog
    if len(values) == 1:
        # Common if/switch and predicate-only while. Keep the same transfer
        # path and its synchronization, avoiding per-value reshapes.
        host = np.empty((), dtype=np.int32)
        if use_transfer_planner:
            program.copy_graph_observations_to_host([values[0].arr], [host])
        else:
            program.copy_ndarrays_to_host([values[0].arr], [host])
        return (host.item(),), host.nbytes
    sources = [value.arr for value in values]
    hosts = [np.empty(shape=(), dtype=np.int32) for _ in values]
    if use_transfer_planner:
        program.copy_graph_observations_to_host(sources, hosts)
    else:
        program.copy_ndarrays_to_host(sources, hosts)
    return (
        tuple(host.item() for host in hosts),
        sum(host.nbytes for host in hosts),
    )


def _structured_chunk_limit(arch, requested, masked_execution):
    cpu_arches = (_ti_core.Arch.x64, _ti_core.Arch.arm64)
    if arch in cpu_arches or not masked_execution:
        return 1
    configured = (
        requested
        if requested is not None
        else os.environ.get("TI_GRAPH_WHILE_CHUNK_SIZE", "4")
    )
    if isinstance(configured, bool) or not isinstance(
        configured, (int, np.integer, str)
    ):
        raise TaichiRuntimeError("Graph while chunk_size must be an integer")
    try:
        configured = int(configured)
    except ValueError as error:
        raise TaichiRuntimeError("Graph while chunk_size must be an integer") from error
    if configured <= 0:
        raise TaichiRuntimeError("Graph while chunk_size must be positive")
    return min(configured, 64)


def _vulkan_structured_strategy():
    strategy = (
        os.environ.get("TI_GRAPH_VULKAN_STRUCTURED_STRATEGY", "auto").strip().lower()
    )
    strategies = {
        "auto": 0,
        "compact": 1,
        "chained": 2,
        "conditional": 3,
        "coarse_conditional": 4,
    }
    if strategy not in strategies:
        raise TaichiRuntimeError(
            "TI_GRAPH_VULKAN_STRUCTURED_STRATEGY must be auto, compact, "
            "chained, conditional, or coarse_conditional"
        )
    return strategies[strategy]


def _vulkan_first_chunk_strategy(value):
    if not isinstance(value, str):
        raise TaichiRuntimeError(
            "Graph while vulkan_first_chunk_strategy must be a string"
        )
    normalized = value.strip().lower()
    strategies = {
        "auto": 0,
        "compact": 1,
        "coarse_conditional": 4,
    }
    if normalized not in strategies:
        raise TaichiRuntimeError(
            "Graph while vulkan_first_chunk_strategy must be auto, compact, "
            "or coarse_conditional"
        )
    return normalized, strategies[normalized]


def _vulkan_compound_strategy_codes(chunk_count, first_chunk_strategy):
    requested = _vulkan_structured_strategy()
    first_name, first_requested = _vulkan_first_chunk_strategy(first_chunk_strategy)
    if requested != 0 and first_name == "auto":
        return (requested,) * chunk_count
    conditional_available = bool(
        impl.get_runtime().prog._vulkan_conditional_rendering_available()
    )
    if first_requested == 4 and not conditional_available:
        raise TaichiRuntimeError(
            "Graph while requested a coarse-conditional first Vulkan chunk, "
            "but VK_EXT_conditional_rendering is unavailable"
        )
    first = first_requested or 1
    if chunk_count <= 1:
        return (first,)
    if requested != 0:
        return (first, *((requested,) * (chunk_count - 1)))
    if not conditional_available:
        return (first, *((1,) * (chunk_count - 1)))
    # The first chunk is likely active and uses the lowest fixed-cost compact
    # path. Later chunks add one coarse predicate gate so a converged region
    # skips its complete encoded tail without invoking per-iteration
    # controllers or payload kernels.
    return (first,) + (4,) * (chunk_count - 1)


def _while_upgrade_status(arch, mode, requested_recipe=None):
    if mode not in ("auto", "portable", "native_required"):
        raise TaichiRuntimeError(
            "Graph while lowering_mode must be auto, portable, or " "native_required"
        )
    if mode == "portable":
        return False, "forced_portable"
    if arch == _ti_core.Arch.vulkan:
        return True, "eligible"
    if arch != _ti_core.Arch.cuda:
        if mode == "native_required":
            raise TaichiRuntimeError(
                "Graph while native_required mode needs CUDA or Vulkan"
            )
        return False, "not_gpu_structured_runtime"
    capabilities = dict(_ti_core.cuda_conditional_graph_capabilities())
    lowering = _cuda_structured_control_lowering(
        capabilities,
        requested_recipe=requested_recipe,
    )
    if lowering is not None:
        return True, (
            "eligible"
            if lowering == "cuda_conditional_graph"
            else "eligible_masked_bounded"
        )
    if not capabilities.get("ordinary_graph_symbols_loaded", False):
        reason = "cuda_graph_capture_symbols_not_loaded"
    else:
        reason = "cuda_device_control_lowering_unavailable"
    if mode == "native_required":
        raise TaichiRuntimeError(
            f"Graph while native CUDA lowering unavailable: {reason}"
        )
    return False, reason


@kernel_impl.kernel
def _branch_packet(
    selector: ndarray_type.ndarray(dtype=i32),
    domain: ndarray_type.ndarray(ndim=1),
    packet: ndarray_type.ndarray(dtype=u32, ndim=1),
    index: i32,
    cases: i32,
    block: i32,
    decision: ndarray_type.ndarray(dtype=i32, ndim=1),
    record: template(),
):
    # A negative case count denotes a nonzero test. For a switch the
    # optional last arm handles both negative and out-of-range selectors.
    for _ in range(1):
        value = selector[impl.static([0] * len(selector.shape))]
        if impl.static(record):
            # Payloads (or later commands) may overwrite the live selector.
            # Deferred run() diagnostics need the value at selection time.
            decision[0] = value
        selected = value
        if cases < 0:
            selected = ops.cast(value == 0, i32)
        elif value < 0 or value >= cases:
            selected = cases
        packet[0] = 0
        if selected == index and domain.shape[0] > 0:
            # The Vulkan range task strides by the actual dispatch width.
            # Cap at the portable grid limit even for very large arrays.
            packet[0] = ops.cast(ops.min((domain.shape[0] - 1) // block + 1, 65535), u32)
        packet[1] = 1
        packet[2] = 1


def _vulkan_branch_sequence(condition, compiled_condition, branches, selector, cases, arm_counts):
    """Gate flat array kernels with the same indirect launches in JIT and AOT."""
    cfg = impl.current_cfg()
    if (not isinstance(branches, _CompiledCGraphNode) or condition._component_capture is not None
            or cfg.kernel_profiler or cfg.vulkan_dispatch_cache):
        return None
    control = next(
        (arg for d in getattr(compiled_condition, "recording_dispatches", ())
         for arg in d.args if arg.name == selector and arg.tag == ArgKind.NDARRAY),
        None,
    )
    if control is None or control.element_shape or str(control.dtype()) != "i32":
        return None
    metadata = branches.compiled_graph._dispatch_metadata
    # The concatenated recording indexes commands. Selection indexes
    # arms. Require an exact partition before replacing any of the work.
    if (not arm_counts or any(n <= 0 for n in arm_counts)
            or sum(arm_counts) != len(metadata)
            or len(metadata) != len(branches.recording_dispatches) or branches.source_native_count):
        return None
    launches = []
    for desc, dispatch in zip(metadata, branches.recording_dispatches):
        domain = desc.get("iteration_domain") or {}
        ids = domain.get("arg_id", ())
        if (dispatch.dispatch_packet is not None or not dispatch.args
                or any(arg.tag != ArgKind.NDARRAY for arg in dispatch.args)):
            return None
        tasks = tuple(impl.get_runtime().prog._kernel_task_manifest(dispatch.kernel))
        if len(tasks) != 1:
            return None
        if tasks[0]["task_type"] == "serial":
            launches.append((None, 1))
            continue
        if (tasks[0]["task_type"] != "range_for" or not tasks[0]["selected_block_size"]
                or domain.get("kind") != "external_tensor" or len(ids) != 1):
            return None
        array = dispatch.args[ids[0]]
        if array.field_dim != 1 or array.element_shape:
            return None
        launches.append((array, int(tasks[0]["selected_block_size"])))
    # Publish all packets before running a body, even if it updates a
    # control resource. The selected command stream owns its private packets.
    region = condition.create_sequential(private_scope=True)
    packets = []
    count = region.private_scalar("cases", i32, cases)
    decision = region.private_ndarray("decision", i32, 1, exclusive_submission=False)
    for arm, length in enumerate(arm_counts):
        index = region.private_scalar(f"index_{arm}", i32, arm)
        arm_packets = {}
        for _ in range(length):
            position = len(packets)
            array, block = launches[position]
            # Serial tasks always need one group. Use the existing
            # singleton decision buffer for its shape only. Packets are
            # immutable across the arm, including writes to the selector.
            domain = decision if array is None else array
            key = (domain.name, block)
            if key in arm_packets:
                packets.append(arm_packets[key])
                continue
            packet = region.private_ndarray(f"gate_{position}", u32, 3, exclusive_submission=False)
            packets.append(packet)
            arm_packets[key] = packet
            region.dispatch(
                _branch_packet, control, domain, packet, index, count,
                region.private_scalar(f"block_{position}", i32, block), decision,
                template_args={"record": position == 0},
            )
    for packet, dispatch, desc in zip(packets, branches.recording_dispatches, metadata):
        region._record_indirect_dispatch(dispatch.kernel, dispatch.args, packet, desc["dispatch_label"])
    return _compile_plain_sequential_runtime_node((region,), name="vulkan_branch"), decision.name


def _branch_selector_source(parts, selector):
    # Find the binding in unconditional work. A loop checks its condition
    # even at zero budget. Its body alone may never provide a value.
    # This identifies the argument, not a value to latch early. All parts
    # (including intervening writes) still precede the branch decision.
    for part in reversed(parts):
        source = part._condition if isinstance(part, _CompiledWhileGraphNode) else part
        if selector in source.recording_runtime_arg_names:
            return source
    return None


def _ordered_branch_condition(node, condition, selector):
    """Recognize an unconditional prefix, never a loop inside a selected arm."""
    if (not node._has_nested_control or node.lowering_mode != "auto"
            or impl.current_cfg().arch not in (_ti_core.Arch.cuda, _ti_core.Arch.vulkan)
            or impl.current_cfg().debug or condition._component_capture is not None
            or any(children for role, children in node._definition_children if role != "condition")
            or not isinstance(node._condition, _CompiledSequentialRegionNode)):
        return ()
    parts = node._condition.nodes
    for part in parts:
        if isinstance(part, _CompiledWhileGraphNode):
            if (not part.supports_native_submission or part._has_nested_control
                    or part.source_native_count or part.temporary_actions):
                return ()
        elif not _plain_snapshot_segment(part) or part.publication_variant is not None:
            return ()
    return parts if _branch_selector_source(parts, selector) is not None else ()


def _select_branch_lowering(node, condition, selector, kind, cases, mode, recipe):
    arch = impl.current_cfg().arch
    node._vulkan_branch = None
    if arch == _ti_core.Arch.vulkan and mode in ("auto", "native_required"):
        if not node._has_nested_control or node._ordered_condition:
            source = (_branch_selector_source(node._ordered_condition, selector)
                      if node._ordered_condition else node._condition)
            recording = _vulkan_branch_sequence(
                condition, source, node._native_branches, selector, cases,
                node._native_branch_dispatch_counts,
            )
            if recording is not None:
                node._vulkan_branch, node._vulkan_decision = recording
                return True, "vulkan_indirect"
        if mode == "native_required":
            raise TaichiRuntimeError(f"Graph {kind} requires flat Vulkan array kernels with one serial or range task per dispatch")
        return False, "unsupported_vulkan_branch"
    return _cuda_branch_upgrade_status(arch, mode, kind, requested_recipe=recipe)


def _cuda_branch_upgrade_status(arch, mode, kind, requested_recipe=None):
    if mode not in ("auto", "portable", "native_required"):
        raise TaichiRuntimeError(
            f"Graph {kind} lowering_mode must be auto, portable, or " "native_required"
        )
    if mode == "portable":
        return False, "forced_portable"
    if arch != _ti_core.Arch.cuda:
        if mode == "native_required":
            raise TaichiRuntimeError(f"Graph {kind} native_required mode needs CUDA")
        return False, "not_cuda"
    capabilities = dict(_ti_core.cuda_conditional_graph_capabilities())
    lowering = _cuda_structured_control_lowering(
        capabilities,
        requested_recipe=requested_recipe,
    )
    if lowering is not None:
        return True, (
            "eligible"
            if lowering == "cuda_conditional_graph"
            else "eligible_masked_bounded"
        )
    if not capabilities.get("ordinary_graph_symbols_loaded", False):
        reason = "cuda_graph_capture_symbols_not_loaded"
    else:
        reason = "cuda_device_control_lowering_unavailable"
    if mode == "native_required":
        raise TaichiRuntimeError(
            f"Graph {kind} native CUDA lowering unavailable: {reason}"
        )
    return False, reason


def _compile_plain_sequential_runtime_node(
    sequences,
    *,
    repetitions=1,
    name,
    region_kind="sequential",
    region_kinds=None,
):
    sequences = tuple(sequences)
    if not sequences or any(
        not isinstance(sequence, Sequential) for sequence in sequences
    ):
        raise TaichiRuntimeError("Structured Graph regions require Sequential values")
    if region_kinds is None:
        region_kinds = (region_kind,) * len(sequences)
    else:
        region_kinds = tuple(region_kinds)
        if len(region_kinds) != len(sequences):
            raise TaichiRuntimeError(
                "Structured Graph region kinds must match its Sequential values"
            )
    builder = _new_runtime_graph_builder(())
    ir_nodes = []
    dispatch_count = 0
    runtime_arg_names = set()
    recording_dispatches = []
    recording_operations = (
        []
        if any(
            manifest.execution_kind == "backend_command"
            for sequence in sequences
            for manifest in sequence._native_action_manifests
        )
        else None
    )
    fixed_runtime_args = {}
    lifetime_leases = []
    source_native_count = 0
    native_action_manifests = []
    temporary_actions = []
    for _ in range(repetitions):
        for sequence, sequence_region_kind in zip(sequences, region_kinds):
            recording_dispatches.extend(
                sequence._dispatch_to(
                    builder,
                    region_kind=sequence_region_kind,
                    recording_operations=recording_operations,
                )
            )
            ir_nodes.extend(sequence._ir_nodes)
            dispatch_count += sequence._dispatch_count
            runtime_arg_names.update(sequence._recording_runtime_arg_names)
            for binding_name, value in sequence._fixed_runtime_args.items():
                existing = fixed_runtime_args.get(binding_name)
                if existing is not None and existing is not value:
                    if not (
                        isinstance(existing, (int, float))
                        and isinstance(value, (int, float))
                        and existing == value
                    ):
                        raise TaichiRuntimeError(
                            "Structured Graph regions provide conflicting "
                            f"fixed binding {binding_name!r}"
                        )
                fixed_runtime_args[binding_name] = value
            lifetime_leases.extend(sequence._lifetime_leases)
            source_native_count += sequence._source_native_count
            native_action_manifests.extend(sequence._native_action_manifests)
            temporary_actions.extend(sequence._temporary_actions)
    return _CompiledCGraphNode(
        builder.compile(),
        dispatch_count,
        runtime_arg_names,
        SequentialRegion(tuple(ir_nodes), name=name),
        recording_dispatches=recording_dispatches,
        recording_operations=recording_operations or (),
        lifetime_leases=lifetime_leases,
        source_native_count=source_native_count,
        region_kind=region_kind,
        fixed_runtime_args=fixed_runtime_args,
        temporary_actions=_deduplicate_temporary_actions(temporary_actions),
        native_action_manifests=native_action_manifests,
    )


def _is_structured_control_node(node):
    return isinstance(
        node,
        (
            _CompiledWhileGraphNode,
            _CompiledIfGraphNode,
            _CompiledSwitchGraphNode,
        ),
    )


def _sequence_structured_nodes(sequence):
    return tuple(item[1] for item in sequence._items if item[0] == "structured")


class _CompiledSequentialRegionNode:
    """Ordered host-level sequence containing control or host native nodes.

    Plain action runs remain coalesced into CGraph segments. Structured
    children stay explicit, so an empty action prefix/suffix never creates a
    meaningless CGraph.
    """

    needs_runtime_args = True
    region_kind = "nested_sequential"

    def __init__(
        self,
        nodes,
        *,
        name,
        ir_node,
        definition_sequences=(),
        definition_region_kinds=(),
        definition_repetitions=1,
    ):
        self.nodes = tuple(nodes)
        if not self.nodes:
            raise TaichiRuntimeError(
                "Structured Graph sequence must contain at least one action"
            )
        self.name = name
        self.ir_node = ir_node
        self.definition_sequence_snapshots = tuple(
            _GraphSequentialRecipeSnapshot(sequence)
            for sequence in definition_sequences
        )
        self.definition_region_kinds = tuple(definition_region_kinds)
        self.definition_repetitions = definition_repetitions

        self.definition_children = tuple(
            _sequence_structured_nodes(sequence) for sequence in definition_sequences
        )
        self.dispatch_count = sum(
            getattr(node, "dispatch_count", 0) for node in self.nodes
        )
        self.physical_dispatch_count = sum(
            getattr(
                node,
                "physical_dispatch_count",
                getattr(node, "dispatch_count", 0),
            )
            for node in self.nodes
        )
        self.source_native_count = sum(
            getattr(node, "source_native_count", 0) for node in self.nodes
        )
        self.native_action_manifests = tuple(
            manifest
            for node in self.nodes
            for manifest in _native_action_manifests_for_node(node)
        )
        if self.source_native_count != len(self.native_action_manifests):
            raise TaichiRuntimeError(
                "Structured sequence native count must match its action manifests"
            )
        self.composer_applied_groups = sum(
            getattr(node, "composer_applied_groups", 0) for node in self.nodes
        )
        self.composer_lowering_available = any(
            getattr(node, "composer_lowering_available", False) for node in self.nodes
        )
        self.temporary_actions = _merge_temporary_actions(self.nodes)
        self.temporary_runtime_arg_names = frozenset().union(
            *(
                getattr(node, "temporary_runtime_arg_names", frozenset())
                for node in self.nodes
            )
        )
        fixed_runtime_args = dict(_merge_fixed_runtime_args(self.nodes))
        for sequence in definition_sequences:
            for binding_name, value in sequence._fixed_runtime_args.items():
                existing = fixed_runtime_args.get(binding_name)
                if existing is not None and existing is not value:
                    if not (
                        isinstance(existing, (int, float))
                        and isinstance(value, (int, float))
                        and existing == value
                    ):
                        raise TaichiRuntimeError(
                            "Structured sequence provides conflicting fixed "
                            f"binding {binding_name!r}"
                        )
                fixed_runtime_args[binding_name] = value
        self.fixed_runtime_args = fixed_runtime_args
        self.recording_runtime_arg_names = frozenset().union(
            *(
                getattr(
                    node,
                    "recording_runtime_arg_names",
                    node.runtime_arg_names,
                )
                for node in self.nodes
            )
        )
        self.derived_runtime_arg_names = _merge_derived_runtime_arg_names(self.nodes)
        self.runtime_arg_names = self.recording_runtime_arg_names.difference(
            (
                *self.fixed_runtime_args,
                *self.temporary_runtime_arg_names,
                *self.derived_runtime_arg_names,
            )
        )
        lifetime_leases = []
        seen_lifetime_leases = set()
        for owner in (*self.nodes, *definition_sequences):
            leases = getattr(
                owner,
                "lifetime_leases",
                getattr(owner, "_lifetime_leases", ()),
            )
            for lease in leases:
                identity = id(lease)
                if identity not in seen_lifetime_leases:
                    seen_lifetime_leases.add(identity)
                    lifetime_leases.append(lease)
        self.lifetime_leases = tuple(lifetime_leases)
        self.snode_tree_dependencies = frozenset().union(
            *(node.snode_tree_dependencies for node in self.nodes)
        )
        self.snode_tree_dependency_info = frozenset().union(
            *(node.snode_tree_dependency_info for node in self.nodes)
        )

    @property
    def control_nodes(self):
        result = []
        seen = set()
        for node in self.nodes:
            candidates = (
                (node,)
                if _is_structured_control_node(node)
                else getattr(node, "control_nodes", ())
            )
            for candidate in candidates:
                identity = id(candidate)
                if identity not in seen:
                    seen.add(identity)
                    result.append(candidate)
        return tuple(result)

    def run(self, context, temporaries=None):
        for node in self.nodes:
            node.run(context, temporaries)

    @property
    def supports_native_submission(self):
        return all(node.supports_native_submission for node in self.control_nodes)

    def run_for_submission(self, context, temporaries=None):
        if not self.supports_native_submission:
            raise TaichiRuntimeError(
                "Structured sequence submission requires every control "
                "region to provide submission-capable native lowering"
            )
        for node in self.nodes:
            if _is_structured_control_node(node):
                node.run_for_submission(context, temporaries)
            elif isinstance(node, _CompiledSequentialRegionNode):
                node.run_for_submission(context, temporaries)
            else:
                node.run(context, temporaries)

    def materialize_pending_report(self):
        for node in self.control_nodes:
            materialize = getattr(node, "materialize_pending_report", None)
            if materialize is not None:
                materialize()

    def invalidate_runtime(self, preserve_executables=False):
        seen = set()
        for node in self.nodes:
            identity = id(node)
            if identity in seen:
                continue
            seen.add(identity)
            invalidate = getattr(node, "invalidate_runtime", None)
            if invalidate is not None:
                invalidate(preserve_executables=preserve_executables)

    @property
    def debug_graph_stats(self):
        return tuple(getattr(node, "debug_graph_stats", ()) for node in self.nodes)

    @property
    def snapshot_graph_stats(self):
        return tuple(getattr(node, "snapshot_graph_stats", ()) for node in self.nodes)

    @property
    def debug_info(self):
        return {
            "kind": self.region_kind,
            "name": self.name,
            "dispatch_count": self.dispatch_count,
            "segment_count": len(self.nodes),
            "structured_control_count": len(self.control_nodes),
        }


def _compile_sequential_runtime_node(
    sequences,
    *,
    repetitions=1,
    name,
    region_kind="sequential",
    region_kinds=None,
):
    sequences = tuple(sequences)
    if not sequences or any(
        not isinstance(sequence, Sequential) for sequence in sequences
    ):
        raise TaichiRuntimeError("Structured Graph regions require Sequential values")
    if region_kinds is None:
        region_kinds = (region_kind,) * len(sequences)
    else:
        region_kinds = tuple(region_kinds)
        if len(region_kinds) != len(sequences):
            raise TaichiRuntimeError(
                "Structured Graph region kinds must match its Sequential values"
            )
    if not any(sequence._structured_depth or sequence._has_host_native for sequence in sequences):
        return _compile_plain_sequential_runtime_node(
            sequences,
            repetitions=repetitions,
            name=name,
            region_kind=region_kind,
            region_kinds=region_kinds,
        )

    nodes = []
    ir_nodes = []
    segment_index = 0

    def flush_plain(sequence, item_pairs, sequence_region_kind):
        nonlocal segment_index
        if not item_pairs:
            return
        view = sequence._plain_view(item_pairs)
        nodes.append(
            _compile_plain_sequential_runtime_node(
                (view,),
                name=f"{name}_actions_{segment_index}",
                region_kind=sequence_region_kind,
            )
        )
        segment_index += 1

    for _ in range(repetitions):
        for sequence, sequence_region_kind in zip(sequences, region_kinds):
            pending = []
            for item, ir_node in zip(sequence._items, sequence._ir_nodes):
                ir_nodes.append(ir_node)
                if item[0] not in ("structured", "host_native"):
                    pending.append((item, ir_node))
                    continue
                flush_plain(sequence, pending, sequence_region_kind)
                pending = []
                nodes.append(item[1])
            flush_plain(sequence, pending, sequence_region_kind)

    return _CompiledSequentialRegionNode(
        nodes,
        name=name,
        ir_node=SequentialRegion(tuple(ir_nodes), name=name),
        definition_sequences=sequences,
        definition_region_kinds=region_kinds,
        definition_repetitions=repetitions,
    )


def _control_transfer_uses_planner(arch):
    return (
        arch == _ti_core.Arch.vulkan
        and os.environ.get("TI_GRAPH_OBSERVATION_TRANSFER_PLANNER", "1") != "0"
    )


def _structured_host_lowering(arch):
    if arch in (_ti_core.Arch.x64, _ti_core.Arch.arm64):
        return "cpu_host_control"
    return "portable_host_control"


def _graph_control_name(value, role):
    name = value if isinstance(value, str) else getattr(value, "name", None)
    if not isinstance(name, str) or not name:
        raise TaichiRuntimeError(
            f"Graph {role} must be a symbolic argument or resource name"
        )
    return name


def _graph_control_names(values, role):
    names = tuple(_graph_control_name(value, role) for value in values)
    if len(names) != len(set(names)):
        raise TaichiRuntimeError(f"Graph {role} must not contain duplicate resources")
    return names


def _prepare_structured_definition(kind, name, lowering_mode, definition_regions):
    sequences = tuple(sequence for _, sequence in definition_regions if sequence)
    if (
        any(sequence._has_host_native for sequence in sequences)
        and impl.current_cfg().arch not in (_ti_core.Arch.x64, _ti_core.Arch.arm64)
        and lowering_mode != "portable"
    ):
        raise TaichiRuntimeError(
            f"Graph {kind} {name!r} contains host native actions; "
            "select lowering_mode='portable' for host control"
        )
    child_depth = max(
        (sequence._structured_depth for sequence in sequences),
        default=0,
    )
    structured_depth = 1 + child_depth
    if structured_depth > 2:
        raise TaichiRuntimeError(
            f"Graph {kind} {name!r} exceeds the maximum structured-control "
            "depth of 2"
        )
    nested = child_depth != 0
    if nested:
        for sequence in sequences:
            for node in _sequence_structured_nodes(sequence):
                node._mark_nested_portable()
    return structured_depth, nested


def _set_control_region_path(node, path, depth):
    if depth > 2:
        raise TaichiRuntimeError(
            "Graph structured-control definition exceeds the maximum depth of 2"
        )
    node.region_path = path
    node.control_depth = depth
    if depth > 1:
        node._mark_nested_portable()
    for role, children in node._definition_children:
        name_counts = {}
        for child in children:
            occurrence = name_counts.get(child.name, 0)
            name_counts[child.name] = occurrence + 1
            suffix = "" if occurrence == 0 else f"[{occurrence}]"
            _set_control_region_path(
                child,
                f"{path}/{role}/{child.name}{suffix}",
                depth + 1,
            )


def _compile_native_nested_while_runtime_node(
    condition,
    body,
    *,
    outer_name,
    outer_predicate,
    outer_counter,
    outer_status,
    outer_max_iterations,
):
    """Build the strict depth-2 while -> while backend replay program.

    The returned CGraph contains one copy of every static dispatch. Native
    CUDA/Vulkan lowering owns bounded command encoding; Python never expands
    the outer x inner Cartesian product.
    """

    def unavailable(reason):
        return None, None, None, reason

    arch = impl.current_cfg().arch
    if arch not in (_ti_core.Arch.cuda, _ti_core.Arch.vulkan):
        return unavailable("backend_is_not_cuda_or_vulkan")
    binding = (
        "jit_submit_bounded_cuda_nested_sequence_cached"
        if arch == _ti_core.Arch.cuda
        else "jit_run_bounded_vulkan_nested_sequence_cached"
    )
    if not hasattr(_ti_core.CompiledGraph, binding):
        return unavailable("nested_runtime_binding_unavailable")
    config = impl.current_cfg()
    if arch == _ti_core.Arch.vulkan and config.kernel_profiler:
        return unavailable("kernel_profiler_enabled")
    if arch == _ti_core.Arch.vulkan and config.vulkan_dispatch_cache:
        return unavailable("vulkan_dispatch_cache_enabled")
    if outer_counter is None:
        return unavailable("outer_counter_required")
    if outer_max_iterations <= 0 or (
        arch == _ti_core.Arch.vulkan and outer_max_iterations > (1 << 32) - 1
    ):
        return unavailable("outer_iteration_budget_out_of_range")
    if (
        arch == _ti_core.Arch.vulkan
        and not impl.get_runtime().prog._vulkan_conditional_rendering_available()
    ):
        return unavailable("vulkan_conditional_rendering_unavailable")

    condition_pairs = tuple(zip(condition._items, condition._ir_nodes))
    body_pairs = tuple(zip(body._items, body._ir_nodes))
    if any(item[0] not in ("dispatch", "native") for item, _ in condition_pairs):
        return unavailable("outer_condition_must_be_plain")
    structured_indices = tuple(
        index for index, (item, _) in enumerate(body_pairs) if item[0] == "structured"
    )
    if not structured_indices:
        return unavailable("inner_region_required")

    outer_controls = {outer_predicate, outer_counter}
    if outer_status is not None:
        outer_controls.add(outer_status)
    all_controls = set(outer_controls)
    inners = []
    inner_sequences = []
    for inner_slot, inner_index in enumerate(structured_indices):
        inner = body_pairs[inner_index][0][1]
        if not isinstance(inner, _CompiledWhileGraphNode):
            return unavailable("inner_region_must_be_while")
        if inner._has_nested_control:
            return unavailable("inner_region_must_be_leaf")
        if inner.counter is None:
            return unavailable("inner_counter_required")
        if inner.max_iterations <= 0 or (
            arch == _ti_core.Arch.vulkan and inner.max_iterations > (1 << 32) - 1
        ):
            return unavailable("inner_iteration_budget_out_of_range")
        if inner.compound_chunk_limit <= 0 or (
            arch == _ti_core.Arch.vulkan and inner.compound_chunk_limit > (1 << 32) - 1
        ):
            return unavailable("inner_chunk_size_out_of_range")
        if not inner._native_upgrade_eligible:
            return unavailable(
                f"inner_native_unavailable:{inner._native_upgrade_reason}"
            )
        controls = {inner.predicate, inner.counter}
        if inner.status is not None:
            controls.add(inner.status)
        if all_controls & controls:
            return unavailable("nested_control_resources_must_be_pairwise_independent")
        all_controls.update(controls)
        regions = dict(inner._definition_regions)
        inner_condition = regions["condition"]
        inner_body = regions["body"]
        for sequence, role in (
            (inner_condition, f"inner_{inner_slot}_condition"),
            (inner_body, f"inner_{inner_slot}_body"),
        ):
            if any(item[0] not in ("dispatch", "native") for item in sequence._items):
                return unavailable(f"{role}_must_be_plain")
        inners.append(inner)
        inner_sequences.append((inner_condition, inner_body))

    plain_segments = []
    cursor = 0
    for inner_index in structured_indices:
        pairs = body_pairs[cursor:inner_index]
        if any(item[0] not in ("dispatch", "native") for item, _ in pairs):
            return unavailable("outer_between_inner_actions_must_be_plain")
        plain_segments.append(body._plain_view(pairs))
        cursor = inner_index + 1
    trailing_pairs = body_pairs[cursor:]
    if any(item[0] not in ("dispatch", "native") for item, _ in trailing_pairs):
        return unavailable("outer_suffix_must_be_plain")
    plain_segments.append(body._plain_view(trailing_pairs))

    outer_condition_count = condition._dispatch_count
    dispatch_cursor = outer_condition_count
    descriptors = []
    flattened_sequences = [condition]
    region_kinds = ["while_condition"]
    repeated_dispatches = 0
    for segment, inner, (inner_condition, inner_body) in zip(
        plain_segments, inners, inner_sequences
    ):
        flattened_sequences.extend(
            (segment, inner_condition, inner_body, inner_condition)
        )
        region_kinds.extend(
            ("while_body", "while_condition", "while_body", "while_condition")
        )
        dispatch_cursor += segment._dispatch_count
        condition_begin = dispatch_cursor
        body_begin = condition_begin + inner_condition._dispatch_count
        end = body_begin + inner_body._dispatch_count + inner_condition._dispatch_count
        descriptors.append((condition_begin, body_begin, end))
        repeated_dispatches += inner.max_iterations * (end - body_begin)
        dispatch_cursor = end
    trailing = plain_segments[-1]
    flattened_sequences.extend((trailing, condition))
    region_kinds.extend(("while_body", "while_condition"))
    flattened_dispatch_count = (
        dispatch_cursor + trailing._dispatch_count + condition._dispatch_count
    )
    single_copy_repeated = sum(end - body for _, body, end in descriptors)
    outer_static_dispatches = (
        flattened_dispatch_count - outer_condition_count - single_copy_repeated
    )
    encoded_action_count = outer_condition_count + outer_max_iterations * (
        outer_static_dispatches + repeated_dispatches
    )
    if flattened_dispatch_count <= 0:
        return unavailable("encoded_action_budget_exceeded")

    compiled = _compile_plain_sequential_runtime_node(
        tuple(flattened_sequences),
        name=f"{outer_name}_{_backend_name(_ti_core.arch_name(arch))}_nested",
        region_kind="while_nested",
        region_kinds=tuple(region_kinds),
    )
    boundaries = (outer_condition_count, tuple(descriptors))
    compiled.nested_requires_conditional = any(
        manifest.execution_kind == "backend_command"
        for manifest in compiled.native_action_manifests
    )
    # Qualification is separate from the default cost preference. Explicit
    # CUDA recipes can exceed the old cutoffs; shared native recorders check
    # count overflow, node ABI fields and actual storage requirements.
    compiled.nested_expanded_eligible = not compiled.nested_requires_conditional
    compiled.nested_expanded_preferred = (
        encoded_action_count <= 4096
        and outer_max_iterations <= 64
        and all(
            inner.max_iterations <= 64 and inner.compound_chunk_limit <= 64
            for inner in inners
        )
        and not compiled.nested_requires_conditional
    )
    eligible = getattr(compiled.compiled_graph, "_cuda_conditional_body_eligible", None)
    compiled.nested_conditional_eligible = bool(eligible and eligible())
    return compiled, tuple(inners), boundaries, "eligible"


class _CompiledWhileGraphNode:
    needs_runtime_args = True
    source_native_count = 0
    region_kind = "structured_while"

    def __init__(
        self,
        condition,
        body,
        *,
        predicate,
        control_inputs,
        carried_state,
        max_iterations,
        counter,
        status,
        chunk_size,
        vulkan_first_chunk_strategy,
        masked_execution,
        lowering_mode,
        name,
        _control_recipe=None,
    ):
        if not isinstance(condition, Sequential) or not condition._items:
            raise TaichiRuntimeError(
                "Graph while condition must be a non-empty Sequential"
            )
        if not isinstance(body, Sequential) or not body._items:
            raise TaichiRuntimeError("Graph while body must be a non-empty Sequential")
        if isinstance(max_iterations, bool) or not isinstance(
            max_iterations, (int, np.integer)
        ):
            raise TaichiRuntimeError("Graph while max_iterations must be an integer")
        if max_iterations < 0:
            raise TaichiRuntimeError("Graph while max_iterations must be non-negative")
        self.name = name
        self.predicate = predicate
        self.control_inputs = tuple(control_inputs)
        self.carried_state = tuple(carried_state)
        self.counter = counter
        self.status = status
        self.max_iterations = int(max_iterations)
        self.masked_execution = bool(masked_execution)
        self.lowering_mode = lowering_mode
        self.region_path = name
        self.control_depth = 1
        self._nested_subregion = False
        self._definition_regions = (
            ("condition", _GraphSequentialRecipeSnapshot(condition).thaw()),
            ("body", _GraphSequentialRecipeSnapshot(body).thaw()),
        )
        self._definition_children = tuple(
            (role, _sequence_structured_nodes(region))
            for role, region in self._definition_regions
        )
        self.structured_depth, self._has_nested_control = (
            _prepare_structured_definition(
                "while",
                name,
                lowering_mode,
                self._definition_regions,
            )
        )
        self._portable_exact_nested = self._has_nested_control
        (
            self.vulkan_first_chunk_strategy,
            self._vulkan_first_chunk_strategy_code,
        ) = _vulkan_first_chunk_strategy(vulkan_first_chunk_strategy)
        self.condition_dispatch_count = condition._dispatch_count
        self.body_dispatch_count = body._dispatch_count
        self.dispatch_count = self.condition_dispatch_count + self.body_dispatch_count
        required_condition = {predicate, *self.control_inputs}
        if status is not None:
            required_condition.add(status)
        missing_condition = sorted(
            required_condition.difference(condition._recording_runtime_arg_names)
        )
        if missing_condition:
            raise TaichiRuntimeError(
                "Graph while condition does not declare control resources: "
                + ", ".join(missing_condition)
            )
        required_body = set(self.carried_state)
        if counter is not None:
            required_body.add(counter)
        # Nested nodes hide private ports from their public argument set.
        missing_body = sorted(required_body.difference(body._recording_runtime_arg_names))
        if missing_body:
            raise TaichiRuntimeError(
                "Graph while body does not declare carried resources: "
                + ", ".join(missing_body)
            )

        arch = impl.current_cfg().arch
        self._native_submission_eligible = not self._has_nested_control and (
            arch == _ti_core.Arch.cuda
            or (
                arch == _ti_core.Arch.vulkan
                and not impl.current_cfg().kernel_profiler
                and not impl.current_cfg().vulkan_dispatch_cache
                and self.max_iterations <= 512
            )
        )
        requested_compound_chunk_limit = _structured_chunk_limit(arch, chunk_size, True)
        # Preserve the caller's declaration for recipe reconstruction. The
        # derived portable chunk_limit can differ from the native compound one.
        self._definition_chunk_size = chunk_size
        self.chunk_limit = (
            1
            # Host actions cannot be speculatively replayed after convergence.
            # Observe every outer iteration, regardless of a masked kernel hint.
            if self._has_nested_control or condition._has_host_native or body._has_host_native
            else min(
                self.max_iterations or 1,
                _structured_chunk_limit(arch, chunk_size, self.masked_execution),
            )
        )
        self.compound_chunk_limit = (
            1
            if self._has_nested_control
            else min(
                self.max_iterations or 1,
                64 if chunk_size is None else requested_compound_chunk_limit,
            )
        )
        self.compound_chunk_count = (
            0
            if self.max_iterations == 0
            else (self.max_iterations + self.compound_chunk_limit - 1)
            // self.compound_chunk_limit
        )
        if (
            arch == _ti_core.Arch.vulkan
            and lowering_mode == "native_required"
            and self._native_submission_eligible
            and self.compound_chunk_count > 8
        ):
            raise TaichiRuntimeError(
                "Native Vulkan Graph while compound submission requires at "
                "most eight chunks; increase chunk_size or reduce "
                "max_iterations"
            )
        if (
            arch == _ti_core.Arch.vulkan
            and self._vulkan_first_chunk_strategy_code == 4
            and not impl.get_runtime().prog._vulkan_conditional_rendering_available()
        ):
            raise TaichiRuntimeError(
                "Graph while requested a coarse-conditional first Vulkan "
                "chunk, but VK_EXT_conditional_rendering is unavailable"
            )
        if self.chunk_limit > 1 and self.counter is None:
            raise TaichiRuntimeError(
                "Chunked Graph while regions require a device counter"
            )
        self._condition = _compile_sequential_runtime_node(
            (condition,),
            name=f"{name}_condition",
            region_kind="while_condition",
        )
        self._chunks = {}
        chunk = 1
        while chunk <= self.chunk_limit and chunk <= self.max_iterations:
            self._chunks[chunk] = _compile_sequential_runtime_node(
                (body, condition),
                repetitions=chunk,
                name=f"{name}_body_condition_{chunk}",
                region_kinds=("while_body", "while_condition"),
            )
            chunk *= 2
        self._vulkan_structured = (
            _compile_sequential_runtime_node(
                (condition, body, condition),
                name=f"{name}_vulkan_structured",
                region_kinds=(
                    "while_condition",
                    "while_body",
                    "while_condition",
                ),
            )
            if arch == _ti_core.Arch.vulkan
            and not self._has_nested_control
            and self.max_iterations
            else None
        )
        self._vulkan_nested = None
        self._vulkan_nested_inner = None
        self._vulkan_nested_boundaries = None
        self._vulkan_nested_reason = "not_nested"
        self._cuda_nested = None
        self._cuda_nested_inner = None
        self._cuda_nested_boundaries = None
        self._cuda_nested_reason = "not_nested"
        self._cuda_nested_control_lowering = None
        self._cuda_nested_submission_options = {}
        if self._has_nested_control and lowering_mode != "portable":
            nested = _compile_native_nested_while_runtime_node(
                condition,
                body,
                outer_name=name,
                outer_predicate=predicate,
                outer_counter=counter,
                outer_status=status,
                outer_max_iterations=self.max_iterations,
            )
            if arch == _ti_core.Arch.vulkan:
                (
                    self._vulkan_nested,
                    self._vulkan_nested_inner,
                    self._vulkan_nested_boundaries,
                    self._vulkan_nested_reason,
                ) = nested
            elif arch == _ti_core.Arch.cuda:
                (
                    self._cuda_nested,
                    self._cuda_nested_inner,
                    self._cuda_nested_boundaries,
                    self._cuda_nested_reason,
                ) = nested
                if self._cuda_nested is not None:
                    capabilities = dict(_ti_core.cuda_conditional_graph_capabilities())
                    required_conditional = False
                    self._cuda_nested_control_lowering = (
                        _cuda_nested_structured_control_lowering(_control_recipe)
                    )
                    compact = (
                        self._cuda_nested_control_lowering
                        == _CUDA_NESTED_CONDITIONAL_ROUTE
                    )
                    eligible = (
                        self._cuda_nested.nested_conditional_eligible
                        if compact
                        else self._cuda_nested.nested_expanded_eligible
                    )
                    prefer_compact = (
                        not compact
                        and not self._cuda_nested.nested_expanded_preferred
                    )
                    if (
                        (not eligible or prefer_compact)
                        and not compact
                        and _control_recipe is None
                        and os.environ.get("TI_GRAPH_CUDA_FORCE_MASKED_CONTROL", "0") != "1"
                        and self._cuda_nested.nested_conditional_eligible
                        and capabilities.get("nested_conditional_graph_available", False)
                        and capabilities.get("nested_explicit_route_compiled", False)
                    ):
                        # Qualified provider commands require the compact route.
                        # Keep the default cost preference separate from explicit
                        # expanded-route qualification.
                        self._cuda_nested_control_lowering = _CUDA_NESTED_CONDITIONAL_ROUTE
                        required_conditional = True
                        eligible = True
                    if not eligible:
                        self._cuda_nested_control_lowering = None
                        unavailable_reason = (
                            "conditional_body_unsupported"
                            if compact
                            else "backend_command_requires_conditional"
                            if self._cuda_nested.nested_requires_conditional
                            else "encoded_action_budget_exceeded"
                        )
                        if lowering_mode == "native_required":
                            self._cuda_nested_reason = unavailable_reason
                        if _control_recipe is not None:
                            raise TaichiRuntimeError(
                                "Selected nested control recipe is unavailable: "
                                + unavailable_reason
                            )
                    if capabilities.get("nested_explicit_route_compiled", False):
                        self._cuda_nested_submission_options = {
                            "execution_route": (
                                {
                                    _CUDA_NESTED_CONDITIONAL_ROUTE: "conditional",
                                    _CUDA_NESTED_DEVICE_UPDATE_ROUTE: "device_update",
                                    _CUDA_NESTED_MASKED_ROUTE: "masked",
                                }.get(self._cuda_nested_control_lowering, "auto")
                                if _control_recipe is not None or required_conditional
                                else "auto"
                            )
                        }
        elif self._has_nested_control:
            self._vulkan_nested_reason = "outer_portable_lowering_requested"
            self._cuda_nested_reason = "outer_portable_lowering_requested"
        dependency_nodes = (
            self._condition,
            *self._chunks.values(),
            *(
                (self._vulkan_structured,)
                if self._vulkan_structured is not None
                else ()
            ),
            *((self._vulkan_nested,) if self._vulkan_nested is not None else ()),
            *((self._cuda_nested,) if self._cuda_nested is not None else ()),
        )
        self.temporary_actions = _merge_temporary_actions(dependency_nodes)
        self.temporary_runtime_arg_names = frozenset().union(
            *(node.temporary_runtime_arg_names for node in dependency_nodes)
        )
        self.fixed_runtime_args = _merge_fixed_runtime_args(dependency_nodes)
        self.recording_runtime_arg_names = frozenset().union(
            *(node.recording_runtime_arg_names for node in dependency_nodes)
        )
        self.derived_runtime_arg_names = _merge_derived_runtime_arg_names(
            dependency_nodes
        )
        self.runtime_arg_names = self.recording_runtime_arg_names.difference(
            (
                *self.fixed_runtime_args,
                *self.temporary_runtime_arg_names,
                *self.derived_runtime_arg_names,
            )
        )
        active_sequences = (
            (condition,) if self.max_iterations == 0 else (condition, body)
        )
        self.lifetime_leases = tuple(
            lease
            for sequence in active_sequences
            for lease in sequence._lifetime_leases
        )
        self.source_native_count = sum(
            sequence._source_native_count for sequence in active_sequences
        )
        # A zero-budget loop executes only its initial condition. Retain the
        # complete declarative body for reconstruction, but expose manifests
        # from the same reachable regions as the count and lifetime leases.
        self.native_action_manifests = tuple(
            manifest
            for sequence in active_sequences
            for manifest in sequence._native_action_manifests
        )
        self.snode_tree_dependencies = frozenset().union(
            *(node.snode_tree_dependencies for node in dependency_nodes)
        )
        self.snode_tree_dependency_info = frozenset().union(
            *(node.snode_tree_dependency_info for node in dependency_nodes)
        )
        self.ir_node = WhileRegion(
            predicate=predicate,
            max_iterations=self.max_iterations,
            condition=SequentialRegion(
                tuple(condition._ir_nodes), name=f"{name}_condition"
            ),
            body=SequentialRegion(tuple(body._ir_nodes), name=f"{name}_body"),
            control_inputs=self.control_inputs,
            carried_state=self.carried_state,
            counter=counter,
            status=status,
            chunk_size=self.chunk_limit,
            compound_chunk_size=self.compound_chunk_limit,
            vulkan_first_chunk_strategy=self.vulkan_first_chunk_strategy,
            masked_execution=self.masked_execution,
            lowering_mode=lowering_mode,
            name=name,
        )
        self._last_report = None
        self._native_jit_cache = _ti_core.CompiledGraphJITCache()
        self._submission_diagnostics = False
        self._native_region_caches = {}
        self._trial_masked_caches = {}
        self._vulkan_chunk_limits = {}
        self._native_upgrade_eligible, self._native_upgrade_reason = (
            _while_upgrade_status(
                arch,
                lowering_mode,
                requested_recipe=_control_recipe,
            )
        )
        self._cuda_control_lowering = (
            _cuda_structured_control_lowering(requested_recipe=_control_recipe)
            if arch == _ti_core.Arch.cuda
            else None
        )
        if self._has_nested_control:
            nested_compiled = self._vulkan_nested is not None or (
                self._cuda_nested is not None
                and self._cuda_nested_control_lowering is not None
            )
            self._native_upgrade_eligible = nested_compiled
            self._native_upgrade_reason = (
                "eligible_nested_bounded"
                if nested_compiled
                else (
                    self._vulkan_nested_reason
                    if arch == _ti_core.Arch.vulkan
                    else self._cuda_nested_reason
                )
            )
            self._native_submission_eligible = nested_compiled
            if lowering_mode == "native_required" and not nested_compiled:
                raise TaichiRuntimeError(
                    f"Graph while {name!r} native nested lowering unavailable: "
                    f"{self._native_upgrade_reason}"
                )
        # Synchronous diagnostics still need a caller counter to report
        # exact iterations after replay. Submission only consumes the
        # predicate. Keep native_required and nested contracts unchanged.
        self._predicate_submission = (
            self.counter is None and self._native_upgrade_eligible and self._native_submission_eligible
            and lowering_mode == "auto" and not self._has_nested_control
            and not impl.current_cfg().debug and self.max_iterations <= 0x7fffffff
            and not self.source_native_count and not self.temporary_actions
            and condition._component_capture is None and body._component_capture is None
            and all(_plain_snapshot_segment(part) and part.publication_variant is None
                    and part.physical_dispatch_count == part.dispatch_count
                    for part in dependency_nodes)
            and (arch != _ti_core.Arch.vulkan or self.compound_chunk_count <= 8)
        )
        self._counted_submission = None
        self._submission_counter = self.counter
        if self._predicate_submission and arch == _ti_core.Arch.vulkan and self.max_iterations:
            # The existing Vulkan packet ABI reserves a separate counter
            # binding. Only synchronous terminal readback reads this word.
            scope = condition.create_sequential(private_scope=True)
            self._submission_counter = scope.private_ndarray("counter", i32, (), exclusive_submission=False).name
            self.fixed_runtime_args.update(scope._fixed_runtime_args)
        if self._native_upgrade_eligible and self.counter is None:
            if lowering_mode == "native_required":
                raise TaichiRuntimeError(
                    "Native Graph while lowering requires an exact " "iteration counter"
                )
            self._native_upgrade_eligible = False
            self._native_upgrade_reason = "exact_counter_required"

        # Everything below describes the materialized control topology. A
        # Graph is invalidated across runtime reinitialization, so none of
        # these facts can change during replay. Keep the replay path focused
        # on the predicate/counter/status resources that are genuinely
        # invocation-dependent.
        self._supports_native_submission = (
            self.lowering_mode in ("auto", "portable")
            if arch in (_ti_core.Arch.x64, _ti_core.Arch.arm64)
            else (
                self.lowering_mode in ("auto", "native_required")
                and (self._predicate_submission or (self._native_upgrade_eligible and self.counter is not None))
                and self._native_submission_eligible
            )
        )
        self._portable_max_chunk = max(self._chunks, default=1)
        nested_inners = self._vulkan_nested_inner or self._cuda_nested_inner or ()
        self._nested_inner_max_iterations = tuple(
            inner.max_iterations for inner in nested_inners
        )
        self._nested_inner_compound_chunk_limits = tuple(
            inner.compound_chunk_limit for inner in nested_inners
        )
        # Only the native flat Vulkan route consumes this tuple, and that
        # route already has a <=512-iteration eligibility bound. Keeping it
        # empty elsewhere avoids turning an intentionally large portable or
        # CUDA iteration budget into persistent host memory at Graph build.
        self._vulkan_chunk_iterations = (
            tuple(
                min(
                    self.compound_chunk_limit,
                    self.max_iterations - offset,
                )
                for offset in range(
                    0,
                    self.max_iterations,
                    self.compound_chunk_limit,
                )
            )
            if arch == _ti_core.Arch.vulkan
            and self._supports_native_submission
            and not self._has_nested_control
            else ()
        )

    def _select_chunk(self, remaining):
        if self._portable_exact_nested:
            return 1
        bounded = min(int(remaining), self._portable_max_chunk)
        return 1 << (bounded.bit_length() - 1)

    def _mark_nested_portable(self):
        # The enclosing control node owns native depth-2 lowering. Mark the
        # child so portable synchronous execution may still reuse its flat
        # backend replay when the parent itself is not submitted.
        self._nested_subregion = True

    @property
    def supports_native_submission(self):
        return self._supports_native_submission

    def new_submission_cache(self):
        # Slot and telemetry caches can first appear after the caller's
        # diagnostic opt-in. Enable counters before their first replay.
        cache = _ti_core.CompiledGraphJITCache()
        if self._submission_diagnostics:
            cache._debug_graph_stats()
        return cache

    def prepare_counted_submission(self):
        if self._counted_submission is not None or not self.max_iterations:
            return
        # Reuse the exact recorded tasks, including the tail condition.
        # Insert one tick at the start of the gated span. Never instrument
        # an ordinary replay or change its capture key.
        vulkan = impl.current_cfg().arch == _ti_core.Arch.vulkan
        source = self._vulkan_structured if vulkan else self._chunks[1]
        boundary = self.condition_dispatch_count if vulkan else 0
        builder = _new_runtime_graph_builder(())
        prefix = "__ti_while_telemetry"
        while prefix in self.recording_runtime_arg_names or prefix + "_index" in self.recording_runtime_arg_names:
            prefix += "_"
        symbols = (Arg(ArgKind.NDARRAY, prefix, i32, ndim=1), Arg(ArgKind.SCALAR, prefix + "_index", i32))
        tick = gen_cpp_kernel(_count_graph_iteration, symbols)
        metadata = source.compiled_graph._dispatch_metadata
        for i, (dispatch, desc) in enumerate(zip(source.recording_dispatches, metadata, strict=True)):
            if i == boundary:
                builder.dispatch(tick, symbols, "")
            builder.dispatch(dispatch.kernel, dispatch.args, desc["dispatch_label"])
        self._counted_submission = builder.compile(), self.new_submission_cache(), prefix

    def run_for_submission(self, context, temporaries=None, *, measurement=None):
        if not self.supports_native_submission:
            raise TaichiRuntimeError(
                "Graph while submission requires a submission-capable "
                "native_required backend lowering"
            )
        if impl.current_cfg().arch in (_ti_core.Arch.x64, _ti_core.Arch.arm64):
            self.run(context, temporaries)
            return
        self._last_report = None
        if self._has_nested_control:
            runtime_args = context.runtime_args()
            nested = (
                self._vulkan_nested
                if impl.current_cfg().arch == _ti_core.Arch.vulkan
                else self._cuda_nested
            )
            inners = (
                self._vulkan_nested_inner
                if impl.current_cfg().arch == _ti_core.Arch.vulkan
                else self._cuda_nested_inner
            )
            boundaries = (
                self._vulkan_nested_boundaries
                if impl.current_cfg().arch == _ti_core.Arch.vulkan
                else self._cuda_nested_boundaries
            )
            if nested is None or inners is None or boundaries is None:
                raise TaichiRuntimeError(
                    "Native nested Graph while submission became unavailable"
                )

            def control_ndarray(name):
                if name is None:
                    return None
                return getattr(runtime_args[name], "arr", None)

            outer_predicate = control_ndarray(self.predicate)
            outer_counter = control_ndarray(self.counter)
            outer_status = control_ndarray(self.status)
            inner_predicates = tuple(
                control_ndarray(inner.predicate) for inner in inners
            )
            inner_counters = tuple(control_ndarray(inner.counter) for inner in inners)
            inner_statuses = tuple(control_ndarray(inner.status) for inner in inners)
            if any(
                value is None
                for value in (
                    outer_predicate,
                    outer_counter,
                    *inner_predicates,
                    *inner_counters,
                )
            ):
                raise TaichiRuntimeError(
                    "Native nested Graph while submission requires ndarray "
                    "predicate and counter resources"
                )
            if (self.status is not None and outer_status is None) or any(
                inner.status is not None and inner_status is None
                for inner, inner_status in zip(inners, inner_statuses)
            ):
                raise TaichiRuntimeError(
                    "Native nested Graph while submission requires ndarray "
                    "status resources"
                )
            outer_condition_count, inner_boundaries = boundaries
            flattened_args = context.flattened_args(nested.recording_runtime_arg_names)
            if impl.current_cfg().arch == _ti_core.Arch.vulkan:
                result = dict(
                    nested.compiled_graph.jit_run_bounded_vulkan_nested_sequence_cached(
                        context.compile_config(),
                        flattened_args,
                        self._native_jit_cache,
                        outer_predicate,
                        outer_counter,
                        inner_predicates,
                        inner_counters,
                        outer_condition_count,
                        inner_boundaries,
                        self.max_iterations,
                        self._nested_inner_max_iterations,
                        self._nested_inner_compound_chunk_limits,
                        outer_status,
                        inner_statuses,
                        False,
                    )
                )
                submitted = bool(result.get("submitted", False))
            else:
                submitted = bool(
                    nested.compiled_graph.jit_submit_bounded_cuda_nested_sequence_cached(
                        context.compile_config(),
                        flattened_args,
                        self._native_jit_cache,
                        outer_predicate,
                        outer_counter,
                        inner_predicates,
                        inner_counters,
                        outer_condition_count,
                        inner_boundaries,
                        self.max_iterations,
                        self._nested_inner_max_iterations,
                        outer_status,
                        inner_statuses,
                        self._cuda_nested_control_lowering
                        == _CUDA_NESTED_DEVICE_UPDATE_ROUTE,
                        **self._cuda_nested_submission_options,
                    )
                )
            if not submitted:
                raise TaichiRuntimeError(
                    "Native nested Graph while submission became unavailable; "
                    "synchronous fallback is disabled"
                )
            return
        if self.max_iterations == 0:
            self._condition.run(context)
            return
        vulkan = impl.current_cfg().arch == _ti_core.Arch.vulkan
        source = self._vulkan_structured if vulkan else self._chunks[1]
        graph, cache = source.compiled_graph, self._native_jit_cache
        flattened_args = context.flattened_args(source.recording_runtime_arg_names)
        if measurement is not None:
            recorder, index = measurement
            graph, cache, prefix = self._counted_submission
            flattened_args = dict(flattened_args)
            flattened_args.update(_GraphRunContext()._flatten_runtime_args({prefix: recorder._storage}))
            flattened_args[prefix + "_index"] = index * recorder._VALUES_PER_REGION + recorder._VALUES_PER_PHASE + 1
        if vulkan:
            runtime_args = context.runtime_args()
            predicate_object = runtime_args[self.predicate]
            counter_object = runtime_args[self._submission_counter]
            status_object = (
                runtime_args[self.status] if self.status is not None else None
            )
            predicate_ndarray = getattr(predicate_object, "arr", None)
            counter_ndarray = getattr(counter_object, "arr", None)
            status_ndarray = (
                getattr(status_object, "arr", None)
                if status_object is not None
                else None
            )
            if predicate_ndarray is None or counter_ndarray is None:
                raise TaichiRuntimeError(
                    "Native Vulkan Graph while submission requires ndarray "
                    "predicate and counter resources"
                )
            if status_object is not None and status_ndarray is None:
                raise TaichiRuntimeError(
                    "Native Vulkan Graph while submission requires an "
                    "ndarray status resource"
                )

            chunk_count = self.compound_chunk_count
            if chunk_count > 8:
                raise TaichiRuntimeError(
                    "Native Vulkan Graph while submission exceeds the fixed "
                    "eight-slot compound chunk budget"
                )
            submitted = graph.jit_submit_bounded_vulkan_compound_cached(
                context.compile_config(),
                flattened_args,
                cache,
                predicate_ndarray,
                counter_ndarray,
                self.condition_dispatch_count,
                self._vulkan_chunk_iterations,
                status_ndarray,
                _vulkan_compound_strategy_codes(
                    chunk_count, self.vulkan_first_chunk_strategy
                ),
            )
            if not submitted:
                raise TaichiRuntimeError(
                    "Native Vulkan Graph while compound submission "
                    "became unavailable; synchronous fallback is disabled"
                )
            return

        self._condition.run(context)
        predicate_object = context.runtime_args()[self.predicate]
        predicate_ndarray = getattr(predicate_object, "arr", None)
        if predicate_ndarray is None:
            raise TaichiRuntimeError(
                "Native CUDA Graph while submission requires an ndarray predicate"
            )
        native_run = (
            graph.jit_run_bounded_cuda_masked_cached
            if self._cuda_control_lowering == "cuda_masked_bounded_graph"
            else graph.jit_run_bounded_cuda_cached
        )
        submitted = native_run(
            context.compile_config(),
            flattened_args,
            cache,
            predicate_ndarray,
            self.max_iterations,
            True,
        )
        if not submitted:
            raise TaichiRuntimeError(
                "Native CUDA Graph while submission became unavailable; "
                "synchronous fallback is disabled"
            )

    def _run_vulkan_nested_structured(
        self,
        context,
        runtime_args,
        transfer_before,
    ):
        if (
            impl.current_cfg().arch != _ti_core.Arch.vulkan
            or self._vulkan_nested is None
            or self._vulkan_nested_inner is None
            or self._vulkan_nested_boundaries is None
            or len(self._vulkan_nested_inner) != 1
            or context.control_trace_enabled()
        ):
            return False
        native_run = getattr(
            self._vulkan_nested.compiled_graph,
            "jit_run_bounded_vulkan_nested_cached",
            None,
        )
        if native_run is None:
            return False

        inner = self._vulkan_nested_inner[0]

        def control_ndarray(name):
            if name is None:
                return None
            return getattr(runtime_args[name], "arr", None)

        outer_predicate = control_ndarray(self.predicate)
        outer_counter = control_ndarray(self.counter)
        outer_status = control_ndarray(self.status)
        inner_predicate = control_ndarray(inner.predicate)
        inner_counter = control_ndarray(inner.counter)
        inner_status = control_ndarray(inner.status)
        if any(
            value is None
            for value in (
                outer_predicate,
                outer_counter,
                inner_predicate,
                inner_counter,
            )
        ):
            return False
        if self.status is not None and outer_status is None:
            return False
        if inner.status is not None and inner_status is None:
            return False

        outer_condition_count, inner_boundaries = self._vulkan_nested_boundaries
        inner_condition_begin, inner_body_begin, outer_suffix_begin = inner_boundaries[
            0
        ]
        result = dict(
            native_run(
                context.compile_config(),
                context.flattened_args(self._vulkan_nested.recording_runtime_arg_names),
                self._native_jit_cache,
                outer_predicate,
                outer_counter,
                inner_predicate,
                inner_counter,
                outer_condition_count,
                inner_condition_begin,
                inner_body_begin,
                outer_suffix_begin,
                self.max_iterations,
                inner.max_iterations,
                inner.compound_chunk_limit,
                outer_status,
                inner_status,
            )
        )
        if not result.get("submitted", False):
            return False

        outer_logical = int(result["outer_logical_iterations"])
        outer_encoded = int(result["outer_encoded_iterations"])
        outer_initial_counter = int(result["outer_initial_counter"])
        outer_final_counter = int(result["outer_final_counter"])
        if (
            outer_logical < 0
            or outer_logical > outer_encoded
            or outer_encoded > self.max_iterations
            or outer_final_counter - outer_initial_counter != outer_logical
        ):
            raise TaichiRuntimeError(
                "Vulkan nested Graph while returned invalid outer iteration counts"
            )

        inner_logical = tuple(
            int(value) for value in result["inner_logical_iterations"]
        )
        inner_encoded = tuple(
            int(value)
            for value in result.get(
                "inner_encoded_iterations",
                (inner.max_iterations,) * len(inner_logical),
            )
        )
        inner_initial_counters = tuple(
            int(value) for value in result["inner_initial_counters"]
        )
        inner_final_counters = tuple(
            int(value) for value in result["inner_final_counters"]
        )
        inner_final_predicates = tuple(
            int(value) for value in result["inner_final_predicates"]
        )
        expected_inner_count = outer_logical
        inner_vectors = (
            inner_logical,
            inner_encoded,
            inner_initial_counters,
            inner_final_counters,
            inner_final_predicates,
        )
        if any(len(values) != expected_inner_count for values in inner_vectors):
            raise TaichiRuntimeError(
                "Vulkan nested Graph while returned incomplete inner telemetry"
            )
        if any(
            logical < 0
            or logical > encoded
            or encoded > inner.max_iterations
            or final_counter - initial_counter != logical
            for logical, encoded, initial_counter, final_counter in zip(
                inner_logical,
                inner_encoded,
                inner_initial_counters,
                inner_final_counters,
            )
        ):
            raise TaichiRuntimeError(
                "Vulkan nested Graph while returned invalid inner iteration counts"
            )

        inner_initial_statuses = tuple(
            int(value) for value in result.get("inner_initial_statuses", ())
        )
        inner_final_statuses = tuple(
            int(value) for value in result.get("inner_final_statuses", ())
        )
        if inner.status is not None and (
            len(inner_initial_statuses) != expected_inner_count
            or len(inner_final_statuses) != expected_inner_count
        ):
            raise TaichiRuntimeError(
                "Vulkan nested Graph while returned incomplete inner status telemetry"
            )

        observation_bytes = int(result["observation_bytes"])
        control_bytes = int(result["control_bytes"])
        indirect_dispatches = int(result["indirect_dispatches"])
        controller_dispatches = int(result["controller_dispatches"])
        controller_invocations = int(result["controller_invocations"])
        zero_dispatches = int(result["zero_dispatches"])
        if expected_inner_count:
            last = expected_inner_count - 1
            last_encoded = inner_encoded[last]
            last_initial_status = (
                inner_initial_statuses[last] if inner.status is not None else None
            )
            last_final_status = (
                inner_final_statuses[last] if inner.status is not None else None
            )
            inner._last_report = GraphWhileReport(
                name=inner.name,
                region_path=inner.region_path,
                structured_depth=inner.control_depth,
                backend="vulkan",
                lowering="vulkan_nested_compact_indirect",
                max_iterations=inner.max_iterations,
                logical_iterations=inner_logical[last],
                executed_iterations=last_encoded,
                overshoot_iterations=last_encoded - inner_logical[last],
                observation_boundaries=(0, last_encoded),
                predicate_values=(inner_final_predicates[last],),
                counter_values=(
                    inner_initial_counters[last],
                    inner_final_counters[last],
                ),
                status_resource=inner.status,
                status_values=(
                    (last_initial_status, last_final_status)
                    if inner.status is not None
                    else ()
                ),
                chunk_sizes=((last_encoded,) if last_encoded else ()),
                observation_batches=1,
                observation_scalar_count=(4 if inner.status is not None else 3),
                device_to_host_bytes=0,
                initial_counter=inner_initial_counters[last],
                final_counter=inner_final_counters[last],
                initial_status=last_initial_status,
                final_status=last_final_status,
                native_upgrade_eligible=True,
                native_upgrade_reason="selected_nested_tree",
                persistent_staging_bytes=0,
                staging_allocations=0,
                staging_reuses=0,
                packed_observation_batches=1,
                direct_observation_batches=0,
                staging_fallback_batches=0,
                packed_observation_bytes=0,
                condition_dispatch_count=inner.condition_dispatch_count,
                body_dispatch_count=inner.body_dispatch_count,
                control_inputs=inner.control_inputs,
                carried_state=inner.carried_state,
                logical_body_dispatch_count=(
                    inner_logical[last] * inner.body_dispatch_count
                ),
                control_arena_bytes=control_bytes,
                encoded_iterations=last_encoded,
                masked_iterations=last_encoded - inner_logical[last],
            )

        outer_initial_status = (
            int(result["outer_initial_status"]) if self.status is not None else None
        )
        outer_final_status = (
            int(result["outer_final_status"]) if self.status is not None else None
        )
        outer_initial_predicate = int(result["outer_initial_predicate"])
        outer_final_predicate = int(result["outer_final_predicate"])
        transfer_after = impl.get_runtime().prog._graph_observation_staging_stats()

        def transfer_delta(name):
            return int(transfer_after[name]) - int(transfer_before[name])

        self._last_report = GraphWhileReport(
            name=self.name,
            region_path=self.region_path,
            structured_depth=self.control_depth,
            backend="vulkan",
            lowering="vulkan_nested_conditional_compact_indirect",
            max_iterations=self.max_iterations,
            logical_iterations=outer_logical,
            executed_iterations=outer_encoded,
            overshoot_iterations=outer_encoded - outer_logical,
            observation_boundaries=(0, outer_encoded),
            predicate_values=(outer_initial_predicate, outer_final_predicate),
            counter_values=(outer_initial_counter, outer_final_counter),
            status_resource=self.status,
            status_values=(
                (outer_initial_status, outer_final_status)
                if self.status is not None
                else ()
            ),
            chunk_sizes=((outer_encoded,) if outer_encoded else ()),
            observation_batches=1,
            observation_scalar_count=(
                4 + len(inner_logical) * (5 if inner.status is not None else 3)
            ),
            device_to_host_bytes=observation_bytes,
            initial_counter=outer_initial_counter,
            final_counter=outer_final_counter,
            initial_status=outer_initial_status,
            final_status=outer_final_status,
            native_upgrade_eligible=True,
            native_upgrade_reason="selected_nested_tree",
            persistent_staging_bytes=0,
            staging_allocations=transfer_delta("allocations"),
            staging_reuses=transfer_delta("reuses"),
            packed_observation_batches=1,
            direct_observation_batches=0,
            staging_fallback_batches=0,
            packed_observation_bytes=observation_bytes,
            condition_dispatch_count=self.condition_dispatch_count,
            body_dispatch_count=self.body_dispatch_count,
            control_inputs=self.control_inputs,
            carried_state=self.carried_state,
            indirect_dispatch_count=indirect_dispatches,
            controller_dispatch_count=controller_dispatches,
            controller_invocation_count=controller_invocations,
            logical_body_dispatch_count=outer_logical * self.body_dispatch_count,
            zero_dispatch_count=zero_dispatches,
            control_arena_bytes=control_bytes,
            nested_region_path=inner.region_path,
            nested_logical_iterations=inner_logical,
            nested_encoded_iterations=inner_encoded,
            encoded_iterations=outer_encoded,
            masked_iterations=outer_encoded - outer_logical,
        )
        return True

    def _run_vulkan_structured(self, context, runtime_args, transfer_before):
        if (
            impl.current_cfg().arch != _ti_core.Arch.vulkan
            or not self._native_upgrade_eligible
            or self._vulkan_structured is None
        ):
            return False
        predicate_object = runtime_args[self.predicate]
        counter_object = runtime_args[self.counter]
        status_object = runtime_args[self.status] if self.status is not None else None
        predicate_ndarray = getattr(predicate_object, "arr", None)
        counter_ndarray = getattr(counter_object, "arr", None)
        status_ndarray = (
            getattr(status_object, "arr", None) if status_object is not None else None
        )
        unavailable = None
        if predicate_ndarray is None:
            unavailable = "predicate_ndarray_required"
        elif counter_ndarray is None:
            unavailable = "counter_ndarray_required"
        elif status_object is not None and status_ndarray is None:
            unavailable = "status_ndarray_required"
        if unavailable is not None:
            if self.lowering_mode == "native_required":
                raise TaichiRuntimeError(
                    "Graph while native Vulkan lowering failed: " f"{unavailable}"
                )
            return False

        flattened_args = context.flattened_args(
            self._vulkan_structured.recording_runtime_arg_names
        )
        strategy_code = _vulkan_structured_strategy()

        def run_chunk(iterations, *, execute_initial_dispatches):
            return dict(
                self._vulkan_structured.compiled_graph.jit_run_bounded_vulkan_cached(
                    context.compile_config(),
                    flattened_args,
                    self._native_jit_cache,
                    predicate_ndarray,
                    counter_ndarray,
                    self.condition_dispatch_count,
                    iterations,
                    status_ndarray,
                    execute_initial_dispatches,
                    strategy_code,
                )
            )

        requested_chunk_limit = min(
            self.max_iterations,
            (
                self.compound_chunk_limit
                if self._nested_subregion
                else self.max_iterations
            ),
        )
        chunk_limit = self._vulkan_chunk_limits.get(
            (strategy_code, requested_chunk_limit)
        )
        first_result = None
        if chunk_limit is None:
            first_result = run_chunk(
                requested_chunk_limit,
                execute_initial_dispatches=True,
            )
            if first_result["submitted"]:
                chunk_limit = requested_chunk_limit
            elif strategy_code in (0, 1) and requested_chunk_limit > 1:
                chunk_limit = min(requested_chunk_limit, 64)
                while chunk_limit >= 1:
                    first_result = run_chunk(
                        chunk_limit,
                        execute_initial_dispatches=True,
                    )
                    if first_result["submitted"]:
                        break
                    chunk_limit //= 2
            if not first_result["submitted"]:
                if self.lowering_mode == "native_required":
                    raise TaichiRuntimeError(
                        "Graph while native Vulkan structured lowering "
                        "became unavailable"
                    )
                return False
            self._vulkan_chunk_limits[(strategy_code, requested_chunk_limit)] = (
                chunk_limit
            )

        results = []
        remaining = self.max_iterations
        execute_initial_dispatches = True
        while True:
            iterations = min(remaining, chunk_limit)
            result = (
                first_result
                if first_result is not None and not results
                else run_chunk(
                    iterations,
                    execute_initial_dispatches=execute_initial_dispatches,
                )
            )
            first_result = None
            if not result["submitted"]:
                if self.lowering_mode == "native_required":
                    raise TaichiRuntimeError(
                        "Graph while native Vulkan structured lowering "
                        "became unavailable during chunk replay"
                    )
                return False
            results.append(result)
            encoded_chunk = int(result["encoded_iterations"])
            logical_chunk = int(result["logical_iterations"])
            if (
                encoded_chunk != iterations
                or logical_chunk < 0
                or logical_chunk > encoded_chunk
            ):
                raise TaichiRuntimeError(
                    "Vulkan Graph while runtime returned an invalid chunk result"
                )
            remaining -= encoded_chunk
            if remaining == 0 or int(result["predicate"]) == 0 or encoded_chunk == 0:
                break
            execute_initial_dispatches = False

        strategy_names = {
            1: "compact_indirect",
            2: "chained_indirect",
            3: "conditional",
            4: "coarse_conditional",
        }
        strategies = {int(result["strategy"]) for result in results}
        if len(strategies) != 1:
            raise TaichiRuntimeError(
                "Vulkan Graph while changed control strategy during chunk replay"
            )
        strategy = strategy_names.get(strategies.pop())
        if strategy is None:
            raise TaichiRuntimeError(
                "Vulkan Graph while runtime returned an invalid control strategy"
            )

        logical = sum(int(result["logical_iterations"]) for result in results)
        encoded = sum(int(result["encoded_iterations"]) for result in results)
        if logical < 0 or logical > encoded or encoded > self.max_iterations:
            raise TaichiRuntimeError(
                "Vulkan Graph while runtime returned an invalid logical "
                "iteration count"
            )
        final_predicate = int(results[-1]["predicate"])
        final_counter = int(results[-1]["counter"])
        final_status = int(results[-1]["status"]) if status_object is not None else None
        initial_status = (
            int(results[0]["initial_status"]) if status_object is not None else None
        )
        initial_counter = final_counter - logical
        observation_bytes = sum(int(result["observation_bytes"]) for result in results)
        chunk_sizes = tuple(
            int(result["encoded_iterations"])
            for result in results
            if int(result["encoded_iterations"]) != 0
        )
        boundaries = []
        boundary = 0
        for chunk in chunk_sizes:
            boundary += chunk
            boundaries.append(boundary)
        chunked = chunk_limit < self.max_iterations
        transfer_after = impl.get_runtime().prog._graph_observation_staging_stats()

        def transfer_delta(name):
            return int(transfer_after[name]) - int(transfer_before[name])

        self._last_report = GraphWhileReport(
            name=self.name,
            region_path=self.region_path,
            structured_depth=self.control_depth,
            backend="vulkan",
            lowering=(
                f"vulkan_chunked_{strategy}" if chunked else f"vulkan_{strategy}"
            ),
            max_iterations=self.max_iterations,
            logical_iterations=logical,
            executed_iterations=encoded,
            overshoot_iterations=encoded - logical,
            observation_boundaries=tuple(boundaries),
            predicate_values=tuple(int(result["predicate"]) for result in results),
            counter_values=tuple(int(result["counter"]) for result in results),
            status_resource=self.status,
            status_values=(
                (
                    initial_status,
                    *(int(result["status"]) for result in results),
                )
                if final_status is not None
                else ()
            ),
            chunk_sizes=chunk_sizes,
            observation_batches=len(results),
            observation_scalar_count=5 * len(results),
            device_to_host_bytes=observation_bytes,
            initial_counter=initial_counter,
            final_counter=final_counter,
            initial_status=initial_status,
            final_status=final_status,
            native_upgrade_eligible=True,
            native_upgrade_reason=("selected_chunked" if chunked else "selected"),
            # Terminal buffers belong to the backend replay slots and are
            # included in backend persistent bytes, not in the Program's
            # portable observation-staging arena.
            persistent_staging_bytes=0,
            staging_allocations=0,
            staging_reuses=0,
            packed_observation_batches=len(results),
            direct_observation_batches=0,
            staging_fallback_batches=0,
            packed_observation_bytes=observation_bytes,
            condition_dispatch_count=self.condition_dispatch_count,
            body_dispatch_count=self.body_dispatch_count,
            control_inputs=self.control_inputs,
            carried_state=self.carried_state,
            indirect_dispatch_count=sum(
                int(result["indirect_dispatches"]) for result in results
            ),
            controller_dispatch_count=sum(
                int(result["controller_dispatches"]) for result in results
            ),
            controller_invocation_count=sum(
                int(result["controller_invocations"]) for result in results
            ),
            logical_body_dispatch_count=logical * self.body_dispatch_count,
            zero_dispatch_count=sum(
                int(result["zero_dispatches"]) for result in results
            ),
            control_arena_bytes=max(int(result["control_bytes"]) for result in results),
            encoded_iterations=encoded,
            masked_iterations=encoded - logical,
        )
        return True

    def run(self, context, temporaries=None):
        trace_frame = context.begin_control_trace(self)
        try:
            self._run(context, temporaries)
            context.end_control_trace(trace_frame, self._last_report)
        except BaseException:
            context.abort_control_trace(trace_frame)
            raise

    def _run(self, context, temporaries=None):
        runtime_args = context.runtime_args()
        predicate_object = runtime_args[self.predicate]
        counter_object = (
            runtime_args[self.counter] if self.counter is not None else None
        )
        status_object = runtime_args[self.status] if self.status is not None else None
        observations = []
        predicate_values = []
        counter_values = []
        status_values = []
        chunks = []
        executed = 0
        encoded_iterations = 0
        masked_iterations = 0
        observation_batches = 0
        observation_scalar_count = 0
        device_to_host_bytes = 0
        program = impl.get_runtime().prog
        arch = impl.current_cfg().arch
        use_transfer_planner = _control_transfer_uses_planner(arch)
        transfer_before = program._graph_observation_staging_stats()
        vulkan_nested_attempted = (
            arch == _ti_core.Arch.vulkan
            and self._vulkan_nested is not None
            and self._vulkan_nested_inner is not None
            and self._vulkan_nested_boundaries is not None
            and not context.control_trace_enabled()
        )
        if self._run_vulkan_nested_structured(
            context,
            runtime_args,
            transfer_before,
        ):
            return
        vulkan_native_attempted = (
            arch == _ti_core.Arch.vulkan
            and self._native_upgrade_eligible
            and self._vulkan_structured is not None
        )
        if self._run_vulkan_structured(context, runtime_args, transfer_before):
            return

        def observe_control(boundary):
            nonlocal observation_batches
            nonlocal observation_scalar_count
            nonlocal device_to_host_bytes
            values = [predicate_object]
            names = [self.predicate]
            if counter_object is not None:
                values.append(counter_object)
                names.append(self.counter)
            if status_object is not None:
                values.append(status_object)
                names.append(self.status)
            observed, byte_count = _control_scalar_values(
                values,
                names,
                use_transfer_planner=use_transfer_planner,
            )
            observation_batches += 1
            observation_scalar_count += len(observed)
            device_to_host_bytes += byte_count
            observations.append(boundary)
            predicate_values.append(observed[0])
            next_index = 1
            if counter_object is not None:
                counter_values.append(observed[next_index])
                next_index += 1
            if status_object is not None:
                status_values.append(observed[next_index])
            return observed[0]

        self._condition.run(context)
        predicate_value = observe_control(0)
        initial_counter = counter_values[-1] if counter_object is not None else None
        initial_status = status_values[-1] if status_object is not None else None
        active = predicate_value != 0
        native_selected = False
        native_reason = (
            "vulkan_nested_runtime_fallback"
            if vulkan_nested_attempted
            else (
                "vulkan_structured_runtime_fallback"
                if vulkan_native_attempted
                else self._native_upgrade_reason
            )
        )
        if (
            arch == _ti_core.Arch.cuda
            and active
            and self.max_iterations > 0
            and self._native_upgrade_eligible
            and not self._has_nested_control
        ):
            predicate_ndarray = getattr(predicate_object, "arr", None)
            if predicate_ndarray is None:
                native_reason = "predicate_ndarray_required"
            else:
                native_run = (
                    self._chunks[1].compiled_graph.jit_run_bounded_cuda_masked_cached
                    if self._cuda_control_lowering == "cuda_masked_bounded_graph"
                    else self._chunks[1].compiled_graph.jit_run_bounded_cuda_cached
                )
                native_selected = native_run(
                    context.compile_config(),
                    context.flattened_args(self.recording_runtime_arg_names),
                    self._native_jit_cache,
                    predicate_ndarray,
                    self.max_iterations,
                    True,
                )
                native_reason = (
                    f"selected_{self._cuda_control_lowering}"
                    if native_selected
                    else "conditional_capture_fallback"
                )
            if not native_selected and self.lowering_mode == "native_required":
                raise TaichiRuntimeError(
                    "Graph while native CUDA lowering failed: " f"{native_reason}"
                )
        if native_selected:
            predicate_value = observe_control(-1)
            logical_native = counter_values[-1] - initial_counter
            if logical_native < 0 or logical_native > self.max_iterations:
                raise TaichiRuntimeError(
                    "Graph while counter left its iteration budget"
                )
            active = predicate_value != 0
            if self._cuda_control_lowering == "cuda_masked_bounded_graph":
                executed = logical_native
                encoded_iterations = self.max_iterations
                masked_iterations = self.max_iterations - logical_native
            else:
                executed = self.max_iterations if active else logical_native
                encoded_iterations = executed
            observations[-1] = executed
            if encoded_iterations:
                chunks.append(encoded_iterations)

        while not native_selected and active and executed < self.max_iterations:
            chunk = self._select_chunk(self.max_iterations - executed)
            context.set_control_trace_iteration(self, executed)
            self._chunks[chunk].run(context)
            executed += chunk
            chunks.append(chunk)
            predicate_value = observe_control(executed)
            active = predicate_value != 0

        if not observations or observations[-1] != executed:
            observe_control(executed)
        final_counter = counter_values[-1] if counter_object is not None else None
        final_status = status_values[-1] if status_object is not None else None
        if final_counter is not None:
            logical = final_counter - initial_counter
            if logical < 0 or logical > executed:
                raise TaichiRuntimeError(
                    "Graph while counter must increase by no more than the "
                    "executed iteration count"
                )
        else:
            logical = executed
        lowering = (
            self._cuda_control_lowering
            if native_selected
            else (
                "cpu_host_loop"
                if arch in (_ti_core.Arch.x64, _ti_core.Arch.arm64)
                else (
                    "portable_chunk_replay"
                    if self.chunk_limit > 1
                    else "portable_exact_replay"
                )
            )
        )
        transfer_after = program._graph_observation_staging_stats()

        def transfer_delta(name):
            return int(transfer_after[name]) - int(transfer_before[name])

        self._last_report = GraphWhileReport(
            name=self.name,
            region_path=self.region_path,
            structured_depth=self.control_depth,
            backend=_backend_name(_ti_core.arch_name(arch)),
            lowering=lowering,
            max_iterations=self.max_iterations,
            logical_iterations=logical,
            executed_iterations=executed,
            overshoot_iterations=executed - logical,
            observation_boundaries=tuple(observations),
            predicate_values=tuple(predicate_values),
            counter_values=tuple(counter_values),
            status_resource=self.status,
            status_values=tuple(status_values),
            chunk_sizes=tuple(chunks),
            observation_batches=observation_batches,
            observation_scalar_count=observation_scalar_count,
            device_to_host_bytes=device_to_host_bytes,
            initial_counter=initial_counter,
            final_counter=final_counter,
            initial_status=initial_status,
            final_status=final_status,
            native_upgrade_eligible=self._native_upgrade_eligible,
            native_upgrade_reason=native_reason,
            persistent_staging_bytes=int(transfer_after["persistent_bytes"]),
            staging_allocations=transfer_delta("allocations"),
            staging_reuses=transfer_delta("reuses"),
            packed_observation_batches=transfer_delta("packed_batches"),
            direct_observation_batches=(
                transfer_delta("direct_batches")
                if use_transfer_planner
                else observation_batches
            ),
            staging_fallback_batches=transfer_delta("fallback_batches"),
            packed_observation_bytes=transfer_delta("packed_payload_bytes"),
            condition_dispatch_count=self.condition_dispatch_count,
            body_dispatch_count=self.body_dispatch_count,
            control_inputs=self.control_inputs,
            carried_state=self.carried_state,
            controller_dispatch_count=(
                self.max_iterations
                if native_selected
                and self._cuda_control_lowering == "cuda_masked_bounded_graph"
                else 0
            ),
            controller_invocation_count=(
                self.max_iterations
                if native_selected
                and self._cuda_control_lowering == "cuda_masked_bounded_graph"
                else 0
            ),
            logical_body_dispatch_count=logical * self.body_dispatch_count,
            encoded_iterations=(encoded_iterations if native_selected else executed),
            masked_iterations=masked_iterations,
        )

    def invalidate_runtime(self, preserve_executables=False):
        if preserve_executables:
            self._native_jit_cache.retire_snode_tree_runtime_state()
        else:
            self._native_jit_cache.clear_runtime_state()
        if self._counted_submission is not None:
            if preserve_executables:
                self._counted_submission[1].retire_snode_tree_runtime_state()
            else:
                self._counted_submission[1].clear_runtime_state()
                self._counted_submission = None
        for cache in (*self._native_region_caches.values(), *self._trial_masked_caches.values()):
            if cache is not None:
                if preserve_executables:
                    cache.retire_snode_tree_runtime_state()
                else:
                    cache.clear_runtime_state()
        self._condition.invalidate_runtime(preserve_executables=preserve_executables)
        for node in self._chunks.values():
            node.invalidate_runtime(preserve_executables=preserve_executables)
        if self._vulkan_structured is not None:
            self._vulkan_structured.invalidate_runtime(
                preserve_executables=preserve_executables
            )
        if self._vulkan_nested is not None:
            self._vulkan_nested.invalidate_runtime(
                preserve_executables=preserve_executables
            )
        if self._cuda_nested is not None:
            self._cuda_nested.invalidate_runtime(
                preserve_executables=preserve_executables
            )

    @property
    def debug_graph_stats(self):
        self._submission_diagnostics = True
        chunk_stats = tuple(node.debug_graph_stats for node in self._chunks.values())
        condition_stats = (self._condition.debug_graph_stats,)
        if self._counted_submission is not None:
            chunk_stats += (self._counted_submission[1]._debug_graph_stats(),)
        if self._native_region_caches:
            # Preserve the standalone loop's diagnostic positions. The fused
            # submission cache can be unused by run() or telemetry replay.
            return (
                self._native_jit_cache._debug_graph_stats(),
                *condition_stats,
                *chunk_stats,
                *(cache._debug_graph_stats() for cache in self._trial_masked_caches.values()),
                *(cache._debug_graph_stats() for cache in self._native_region_caches.values()),
            )
        if self._vulkan_nested is not None or self._cuda_nested is not None:
            return (
                self._native_jit_cache._debug_graph_stats(),
                *condition_stats,
                *chunk_stats,
            )
        if not self._native_upgrade_eligible and not self._predicate_submission:
            return (*condition_stats, *chunk_stats)
        if self._vulkan_structured is not None:
            return (
                self._native_jit_cache._debug_graph_stats(),
                *condition_stats,
                *chunk_stats,
            )
        return (
            self._native_jit_cache._debug_graph_stats(),
            *condition_stats,
            *chunk_stats,
        )

    @property
    def snapshot_graph_stats(self):
        chunk_stats = tuple(node.snapshot_graph_stats for node in self._chunks.values())
        condition_stats = (self._condition.snapshot_graph_stats,)
        if self._counted_submission is not None:
            chunk_stats += (self._counted_submission[1]._debug_graph_stats(False),)
        if self._native_region_caches:
            return (
                self._native_jit_cache._debug_graph_stats(False),
                *condition_stats,
                *chunk_stats,
                *(cache._debug_graph_stats(False) for cache in self._trial_masked_caches.values()),
                *(cache._debug_graph_stats(False) for cache in self._native_region_caches.values()),
            )
        if self._vulkan_nested is not None or self._cuda_nested is not None:
            return (
                self._native_jit_cache._debug_graph_stats(False),
                *condition_stats,
                *chunk_stats,
            )
        if not self._native_upgrade_eligible and not self._predicate_submission:
            return (*condition_stats, *chunk_stats)
        return (
            self._native_jit_cache._debug_graph_stats(False),
            *condition_stats,
            *chunk_stats,
        )

    @property
    def last_report(self):
        return self._last_report

    @property
    def debug_info(self):
        return {
            "kind": "structured_while",
            "name": self.name,
            "region_path": self.region_path,
            "structured_depth": self.control_depth,
            "max_nested_depth": self.structured_depth,
            "nested_portable_exact": self._portable_exact_nested,
            "nested_subregion": self._nested_subregion,
            "nested_leaf_native_upgrade_eligible": (
                self._nested_subregion and self._native_upgrade_eligible
            ),
            "nested_native_upgrade_eligible": (
                self._vulkan_nested is not None or self._cuda_nested is not None
            ),
            "nested_native_upgrade_reason": (
                self._vulkan_nested_reason
                if impl.current_cfg().arch == _ti_core.Arch.vulkan
                else self._cuda_nested_reason
            ),
            "cuda_nested_control_lowering": (self._cuda_nested_control_lowering),
            "condition_dispatch_count": self.condition_dispatch_count,
            "body_dispatch_count": self.body_dispatch_count,
            "max_iterations": self.max_iterations,
            "chunk_limit": self.chunk_limit,
            "compound_chunk_limit": self.compound_chunk_limit,
            "compound_chunk_count": self.compound_chunk_count,
            "vulkan_first_chunk_strategy": self.vulkan_first_chunk_strategy,
            "control_input_count": len(self.control_inputs),
            "carried_state_count": len(self.carried_state),
            "has_status": self.status is not None,
            "masked_execution": self.masked_execution,
            "lowering_mode": self.lowering_mode,
            "native_upgrade_eligible": self._native_upgrade_eligible,
        }


def _branch_submission_eligible(node):
    if not node._native_upgrade_eligible:
        return False
    if node._vulkan_branch is not None or node.lowering_mode == "native_required":
        return True
    # CUDA auto can submit ordinary flat branches with the existing
    # device route. Keep provider capture opt-in and preflight both
    # regions before running even the condition. Never retry on host.
    if not node._cuda_control_lowering or impl.current_cfg().debug:
        return False
    for region in (node._submission_condition, node._native_branches):
        if isinstance(region, _CompiledWhileGraphNode):
            # Already admitted as a full loop in the unconditional prefix.
            continue
        if not isinstance(region, _CompiledCGraphNode) or region.source_native_count:
            return False
        dispatches = _recordable_backend_dispatches(region, "cuda")
        if (not dispatches or len(dispatches) != region.physical_dispatch_count
                or any(d.dispatch_packet is not None for d in dispatches)):
            return False
    branches = node._native_branches
    eligible = getattr(branches.compiled_graph, "_cuda_conditional_body_eligible", None)
    return (sum(node._native_branch_dispatch_counts) == branches.physical_dispatch_count
            and eligible is not None and eligible())


@kernel_impl.kernel
def _save_cuda_branch_decision(
    selector: ndarray_type.ndarray(dtype=i32),
    decision: ndarray_type.ndarray(dtype=i32, ndim=1),
):
    decision[0] = selector[impl.static([0] * len(selector.shape))]


def _branch_report_source(node, runtime_args, selector):
    if node._vulkan_branch is not None:
        return runtime_args[node._vulkan_decision]
    # The branch itself or a later dispatch can overwrite the selector,
    # even through another argument. Only run() offers deferred reports.
    if node._cuda_decision is None:
        node._cuda_decision = ScalarNdarray(i32, (1,))
    report = node._cuda_report_kernel
    if report is None:
        _save_cuda_branch_decision(runtime_args[selector], node._cuda_decision)
    else:
        report.jit_run(
            impl.get_runtime().prog.config(),
            {"selector": runtime_args[selector].arr, "decision": node._cuda_decision.arr},
        )
    return node._cuda_decision


def _branch_caches(branch):
    yield branch._native_jit_cache
    if branch._trial_baseline_cache is not None:
        yield branch._trial_baseline_cache
    if branch._trial_arm_cache is not None:
        yield branch._trial_arm_cache


def _try_trial_arms(branch, context, masked):
    # Use the existing device latch. An arm may overwrite its own selector.
    is_if = isinstance(branch, _CompiledIfGraphNode)
    selector = context.runtime_args()[branch.predicate if is_if else branch.selector]
    array = getattr(selector, "arr", None)
    if array is None:
        return False
    arms = branch._native_branches
    if masked:
        if branch._trial_arm_cache is None:
            branch._trial_arm_cache = _ti_core.CompiledGraphJITCache()
        cache = branch._trial_arm_cache
        submit = arms.compiled_graph.jit_run_conditional_cuda_masked_cached
    else:
        # The baseline shares registrations, never an executable or a
        # selector latch. Dictionary calls keep their original cache.
        if branch._trial_baseline_cache is None:
            branch._trial_baseline_cache = _ti_core.CompiledGraphJITCache._for_adaptive_arms()
        cache = branch._trial_baseline_cache
        submit = arms.compiled_graph.jit_run_conditional_cuda_cached
    return submit(
        context.compile_config(), context.flattened_args(arms.recording_runtime_arg_names),
        cache, array, branch._native_branch_dispatch_counts,
        0 if is_if else 2, -1 if is_if else branch._native_default_branch,
    )


def _submit_trial_decision(step, policy, context):
    if isinstance(step, _BranchArms):
        branch = step.branch  # The loop and the rest of the condition ran.
    else:
        branch = step
        branch._condition.run(context)
    branch._last_report = branch._pending_report = None
    if not _try_trial_arms(branch, context, policy.masked):
        # False means no arm launched. Never repeat the condition, or
        # catch an exception from a potentially submitted branch.
        policy.interrupt(disable=True)
        branch._submit_arms(context)


class _CompiledIfGraphNode:
    needs_runtime_args = True
    source_native_count = 0
    region_kind = "structured_if"

    def __init__(
        self,
        condition,
        then_region,
        else_region,
        *,
        predicate,
        control_inputs,
        lowering_mode,
        name,
        _control_recipe=None,
    ):
        if not isinstance(condition, Sequential) or not condition._items:
            raise TaichiRuntimeError(
                "Graph if condition must be a non-empty Sequential"
            )
        if not isinstance(then_region, Sequential) or not then_region._items:
            raise TaichiRuntimeError(
                "Graph if then_region must be a non-empty Sequential"
            )
        if else_region is not None and (
            not isinstance(else_region, Sequential) or not else_region._items
        ):
            raise TaichiRuntimeError(
                "Graph if else_region must be a non-empty Sequential"
            )
        self.name = name
        self.predicate = predicate
        self.control_inputs = tuple(control_inputs)
        self.lowering_mode = lowering_mode
        self.region_path = name
        self.control_depth = 1
        self._nested_subregion = False
        self._definition_regions = tuple(
            (role, _GraphSequentialRecipeSnapshot(region).thaw())
            for role, region in (
                ("condition", condition),
                ("then", then_region),
                ("else", else_region),
            )
            if region is not None
        )
        self._definition_children = tuple(
            (role, _sequence_structured_nodes(region))
            for role, region in self._definition_regions
        )
        self.structured_depth, self._has_nested_control = (
            _prepare_structured_definition(
                "if",
                name,
                lowering_mode,
                self._definition_regions,
            )
        )
        required = {predicate, *self.control_inputs}
        missing = sorted(required.difference(condition._runtime_arg_names))
        if missing:
            raise TaichiRuntimeError(
                "Graph if condition does not declare control resources: "
                + ", ".join(missing)
            )
        self._condition = _compile_sequential_runtime_node(
            (condition,),
            name=f"{name}_condition",
            region_kind="if_condition",
        )
        self._then = _compile_sequential_runtime_node(
            (then_region,), name=f"{name}_then", region_kind="if_branch"
        )
        self._else = (
            None
            if else_region is None
            else _compile_sequential_runtime_node(
                (else_region,), name=f"{name}_else", region_kind="if_branch"
            )
        )
        branch_sequences = (
            (then_region,) if else_region is None else (then_region, else_region)
        )
        self._ordered_condition = _ordered_branch_condition(self, condition, predicate)
        self._submission_condition = self._ordered_condition[-1] if self._ordered_condition else self._condition
        self._native_branches = (
            None
            if self._has_nested_control and not self._ordered_condition
            else _compile_sequential_runtime_node(
                branch_sequences,
                name=f"{name}_native_branches",
                region_kind="if_branch",
                region_kinds=("if_branch",) * len(branch_sequences),
            )
        )
        self._native_branch_dispatch_counts = tuple(
            region._dispatch_count for region in branch_sequences
        )
        arch = impl.current_cfg().arch
        self._native_upgrade_eligible, self._native_upgrade_reason = (
            _select_branch_lowering(
                self, condition, predicate, "if", -1, lowering_mode, _control_recipe
            )
        )
        self._cuda_control_lowering = (
            _cuda_structured_control_lowering(requested_recipe=_control_recipe)
            if arch == _ti_core.Arch.cuda
            else None
        )
        self._supports_native_submission = (
            (not self._has_nested_control or bool(self._ordered_condition))
            and _branch_submission_eligible(self)
        )
        if self._has_nested_control:
            # Keep synchronous tracing and its original host decisions.
            self._native_upgrade_eligible = False
            self._native_upgrade_reason = "nested_structured_portable_exact"
        self._native_jit_cache = _ti_core.CompiledGraphJITCache()
        self._trial_baseline_cache = self._trial_arm_cache = None
        nodes = tuple(
            node for node in (self._condition, self._then, self._else) if node
        )
        self.temporary_actions = _merge_temporary_actions(nodes)
        self.temporary_runtime_arg_names = frozenset().union(
            *(node.temporary_runtime_arg_names for node in nodes)
        )
        self.fixed_runtime_args = _merge_fixed_runtime_args(nodes)
        if self._vulkan_branch is not None:
            self.fixed_runtime_args.update(self._vulkan_branch.fixed_runtime_args)
            nodes = (*nodes, self._vulkan_branch)
        self.recording_runtime_arg_names = frozenset().union(
            *(node.recording_runtime_arg_names for node in nodes)
        )
        self.derived_runtime_arg_names = _merge_derived_runtime_arg_names(nodes)
        self.runtime_arg_names = self.recording_runtime_arg_names.difference(
            (
                *self.fixed_runtime_args,
                *self.temporary_runtime_arg_names,
                *self.derived_runtime_arg_names,
            )
        )
        sequences = tuple(
            region
            for region in (condition, then_region, else_region)
            if region is not None
        )
        self.lifetime_leases = tuple(
            lease for region in sequences for lease in region._lifetime_leases
        )
        self.source_native_count = sum(
            region._source_native_count for region in sequences
        )
        self.snode_tree_dependencies = frozenset().union(
            *(node.snode_tree_dependencies for node in nodes)
        )
        self.snode_tree_dependency_info = frozenset().union(
            *(node.snode_tree_dependency_info for node in nodes)
        )
        self.condition_dispatch_count = condition._dispatch_count
        self.then_dispatch_count = then_region._dispatch_count
        self.else_dispatch_count = (
            0 if else_region is None else else_region._dispatch_count
        )
        self.dispatch_count = (
            self.condition_dispatch_count
            + self.then_dispatch_count
            + self.else_dispatch_count
        )
        self.ir_node = IfRegion(
            predicate=predicate,
            condition=SequentialRegion(
                tuple(condition._ir_nodes), name=f"{name}_condition"
            ),
            then_region=SequentialRegion(
                tuple(then_region._ir_nodes), name=f"{name}_then"
            ),
            else_region=(
                None
                if else_region is None
                else SequentialRegion(tuple(else_region._ir_nodes), name=f"{name}_else")
            ),
            control_inputs=self.control_inputs,
            name=name,
        )
        self._last_report = None
        self._pending_report = None
        self._cuda_decision = None
        self._cuda_report_kernel = None

    @property
    def supports_native_submission(self):
        return self._supports_native_submission

    def _run_native_branch(self, context):
        if self._vulkan_branch is not None:
            self._vulkan_branch.run(context)
            return True
        if self._native_branches is None:
            return False
        predicate_object = context.runtime_args()[self.predicate]
        predicate_ndarray = getattr(predicate_object, "arr", None)
        if predicate_ndarray is None:
            return False
        native_run = (
            self._native_branches.compiled_graph.jit_run_conditional_cuda_masked_cached
            if self._cuda_control_lowering == "cuda_masked_bounded_graph"
            else self._native_branches.compiled_graph.jit_run_conditional_cuda_cached
        )
        return native_run(
            context.compile_config(),
            context.flattened_args(self._native_branches.recording_runtime_arg_names),
            self._native_jit_cache,
            predicate_ndarray,
            self._native_branch_dispatch_counts,
            0,
            -1,
        )

    def _mark_nested_portable(self):
        if self.lowering_mode == "native_required":
            raise TaichiRuntimeError(
                f"Graph if {self.name!r} is nested at {self.region_path!r}, "
                "but nested native_required lowering is unavailable"
            )
        self._nested_subregion = True

    def run_for_submission(self, context, temporaries=None):
        if not self.supports_native_submission:
            raise TaichiRuntimeError(
                "Graph if submission requires a device-side branch lowering"
            )
        if self._ordered_condition:
            self._condition.run_for_submission(context, temporaries)
        else:
            self._condition.run(context)
        self._submit_arms(context)

    def _submit_arms(self, context):
        self._last_report = None
        self._pending_report = None
        if not self._run_native_branch(context):
            raise TaichiRuntimeError(
                "Native CUDA Graph if submission became unavailable; "
                "synchronous fallback is disabled"
            )

    def run(self, context, temporaries=None):
        trace_frame = context.begin_control_trace(self)
        try:
            self._run(context, temporaries)
            if trace_frame is not None and self._last_report is None:
                self.materialize_pending_report()
            context.end_control_trace(trace_frame, self._last_report)
        except BaseException:
            context.abort_control_trace(trace_frame)
            raise

    def _run(self, context, temporaries=None):
        self._condition.run(context)
        runtime_args = context.runtime_args()
        arch = impl.current_cfg().arch
        native_selected = False
        native_reason = self._native_upgrade_reason
        if self._native_upgrade_eligible:
            decision = _branch_report_source(self, runtime_args, self.predicate)
            native_selected = self._run_native_branch(context)
            native_reason = (
                "selected" if native_selected else "conditional_capture_fallback"
            )
            if not native_selected and self.lowering_mode == "native_required":
                raise TaichiRuntimeError(
                    f"Graph if native CUDA lowering failed: {native_reason}"
                )
        if native_selected:
            self._last_report = None
            self._pending_report = (
                decision,
                arch,
                "vulkan_indirect" if self._vulkan_branch is not None else self._cuda_control_lowering,
            )
            return
        self._pending_report = None
        observed, byte_count = _control_scalar_values(
            [runtime_args[self.predicate]],
            [self.predicate],
            use_transfer_planner=_control_transfer_uses_planner(arch),
        )
        predicate_value = observed[0]
        if predicate_value != 0:
            selected = "then"
            selected_dispatches = self.then_dispatch_count
            if not native_selected:
                self._then.run(context)
        elif self._else is not None:
            selected = "else"
            selected_dispatches = self.else_dispatch_count
            if not native_selected:
                self._else.run(context)
        else:
            selected = "none"
            selected_dispatches = 0
        self._last_report = GraphBranchReport(
            name=self.name,
            region_path=self.region_path,
            structured_depth=self.control_depth,
            backend=_backend_name(_ti_core.arch_name(arch)),
            kind="if",
            lowering=(
                "cuda_conditional_graph"
                if native_selected
                else _structured_host_lowering(arch)
            ),
            selector_resource=self.predicate,
            selector_value=predicate_value,
            selected_branch=selected,
            observation_scalar_count=1,
            device_to_host_bytes=byte_count,
            condition_dispatch_count=self.condition_dispatch_count,
            branch_dispatch_count=selected_dispatches,
            control_inputs=self.control_inputs,
        )

    def materialize_pending_report(self):
        if self._pending_report is None:
            return
        predicate_object, arch, lowering = self._pending_report
        observed, byte_count = _control_scalar_values(
            [predicate_object],
            [self.predicate],
            use_transfer_planner=_control_transfer_uses_planner(arch),
        )
        predicate_value = observed[0]
        if predicate_value != 0:
            selected = "then"
            selected_dispatches = self.then_dispatch_count
        elif self._else is not None:
            selected = "else"
            selected_dispatches = self.else_dispatch_count
        else:
            selected = "none"
            selected_dispatches = 0
        self._last_report = GraphBranchReport(
            name=self.name,
            region_path=self.region_path,
            structured_depth=self.control_depth,
            backend=_backend_name(_ti_core.arch_name(arch)),
            kind="if",
            lowering=lowering,
            selector_resource=self.predicate,
            selector_value=predicate_value,
            selected_branch=selected,
            observation_scalar_count=1,
            device_to_host_bytes=byte_count,
            condition_dispatch_count=self.condition_dispatch_count,
            branch_dispatch_count=selected_dispatches,
            control_inputs=self.control_inputs,
            encoded_dispatch_count=(
                sum(self._native_branch_dispatch_counts)
                if lowering in ("cuda_masked_bounded_graph", "vulkan_indirect")
                else selected_dispatches
            ),
            masked_dispatch_count=(
                sum(self._native_branch_dispatch_counts) - selected_dispatches
                if lowering in ("cuda_masked_bounded_graph", "vulkan_indirect")
                else 0
            ),
        )
        self._pending_report = None

    def invalidate_runtime(self, preserve_executables=False):
        self._pending_report = None
        self._cuda_decision = None
        self._cuda_report_kernel = None
        if self._vulkan_branch is not None:
            self._vulkan_branch.invalidate_runtime(preserve_executables=preserve_executables)
        for cache in _branch_caches(self):
            if preserve_executables:
                cache.retire_snode_tree_runtime_state()
            else:
                cache.clear_runtime_state()
        self._condition.invalidate_runtime(preserve_executables=preserve_executables)
        self._then.invalidate_runtime(preserve_executables=preserve_executables)
        if self._else is not None:
            self._else.invalidate_runtime(preserve_executables=preserve_executables)

    @property
    def debug_graph_stats(self):
        nodes = tuple(
            node for node in (self._condition, self._then, self._else) if node
        )
        child_stats = tuple(node.debug_graph_stats for node in nodes)
        if not self._native_upgrade_eligible and not self._supports_native_submission:
            return child_stats
        return (*(cache._debug_graph_stats() for cache in _branch_caches(self)), *child_stats)

    @property
    def snapshot_graph_stats(self):
        nodes = tuple(
            node for node in (self._condition, self._then, self._else) if node
        )
        child_stats = tuple(node.snapshot_graph_stats for node in nodes)
        if not self._native_upgrade_eligible and not self._supports_native_submission:
            return child_stats
        return (
            *(cache._debug_graph_stats(False) for cache in _branch_caches(self)),
            *child_stats,
        )

    @property
    def last_report(self):
        return self._last_report

    @property
    def debug_info(self):
        return {
            "kind": "structured_if",
            "name": self.name,
            "region_path": self.region_path,
            "structured_depth": self.control_depth,
            "max_nested_depth": self.structured_depth,
            "nested_portable_exact": self._has_nested_control
            or (self.control_depth > 1 and not self._native_upgrade_eligible),
            "nested_subregion": self._nested_subregion,
            "nested_leaf_native_upgrade_eligible": (
                self._nested_subregion and self._native_upgrade_eligible
            ),
            "condition_dispatch_count": self.condition_dispatch_count,
            "then_dispatch_count": self.then_dispatch_count,
            "else_dispatch_count": self.else_dispatch_count,
            "control_input_count": len(self.control_inputs),
            "lowering_mode": self.lowering_mode,
            "native_upgrade_eligible": self._native_upgrade_eligible,
        }


class _CompiledSwitchGraphNode:
    needs_runtime_args = True
    source_native_count = 0
    region_kind = "structured_switch"

    def __init__(
        self,
        condition,
        branches,
        default_region,
        *,
        selector,
        control_inputs,
        lowering_mode,
        name,
        _control_recipe=None,
    ):
        if not isinstance(condition, Sequential) or not condition._items:
            raise TaichiRuntimeError(
                "Graph switch condition must be a non-empty Sequential"
            )
        branches = tuple(branches)
        if not branches or any(
            not isinstance(branch, Sequential) or not branch._items
            for branch in branches
        ):
            raise TaichiRuntimeError(
                "Graph switch requires non-empty Sequential branches"
            )
        if default_region is not None and (
            not isinstance(default_region, Sequential)
            or not default_region._items
        ):
            raise TaichiRuntimeError(
                "Graph switch default_region must be a non-empty Sequential"
            )
        self.name = name
        self.selector = selector
        self.control_inputs = tuple(control_inputs)
        self.lowering_mode = lowering_mode
        self.region_path = name
        self.control_depth = 1
        self._nested_subregion = False
        definition_regions = [("condition", condition)]
        definition_regions.extend(
            (f"case_{index}", branch) for index, branch in enumerate(branches)
        )
        if default_region is not None:
            definition_regions.append(("default", default_region))
        self._definition_regions = tuple(
            (role, _GraphSequentialRecipeSnapshot(region).thaw())
            for role, region in definition_regions
        )
        self._definition_children = tuple(
            (role, _sequence_structured_nodes(region))
            for role, region in self._definition_regions
        )
        self.structured_depth, self._has_nested_control = (
            _prepare_structured_definition(
                "switch",
                name,
                lowering_mode,
                self._definition_regions,
            )
        )
        required = {selector, *self.control_inputs}
        missing = sorted(required.difference(condition._runtime_arg_names))
        if missing:
            raise TaichiRuntimeError(
                "Graph switch condition does not declare control resources: "
                + ", ".join(missing)
            )
        self._condition = _compile_sequential_runtime_node(
            (condition,),
            name=f"{name}_condition",
            region_kind="switch_condition",
        )
        self._branches = tuple(
            _compile_sequential_runtime_node(
                (branch,),
                name=f"{name}_case_{index}",
                region_kind="switch_branch",
            )
            for index, branch in enumerate(branches)
        )
        self._default = (
            None
            if default_region is None
            else _compile_sequential_runtime_node(
                (default_region,),
                name=f"{name}_default",
                region_kind="switch_branch",
            )
        )
        branch_sequences = branches
        if default_region is not None:
            branch_sequences = (*branch_sequences, default_region)
        self._ordered_condition = _ordered_branch_condition(self, condition, selector)
        self._submission_condition = self._ordered_condition[-1] if self._ordered_condition else self._condition
        self._native_branches = (
            None
            if self._has_nested_control and not self._ordered_condition
            else _compile_sequential_runtime_node(
                branch_sequences,
                name=f"{name}_native_branches",
                region_kind="switch_branch",
                region_kinds=("switch_branch",) * len(branch_sequences),
            )
        )
        self._native_branch_dispatch_counts = tuple(
            region._dispatch_count for region in branch_sequences
        )
        self._native_default_branch = -1 if default_region is None else len(branches)
        arch = impl.current_cfg().arch
        self._native_upgrade_eligible, self._native_upgrade_reason = (
            _select_branch_lowering(
                self, condition, selector, "switch", len(branches), lowering_mode, _control_recipe
            )
        )
        self._cuda_control_lowering = (
            _cuda_structured_control_lowering(requested_recipe=_control_recipe)
            if arch == _ti_core.Arch.cuda
            else None
        )
        self._supports_native_submission = (
            (not self._has_nested_control or bool(self._ordered_condition))
            and _branch_submission_eligible(self)
        )
        if self._has_nested_control:
            # Keep synchronous tracing and its original host decisions.
            self._native_upgrade_eligible = False
            self._native_upgrade_reason = "nested_structured_portable_exact"
        self._native_jit_cache = _ti_core.CompiledGraphJITCache()
        self._trial_baseline_cache = self._trial_arm_cache = None
        nodes = (self._condition, *self._branches)
        if self._default is not None:
            nodes = (*nodes, self._default)
        self.temporary_actions = _merge_temporary_actions(nodes)
        self.temporary_runtime_arg_names = frozenset().union(
            *(node.temporary_runtime_arg_names for node in nodes)
        )
        self.fixed_runtime_args = _merge_fixed_runtime_args(nodes)
        if self._vulkan_branch is not None:
            self.fixed_runtime_args.update(self._vulkan_branch.fixed_runtime_args)
            nodes = (*nodes, self._vulkan_branch)
        self.recording_runtime_arg_names = frozenset().union(
            *(node.recording_runtime_arg_names for node in nodes)
        )
        self.derived_runtime_arg_names = _merge_derived_runtime_arg_names(nodes)
        self.runtime_arg_names = self.recording_runtime_arg_names.difference(
            (
                *self.fixed_runtime_args,
                *self.temporary_runtime_arg_names,
                *self.derived_runtime_arg_names,
            )
        )
        sequences = (condition, *branches)
        if default_region is not None:
            sequences = (*sequences, default_region)
        self.lifetime_leases = tuple(
            lease for region in sequences for lease in region._lifetime_leases
        )
        self.source_native_count = sum(
            region._source_native_count for region in sequences
        )
        self.snode_tree_dependencies = frozenset().union(
            *(node.snode_tree_dependencies for node in nodes)
        )
        self.snode_tree_dependency_info = frozenset().union(
            *(node.snode_tree_dependency_info for node in nodes)
        )
        self.condition_dispatch_count = condition._dispatch_count
        self.branch_dispatch_counts = tuple(
            branch._dispatch_count for branch in branches
        )
        self.default_dispatch_count = (
            0 if default_region is None else default_region._dispatch_count
        )
        self.dispatch_count = (
            self.condition_dispatch_count
            + sum(self.branch_dispatch_counts)
            + self.default_dispatch_count
        )
        self.ir_node = SwitchRegion(
            selector=selector,
            condition=SequentialRegion(
                tuple(condition._ir_nodes), name=f"{name}_condition"
            ),
            branches=tuple(
                SequentialRegion(tuple(branch._ir_nodes), name=f"{name}_case_{index}")
                for index, branch in enumerate(branches)
            ),
            default_region=(
                None
                if default_region is None
                else SequentialRegion(
                    tuple(default_region._ir_nodes), name=f"{name}_default"
                )
            ),
            control_inputs=self.control_inputs,
            name=name,
        )
        self._last_report = None
        self._pending_report = None
        self._cuda_decision = None
        self._cuda_report_kernel = None

    @property
    def supports_native_submission(self):
        return self._supports_native_submission

    def _run_native_branch(self, context):
        if self._vulkan_branch is not None:
            self._vulkan_branch.run(context)
            return True
        if self._native_branches is None:
            return False
        selector_object = context.runtime_args()[self.selector]
        selector_ndarray = getattr(selector_object, "arr", None)
        if selector_ndarray is None:
            return False
        native_run = (
            self._native_branches.compiled_graph.jit_run_conditional_cuda_masked_cached
            if self._cuda_control_lowering == "cuda_masked_bounded_graph"
            else self._native_branches.compiled_graph.jit_run_conditional_cuda_cached
        )
        return native_run(
            context.compile_config(),
            context.flattened_args(self._native_branches.recording_runtime_arg_names),
            self._native_jit_cache,
            selector_ndarray,
            self._native_branch_dispatch_counts,
            2,
            self._native_default_branch,
        )

    def _mark_nested_portable(self):
        if self.lowering_mode == "native_required":
            raise TaichiRuntimeError(
                f"Graph switch {self.name!r} is nested at {self.region_path!r}, "
                "but nested native_required lowering is unavailable"
            )
        self._nested_subregion = True

    def run_for_submission(self, context, temporaries=None):
        if not self.supports_native_submission:
            raise TaichiRuntimeError(
                "Graph switch submission requires a device-side branch lowering"
            )
        if self._ordered_condition:
            self._condition.run_for_submission(context, temporaries)
        else:
            self._condition.run(context)
        self._submit_arms(context)

    def _submit_arms(self, context):
        self._last_report = None
        self._pending_report = None
        if not self._run_native_branch(context):
            raise TaichiRuntimeError(
                "Native CUDA Graph switch submission became unavailable; "
                "synchronous fallback is disabled"
            )

    def run(self, context, temporaries=None):
        trace_frame = context.begin_control_trace(self)
        try:
            self._run(context, temporaries)
            if trace_frame is not None and self._last_report is None:
                self.materialize_pending_report()
            context.end_control_trace(trace_frame, self._last_report)
        except BaseException:
            context.abort_control_trace(trace_frame)
            raise

    def _run(self, context, temporaries=None):
        self._condition.run(context)
        runtime_args = context.runtime_args()
        arch = impl.current_cfg().arch
        native_selected = False
        native_reason = self._native_upgrade_reason
        if self._native_upgrade_eligible:
            decision = _branch_report_source(self, runtime_args, self.selector)
            native_selected = self._run_native_branch(context)
            native_reason = (
                "selected" if native_selected else "conditional_capture_fallback"
            )
            if not native_selected and self.lowering_mode == "native_required":
                raise TaichiRuntimeError(
                    f"Graph switch native CUDA lowering failed: {native_reason}"
                )
        if native_selected:
            self._last_report = None
            self._pending_report = (
                decision,
                arch,
                "vulkan_indirect" if self._vulkan_branch is not None else self._cuda_control_lowering,
            )
            return
        self._pending_report = None
        observed, byte_count = _control_scalar_values(
            [runtime_args[self.selector]],
            [self.selector],
            use_transfer_planner=_control_transfer_uses_planner(arch),
        )
        selector_value = int(observed[0])
        if 0 <= selector_value < len(self._branches):
            selected = f"case_{selector_value}"
            selected_dispatches = self.branch_dispatch_counts[selector_value]
            if not native_selected:
                self._branches[selector_value].run(context)
        elif self._default is not None:
            selected = "default"
            selected_dispatches = self.default_dispatch_count
            if not native_selected:
                self._default.run(context)
        else:
            selected = "none"
            selected_dispatches = 0
        self._last_report = GraphBranchReport(
            name=self.name,
            region_path=self.region_path,
            structured_depth=self.control_depth,
            backend=_backend_name(_ti_core.arch_name(arch)),
            kind="switch",
            lowering=(
                "cuda_conditional_graph"
                if native_selected
                else _structured_host_lowering(arch)
            ),
            selector_resource=self.selector,
            selector_value=selector_value,
            selected_branch=selected,
            observation_scalar_count=1,
            device_to_host_bytes=byte_count,
            condition_dispatch_count=self.condition_dispatch_count,
            branch_dispatch_count=selected_dispatches,
            control_inputs=self.control_inputs,
        )

    def materialize_pending_report(self):
        if self._pending_report is None:
            return
        selector_object, arch, lowering = self._pending_report
        observed, byte_count = _control_scalar_values(
            [selector_object],
            [self.selector],
            use_transfer_planner=_control_transfer_uses_planner(arch),
        )
        selector_value = int(observed[0])
        if 0 <= selector_value < len(self._branches):
            selected = f"case_{selector_value}"
            selected_dispatches = self.branch_dispatch_counts[selector_value]
        elif self._default is not None:
            selected = "default"
            selected_dispatches = self.default_dispatch_count
        else:
            selected = "none"
            selected_dispatches = 0
        self._last_report = GraphBranchReport(
            name=self.name,
            region_path=self.region_path,
            structured_depth=self.control_depth,
            backend=_backend_name(_ti_core.arch_name(arch)),
            kind="switch",
            lowering=lowering,
            selector_resource=self.selector,
            selector_value=selector_value,
            selected_branch=selected,
            observation_scalar_count=1,
            device_to_host_bytes=byte_count,
            condition_dispatch_count=self.condition_dispatch_count,
            branch_dispatch_count=selected_dispatches,
            control_inputs=self.control_inputs,
            encoded_dispatch_count=(
                sum(self._native_branch_dispatch_counts)
                if lowering in ("cuda_masked_bounded_graph", "vulkan_indirect")
                else selected_dispatches
            ),
            masked_dispatch_count=(
                sum(self._native_branch_dispatch_counts) - selected_dispatches
                if lowering in ("cuda_masked_bounded_graph", "vulkan_indirect")
                else 0
            ),
        )
        self._pending_report = None

    def invalidate_runtime(self, preserve_executables=False):
        self._pending_report = None
        self._cuda_decision = None
        self._cuda_report_kernel = None
        if self._vulkan_branch is not None:
            self._vulkan_branch.invalidate_runtime(preserve_executables=preserve_executables)
        for cache in _branch_caches(self):
            if preserve_executables:
                cache.retire_snode_tree_runtime_state()
            else:
                cache.clear_runtime_state()
        self._condition.invalidate_runtime(preserve_executables=preserve_executables)
        for branch in self._branches:
            branch.invalidate_runtime(preserve_executables=preserve_executables)
        if self._default is not None:
            self._default.invalidate_runtime(preserve_executables=preserve_executables)

    @property
    def debug_graph_stats(self):
        nodes = (self._condition, *self._branches)
        if self._default is not None:
            nodes = (*nodes, self._default)
        child_stats = tuple(node.debug_graph_stats for node in nodes)
        if not self._native_upgrade_eligible and not self._supports_native_submission:
            return child_stats
        return (*(cache._debug_graph_stats() for cache in _branch_caches(self)), *child_stats)

    @property
    def snapshot_graph_stats(self):
        nodes = (self._condition, *self._branches)
        if self._default is not None:
            nodes = (*nodes, self._default)
        child_stats = tuple(node.snapshot_graph_stats for node in nodes)
        if not self._native_upgrade_eligible and not self._supports_native_submission:
            return child_stats
        return (
            *(cache._debug_graph_stats(False) for cache in _branch_caches(self)),
            *child_stats,
        )

    @property
    def last_report(self):
        return self._last_report

    @property
    def debug_info(self):
        return {
            "kind": "structured_switch",
            "name": self.name,
            "region_path": self.region_path,
            "structured_depth": self.control_depth,
            "max_nested_depth": self.structured_depth,
            "nested_portable_exact": self._has_nested_control
            or (self.control_depth > 1 and not self._native_upgrade_eligible),
            "nested_subregion": self._nested_subregion,
            "nested_leaf_native_upgrade_eligible": (
                self._nested_subregion and self._native_upgrade_eligible
            ),
            "condition_dispatch_count": self.condition_dispatch_count,
            "branch_dispatch_counts": self.branch_dispatch_counts,
            "default_dispatch_count": self.default_dispatch_count,
            "control_input_count": len(self.control_inputs),
            "lowering_mode": self.lowering_mode,
            "native_upgrade_eligible": self._native_upgrade_eligible,
        }


def _structured_root_call_sites(node):
    if _is_structured_control_node(node):
        yield node
        return
    if isinstance(node, _CompiledSequentialRegionNode):
        for child in node.nodes:
            yield from _structured_root_call_sites(child)


def _prepare_structured_definition_tree(nodes):
    """Validate a tree-shaped, single-owner structured definition.

    Compiled control nodes contain mutable reports, paths, and backend caches.
    Sharing one node across call sites or Graph objects would therefore bypass
    the per-Graph lifecycle lock. Structured definitions are intentionally
    single-consumer until compiled nodes can be cloned with independent state.
    """

    result = []
    seen_paths = {}
    active = set()
    root_name_counts = {}

    def visit(node, path, depth):
        identity = id(node)
        if identity in active:
            raise TaichiRuntimeError(
                f"Graph structured-control definition contains a cycle at {path!r}"
            )
        previous_path = seen_paths.get(identity)
        if previous_path is not None:
            raise TaichiRuntimeError(
                "Graph structured-control node is reused at multiple call "
                f"sites: {previous_path!r} and {path!r}. Build a fresh "
                "structured node for each call site."
            )
        if getattr(node, "_graph_owner_token", None) is not None:
            raise TaichiRuntimeError(
                f"Graph structured-control node at {path!r} already belongs "
                "to a compiled Graph. Rebuild the structured definition "
                "before compiling another Graph."
            )
        if depth > 2:
            raise TaichiRuntimeError(
                "Graph structured-control definition exceeds the maximum depth of 2"
            )
        seen_paths[identity] = path
        result.append((node, path, depth))
        active.add(identity)
        try:
            for role, children in node._definition_children:
                name_counts = {}
                for child in children:
                    occurrence = name_counts.get(child.name, 0)
                    name_counts[child.name] = occurrence + 1
                    suffix = "" if occurrence == 0 else f"[{occurrence}]"
                    visit(
                        child,
                        f"{path}/{role}/{child.name}{suffix}",
                        depth + 1,
                    )
        finally:
            active.remove(identity)

    for source_node in nodes:
        roots = tuple(_structured_root_call_sites(source_node))
        for root in roots:
            occurrence = root_name_counts.get(root.name, 0)
            root_name_counts[root.name] = occurrence + 1
            suffix = "" if occurrence == 0 else f"[{occurrence}]"
            visit(root, f"{root.name}{suffix}", 1)

    for node, path, depth in result:
        if depth == 1:
            root = node
        if isinstance(node, _CompiledWhileGraphNode):
            # Only a parent loop repeats a child. An ordered condition
            # runs once and retains its actual depth in the user trace.
            node._repeated_by_parent = depth > 1 and isinstance(root, _CompiledWhileGraphNode)
        node.region_path = path
        node.control_depth = depth
        if depth > 1:
            node._mark_nested_portable()
    return tuple(node for node, _, _ in result)


def _reset_control_flow_reports(control_nodes):
    for node in control_nodes:
        node._last_report = None
        if hasattr(node, "_pending_report"):
            node._pending_report = None


def _structured_control_roles(node):
    if isinstance(node, _CompiledWhileGraphNode):
        return tuple(
            (role, name)
            for role, name in (
                ("predicate", node.predicate),
                ("counter", node.counter),
                ("status", node.status),
            )
            if name is not None
        )
    if isinstance(node, _CompiledIfGraphNode):
        return (("predicate", node.predicate),)
    if isinstance(node, _CompiledSwitchGraphNode):
        return (("selector", node.selector),)
    return ()


@dataclass(frozen=True)
class _StructuredControlBindingPlan:
    """Static control slots and the allocation identities that must differ."""

    bindings: tuple
    distinct_groups: tuple
    names: tuple


def _structured_control_binding_plan(control_nodes):
    bindings = tuple(
        (node.region_path, role, name)
        for node in control_nodes
        for role, name in _structured_control_roles(node)
    )
    root_subtrees = []
    current = []
    for node in control_nodes:
        if node.control_depth == 1:
            if current:
                root_subtrees.append(tuple(current))
            current = [node]
        else:
            current.append(node)
    if current:
        root_subtrees.append(tuple(current))

    distinct_groups = []
    for subtree in root_subtrees:
        root = subtree[0]
        if len(subtree) > 1:
            group_bindings = tuple(
                (node.region_path, role, name)
                for node in subtree
                for role, name in _structured_control_roles(node)
            )
            scope = f"nested root {root.region_path!r}"
        elif isinstance(root, _CompiledWhileGraphNode):
            group_bindings = tuple(
                (root.region_path, role, name)
                for role, name in _structured_control_roles(root)
            )
            scope = f"while region {root.region_path!r}"
        else:
            continue

        symbolic_owners = {}
        for path, role, name in group_bindings:
            previous = symbolic_owners.get(name)
            if previous is not None:
                previous_path, previous_role = previous
                raise TaichiRuntimeError(
                    "Structured Graph control resources must be independent "
                    f"within {scope}; {name!r} is used by "
                    f"{previous_path!r} {previous_role} and {path!r} {role}"
                )
            symbolic_owners[name] = (path, role)
        if len(group_bindings) > 1:
            distinct_groups.append(
                (
                    scope,
                    tuple((path, role, name) for path, role, name in group_bindings),
                )
            )

    return _StructuredControlBindingPlan(
        bindings=bindings,
        distinct_groups=tuple(distinct_groups),
        names=tuple(sorted({name for _, _, name in bindings})),
    )


class _BranchArms:
    """The ordered condition has run. Only the selected arm may execute."""

    def __init__(self, branch):
        self.branch = branch
        self.recording_runtime_arg_names = branch.recording_runtime_arg_names

    def run(self, context, temporaries=None):
        self.branch._submit_arms(context)


class _AOTSequentialSnapshot:
    def __init__(self, dispatches, dispatch_labels=()):
        if dispatch_labels and len(dispatch_labels) != len(dispatches):
            raise TaichiRuntimeError(
                "Sequential dispatch labels do not match dispatches"
            )
        if not dispatch_labels:
            dispatch_labels = ("",) * len(dispatches)
        self._dispatches = tuple(
            (kernel_cpp, tuple(args)) for kernel_cpp, args in dispatches
        )
        self._dispatch_labels = tuple(dispatch_labels)

    def _dispatch_to(self, builder):
        for (kernel_cpp, args), label in zip(self._dispatches, self._dispatch_labels):
            builder.dispatch(kernel_cpp, args, label)


class _GraphSequentialRecipeSnapshot:
    """Frozen replay input for a Sequential and its dispatch provenance."""

    def __init__(self, sequence):
        self._items = tuple(sequence._items)
        self._ir_nodes = tuple(sequence._ir_nodes)
        self._dispatches = tuple(
            (kernel_cpp, tuple(args)) for kernel_cpp, args in sequence._dispatches
        )
        self._dispatch_labels = tuple(sequence._dispatch_labels)
        self._kernel_configuration_sources = dict(
            sequence._kernel_configuration_sources
        )
        self._runtime_arg_names = frozenset(sequence._runtime_arg_names)
        self._recording_runtime_arg_names = frozenset(
            sequence._recording_runtime_arg_names
        )
        self._derived_runtime_arg_names = frozenset(sequence._derived_runtime_arg_names)
        self._fixed_runtime_args = dict(sequence._fixed_runtime_args)
        self._lifetime_leases = tuple(sequence._lifetime_leases)
        self._source_native_count = int(sequence._source_native_count)
        self._native_action_manifests = tuple(sequence._native_action_manifests)
        self._temporary_actions = tuple(sequence._temporary_actions)
        self._dispatch_count = int(sequence._dispatch_count)
        self._has_indirect_dispatch = bool(sequence._has_indirect_dispatch)
        self._structured_depth = int(sequence._structured_depth)
        # A control node snapshots its condition before the backend
        # allocates private branch packets. Recreate that allocation at
        # the same ordinal without mutating the builder or another thaw.
        self._next_private_scope = sequence._private_scope_state[0]

    def thaw(self):
        sequence = Sequential(
            _capture_recipe_sources=False, _private_scope_state=[self._next_private_scope]
        )
        sequence._items = list(self._items)
        sequence._ir_nodes = list(self._ir_nodes)
        sequence._dispatches = [
            (kernel_cpp, list(args)) for kernel_cpp, args in self._dispatches
        ]
        sequence._dispatch_labels = list(self._dispatch_labels)
        sequence._kernel_configuration_sources = dict(
            self._kernel_configuration_sources
        )
        sequence._runtime_arg_names = set(self._runtime_arg_names)
        sequence._recording_runtime_arg_names = set(self._recording_runtime_arg_names)
        sequence._derived_runtime_arg_names = set(self._derived_runtime_arg_names)
        sequence._fixed_runtime_args = dict(self._fixed_runtime_args)
        sequence._lifetime_leases = list(self._lifetime_leases)
        sequence._source_native_count = self._source_native_count
        sequence._native_action_manifests = list(self._native_action_manifests)
        sequence._temporary_actions = list(self._temporary_actions)
        sequence._dispatch_count = self._dispatch_count
        sequence._has_indirect_dispatch = self._has_indirect_dispatch
        sequence._structured_depth = self._structured_depth
        return sequence


def _declared_private_arguments(declarations, args):
    for symbolic in args:
        declared = declarations.get(getattr(symbolic, "name", None))
        if declared is None:
            continue
        expected, requirement = declared
        if symbolic is not expected:
            raise TaichiRuntimeError(
                f"Graph private binding {expected.name!r} must use the "
                "symbol returned by private_ndarray()"
            )
        yield symbolic, requirement


def _bind_managed_array_arguments(builder, arguments):
    """Retain concrete normal arrays using Graph's existing fixed bindings."""
    from taichi_forge.lang._ndarray import Ndarray
    from taichi_forge.lang._storage_view import DenseNdarrayView

    result = []
    for value in arguments:
        if isinstance(value, (Ndarray, DenseNdarrayView)):
            if (value._runtime_prog is not impl.get_runtime().prog or
                    isinstance(value, Ndarray) and value.arr is None):
                raise TaichiRuntimeError("Graph array belongs to a retired or different Runtime")
            # This name is local to a live JIT Graph, never a component code key.
            symbol = Arg(ArgKind.NDARRAY, f"__ti_managed_array_{id(value)}",
                         value.get_type().element_type, ndim=len(value.shape))
            if hasattr(builder, "_bind_internal_runtime_arg"):
                builder._bind_internal_runtime_arg(symbol, value)
            else:
                builder._fixed_runtime_args[symbol.name] = value
            value = symbol
        result.append(value)
    return tuple(result)


def _allocate_private_scope_prefix(builder):
    ordinal = builder._private_scope_state[0]
    builder._private_scope_state[0] += 1
    return f"__ti_private_region_{ordinal}__"


def _new_sequential_region(builder, private_scope):
    if type(private_scope) is not bool:
        raise TypeError("private_scope must be a bool")
    prefix = builder._private_scope_prefix
    if private_scope:
        prefix = _allocate_private_scope_prefix(builder)
    return Sequential(
        _declared_private_bindings=builder._declared_private_bindings,
        _capture_recipe_sources=builder._capture_recipe_sources,
        _recipe_task_facts=builder._recipe_task_facts,
        _component_capture=builder._component_capture,
        _private_scope_state=builder._private_scope_state,
        _private_scope_prefix=prefix,
    )


class Sequential:

    def __init__(
        self,
        *,
        _declared_private_bindings=None,
        _capture_recipe_sources=True,
        _recipe_task_facts=None,
        _component_capture=None,
        _private_scope_state=None,
        _private_scope_prefix="",
    ):
        self._component_capture = _component_capture
        self._private_scope_state = [0] if _private_scope_state is None else _private_scope_state
        self._private_scope_prefix = _private_scope_prefix
        # Share declarations while recording; append freezes referenced owners.
        self._declared_private_bindings = (
            {} if _declared_private_bindings is None else _declared_private_bindings
        )
        self._dispatch_count = 0
        self._dispatches = []
        self._dispatch_labels = []
        self._capture_recipe_sources = _capture_recipe_sources
        self._recipe_task_facts = (
            {} if _recipe_task_facts is None else _recipe_task_facts
        )
        self._kernel_configuration_sources = {}
        self._items = []
        self._ir_nodes = []
        self._runtime_arg_names = set()
        self._recording_runtime_arg_names = set()
        self._derived_runtime_arg_names = set()
        self._fixed_runtime_args = {}
        self._lifetime_leases = []
        self._source_native_count = 0
        self._native_action_manifests = []
        self._temporary_actions = []
        self._has_indirect_dispatch = False
        self._structured_depth = 0

    @property
    def _has_host_native(self):
        # Explicit host issue boundaries also include loaded backend commands
        # that do not yet have a qualified device-control capture recipe.
        return (
            any(item[0] == "host_native" for item in self._items)
            or any(manifest.execution_kind == "opaque_host" for manifest in self._native_action_manifests)
        )

    def _bind_declared_private_args(self, args):
        for symbolic, requirement in _declared_private_arguments(
            self._declared_private_bindings, args
        ):
            previous = self._fixed_runtime_args.get(symbolic.name)
            if previous is not None and previous is not requirement:
                raise TaichiRuntimeError(
                    f"Graph internal fixed binding {symbolic.name!r} is already defined"
                )
            self._fixed_runtime_args[symbolic.name] = requirement

    def _bind_internal_ndarray(
        self,
        name,
        dtype,
        shape,
        *,
        exclusive_submission=False,
    ):
        """Reserve private address-stable storage for a provider sequence."""

        if not isinstance(name, str) or not name:
            raise TaichiRuntimeError(
                "Graph internal ndarray binding name must be nonempty"
            )
        if name in self._fixed_runtime_args:
            raise TaichiRuntimeError(
                f"Graph internal binding {name!r} is already defined"
            )
        shape, shape_bindings = private_array_shape(shape, self._component_capture)
        self._fixed_runtime_args[name] = InternalNdarrayRequirement(
            dtype,
            shape,
            _ti_core.data_type_size(dtype),
            bool(exclusive_submission),
            shape_bindings,
        )
        return Arg(ArgKind.NDARRAY, name, dtype, ndim=len(shape))

    def private_ndarray(
        self,
        name,
        dtype,
        shape,
        *,
        exclusive_submission=True,
    ):
        """Declare private address-stable storage for this recorded region."""

        if not isinstance(name, str) or not name:
            raise TaichiRuntimeError("Graph private ndarray name must be nonempty")
        if isinstance(shape, int):
            shape = (shape,)
        return self._bind_internal_ndarray(
            self._private_scope_prefix + name,
            dtype,
            shape,
            exclusive_submission=exclusive_submission,
        )

    def private_scalar(self, name, dtype, value):
        """Bind an immutable scalar in this recording scope (not device state)."""
        from taichi_forge.graph._lowering import fixed_scalar_resource

        if not isinstance(name, str) or not name:
            raise ValueError("Graph private scalar name must be nonempty")
        if type(value) not in (bool, int, float):
            raise TypeError("Graph private scalar requires a Python numeric value")
        name = self._private_scope_prefix + name
        if name in self._fixed_runtime_args or name in self._declared_private_bindings:
            raise TaichiRuntimeError(f"Graph private binding {name!r} is already defined")
        symbolic = Arg(ArgKind.SCALAR, name, dtype)
        fixed_scalar_resource(name, str(symbolic.dtype()), value)
        return self._bind_internal_scalar(name, dtype, value)

    def _bind_internal_scalar(self, name, dtype, value):
        """Bind one private immutable scalar for a provider sequence."""

        if not isinstance(name, str) or not name:
            raise TaichiRuntimeError(
                "Graph internal scalar binding name must be nonempty"
            )
        if name in self._fixed_runtime_args:
            raise TaichiRuntimeError(
                f"Graph internal binding {name!r} is already defined"
            )
        self._fixed_runtime_args[name] = value
        return Arg(ArgKind.SCALAR, name, dtype)

    def create_sequential(self, *, private_scope=False):
        """Create a child; private_scope gives its private arrays fresh stable names.

        Children inherit this scope unless they request another. Symbols returned
        by private_ndarray remain explicit references when passed to descendants.
        Scope ordinals belong to this recording, never to Python owner addresses.
        """
        return _new_sequential_region(self, private_scope)

    def append(self, node):
        """Append a snapshot of a child recording, retaining its private bindings.

        Sequential composition adds no control level. Existing structured nodes
        retain their conditions, scope, native recipes and lifetime owners.
        """
        if not isinstance(node, Sequential) or node is self:
            raise TaichiRuntimeError("Sequential.append expects a distinct Sequential")
        if node._component_capture is not self._component_capture:
            raise TaichiRuntimeError("Appended sequence belongs to a different component capture")
        return self._extend_recorded_sequence(node)

    def dispatch(self, kernel_fn, *args, template_args=None, label=None):
        label = _normalize_dispatch_label(label)
        if self._component_capture is not None:
            return self._component_capture.dispatch(self, kernel_fn, args, template_args, label)
        args = _bind_managed_array_arguments(self, args)
        kernel_cpp = gen_cpp_kernel(kernel_fn, args, template_args=template_args)
        unzipped_args = flatten_args(args)
        self._bind_declared_private_args(unzipped_args)
        ir_node = _dispatch_ir_node(kernel_cpp, unzipped_args, dispatch_label=label)
        if self._capture_recipe_sources and impl.current_cfg().arch in (
            _ti_core.Arch.cuda,
            _ti_core.Arch.vulkan,
        ):
            from taichi_forge.graph._recipes.kernel_configuration import (
                GraphKernelConfigurationSource,
            )
            from taichi_forge.graph._recipes.task_facts import GraphKernelTaskFacts

            facts = self._recipe_task_facts.get(kernel_cpp)
            if facts is None:
                facts = GraphKernelTaskFacts(kernel_cpp)
                self._recipe_task_facts[kernel_cpp] = facts
            source = GraphKernelConfigurationSource.try_create(
                kernel_fn, args, kernel_cpp, template_args, facts
            )
            if source is not None:
                self._kernel_configuration_sources[len(self._items)] = source
        return self._record_dispatch(kernel_cpp, unzipped_args, label, ir_node=ir_node)

    def _record_dispatch(self, kernel_cpp, unzipped_args, label, *, ir_node=None):
        if ir_node is None:
            self._bind_declared_private_args(unzipped_args)
            ir_node = _dispatch_ir_node(kernel_cpp, unzipped_args, dispatch_label=label)
        self._dispatches.append((kernel_cpp, unzipped_args))
        self._dispatch_labels.append(label)
        self._items.append(("dispatch", kernel_cpp, unzipped_args, label))
        self._ir_nodes.append(ir_node)
        names = _runtime_arg_names(unzipped_args)
        self._runtime_arg_names.update(names)
        self._recording_runtime_arg_names.update(names)
        self._dispatch_count += 1
        return self

    def _dispatch_bounded(
        self,
        kernel_fn,
        *args,
        extent,
        capacity,
        block_dim=128,
        template_args=None,
        label=None,
    ):
        """Append an internal device-bounded CUDA payload to this region.

        Structured Vulkan replay does not yet carry a reusable indirect packet
        inside a conditional body, so this deliberately fails closed outside
        CUDA.  The private entry point keeps that backend qualification from
        becoming a broader public Graph promise before the Vulkan ownership
        model is complete.
        """

        backend = _backend_name(_ti_core.arch_name(impl.current_cfg().arch))
        if backend != "cuda":
            raise TaichiRuntimeError(
                "structured bounded dispatch is currently qualified only for CUDA"
            )
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise TypeError("bounded dispatch capacity must be an integer")
        if capacity <= 0 or capacity > 0x7FFFFFFF:
            raise ValueError("bounded dispatch capacity must be in [1, 2^31-1]")
        extent = _require_bounded_symbolic_ndarray(extent, "extent", i32)
        unzipped_args = flatten_args(args)
        self._bind_declared_private_args((*unzipped_args, extent))
        if extent.name not in _runtime_arg_names(unzipped_args):
            raise TaichiRuntimeError(
                "bounded dispatch payload arguments must include the extent argument"
            )
        route = _bounded_route(backend, False)
        if not (route.device_known_count and route.no_host_readback):
            raise TaichiRuntimeError(
                "CUDA structured bounded dispatch requires a device-known, "
                "no-readback route"
            )
        policy = _bounded_launch_policy(block_dim, "require", backend)
        kernel_cpp = gen_cpp_kernel(
            kernel_fn,
            args,
            template_args=template_args,
            task_launch_policy=policy,
            range_one_to_one=False,
        )
        selected_block = _bounded_kernel_geometry(kernel_cpp, backend)
        label = _normalize_dispatch_label(label)
        ir_node = replace(
            _dispatch_ir_node(kernel_cpp, unzipped_args, dispatch_label=label),
            bounded_domain=BoundedDomain(
                extent=extent.name,
                capacity=capacity,
                block_dim=selected_block,
                block_mode=policy.mode,
                # CUDA's standalone bounded node cannot currently be nested
                # safely in a conditional Graph. Keep the capacity grid and
                # use the compact prefix as the semantic mask; capability
                # reporting must not call this exact physical dispatch.
                physical_grid_requirement="auto",
            ),
        )
        self._dispatches.append((kernel_cpp, unzipped_args))
        self._dispatch_labels.append(label)
        self._items.append(("dispatch", kernel_cpp, unzipped_args, label))
        self._ir_nodes.append(ir_node)
        names = _runtime_arg_names(unzipped_args)
        self._runtime_arg_names.update(names)
        self._recording_runtime_arg_names.update(names)
        self._dispatch_count += 1
        return self

    def dispatch_indirect(
        self,
        kernel_fn,
        *args,
        dispatch_packet,
        template_args=None,
        label=None,
    ):
        label = _normalize_dispatch_label(label)
        kernel_cpp = gen_cpp_kernel(kernel_fn, args, template_args=template_args)
        unzipped_args = flatten_args(args)
        return self._record_indirect_dispatch(kernel_cpp, unzipped_args, dispatch_packet, label)

    def _record_indirect_dispatch(self, kernel_cpp, unzipped_args, dispatch_packet, label):
        self._bind_declared_private_args((*unzipped_args, dispatch_packet))
        self._items.append(
            (
                "indirect",
                kernel_cpp,
                unzipped_args,
                dispatch_packet,
                label,
            )
        )
        self._ir_nodes.append(
            _dispatch_ir_node(
                kernel_cpp,
                unzipped_args,
                dispatch_packet=dispatch_packet,
                dispatch_label=label,
            )
        )
        names = _runtime_arg_names(unzipped_args)
        names.add(dispatch_packet.name)
        self._runtime_arg_names.update(names)
        self._recording_runtime_arg_names.update(names)
        self._dispatch_count += 1
        self._has_indirect_dispatch = True
        return self

    def append_native(self, node, *, prewarm=False):
        """Append a native action, retaining host calls as explicit boundaries.

        GPU control regions containing host calls require ``lowering_mode="portable"``.
        The provider retains responsibility for its submission/completion contract.
        """
        executable = compile_native_graph_node(node)
        if self._component_capture is not None:
            return self._component_capture.append_native(self, executable)
        if prewarm:
            executable.prewarm()
        return self._append_native_executable(executable)

    def dispatch_loaded(self, entry, *args):
        """Append a loaded entry as an ordered, explicitly segmented boundary.

        Native-required control still rejects this boundary until the loaded
        command has a device-region lowering. No numerical source is compiled.
        """
        from taichi_forge.graph._loaded import LoadedKernelExecutable

        return self._append_native_executable(
            LoadedKernelExecutable(entry, args), allow_command_boundary=True
        )

    def dispatch_loaded_plan(self, module, name, arguments, *, execution="preserve"):
        """Append a whole loaded Plan without changing its internal control."""
        from taichi_forge.graph._loaded import LoadedPlanExecutable

        return self._append_native_executable(
            LoadedPlanExecutable(module, name, arguments, execution=execution), allow_command_boundary=True
        )

    def dispatch_loaded_component(
        self, instance, *, values=None, dimensions=None, arguments=None, execution="preserve"
    ):
        """Append an instance-bound component using its compiler resource contract."""
        from taichi_forge.graph._loaded import LoadedComponentExecutable

        return self._append_native_executable(
            LoadedComponentExecutable(
                instance, values=values, dimensions=dimensions, arguments=arguments, execution=execution
            ),
            allow_command_boundary=True,
        )

    def _append_native_executable(self, executable, *, allow_command_boundary=False):
        # Expand composite providers before considering opaque Host fallback.
        # Their head/native actions retain the same explicit issue boundaries;
        # later conditional admission still sees and rejects those boundaries
        # when a device-only control region was requested.
        namespace = f"__native_sequence_{self._private_scope_state[0]}"
        actions = executable.recordable_root_actions(namespace)
        if actions is not None:
            actions = tuple(actions)
            if not actions:
                raise TaichiRuntimeError("A native ordered expansion must contain an action")
            self._private_scope_state[0] += 1
            for action in actions:
                self._append_native_executable(action, allow_command_boundary=True)
            return self
        self._bind_declared_private_args(executable.graph_binding_symbols)
        structured = executable.recordable_sequence
        if structured is not None:
            return self._append_recordable_sequence(structured, executable)
        compiled = _CompiledNativeGraphNode(executable)
        action = compiled.recordable_action
        if action is None:
            return self._append_host_native_boundary(compiled)
        backend = _backend_name(_ti_core.arch_name(impl.current_cfg().arch))
        if not action.supports_backend(backend):
            raise TaichiRuntimeError(
                f"Recordable action does not support the active {backend} backend"
            )
        dispatches = tuple(action.dispatches)
        capture_recipe = _recordable_cuda_capture(action, backend)
        if action.backend_command_recording is not None and capture_recipe is None:
            if allow_command_boundary:
                return self._append_host_native_boundary(compiled)
            raise TaichiRuntimeError(
                "Backend command actions are not yet qualified inside a "
                "structured Graph Sequential"
            )
        if not dispatches and capture_recipe is None:
            raise TaichiRuntimeError(
                "Recordable action must provide at least one dispatch"
            )
        for name, value in compiled.fixed_runtime_args.items():
            existing = self._fixed_runtime_args.get(name)
            if existing is not None and existing is not value:
                if not (
                    isinstance(existing, (int, float))
                    and isinstance(value, (int, float))
                    and existing == value
                ):
                    raise TaichiRuntimeError(
                        "Sequential recordable actions provide conflicting "
                        f"fixed binding {name!r}"
                    )
            self._fixed_runtime_args[name] = value
        self._items.append(("native", compiled))
        self._ir_nodes.append(compiled.ir_node)
        self._runtime_arg_names.update(compiled.runtime_arg_names)
        self._recording_runtime_arg_names.update(compiled.recording_runtime_arg_names)
        self._derived_runtime_arg_names.update(compiled.derived_runtime_arg_names)
        self._lifetime_leases.extend(compiled.lifetime_leases)
        self._temporary_actions.extend(compiled.temporary_actions)
        self._source_native_count += compiled.source_native_count
        self._native_action_manifests.extend(compiled.native_action_manifests)
        self._dispatch_count += 1 if capture_recipe is not None else len(dispatches)
        return self

    def _append_host_native_boundary(self, compiled):
        for name, value in compiled.fixed_runtime_args.items():
            previous = self._fixed_runtime_args.get(name)
            if previous is not None and previous is not value:
                if not (isinstance(previous, (int, float)) and isinstance(value, (int, float)) and previous == value):
                    raise TaichiRuntimeError(f"Sequential native binding {name!r} conflicts with its declaration")
            self._fixed_runtime_args[name] = value
        self._items.append(("host_native", compiled))
        self._ir_nodes.append(compiled.ir_node)
        self._runtime_arg_names.update(compiled.runtime_arg_names)
        self._recording_runtime_arg_names.update(compiled.recording_runtime_arg_names)
        self._derived_runtime_arg_names.update(compiled.derived_runtime_arg_names)
        self._lifetime_leases.extend(compiled.lifetime_leases)
        self._temporary_actions.extend(compiled.temporary_actions)
        self._source_native_count += compiled.source_native_count
        self._native_action_manifests.extend(compiled.native_action_manifests)
        return self

    def _append_recordable_sequence(self, sequence, executable):
        if not isinstance(sequence, Sequential):
            raise TaichiRuntimeError(
                "Native recordable_sequence must be a Graph Sequential"
            )
        if not sequence._items:
            raise TaichiRuntimeError(
                "Native recordable_sequence must contain at least one action"
            )
        schema = tuple(executable.runtime_arg_schema)
        if any(not binding.required for binding in schema):
            raise TaichiRuntimeError(
                "Optional structured native Graph arguments are not supported"
            )
        schema_names = frozenset(binding.name for binding in schema)
        if len(schema_names) != len(schema):
            raise TaichiRuntimeError(
                "Structured native Graph runtime bindings must be unique"
            )
        public_names = sequence._recording_runtime_arg_names.difference(
            (
                *sequence._fixed_runtime_args,
                *sequence._derived_runtime_arg_names,
            )
        )
        if public_names != schema_names:
            missing = sorted(schema_names.difference(public_names))
            unexpected = sorted(public_names.difference(schema_names))
            details = []
            if missing:
                details.append("missing " + ", ".join(missing))
            if unexpected:
                details.append("unexpected " + ", ".join(unexpected))
            raise TaichiRuntimeError(
                "Structured native Graph sequence bindings do not match its "
                "public schema: " + "; ".join(details)
            )
        self._extend_recorded_sequence(sequence)
        self._lifetime_leases.append(executable)
        return self

    def _extend_recorded_sequence(self, sequence):
        # Validate all bindings before publishing any part of this recording.
        for name, value in sequence._fixed_runtime_args.items():
            existing = self._fixed_runtime_args.get(name)
            if existing is not None and existing is not value:
                if not (
                    isinstance(existing, (int, float))
                    and isinstance(value, (int, float))
                    and existing == value
                ):
                    raise TaichiRuntimeError(
                        "Structured native actions provide conflicting fixed "
                        f"binding {name!r}"
                    )
        self._fixed_runtime_args.update(sequence._fixed_runtime_args)
        offset = len(self._items)
        self._kernel_configuration_sources.update(
            (offset + index, source)
            for index, source in sequence._kernel_configuration_sources.items()
        )
        self._items.extend(sequence._items)
        self._ir_nodes.extend(sequence._ir_nodes)
        self._dispatches.extend(sequence._dispatches)
        self._dispatch_labels.extend(sequence._dispatch_labels)
        self._runtime_arg_names.update(sequence._runtime_arg_names)
        self._recording_runtime_arg_names.update(sequence._recording_runtime_arg_names)
        self._derived_runtime_arg_names.update(sequence._derived_runtime_arg_names)
        self._lifetime_leases.extend(sequence._lifetime_leases)
        self._temporary_actions.extend(sequence._temporary_actions)
        self._source_native_count += sequence._source_native_count
        self._native_action_manifests.extend(sequence._native_action_manifests)
        self._dispatch_count += sequence._dispatch_count
        self._has_indirect_dispatch |= sequence._has_indirect_dispatch
        self._structured_depth = max(self._structured_depth, sequence._structured_depth)
        return self

    def _plain_view(self, item_pairs):
        view = Sequential()
        for item, ir_node in item_pairs:
            kind = item[0]
            if kind == "structured":
                raise TaichiRuntimeError(
                    "Internal Graph plain sequence view cannot contain "
                    "structured control"
                )
            view._items.append(item)
            view._ir_nodes.append(ir_node)
            if kind == "dispatch":
                _, kernel_cpp, args, label = item
                view._dispatches.append((kernel_cpp, args))
                view._dispatch_labels.append(label)
                names = _runtime_arg_names(args)
                view._runtime_arg_names.update(names)
                view._recording_runtime_arg_names.update(names)
                view._dispatch_count += 1
            elif kind == "indirect":
                _, _, args, dispatch_packet, _ = item
                names = _runtime_arg_names(args)
                names.add(dispatch_packet.name)
                view._runtime_arg_names.update(names)
                view._recording_runtime_arg_names.update(names)
                view._dispatch_count += 1
                view._has_indirect_dispatch = True
            else:
                _, compiled = item
                view._fixed_runtime_args.update(compiled.fixed_runtime_args)
                view._runtime_arg_names.update(compiled.runtime_arg_names)
                view._recording_runtime_arg_names.update(
                    compiled.recording_runtime_arg_names
                )
                view._derived_runtime_arg_names.update(
                    compiled.derived_runtime_arg_names
                )
                view._lifetime_leases.extend(compiled.lifetime_leases)
                view._temporary_actions.extend(compiled.temporary_actions)
                view._source_native_count += compiled.source_native_count
                view._native_action_manifests.extend(compiled.native_action_manifests)
                action = compiled.recordable_action
                view._dispatch_count += (
                    1 if action.backend_command_recording is not None else len(action.dispatches)
                )
        return view

    def _append_structured(self, node):
        if not _is_structured_control_node(node):
            raise TaichiRuntimeError(
                "Sequential structured action must be while, if, or switch"
            )
        for binding_name, value in node.fixed_runtime_args.items():
            existing = self._fixed_runtime_args.get(binding_name)
            if existing is not None and existing is not value:
                if not (
                    isinstance(existing, (int, float))
                    and isinstance(value, (int, float))
                    and existing == value
                ):
                    raise TaichiRuntimeError(
                        "Sequential structured actions provide conflicting "
                        f"fixed binding {binding_name!r}"
                    )
            self._fixed_runtime_args[binding_name] = value
        self._items.append(("structured", node))
        self._ir_nodes.append(node.ir_node)
        self._runtime_arg_names.update(node.runtime_arg_names)
        self._recording_runtime_arg_names.update(node.recording_runtime_arg_names)
        self._derived_runtime_arg_names.update(node.derived_runtime_arg_names)
        self._lifetime_leases.extend(node.lifetime_leases)
        self._temporary_actions.extend(node.temporary_actions)
        self._source_native_count += node.source_native_count
        self._native_action_manifests.extend(_native_action_manifests_for_node(node))
        self._dispatch_count += node.dispatch_count
        self._structured_depth = max(self._structured_depth, node.structured_depth)
        return self

    def while_loop(
        self,
        condition,
        body,
        *,
        predicate,
        max_iterations,
        control_inputs=(),
        carried_state=(),
        counter=None,
        status=None,
        chunk_size=None,
        vulkan_first_chunk_strategy="auto",
        masked_execution=False,
        lowering_mode="auto",
        name="while",
    ):
        """Append a depth-bounded structured while child to this region."""
        return self._append_structured(
            _CompiledWhileGraphNode(
                condition,
                body,
                predicate=_graph_control_name(predicate, "while predicate"),
                control_inputs=_graph_control_names(
                    control_inputs, "while control_inputs"
                ),
                carried_state=_graph_control_names(
                    carried_state, "while carried_state"
                ),
                max_iterations=max_iterations,
                counter=(
                    None
                    if counter is None
                    else _graph_control_name(counter, "while counter")
                ),
                status=(
                    None
                    if status is None
                    else _graph_control_name(status, "while status")
                ),
                chunk_size=chunk_size,
                vulkan_first_chunk_strategy=vulkan_first_chunk_strategy,
                masked_execution=masked_execution,
                lowering_mode=lowering_mode,
                name=name,
            )
        )

    def if_then_else(
        self,
        condition,
        then_region,
        *,
        predicate,
        control_inputs=(),
        else_region=None,
        lowering_mode="auto",
        name="if",
    ):
        """Append a depth-bounded structured conditional child."""
        return self._append_structured(
            _CompiledIfGraphNode(
                condition,
                then_region,
                else_region,
                predicate=_graph_control_name(predicate, "if predicate"),
                control_inputs=_graph_control_names(
                    control_inputs, "if control_inputs"
                ),
                lowering_mode=lowering_mode,
                name=name,
            )
        )

    def switch(
        self,
        condition,
        branches,
        *,
        selector,
        control_inputs=(),
        default_region=None,
        lowering_mode="auto",
        name="switch",
    ):
        """Append a depth-bounded zero-based structured switch child."""
        return self._append_structured(
            _CompiledSwitchGraphNode(
                condition,
                tuple(branches),
                default_region,
                selector=_graph_control_name(selector, "switch selector"),
                control_inputs=_graph_control_names(
                    control_inputs, "switch control_inputs"
                ),
                lowering_mode=lowering_mode,
                name=name,
            )
        )

    def _dispatch_to(self, builder, *, region_kind="sequential", recording_operations=None):
        backend = _backend_name(_ti_core.arch_name(impl.current_cfg().arch))
        recording_dispatches = []
        for item, ir_node in zip(self._items, self._ir_nodes):
            if item[0] == "dispatch":
                _, kernel_cpp, args, label = item
                _record_backend_dispatch(
                    builder,
                    backend,
                    _RecordingDispatch(kernel_cpp, tuple(args)),
                    ir_node,
                )
                recording_dispatches.append(_RecordingDispatch(kernel_cpp, tuple(args)))
                if recording_operations is not None:
                    recording_operations.append(("dispatch", kernel_cpp, tuple(args), label))
                continue
            elif item[0] == "indirect":
                _, kernel_cpp, args, dispatch_packet, label = item
                builder.dispatch_indirect(kernel_cpp, args, dispatch_packet, label)
                recording_dispatches.append(
                    _RecordingDispatch(
                        kernel_cpp,
                        tuple(args),
                        dispatch_packet,
                    )
                )
                if recording_operations is not None:
                    recording_operations.append(("indirect",))
                continue
            elif item[0] == "native":
                _, node = item
                label = ""
                action = node.recordable_action
                if not action.supports_backend(backend):
                    raise TaichiRuntimeError(
                        f"Recordable action does not support the active {backend} backend"
                    )
                if not action.supports_region(region_kind):
                    raise TaichiRuntimeError(
                        "Recordable action is not qualified for Graph region "
                        f"{region_kind!r}"
                    )
                capture_recipe = _recordable_cuda_capture(action, backend)
                if capture_recipe is not None:
                    capture_recipe.append_to_graph(builder, impl.get_runtime().prog)
                    if recording_operations is not None:
                        recording_operations.append(("native", node.executable))
                    continue
                dispatches = tuple(action.dispatches)
            else:
                raise TaichiRuntimeError(
                    "Nested structured control cannot be flattened into a "
                    "single CGraph segment"
                )
            for kernel_cpp, args in dispatches:
                builder.dispatch(kernel_cpp, args, label)
                recording_dispatches.append(_RecordingDispatch(kernel_cpp, tuple(args)))
                if recording_operations is not None:
                    recording_operations.append(("dispatch", kernel_cpp, tuple(args), label))
        return tuple(recording_dispatches)
