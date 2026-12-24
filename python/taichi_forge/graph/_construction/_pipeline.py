"""Recording dispatches, mapping, publications and pipeline partitioning."""

from dataclasses import asdict, dataclass, replace
from taichi_forge._lib import core as _ti_core
from taichi_forge.lang import impl
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.graph._ir import DispatchNode, NativeCallNode, SequentialRegion, analyze_parallel_candidate
from ._arguments import _runtime_arg_names
from taichi_forge.graph._control_flow._capabilities import _CUDA_NESTED_CONDITIONAL_ROUTE, _CUDA_NESTED_DEVICE_UPDATE_ROUTE
from taichi_forge.graph._control_flow._control import (
    _CompiledIfGraphNode,
    _CompiledSequentialRegionNode,
    _CompiledSwitchGraphNode,
    _CompiledWhileGraphNode,
    _is_structured_control_node,
)
from ._dispatch import _backend_name
from ._dispatch_ir import _new_runtime_graph_builder
from ._recording import (
    _deduplicate_temporary_actions,
    _effect_publishes_resource,
    _merge_fixed_runtime_args,
    _native_action_manifests_for_node,
    _record_backend_dispatch,
    _recordable_backend_dispatches,
    _recording_dispatch_ir_nodes,
)
from taichi_forge.graph._execution._runtime_nodes import _CompiledCGraphNode, _CompiledNativeGraphNode, _PublicationVariant
from taichi_forge.graph._execution._snapshot_replay import _CompiledObservationGraphNode


def _gpu_plan_logical_order(ir_node):
    if isinstance(ir_node, SequentialRegion):
        return tuple(
            kind
            for child in ir_node.children
            for kind in _gpu_plan_logical_order(child)
        )
    if isinstance(ir_node, DispatchNode):
        return ("dispatch",)
    if isinstance(ir_node, NativeCallNode):
        return ("native",)
    return ("structured",)


def _ir_contains_flag(node, flag):
    return bool(getattr(node, flag, False)) or any(
        _ir_contains_flag(child, flag) for child in getattr(node, "children", ())
    )


def _pipeline_task_manifests(node):
    if not isinstance(node, _CompiledCGraphNode):
        return (), ()
    frozen = getattr(node, "_frozen_pipeline_task_manifests", None)
    if frozen is not None:
        return frozen
    from taichi_forge.lang.task_manifest import GraphTaskManifest

    program = impl.get_runtime().prog
    raw = (
        program._graph_task_manifest(node.compiled_graph, include_external_commands=True)
        if node.source_native_count
        else program._graph_task_manifest(node.compiled_graph)
    )
    return (
        tuple(GraphTaskManifest._from_core(item) for item in raw if "external_command" not in item),
        tuple(dict(item) for item in raw if "external_command" in item),
    )


def _structured_compiled_regions(node):
    """Cold evidence of retained control-region code, not an execution DAG.

    A loop can retain several chunk variants and native replay containers.
    Report their compiled tasks separately without treating them as one
    unconditional sequence or claiming an observed device command topology.
    """
    result = []

    def visit(current, path):
        if isinstance(current, _CompiledCGraphNode):
            tasks, external = _pipeline_task_manifests(current)
            result.append(
                {
                    "path": path,
                    "tasks": tuple(asdict(task) for task in tasks),
                    "external_commands": external,
                }
            )
        elif isinstance(current, _CompiledSequentialRegionNode):
            for index, child in enumerate(current.nodes):
                visit(child, f"{path}/{index}")
        elif isinstance(current, _CompiledWhileGraphNode):
            visit(current._condition, f"{path}/condition")
            for count, child in current._chunks.items():
                visit(child, f"{path}/chunk:{count}")
            for role in ("_vulkan_structured", "_vulkan_nested", "_cuda_nested"):
                child = getattr(current, role, None)
                if child is not None:
                    visit(child, f"{path}/{role[1:]}")
        elif isinstance(current, _CompiledIfGraphNode):
            for role in ("condition", "then", "else"):
                child = getattr(current, f"_{role}")
                if child is not None:
                    visit(child, f"{path}/{role}")
        elif isinstance(current, _CompiledSwitchGraphNode):
            visit(current._condition, f"{path}/condition")
            for index, child in enumerate(current._branches):
                visit(child, f"{path}/branch:{index}")

    if not isinstance(node, _CompiledCGraphNode):
        visit(node, "control")
    return tuple(result)


def _pipeline_mapping_status(node, external_commands=()):
    if isinstance(node, _CompiledCGraphNode):
        if external_commands:
            return "partial_external_commands", "partial_external_commands"
        return "available", "available"
    if _is_structured_control_node(node):
        return "structured_runtime_dependent", "structured_runtime_dependent"
    return "not_applicable", "not_applicable"


def _pipeline_physical_dispatch_map(tasks, logical_count):
    by_index = {}
    for task in tasks:
        by_index.setdefault(int(task.dispatch_index), []).append(task)
    mapping = []
    for physical_index in sorted(by_index):
        source_count = max(
            max(1, int(task.source_dispatch_count)) for task in by_index[physical_index]
        )
        mapping.extend((physical_index,) * source_count)
    if len(mapping) != logical_count:
        return (None,) * logical_count
    return tuple(mapping)


def _pipeline_bounded_dispatches(node, tasks, dispatch_count):
    return _pipeline_bounded_dispatches_with_publications(
        node, tasks, dispatch_count, {}
    )


def _advance_publication_epochs(ir_node, publication_epochs, ignored_resources=()):
    ignored_resources = frozenset(ignored_resources)
    children = tuple(getattr(ir_node, "children", ()))
    if children:
        for child in children:
            _advance_publication_epochs(child, publication_epochs, ignored_resources)
        return
    for effect in getattr(ir_node, "effects", ()):
        if (
            effect.runtime_bound
            and effect.resource not in ignored_resources
            and _effect_publishes_resource(effect)
        ):
            publication_epochs[effect.resource] = (
                publication_epochs.get(effect.resource, 0) + 1
            )


def _pipeline_bounded_dispatches_with_publications(
    node, tasks, dispatch_count, publication_epochs
):
    ir_nodes = _recording_dispatch_ir_nodes(node, dispatch_count)
    physical_map = _pipeline_physical_dispatch_map(tasks, dispatch_count)
    label_indices = {}
    for task in tasks:
        if task.dispatch_label:
            label_indices.setdefault(task.dispatch_label, set()).add(
                int(task.dispatch_index)
            )
    result = []
    for logical_index, ir_node in enumerate(ir_nodes):
        if not isinstance(ir_node, DispatchNode):
            continue
        domain = ir_node.bounded_domain
        if domain is None:
            _advance_publication_epochs(ir_node, publication_epochs)
            continue
        publication_epoch = publication_epochs.get(domain.extent, 0)
        domain = replace(domain, publication_epoch=publication_epoch)
        physical_index = physical_map[logical_index]
        label_matches = label_indices.get(ir_node.dispatch_label, set())
        if ir_node.dispatch_label and len(label_matches) == 1:
            physical_index = next(iter(label_matches))
        snapshot_key = (
            domain.count_source,
            domain.extent,
            int(domain.capacity),
        )
        publication_key = (
            domain.count_source,
            domain.extent,
            int(domain.capacity),
            domain.block_dim,
            publication_epoch,
        )
        result.append(
            {
                "logical_dispatch_index": logical_index,
                "physical_dispatch_index": physical_index,
                "label": ir_node.dispatch_label,
                "domain": domain,
                "count_source": domain.count_source,
                "count_name": domain.extent,
                "capacity": int(domain.capacity),
                "snapshot_key": snapshot_key,
                "publication_key": publication_key,
            }
        )
        # A bounded payload is contractually a consumer of its extent.  Older
        # dispatch metadata conservatively labels every ndarray read_write;
        # allowing that fallback label to manufacture a new publication would
        # defeat reuse between adjacent consumers.
        _advance_publication_epochs(ir_node, publication_epochs, (domain.extent,))
    return tuple(result)


def _runtime_node_physical_plan_id(node):
    parallel_groups = tuple(getattr(node, "parallel_dispatch_groups", ()))
    if parallel_groups:
        encoded = ";".join(
            ",".join(str(index) for index in group) for group in parallel_groups
        )
        return f"{node.parallel_backend}-fork-join:" + encoded
    controls = (
        (node,)
        if _is_structured_control_node(node)
        else tuple(getattr(node, "control_nodes", ()))
    )
    routes = []
    for control in controls:
        route = getattr(control, "_cuda_nested_control_lowering", None)
        if getattr(control, "_cuda_nested", None) is not None and not route:
            route = "portable_exact_nested"
        if route == _CUDA_NESTED_CONDITIONAL_ROUTE:
            route += ":static_bodies:entry_device_reset"
        if route == _CUDA_NESTED_DEVICE_UPDATE_ROUTE and dict(
            _ti_core.cuda_bounded_dispatch_capabilities()
        ).get("nested_parent_gated_updaters_compiled", False):
            # A cold, native-owned implementation fact, not a resource snapshot
            # or a replay-time probe. Old native builds retain their old ID.
            route += ":parent_gated_updaters"
        if not route:
            route = getattr(control, "_cuda_control_lowering", None)
        if (
            isinstance(control, _CompiledWhileGraphNode)
            and route == "cuda_conditional_graph"
            and dict(_ti_core.cuda_conditional_graph_capabilities()).get(
                "while_device_reset_compiled", False
            )
        ):
            route += ":device_reset"
        if route:
            routes.append((control.region_path, route))
    if not routes:
        return ""
    return "structured-control:" + ";".join(f"{path}={route}" for path, route in routes)


def _graph_pipeline_definition(nodes):
    stages = []
    publication_epochs = {}
    for index, node in enumerate(nodes):
        manifests = _native_action_manifests_for_node(node)
        source_native_count = int(getattr(node, "source_native_count", 0))
        if source_native_count != len(manifests):
            raise TaichiRuntimeError(
                "Graph pipeline native count must match its action manifests"
            )
        ir_node = node.ir_node
        if isinstance(node, _CompiledWhileGraphNode):
            kind = "while"
        elif isinstance(node, _CompiledIfGraphNode):
            kind = "if"
        elif isinstance(node, _CompiledSwitchGraphNode):
            kind = "switch"
        elif isinstance(node, _CompiledCGraphNode):
            kind = "cgraph"
        elif isinstance(node, _CompiledNativeGraphNode):
            kind = "native"
        elif isinstance(node, _CompiledObservationGraphNode):
            kind = "observation"
        else:
            kind = str(getattr(ir_node, "kind", type(node).__name__))
        path_id = (
            str(node.region_path)
            if _is_structured_control_node(node)
            else f"root/{index}"
        )
        name = str(getattr(node, "name", getattr(ir_node, "name", f"stage_{index}")))
        dispatch_count = int(getattr(node, "dispatch_count", 0))
        tasks, external_commands = _pipeline_task_manifests(node)
        task_mapping_status, bounded_mapping_status = _pipeline_mapping_status(node, external_commands)
        bounded_dispatches = _pipeline_bounded_dispatches_with_publications(
            node, tasks, dispatch_count, publication_epochs
        )
        if dispatch_count == 0:
            _advance_publication_epochs(ir_node, publication_epochs)
        stages.append(
            {
                "stage_index": index,
                "path_id": path_id,
                "name": name,
                "kind": kind,
                "region_kind": str(getattr(node, "region_kind", kind)),
                "physical_plan_id": _runtime_node_physical_plan_id(node),
                "parallel_backend": getattr(node, "parallel_backend", ""),
                "parallel_dispatch_groups": tuple(
                    getattr(node, "parallel_dispatch_groups", ())
                ),
                "dispatch_count": dispatch_count,
                "physical_dispatch_count": int(
                    getattr(node, "physical_dispatch_count", dispatch_count)
                ),
                "runtime_arg_names": tuple(
                    sorted(getattr(node, "runtime_arg_names", ()))
                ),
                "source_native_count": source_native_count,
                "native_actions": manifests,
                "task_mapping_status": task_mapping_status,
                "bounded_mapping_status": bounded_mapping_status,
                "tasks": tasks,
                "external_commands": external_commands,
                "bounded_dispatches": bounded_dispatches,
                "synchronization": _ir_contains_flag(ir_node, "synchronization"),
                "opaque": _ir_contains_flag(ir_node, "opaque"),
            }
        )
    return tuple(stages)


def _publication_variant(region, backend):
    """Re-record one region without redundant prepares, preserving command order."""
    if backend != "vulkan" or not any(
        d.publication_gap for _, dispatches in region for d in dispatches
    ):
        return None
    pairs = set()
    skip = set()
    commands = []
    for node, dispatches in region:
        effects = _recording_dispatch_ir_nodes(node, len(dispatches))
        for index, (dispatch, ir) in enumerate(zip(dispatches, effects)):
            gap = dispatch.publication_gap
            if gap and gap == index:
                extent = dispatch.args[0].name
                intervening = effects[:index]
                if all(
                    isinstance(step, DispatchNode)
                    and not step.opaque and not step.synchronization
                    and not step.side_effects and step.bounded_domain is None
                    for step in intervening
                ):
                    writers = {
                        effect.resource
                        for step in intervening for effect in step.effects
                        if effect.runtime_bound and _effect_publishes_resource(effect)
                    }
                    if extent not in writers:
                        pairs.update((extent, name) for name in writers)
                        skip.add(len(commands))
            commands.append((dispatch, ir))
    if not skip:
        return None
    builder = _new_runtime_graph_builder()
    for index, (dispatch, ir) in enumerate(commands):
        if index not in skip:
            _record_backend_dispatch(builder, backend, dispatch, ir)
    return _PublicationVariant(builder.compile(), tuple(sorted(pairs)), frozenset(skip))


def _lower_mixed_backend_regions(nodes):
    backend = _backend_name(_ti_core.arch_name(impl.current_cfg().arch))
    nodes = tuple(nodes)
    lowered = []
    mixed_region_count = 0
    lowered_native_count = 0
    cursor = 0
    while cursor < len(nodes):
        if _recordable_backend_dispatches(nodes[cursor], backend) is None:
            lowered.append(nodes[cursor])
            cursor += 1
            continue

        end = cursor
        region = []
        while end < len(nodes):
            dispatches = _recordable_backend_dispatches(nodes[end], backend)
            if dispatches is None:
                break
            region.append((nodes[end], dispatches))
            end += 1

        has_cgraph = any(isinstance(node, _CompiledCGraphNode) for node, _ in region)
        has_native = any(
            isinstance(node, _CompiledNativeGraphNode) for node, _ in region
        )
        if not has_native:
            lowered.extend(node for node, _ in region)
            cursor = end
            continue

        builder = _new_runtime_graph_builder()
        recording_dispatches = []
        runtime_arg_names = set()
        fixed_runtime_args = _merge_fixed_runtime_args(node for node, _ in region)
        ir_children = []
        lifetime_leases = []
        region_native_count = 0
        native_action_manifests = []
        temporary_actions = []
        for node, dispatches in region:
            dispatch_ir_nodes = _recording_dispatch_ir_nodes(node, len(dispatches))
            for dispatch, dispatch_ir_node in zip(dispatches, dispatch_ir_nodes):
                _record_backend_dispatch(
                    builder,
                    backend,
                    dispatch,
                    dispatch_ir_node,
                )
                recording_dispatches.append(dispatch)
            runtime_arg_names.update(
                getattr(
                    node,
                    "recording_runtime_arg_names",
                    node.runtime_arg_names,
                )
            )
            if isinstance(node.ir_node, SequentialRegion):
                ir_children.extend(node.ir_node.children)
            else:
                ir_children.append(node.ir_node)
            lifetime_leases.extend(getattr(node, "lifetime_leases", ()))
            temporary_actions.extend(getattr(node, "temporary_actions", ()))
            region_native_count += getattr(node, "source_native_count", 0)
            native_action_manifests.extend(_native_action_manifests_for_node(node))

        lowered.append(
            _CompiledCGraphNode(
                builder.compile(),
                len(recording_dispatches),
                runtime_arg_names,
                SequentialRegion(
                    tuple(ir_children),
                    name=(
                        "mixed_backend_region"
                        if has_cgraph
                        else "recordable_provider_region"
                    ),
                ),
                recording_dispatches=recording_dispatches,
                lifetime_leases=lifetime_leases,
                source_native_count=region_native_count,
                region_kind=(
                    "mixed_cgraph_native" if has_cgraph else "recordable_provider"
                ),
                fixed_runtime_args=fixed_runtime_args,
                temporary_actions=_deduplicate_temporary_actions(temporary_actions),
                native_action_manifests=native_action_manifests,
                publication_variant=_publication_variant(region, backend),
            )
        )
        mixed_region_count += 1
        lowered_native_count += region_native_count
        cursor = end

    backend_command_nodes = sum(
        isinstance(node, _CompiledNativeGraphNode)
        and node.recordable_action is not None
        and node.recordable_action.backend_command_recording is not None
        for node in nodes
    )
    opaque_native_nodes = sum(
        isinstance(node, _CompiledNativeGraphNode) and node.recordable_action is None
        for node in nodes
    )
    statistics = {
        "backend": backend,
        "input_segments": len(nodes),
        "output_segments": len(lowered),
        "mixed_backend_regions": mixed_region_count,
        "lowered_native_nodes": lowered_native_count,
        "opaque_native_nodes": opaque_native_nodes,
    }
    if backend_command_nodes:
        statistics["backend_command_nodes"] = backend_command_nodes
    return tuple(lowered), statistics


def _normalize_parallel_branch_indices(branches, child_count):
    try:
        normalized = tuple(tuple(branch) for branch in branches)
    except TypeError as exc:
        raise TaichiRuntimeError(
            "parallel candidate branches must be an iterable of index iterables"
        ) from exc
    if len(normalized) < 2:
        raise TaichiRuntimeError(
            "parallel candidate analysis requires at least two branches"
        )
    flat = []
    for branch_index, indices in enumerate(normalized):
        if not indices:
            raise TaichiRuntimeError(
                f"parallel candidate branch {branch_index} must not be empty"
            )
        if not all(
            isinstance(index, int) and not isinstance(index, bool) for index in indices
        ):
            raise TaichiRuntimeError("parallel candidate node indices must be integers")
        if (
            tuple(sorted(indices)) != indices
            or tuple(range(indices[0], indices[-1] + 1)) != indices
        ):
            raise TaichiRuntimeError(
                f"parallel candidate branch {branch_index} must select one "
                "ordered contiguous node range"
            )
        if indices[0] < 0 or indices[-1] >= child_count:
            raise TaichiRuntimeError(
                f"parallel candidate branch {branch_index} selects a node "
                "outside the Graph root"
            )
        flat.extend(indices)
    if len(flat) != len(set(flat)):
        raise TaichiRuntimeError(
            "parallel candidate branches must not select the same node twice"
        )
    if tuple(flat) != tuple(range(flat[0], flat[-1] + 1)):
        raise TaichiRuntimeError(
            "parallel candidate branches must form one ordered contiguous root range"
        )
    return normalized


def _parallel_logical_root_children(root):
    children = []
    for child in root.children:
        if isinstance(child, SequentialRegion):
            children.extend(_parallel_logical_root_children(child))
        else:
            children.append(child)
    return tuple(children)


@dataclass(frozen=True)
class _GraphBranchJoinRecipeSource:
    """One compiler-proven contiguous fork/join candidate."""

    source_key: str
    node_index: int
    branch_groups: tuple
    join_index: int
    disjoint_pairs: tuple
    sequential_temporary_bytes: int
    parallel_temporary_bytes: int
    backend: str

    @property
    def recipe_id(self):
        groups = ";".join(
            ",".join(str(index) for index in group) for group in self.branch_groups
        )
        return f"{self.backend}-fork-join-v1:{self.node_index}:{groups}:{self.join_index}"


@dataclass(frozen=True)
class _GraphRecordingPartitionRecipeSource:
    """One bounded CUDA recording cut at a public binding frontier."""

    source_key: str
    node_index: int
    cut_index: int
    dispatch_count: int
    isolated_bindings: tuple
    stable_dispatch_count: int

    @property
    def recipe_id(self):
        return (
            "cuda-binding-frontier-v1:"
            f"{self.node_index}:{self.cut_index}:{self.dispatch_count}"
        )


def _discover_branch_join_sources(source_nodes, backend):
    """Offer one dependency-closed partition, retaining the final serial suffix.

    A suffix may publish READY without reading the branch outputs. Its original
    order still requires every branch to complete first; no fake read is needed.
    """
    from taichi_forge.graph._ir import contiguous_parallel_groups

    if backend not in ("cuda", "vulkan") or len(source_nodes) != 1:
        return ()
    node = source_nodes[0]
    if not isinstance(node, _CompiledCGraphNode):
        return ()
    children = tuple(node.ir_node.children)
    operations = tuple(node.recipe_operations)
    if (
        len(children) < 3
        or len(operations) != len(children)
        or any(operation[0] != "dispatch" for operation in operations)
        or any(not isinstance(child, DispatchNode) or child.bounded_domain is not None
               or child.opaque or child.synchronization or child.side_effects
               for child in children)
    ):
        return ()
    groups = contiguous_parallel_groups(children[:-1])
    if len(groups) < 2:
        return ()
    plan = analyze_parallel_candidate(tuple(
        SequentialRegion(tuple(children[index] for index in group),
                         name=f"branch_join_candidate_{branch}")
        for branch, group in enumerate(groups)
    ))
    if plan.blockers or plan.conflicts:
        return ()
    disjoint_pairs = tuple(sorted({
        tuple(sorted((item.left_resource, item.right_resource)))
        for item in plan.unresolved_aliases
    }))
    join_index = len(children) - 1
    cuts = ",".join(str(group[-1] + 1) for group in groups[:-1])
    return (_GraphBranchJoinRecipeSource(
        source_key=f"branch-join:{cuts}:{join_index}",
        node_index=0,
        branch_groups=groups,
        join_index=join_index,
        disjoint_pairs=disjoint_pairs,
        sequential_temporary_bytes=plan.sequential_fallback_peak_bytes,
        parallel_temporary_bytes=plan.parallel_peak_bytes,
        backend=backend,
    ),)


def _discover_cuda_recording_partition_sources(source_nodes, backend):
    """Find bounded cuts that can isolate binding churn from a stable region.

    This is definition-time topology analysis only.  It does not guess which
    binding will change at runtime and it never exposes a raw cut index as a
    public optimization option.  Complete recipes carry the physical cut as
    an opaque Forge-owned choice for workload evaluation.
    """

    if backend != "cuda" or len(source_nodes) != 1:
        return ()
    node = source_nodes[0]
    children = tuple(getattr(node.ir_node, "children", ()))
    operations = tuple(getattr(node, "recipe_operations", ()))
    dispatches = tuple(getattr(node, "recording_dispatches", ()))
    if (
        not isinstance(node, _CompiledCGraphNode)
        or len(children) < 8
        or len(children) != len(operations)
        or len(children) != len(dispatches)
        or node.source_native_count
        or node.temporary_actions
        or node.parallel_dispatch_groups
        or any(not isinstance(child, DispatchNode) for child in children)
        or any(child.bounded_domain is not None for child in children)
        or any(operation[0] != "dispatch" for operation in operations)
    ):
        return ()

    # DispatchNode bindings preserve kernel-parameter roles (for example many
    # kernels may each have a local parameter called ``source``).  Recording
    # identity is keyed by the enclosing Graph's symbolic arguments instead,
    # so derive frontiers from the frozen operation arguments.
    public_bindings = frozenset(node.runtime_arg_names)
    binding_sets = tuple(
        frozenset(_runtime_arg_names(operation[2])).intersection(public_bindings)
        for operation in operations
    )
    prefix = []
    accumulated = frozenset()
    for bindings in binding_sets:
        accumulated = accumulated.union(bindings)
        prefix.append(accumulated)
    suffix = [frozenset()] * len(binding_sets)
    accumulated = frozenset()
    for index in range(len(binding_sets) - 1, -1, -1):
        accumulated = accumulated.union(binding_sets[index])
        suffix[index] = accumulated

    ranked = []
    for cut_index in range(1, len(children)):
        left_only = prefix[cut_index - 1].difference(suffix[cut_index])
        right_only = suffix[cut_index].difference(prefix[cut_index - 1])
        stable_dispatch_count = max(
            len(children) - cut_index if left_only else 0,
            cut_index if right_only else 0,
        )
        if stable_dispatch_count < 4:
            continue
        isolated_bindings = tuple(sorted(left_only.union(right_only)))
        if not isolated_bindings:
            continue
        ranked.append(
            (
                -stable_dispatch_count,
                min(cut_index, len(children) - cut_index),
                cut_index,
                isolated_bindings,
            )
        )

    # Four physical alternatives are enough to represent both edge frontiers
    # and the strongest interior frontiers without creating a raw partition
    # combinatorics problem for the complete-recipe catalog.
    result = []
    for _, _, cut_index, isolated_bindings in sorted(ranked)[:4]:
        stable_dispatch_count = max(
            (
                len(children) - cut_index
                if prefix[cut_index - 1].difference(suffix[cut_index])
                else 0
            ),
            cut_index if suffix[cut_index].difference(prefix[cut_index - 1]) else 0,
        )
        result.append(
            _GraphRecordingPartitionRecipeSource(
                source_key=f"recording-partition:0:{cut_index}",
                node_index=0,
                cut_index=cut_index,
                dispatch_count=len(children),
                isolated_bindings=isolated_bindings,
                stable_dispatch_count=stable_dispatch_count,
            )
        )
    return tuple(result)
