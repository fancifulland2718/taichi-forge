"""Graph resource, semantic, parallel and invocation requirements."""

import numpy as np
from dataclasses import replace
from types import MappingProxyType
from taichi_forge._lib import core as _ti_core
from taichi_forge.lang import _torch_saved, impl
from taichi_forge.lang._ndarray import Ndarray
from taichi_forge.lang._storage_view import (
    DenseNdarrayView,
    StorageDescription,
    analyze_storage_alias,
    describe_storage,
    validate_storage_owner,
)
from taichi_forge.lang.argpack import ArgPack
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.lang.matrix import Matrix
from taichi_forge.graph._native import ProviderOwnedNdarrayBinding
from taichi_forge.graph._ir import DispatchNode, IfRegion, GraphAccess, SequentialRegion, SwitchRegion, WhileRegion
from taichi_forge.graph._optimization import _GraphBoundedExecutionRecipeManifest
from ._arguments import ArgKind
from taichi_forge.graph._control_flow._control import (
    _CompiledIfGraphNode,
    _CompiledSequentialRegionNode,
    _CompiledSwitchGraphNode,
    _CompiledWhileGraphNode,
)
from ._dispatch import _cuda_nested_device_update_available
from taichi_forge.graph._reporting._reports import ParallelStorageFact
from taichi_forge.graph._execution._runtime_nodes import _CompiledCGraphNode, _CompiledNativeGraphNode
from taichi_forge.graph._execution._storage import _GraphInternalNdarraySpec


def _graph_resource_binding_requirements(nodes):
    """Collect frozen symbolic resource contracts, never inspect replay values."""
    requirements = {}
    packs = []
    image_aliases = set()

    def add(args, *, dispatch=True):
        images = []
        for arg in args:
            if arg.tag == getattr(ArgKind, "ARGPACK", None):
                packs.append(arg)
                continue
            if arg.tag in (
                ArgKind.TEXTURE,
                ArgKind.RWTEXTURE,
                getattr(ArgKind, "TEXTURE_COLLECTION", None),
                getattr(ArgKind, "ACCELERATION_STRUCTURE", None),
            ):
                if arg.tag == getattr(ArgKind, "TEXTURE_COLLECTION", None):
                    key = (
                        arg.name,
                        int(arg.tag),
                        arg.field_dim,
                        tuple(arg.element_shape),
                    )
                else:
                    key = (arg.name, int(arg.tag), len(arg.texture_shape))
                if arg.tag == ArgKind.RWTEXTURE:
                    key += (str(arg.channel_format()), arg.num_channels, str(arg.texture_format))
                requirements[key] = arg
                if dispatch and arg.tag in (ArgKind.TEXTURE, ArgKind.RWTEXTURE, ArgKind.TEXTURE_COLLECTION):
                    images.append(arg)
        # Only simultaneous access is ambiguous. Different dispatches may
        # name the very same image through different views.
        for index, write in enumerate(images):
            if write.tag == ArgKind.RWTEXTURE:
                image_aliases.update((write.name, other.name) for i, other in enumerate(images) if i != index)

    def visit(node):
        if isinstance(node, _CompiledNativeGraphNode):
            add(node.executable.graph_binding_symbols, dispatch=False)
        for dispatch in getattr(node, "recording_dispatches", ()):
            add(dispatch.args)
        for child in getattr(node, "nodes", ()):
            visit(child)
        for _, sequence in getattr(node, "_definition_regions", ()):
            for _, args in sequence._dispatches:
                add(args)
        for _, children in getattr(node, "_definition_children", ()):
            for child in children:
                visit(child)

    for node in nodes:
        visit(node)
    return (*requirements.values(), *packs), tuple(sorted(image_aliases))


def _graph_native_preparation_nodes(nodes):
    """Visit actual executable regions, retaining shared packets by node identity."""
    pending, seen = list(reversed(nodes)), set()
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, _CompiledNativeGraphNode):
            yield node
        elif isinstance(node, _CompiledSequentialRegionNode):
            pending.extend(reversed(node.nodes))
        elif isinstance(node, _CompiledWhileGraphNode):
            pending.extend(reversed((node._condition, *node._chunks.values())))
        elif isinstance(node, _CompiledIfGraphNode):
            pending.extend(child for child in (node._else, node._then, node._condition) if child is not None)
        elif isinstance(node, _CompiledSwitchGraphNode):
            pending.extend(reversed((node._condition, *node._branches)))


def _graph_memory_disjoint_pairs(root):
    pairs = set()

    def visit(node):
        if isinstance(node, DispatchNode):
            pairs.update(tuple(pair) for pair in node.memory_disjoint_pairs)
        for child in node.children:
            visit(child)

    visit(root)
    return tuple(sorted(pairs))


def _graph_memory_layout_requirements(root):
    requirements = set()

    def visit(node):
        if isinstance(node, DispatchNode):
            requirements.update(tuple(item) for item in node.memory_layout_requirements)
        for child in node.children:
            visit(child)

    visit(root)
    return tuple(sorted(requirements))


def _graph_memory_semantic_root(root):
    """Remove only physical binding requirements from the first memory slice."""

    dispatch_count = 0

    def strip(node):
        nonlocal dispatch_count
        if isinstance(node, DispatchNode):
            dispatch_count += 1
            return replace(
                node,
                memory_disjoint_pairs=(),
                memory_layout_requirements=(),
            )
        if isinstance(node, SequentialRegion):
            return replace(
                node, children=tuple(strip(child) for child in node.children)
            )
        raise ValueError(
            "the initial GraphMemory recipe accepts sequential dispatch regions only"
        )

    semantic = strip(root)
    if dispatch_count != 1:
        raise ValueError("the initial GraphMemory recipe requires one logical dispatch")
    return semantic


def _graph_bounded_semantic_root(root):
    """Strip physical bounded choices while retaining the semantic domain."""

    def strip(node):
        if isinstance(node, DispatchNode):
            domain = node.bounded_domain
            if domain is None:
                return node
            return replace(
                node,
                logical_kernel_identity=domain.semantic_kernel_identity,
                bounded_domain=replace(
                    domain,
                    physical_grid_requirement="auto",
                    update_policy="",
                ),
            )
        if isinstance(node, SequentialRegion):
            return replace(
                node,
                children=tuple(strip(child) for child in node.children),
            )
        raise ValueError(
            "the initial GraphBounded recipe accepts sequential dispatch regions only"
        )

    return strip(root)


def _graph_definition_semantic_root(root):
    """Remove recipe-owned physical choices from a frozen semantic Graph.

    This normalization is definition-time only. Runtime binding generations,
    resource leases, and replay state remain owned by the compiled Graph.
    """

    def strip(node):
        if isinstance(node, DispatchNode):
            bounded = node.bounded_domain
            logical_kernel_identity = node.logical_kernel_identity
            if bounded is not None:
                logical_kernel_identity = (
                    bounded.semantic_kernel_identity or logical_kernel_identity
                )
                bounded = replace(
                    bounded,
                    block_dim=None,
                    block_mode="auto",
                    physical_grid_policy="auto",
                    physical_grid_requirement="auto",
                    update_policy="",
                    publication_epoch=None,
                )
            name = node.dispatch_label
            if not name:
                name = "dispatch" if logical_kernel_identity else node.name
            return replace(
                node,
                name=name,
                bounded_domain=bounded,
                logical_kernel_identity=logical_kernel_identity,
                fusion_blocker="",
                memory_disjoint_pairs=(),
                memory_layout_requirements=(),
            )
        if isinstance(node, SequentialRegion):
            return replace(
                node,
                children=tuple(strip(child) for child in node.children),
            )
        if isinstance(node, WhileRegion):
            return replace(
                node,
                condition=strip(node.condition),
                body=strip(node.body),
                chunk_size=1,
                compound_chunk_size=1,
                vulkan_first_chunk_strategy="auto",
                masked_execution=False,
                lowering_mode="auto",
            )
        if isinstance(node, IfRegion):
            return replace(
                node,
                condition=strip(node.condition),
                then_region=strip(node.then_region),
                else_region=(
                    None if node.else_region is None else strip(node.else_region)
                ),
            )
        if isinstance(node, SwitchRegion):
            return replace(
                node,
                condition=strip(node.condition),
                branches=tuple(strip(branch) for branch in node.branches),
                default_region=(
                    None if node.default_region is None else strip(node.default_region)
                ),
            )
        return node

    return strip(root)


def _graph_bounded_recipe_scope(pipeline):
    bounded = tuple(
        dispatch for stage in pipeline for dispatch in stage["bounded_dispatches"]
    )
    if not bounded:
        return (), "", "no_bounded_dispatch"
    domains = tuple(dispatch["domain"] for dispatch in bounded)
    if any(
        domain.count_source != "device_extent"
        or domain.ordered
        or domain.physical_grid_policy != "auto"
        or not domain.semantic_kernel_identity
        for domain in domains
    ):
        return (), "", "source_policy_out_of_scope"

    requirements = {domain.physical_grid_requirement for domain in domains}
    update_policies = {domain.update_policy for domain in domains}
    if requirements == {"logical_exact"} and update_policies == {""}:
        selected_strategy = "logical_exact"
    elif requirements == {"adaptive_grid"} and update_policies == {"per_node"}:
        selected_strategy = "adaptive_per_node"
    elif requirements == {"adaptive_grid"} and update_policies == {"grouped_stateful"}:
        selected_strategy = "adaptive_grouped"
    elif requirements == {"auto"} and update_policies == {""}:
        selected_strategy = "masked_capacity"
    else:
        return (), "", "mixed_or_unknown_materialization"

    grouped = {}
    for dispatch in bounded:
        key = dispatch["publication_key"]
        item = grouped.setdefault(
            key,
            {
                "count_name": dispatch["count_name"],
                "capacity": dispatch["capacity"],
                "block_dim": dispatch["domain"].block_dim,
                "publication_epoch": dispatch["domain"].publication_epoch,
                "consumer_count": 0,
            },
        )
        item["consumer_count"] += 1
    groups = tuple(grouped.values())
    strategies = ["logical_exact"]
    if _cuda_nested_device_update_available():
        strategies.append("adaptive_per_node")
        if any(group["consumer_count"] >= 2 for group in groups):
            strategies.append("adaptive_grouped")
    strategies.append("masked_capacity")
    manifests = tuple(
        _GraphBoundedExecutionRecipeManifest.from_payload(
            {
                "strategy": strategy,
                "source_physical_grid_policy": "auto",
                "bounded_dispatch_count": len(bounded),
                "publication_groups": groups,
            }
        )
        for strategy in strategies
    )
    selected = next(
        (
            manifest.recipe_id
            for manifest in manifests
            if manifest.strategy == selected_strategy
        ),
        "",
    )
    if not selected:
        return (), "", "materialization_outside_recipe_domain"
    return manifests, selected, "complete_recipe_domain"


def _parallel_identity_tuple(value):
    if value is None:
        return None
    result = []
    for item in tuple(value):
        if isinstance(item, (bool, int, str)):
            result.append(item)
        else:
            result.append(str(item))
    return tuple(result)


def _unsupported_parallel_storage_fact(resource, failure_reason, owner_status):
    return ParallelStorageFact(
        resource=resource,
        supported=False,
        owner_status=owner_status,
        failure_reason=failure_reason,
        source_kind="",
        owner_kind="",
        program_domain=None,
        resource_identity=None,
        tree_identity=None,
        byte_offset=None,
        byte_begin=None,
        byte_end=None,
        compact_contiguous=None,
        index_shape=(),
        index_strides_bytes=(),
        element_shape=(),
        scalar_count=None,
        record_stride=None,
    )


def _parallel_storage_fact(resource, description, owner_status):
    descriptor = description.descriptor
    if descriptor is None:
        return _unsupported_parallel_storage_fact(
            resource,
            description.failure_reason,
            description.failure_reason,
        )
    properties = description.properties
    return ParallelStorageFact(
        resource=resource,
        supported=True,
        owner_status=owner_status,
        failure_reason="kNone",
        source_kind=str(descriptor.source_kind),
        owner_kind=str(descriptor.owner_kind),
        program_domain=int(descriptor.program_domain),
        resource_identity=_parallel_identity_tuple(descriptor.resource_identity),
        tree_identity=_parallel_identity_tuple(descriptor.tree_identity),
        byte_offset=int(descriptor.byte_offset),
        byte_begin=int(properties.get("reachable_begin", descriptor.byte_offset)),
        byte_end=int(properties.get("reachable_end", descriptor.byte_offset)),
        compact_contiguous=bool(properties.get("compact_contiguous", False)),
        index_shape=tuple(int(value) for value in descriptor.index_shape),
        index_strides_bytes=tuple(
            int(value) for value in descriptor.index_strides_bytes
        ),
        element_shape=tuple(int(value) for value in descriptor.element_shape),
        scalar_count=int(properties.get("scalar_count", 0)),
        record_stride=int(properties.get("record_stride", 0)),
    )


def _describe_parallel_storage(value):
    if isinstance(value, ProviderOwnedNdarrayBinding):
        return StorageDescription(
            _ti_core._describe_ndarray_storage(value.arr, "readwrite")
        )
    return describe_storage(value, access="readwrite")


def _parallel_storage_description(resource, value):
    try:
        description = _describe_parallel_storage(value)
    except Exception as exc:
        return (
            _unsupported_parallel_storage_fact(
                resource,
                f"{type(exc).__name__}:{exc}",
                "kUnknown",
            ),
            None,
        )
    try:
        owner_status = validate_storage_owner(description)
    except Exception as exc:
        owner_status = f"{type(exc).__name__}:{exc}"
    return _parallel_storage_fact(resource, description, owner_status), description


def _graph_public_resource_accesses(root, public_names):
    public_names = frozenset(public_names)
    accesses = {}

    def visit(node):
        for effect in getattr(node, "effects", ()):
            if not effect.runtime_bound or effect.resource not in public_names:
                continue
            reads, writes = accesses.get(effect.resource, (False, False))
            reads = reads or effect.access in (
                GraphAccess.READ,
                GraphAccess.READ_WRITE,
                GraphAccess.ATOMIC,
                GraphAccess.OPAQUE,
            )
            writes = writes or effect.access in (
                GraphAccess.WRITE,
                GraphAccess.READ_WRITE,
                GraphAccess.ATOMIC,
                GraphAccess.OPAQUE,
            )
            accesses[effect.resource] = (reads, writes)
        for child in getattr(node, "children", ()):
            visit(child)

    visit(root)
    return MappingProxyType(accesses)


def _certify_graph_invocation_pair(spec, versions):
    accesses = _graph_public_resource_accesses(
        spec.pre_optimization_ir_root,
        spec.runtime_arg_names,
    )
    descriptions = [{}, {}]

    def storage(invocation, resource):
        cached = descriptions[invocation].get(resource)
        if cached is not None:
            return cached
        value = versions[invocation].arguments[resource]
        if isinstance(
            value,
            (int, float, np.integer, np.floating, Matrix),
        ) and not isinstance(value, (bool, np.bool_)):
            descriptions[invocation][resource] = False
            return False
        fact, description = _parallel_storage_description(resource, value)
        if description is None or not fact.supported or fact.owner_status != "kNone":
            raise TaichiRuntimeError(
                "Graph.bind_batch() requires certified device storage for "
                f"{resource!r} in invocation {invocation}"
            )
        descriptions[invocation][resource] = description
        return description

    disjoint_pairs = []
    for left, (_, left_writes) in accesses.items():
        for right, (_, right_writes) in accesses.items():
            if not left_writes and not right_writes:
                continue
            left_storage = storage(0, left)
            right_storage = storage(1, right)
            if left_storage is False or right_storage is False:
                continue
            try:
                alias = analyze_storage_alias(left_storage, right_storage)
            except Exception:
                alias = "kUnknown"
            if alias != "kProvenDisjoint":
                raise TaichiRuntimeError(
                    "Graph.bind_batch() requires proven disjoint cross-invocation "
                    f"storage for {left!r} and {right!r}; got {alias}"
                )
            disjoint_pairs.append((left, right))
    return tuple(disjoint_pairs)


def _workspace_concurrency_spec_eligible(spec, backend):
    if backend != "cuda":
        return False
    if (
        spec.native_count
        or spec.structured_control_count
        or spec.observation_count
        or spec.temporary_actions
        or spec.lifetime_leases
        or spec.exclusive_provider_submission
        or len(spec.nodes) != 1
    ):
        return False
    node = spec.nodes[0]
    if (
        not isinstance(node, _CompiledCGraphNode)
        or node.dispatch_count < 2
        or node.source_native_count
        or node.parallel_dispatch_groups
        or any(item.dispatch_packet is not None for item in node.recording_dispatches)
        or bool(getattr(node.compiled_graph, "_has_dispatch_labels", False))
    ):
        return False
    if not spec.fixed_runtime_args or not all(
        isinstance(value, _GraphInternalNdarraySpec) and value.exclusive_submission
        for value in spec.fixed_runtime_args.values()
    ):
        return False
    return bool(
        _graph_public_resource_accesses(
            spec.pre_optimization_ir_root,
            spec.runtime_arg_names,
        )
    )


def _saved_collective_reader(nodes, name):
    """Prove a flat CUDA argument read-only for the save guard alone."""
    if len(nodes) != 1 or not isinstance(nodes[0], _CompiledCGraphNode):
        return False
    node = nodes[0]
    if (
        node.parallel_backend != "cuda"
        or node.source_native_count
        or node.temporary_actions
        or node.composer_applied_groups
        or node.parallel_dispatch_groups
        or node.physical_dispatch_count != node.dispatch_count
        or len(node.recording_dispatches) != node.dispatch_count
        or not isinstance(node.ir_node, SequentialRegion)
        or len(node.ir_node.children) != node.dispatch_count
    ):
        return False
    # A local collective can obscure reads in Graph IR. Use the same
    # per-slot write proof as eager borrowing, across *every* occurrence.
    # Never change IR effects, parallel admission or scheduling metadata.
    opaque_use = False
    prog = impl.get_runtime().prog
    for ir, record in zip(node.ir_node.children, node.recording_dispatches):
        if (
            not isinstance(ir, DispatchNode)
            or record.dispatch_packet is not None
            or ir.bounded_domain is not None
            or len(ir.bindings) != len(record.args)
        ):
            return False
        for slot, (binding, arg) in enumerate(zip(ir.bindings, record.args)):
            if binding.name != arg.name or arg.tag not in (ArgKind.NDARRAY, ArgKind.SCALAR):
                return False
            if arg.name != name:
                continue
            if arg.tag != ArgKind.NDARRAY or not _torch_saved.read_only(prog, record.kernel, (slot,)):
                return False
            opaque_use |= ir.opaque
    return opaque_use


def _check_saved_graph_value(value, *, reader=False):
    from taichi_forge.lang.device_extent import DeviceExtent

    if isinstance(value, Ndarray):
        _torch_saved.check_array(value, reader=reader)
    elif isinstance(value, DenseNdarrayView):
        _torch_saved.check_view(value, value._runtime_prog, reader=reader)
    elif isinstance(value, DeviceExtent):
        _torch_saved.check_array(value.state, reader=reader)
    elif isinstance(value, ArgPack):
        for _, member in value.items:
            _check_saved_graph_value(member, reader=reader)
    elif isinstance(value, ProviderOwnedNdarrayBinding):
        if value._runtime_prog.config().arch == _ti_core.Arch.cuda:
            start, size = _ti_core._cuda_ndarray_span(value._runtime_prog, value.arr)
            _torch_saved.check((start, start + size), reader=reader)
