"""Dispatch recording and shared executable facts."""

from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.graph._native import NativeActionManifest
from taichi_forge.graph._ir import DispatchNode, GraphAccess, SequentialRegion
from ._arguments import ArgKind
from taichi_forge.graph._execution._runtime_nodes import _CompiledCGraphNode, _CompiledNativeGraphNode, _normalize_recording_dispatch


def _plain_snapshot_segment(node, *, allow_packets=False):
    return not (
        not isinstance(node, _CompiledCGraphNode)
        or node.source_native_count
        or node.parallel_dispatch_groups
        or node.composer_applied_groups
        or not node.recording_dispatches
        or len(node.recording_dispatches) != node.dispatch_count
        or any(
            not isinstance(ir, DispatchNode) or ir.bounded_domain is not None
            for ir in _recording_dispatch_ir_nodes(node, node.dispatch_count)
        )
        or any(
            (dispatch.dispatch_packet is not None and not allow_packets)
            or any(arg.tag not in (ArgKind.NDARRAY, ArgKind.SCALAR) for arg in dispatch.args)
            for dispatch in node.recording_dispatches
        )
    )


def _recordable_backend_dispatches(node, backend):
    if isinstance(node, _CompiledCGraphNode):
        if (
            node.dispatch_count == 0
            or len(node.recording_dispatches) != node.dispatch_count
            or node.parallel_dispatch_groups
        ):
            return None
        return node.recording_dispatches
    if not isinstance(node, _CompiledNativeGraphNode):
        return None
    recorder = node.recordable_action
    if recorder is None or not recorder.supports_backend(backend):
        return None
    dispatches = tuple(
        _normalize_recording_dispatch(dispatch) for dispatch in recorder.dispatches
    )
    return dispatches or None


def _recording_dispatch_ir_nodes(node, dispatch_count):
    ir_node = getattr(node, "ir_node", None)
    if isinstance(ir_node, SequentialRegion):
        children = tuple(ir_node.children)
        if len(children) == dispatch_count:
            return children
    if dispatch_count == 1 and isinstance(ir_node, DispatchNode):
        return (ir_node,)
    return (None,) * dispatch_count


def _record_backend_dispatch(builder, backend, dispatch, ir_node):
    dispatch = _normalize_recording_dispatch(dispatch)
    kernel = dispatch.kernel
    args = dispatch.args
    label = ir_node.dispatch_label if isinstance(ir_node, DispatchNode) else ""
    if dispatch.dispatch_packet is not None:
        builder.dispatch_indirect(
            kernel,
            args,
            dispatch.dispatch_packet,
            label,
        )
        return
    domain = ir_node.bounded_domain if isinstance(ir_node, DispatchNode) else None
    if domain is None or domain.count_source == "host_scalar":
        # Host counts are ordinary scalar arguments, never device extent packets.
        builder.dispatch(kernel, args, label)
        return
    requirement = domain.physical_grid_requirement
    if backend == "cuda" and requirement in (
        "logical_exact",
        "adaptive_grid",
        "require_exact",
    ):
        extent = next(
            (arg for arg in args if getattr(arg, "name", None) == domain.extent),
            None,
        )
        if extent is None:
            raise TaichiRuntimeError(
                "CUDA bounded Graph lowering lost its symbolic extent binding"
            )
        if domain.block_dim is None:
            raise TaichiRuntimeError(
                "CUDA bounded Graph lowering requires a block dimension"
            )
        builder.dispatch_cuda_bounded(
            kernel,
            args,
            extent,
            domain.capacity,
            domain.block_dim,
            requirement in ("adaptive_grid", "require_exact"),
            (
                requirement in ("adaptive_grid", "require_exact")
                and domain.update_policy == "grouped_stateful"
            ),
            label,
        )
        return
    if requirement != "require_exact":
        builder.dispatch(kernel, args, label)
        return
    extent = next(
        (arg for arg in args if getattr(arg, "name", None) == domain.extent),
        None,
    )
    if extent is None:
        raise TaichiRuntimeError(
            "Exact bounded Graph lowering lost its symbolic extent binding"
        )
    if backend == "cpu":
        builder.dispatch_cpu_bounded(
            kernel,
            args,
            extent,
            domain.capacity,
            label,
        )
        return
    raise TaichiRuntimeError(
        "Exact bounded Graph lowering cannot reconstruct the backend launch "
        f"recipe for {backend}"
    )


def _merge_fixed_runtime_args(nodes):
    merged = {}
    for node in nodes:
        for name, value in getattr(node, "fixed_runtime_args", {}).items():
            existing = merged.get(name)
            if existing is not None and existing is not value:
                if not (
                    isinstance(existing, (int, float))
                    and isinstance(value, (int, float))
                    and existing == value
                ):
                    raise TaichiRuntimeError(
                        "Recordable actions provide conflicting fixed binding "
                        f"{name!r}"
                    )
            merged[name] = value
    return merged


def _deduplicate_temporary_actions(actions):
    merged = []
    seen = set()
    for action in actions:
        identity = id(action)
        if identity in seen:
            continue
        seen.add(identity)
        merged.append(action)
    return tuple(merged)


def _merge_temporary_actions(nodes):
    return _deduplicate_temporary_actions(
        action for node in nodes for action in getattr(node, "temporary_actions", ())
    )


def _native_action_manifests_for_node(node):
    direct = getattr(node, "native_action_manifests", None)
    if direct is not None:
        manifests = tuple(direct)
    else:
        manifests = tuple(
            manifest
            for _, sequence in getattr(node, "_definition_regions", ())
            for manifest in getattr(sequence, "_native_action_manifests", ())
        )
    if not all(isinstance(item, NativeActionManifest) for item in manifests):
        raise TaichiRuntimeError(
            "Graph native action manifests must contain NativeActionManifest values"
        )
    return manifests


def _effect_publishes_resource(effect):
    return effect.access in (
        GraphAccess.WRITE,
        GraphAccess.READ_WRITE,
        GraphAccess.ATOMIC,
        GraphAccess.OPAQUE,
    )


def _merge_derived_runtime_arg_names(nodes):
    return frozenset().union(
        *(getattr(node, "derived_runtime_arg_names", frozenset()) for node in nodes)
    )
