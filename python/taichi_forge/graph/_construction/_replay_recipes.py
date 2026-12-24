"""Reconstruction of frozen dispatches and structured control recipes."""

from dataclasses import replace
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.graph._ir import DispatchNode
from taichi_forge.graph._optimization import (
    _CUDA_CONDITIONAL_CONTROL_RECIPE_ID,
    _CUDA_CONTROL_RECIPE_IDS,
    _CUDA_MASKED_CONTROL_RECIPE_ID,
    _CUDA_NESTED_DEVICE_UPDATE_CONTROL_RECIPE_ID,
    _CUDA_NESTED_CONDITIONAL_CONTROL_RECIPE_ID,
    _CUDA_NESTED_MASKED_CONTROL_RECIPE_ID,
)
from taichi_forge.graph._control_flow._capabilities import (
    _CUDA_NESTED_CONDITIONAL_ROUTE,
    _CUDA_NESTED_DEVICE_UPDATE_ROUTE,
    _CUDA_NESTED_MASKED_ROUTE,
    _cuda_nested_structured_control_routes,
    _cuda_structured_control_routes,
)
from taichi_forge.graph._control_flow._control import (
    _CompiledIfGraphNode,
    _CompiledSequentialRegionNode,
    _CompiledSwitchGraphNode,
    _CompiledWhileGraphNode,
    _GraphSequentialRecipeSnapshot,
    _compile_sequential_runtime_node,
    _is_structured_control_node,
)
from ._dispatch_ir import _dispatch_ir_node
from taichi_forge.graph._execution._runtime_nodes import _CompiledNativeGraphNode
from taichi_forge.graph._execution._snapshot_replay import _CompiledObservationGraphNode, _generated_control_names
from taichi_forge.graph._execution._storage import _GraphInternalNdarraySpec


def _cuda_structured_control_recipe_domain(source_nodes, control_nodes, backend):
    """Describe one exact CUDA control domain without changing Graph IR."""

    source_nodes = tuple(source_nodes)
    control_nodes = tuple(control_nodes)
    if backend != "cuda":
        return (), ""
    if len(control_nodes) == 1 and any(
        isinstance(source, (_CompiledNativeGraphNode, _CompiledObservationGraphNode))
        or getattr(source, "source_native_count", 0)
        for source in source_nodes
    ):
        return (), ""

    if len(control_nodes) == 1:
        node = control_nodes[0]
        if (
            not isinstance(node, _CompiledWhileGraphNode)
            or node.control_depth != 1
            or node.structured_depth != 1
            or node._has_nested_control
            or node.lowering_mode != "auto"
            or node.counter is None
            or not node._native_upgrade_eligible
            or not node._native_submission_eligible
        ):
            return (), ""
        routes = _cuda_structured_control_routes()
        if routes != (
            "cuda_conditional_graph",
            "cuda_masked_bounded_graph",
        ):
            return (), ""
        selected_by_route = {
            "cuda_conditional_graph": _CUDA_CONDITIONAL_CONTROL_RECIPE_ID,
            "cuda_masked_bounded_graph": _CUDA_MASKED_CONTROL_RECIPE_ID,
        }
        selected = selected_by_route.get(node._cuda_control_lowering, "")
        if not selected:
            return (), ""
        return _CUDA_CONTROL_RECIPE_IDS, selected

    roots = tuple(node for node in control_nodes if node.control_depth == 1)
    if len(roots) != 1 or len(control_nodes) < 2:
        return (), ""
    outer = roots[0]
    if (
        not isinstance(outer, _CompiledWhileGraphNode)
        or outer.structured_depth != 2
        or not outer._has_nested_control
        or outer.lowering_mode not in ("auto", "native_required")
        or outer.counter is None
        or outer._cuda_nested is None
        or outer._cuda_nested_reason != "eligible"
    ):
        return (), ""
    body_children = ()
    for role, children in outer._definition_children:
        if role == "body":
            body_children = tuple(children)
        elif children:
            return (), ""
    inners = tuple(control_nodes[1:])
    if body_children != inners or not inners:
        return (), ""
    if any(
        not isinstance(inner, _CompiledWhileGraphNode)
        or inner.control_depth != 2
        or inner.structured_depth != 1
        or inner._has_nested_control
        or inner.lowering_mode not in ("auto", "native_required")
        or inner.counter is None
        or not inner._native_upgrade_eligible
        or not inner._native_submission_eligible
        for inner in inners
    ):
        return (), ""

    routes = _cuda_nested_structured_control_routes()
    if any(
        getattr(source, "source_native_count", 0) for source in source_nodes
    ) and not (outer._cuda_nested.nested_conditional_eligible):
        # Only reopen native actions actually lowered to eligible kernels;
        # ordinary vendor capture is not proof of conditional-body support.
        return (), ""
    routes = tuple(
        route
        for route in routes
        if (
            outer._cuda_nested.nested_conditional_eligible
            if route == _CUDA_NESTED_CONDITIONAL_ROUTE
            else outer._cuda_nested.nested_expanded_eligible
        )
    )
    selected_by_route = {
        _CUDA_NESTED_DEVICE_UPDATE_ROUTE: (
            _CUDA_NESTED_DEVICE_UPDATE_CONTROL_RECIPE_ID
        ),
        _CUDA_NESTED_MASKED_ROUTE: _CUDA_NESTED_MASKED_CONTROL_RECIPE_ID,
        _CUDA_NESTED_CONDITIONAL_ROUTE: _CUDA_NESTED_CONDITIONAL_CONTROL_RECIPE_ID,
    }
    selected = selected_by_route.get(outer._cuda_nested_control_lowering, "")
    return tuple(selected_by_route[route] for route in routes), selected


def _restore_frozen_recipe_bindings(builder, node, args):
    # Reconstruct only bindings still consumed by this dispatch. Copying the
    # entire old fixed frame would also retain workspaces of replaced recipes.
    # The frozen declaration object preserves private aliases and lifetime.
    for symbolic in args:
        name = getattr(symbolic, "name", None)
        if name in node.fixed_runtime_args:
            builder._bind_internal_runtime_arg(symbolic, node.fixed_runtime_args[name])


def _record_frozen_recipe_dispatch(builder, node, kernel_cpp, args, label):
    _restore_frozen_recipe_bindings(builder, node, args)
    builder._record_dispatch(kernel_cpp, list(args), label)


def _dispatch_leaf_count(node):
    if isinstance(node, DispatchNode):
        return 1
    return sum(_dispatch_leaf_count(child) for child in node.children)


def _clone_control_recipe_runtime_node(node, control_recipe, *, assembly=None):
    if _is_structured_control_node(node):
        return _clone_structured_recipe_node(node, control_recipe, assembly=assembly)
    if isinstance(node, _CompiledSequentialRegionNode):
        sequences = tuple(
            _clone_recipe_sequential(sequence, control_recipe, assembly=assembly)
            for sequence in node.definition_sequence_snapshots
        )
        if not sequences:
            raise TaichiRuntimeError(
                "structured sequential recipe has no frozen definition source"
            )
        return _compile_sequential_runtime_node(
            sequences,
            name=node.name,
            # nested_sequential labels the container, not the qualification
            # region of its original actions (root/condition/body/etc.).
            region_kinds=node.definition_region_kinds,
            repetitions=node.definition_repetitions,
        )
    raise TaichiRuntimeError("unknown structured-control recipe container")


def _clone_structured_recipe_node(node, control_recipe, *, assembly=None):
    # No override means preserve this node's frozen route, not choose again
    # from process-wide environment. Children keep their own frozen choices.
    selected_recipe = control_recipe
    if selected_recipe is None:
        nested_route = getattr(node, "_cuda_nested_control_lowering", None)
        selected_recipe = {
            _CUDA_NESTED_DEVICE_UPDATE_ROUTE: "cuda_nested_device_update",
            _CUDA_NESTED_MASKED_ROUTE: "cuda_nested_masked_bounded",
            _CUDA_NESTED_CONDITIONAL_ROUTE: "cuda_nested_conditional",
        }.get(
            nested_route,
            (
                None
                if node._has_nested_control and not getattr(node, "_ordered_condition", ())
                else getattr(node, "_cuda_control_lowering", None)
            ),
        )
    regions = {
        role: _clone_recipe_sequential(region, control_recipe, assembly=assembly)
        for role, region in node._definition_regions
    }
    if isinstance(node, _CompiledWhileGraphNode):
        return _CompiledWhileGraphNode(
            regions["condition"],
            regions["body"],
            predicate=node.predicate,
            control_inputs=node.control_inputs,
            carried_state=node.carried_state,
            max_iterations=node.max_iterations,
            counter=node.counter,
            status=node.status,
            chunk_size=node._definition_chunk_size,
            vulkan_first_chunk_strategy=node.vulkan_first_chunk_strategy,
            masked_execution=node.masked_execution,
            lowering_mode=node.lowering_mode,
            name=node.name,
            _control_recipe=selected_recipe,
        )
    if isinstance(node, _CompiledIfGraphNode):
        return _CompiledIfGraphNode(
            regions["condition"],
            regions["then"],
            regions.get("else"),
            predicate=node.predicate,
            control_inputs=node.control_inputs,
            lowering_mode=node.lowering_mode,
            name=node.name,
            _control_recipe=selected_recipe,
        )
    if isinstance(node, _CompiledSwitchGraphNode):
        branches = tuple(
            region for role, region in regions.items() if role.startswith("case_")
        )
        return _CompiledSwitchGraphNode(
            regions["condition"],
            branches,
            regions.get("default"),
            selector=node.selector,
            control_inputs=node.control_inputs,
            lowering_mode=node.lowering_mode,
            name=node.name,
            _control_recipe=selected_recipe,
        )
    raise TaichiRuntimeError("unknown structured-control recipe source")


def _clone_recipe_sequential(sequence, control_recipe, *, assembly=None):
    clone = (
        sequence.thaw()
        if isinstance(sequence, _GraphSequentialRecipeSnapshot)
        else _GraphSequentialRecipeSnapshot(sequence).thaw()
    )
    for index, item in enumerate(tuple(clone._items)):
        if item[0] == "structured":
            child = _clone_structured_recipe_node(
                item[1], control_recipe, assembly=assembly
            )
            # The parent copied its child's generated packet declarations
            # when it was recorded. A rebuilt child owns new declarations.
            # Rebind just that projection, never a user or provider alias.
            for name in _generated_control_names(item[1]) & _generated_control_names(child):
                previous = item[1].fixed_runtime_args[name]
                current = child.fixed_runtime_args[name]
                if (clone._fixed_runtime_args.get(name) is previous and type(previous) is _GraphInternalNdarraySpec
                        and not previous.exclusive_submission and current == previous):
                    clone._fixed_runtime_args[name] = current
            clone._items[index] = ("structured", child)
            clone._ir_nodes[index] = child.ir_node
        elif item[0] == "dispatch" and assembly is not None:
            source = clone._kernel_configuration_sources.get(index)
            rewriter = assembly.dispatch_rewriter(source)
            if rewriter is not None:
                kernel_cpp, contracts, layouts = rewriter()
                _, _, args, label = item
                clone._items[index] = ("dispatch", kernel_cpp, args, label)
                clone._ir_nodes[index] = replace(
                    _dispatch_ir_node(kernel_cpp, args, dispatch_label=label),
                    memory_disjoint_pairs=contracts,
                    memory_layout_requirements=layouts,
                )
    # The list is a plain-dispatch projection of the ordered items; indirect
    # and native actions retain their own recording/ownership paths.
    clone._dispatches = [
        (item[1], item[2]) for item in clone._items if item[0] == "dispatch"
    ]
    clone._dispatch_labels = [item[3] for item in clone._items if item[0] == "dispatch"]
    return clone

_CONTROL_RECIPE_ROUTES = {
    _CUDA_CONDITIONAL_CONTROL_RECIPE_ID: "cuda_conditional_graph",
    _CUDA_MASKED_CONTROL_RECIPE_ID: "cuda_masked_bounded_graph",
    _CUDA_NESTED_DEVICE_UPDATE_CONTROL_RECIPE_ID: "cuda_nested_device_update",
    _CUDA_NESTED_MASKED_CONTROL_RECIPE_ID: "cuda_nested_masked_bounded",
    _CUDA_NESTED_CONDITIONAL_CONTROL_RECIPE_ID: "cuda_nested_conditional",
}
