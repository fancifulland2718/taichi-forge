"""Kernel compilation, task extraction and dispatch IR."""

import os
from taichi_forge._lib import core as _ti_core
from taichi_forge.aot.utils import produce_injected_args_for_graph
from taichi_forge.lang import impl, kernel_impl
from taichi_forge.lang.exception import TaichiCompilationError, TaichiRuntimeError
from taichi_forge.graph._ir import DispatchNode, GraphAccess, ResourceEffect, RuntimeBinding
from ._arguments import ArgKind


def _decode_exact_map_partition(value):
    prefix = "exact-v1:"
    if not value.startswith(prefix):
        return None
    if len(value) > 4096:
        raise TaichiRuntimeError("Exact map partition payload is too large")
    payload = value[len(prefix) :]
    if not payload:
        raise TaichiRuntimeError("Exact map partition requires source groups")
    groups = []
    previous_end = -1
    for encoded_group in payload.split(";"):
        fields = encoded_group.split(",")
        if (
            len(fields) < 2
            or len(fields) > 4
            or any(not field.isdigit() for field in fields)
        ):
            raise TaichiRuntimeError(
                "Exact map partition groups require two to four logical IDs"
            )
        group = tuple(int(field) for field in fields)
        if tuple(range(group[0], group[0] + len(group))) != group:
            raise TaichiRuntimeError("Exact map partition groups must be contiguous")
        if group[0] <= previous_end:
            raise TaichiRuntimeError(
                "Exact map partition groups must be ordered and disjoint"
            )
        previous_end = group[-1]
        groups.append(group)
    canonical = prefix + ";".join(
        ",".join(str(item) for item in group) for group in groups
    )
    if canonical != value:
        raise TaichiRuntimeError("Exact map partition encoding is not canonical")
    return tuple(groups)


def _new_runtime_graph_builder(explicit_source_groups=None, map_recipe=None):
    builder = _ti_core.GraphBuilder()
    if explicit_source_groups is not None:
        source_groups = tuple(tuple(group) for group in explicit_source_groups)
        if source_groups:
            builder._set_map_composer_max_group_size(
                max(len(group) for group in source_groups)
            )
            builder._set_map_composer_allowed_groups(source_groups)
        return builder

    internal_recipe = map_recipe
    if internal_recipe is not None:
        internal_recipe = internal_recipe.strip().lower()
        exact_groups = _decode_exact_map_partition(internal_recipe)
        if exact_groups is not None:
            builder._set_map_composer_max_group_size(
                max(len(group) for group in exact_groups)
            )
            builder._set_map_composer_allowed_groups(exact_groups)
            return builder
        recipe_sizes = {
            "baseline": 1,
            "pair": 2,
            "map2": 2,
            "map3": 3,
            "map4": 4,
        }
        if internal_recipe not in recipe_sizes:
            raise TaichiRuntimeError(
                "internal map recipe must be baseline, pair, map3, "
                "map4, or a canonical exact-v1 partition"
            )
        max_group_size = recipe_sizes[internal_recipe]
        if max_group_size == 2:
            builder._enable_two_map_composer()
        elif max_group_size > 2:
            builder._set_map_composer_max_group_size(max_group_size)
        return builder
    composer_setting = os.environ.get("TI_GRAPH_TWO_MAP_COMPOSER")
    composer_enabled = (
        composer_setting != "0"
        if composer_setting is not None
        else impl.current_cfg().arch != _ti_core.Arch.vulkan
    )
    if composer_enabled:
        builder._enable_two_map_composer()
    return builder


def gen_cpp_kernel(
    kernel_fn,
    args,
    *,
    template_args=None,
    task_launch_policy=None,
    range_one_to_one=False,
    allow_graph_memory_recipe=False,
    kernel_optimization_spec=None,
):
    execution_plan = None
    if isinstance(kernel_fn, kernel_impl._OffloadExecutionPlanBinding):
        kernel = kernel_fn._kernel
        if kernel_fn._bound_args:
            template_args = {} if template_args is None else dict(template_args)
            for argument, value in zip(kernel.arguments, kernel_fn._bound_args):
                if not isinstance(argument.annotation, kernel_impl.template):
                    raise TaichiCompilationError(
                        "Bound Graph execution-plan arguments must be templates"
                    )
                if (
                    argument.name in template_args
                    and template_args[argument.name] is not value
                ):
                    raise TaichiCompilationError(
                        "Graph execution-plan template owner differs from its bound kernel"
                    )
                template_args[argument.name] = value
        execution_plan = kernel_fn.plan
        if execution_plan.requires_graph_memory and not allow_graph_memory_recipe:
            raise TaichiCompilationError(
                "shared-staged execution plans require the private "
                "Graph-owned memory recipe materializer"
            )
    else:
        kernel = (
            kernel_fn
            if isinstance(kernel_fn, kernel_impl.Kernel)
            else getattr(kernel_fn, "_primal", None)
        )
    if not isinstance(kernel, kernel_impl.Kernel):
        raise TaichiCompilationError(
            "Graph dispatch expects a decorated Taichi kernel or an explicit "
            "kernel.grad object. Python callables and ti.func objects cannot "
            "be submitted as Graph nodes."
        )
    injected_args = produce_injected_args_for_graph(
        kernel, symbolic_args=args, template_args=template_args
    )
    if execution_plan is not None:
        if task_launch_policy is not None or range_one_to_one or kernel_optimization_spec is not None:
            raise TaichiCompilationError(
                "Graph task-indexed execution plans cannot be combined with "
                "legacy launch-policy or one-to-one lowering controls"
            )
        key = kernel._ensure_compiled_with_offload_execution_plan(
            execution_plan, *injected_args
        )
        kernel._validate_offload_execution_plan_specialization(key, execution_plan)
    elif kernel_optimization_spec is not None:
        from taichi_forge.lang.task_launch import TaskLaunchPolicy

        if task_launch_policy is not None or range_one_to_one:
            raise TaichiCompilationError("Graph kernel configuration owns its launch policy")
        spec = kernel_optimization_spec
        if spec.backend.workgroup_size is None:
            key = kernel._ensure_compiled_with_kernel_optimization_spec(spec, *injected_args)
            kernel._validate_kernel_optimization_specialization(key)
        else:
            policy = TaskLaunchPolicy.block(spec.backend.workgroup_size, mode=spec.launch.block_mode)
            key = kernel._ensure_compiled_with_task_launch_policy(
                policy, *injected_args, optimization_spec=spec,
            )
            kernel._validate_task_launch_policy_specialization(key, policy)
    elif (task_launch_policy is None or task_launch_policy.mode == "auto") and not (
        range_one_to_one
    ):
        key = kernel.ensure_compiled(*injected_args)
    else:
        if task_launch_policy is None:
            from taichi_forge.lang.task_launch import TaskLaunchPolicy

            task_launch_policy = TaskLaunchPolicy.auto()
        key = kernel._ensure_compiled_with_task_launch_policy(
            task_launch_policy,
            *injected_args,
            range_one_to_one=range_one_to_one,
        )
        kernel._validate_task_launch_policy_specialization(key, task_launch_policy)
    return kernel.compiled_kernels[key]


def _bounded_semantic_kernel_identity(kernel_cpp):
    raw = impl.get_runtime().prog._kernel_gpu_semantics_snapshot(kernel_cpp)
    identity = str(
        raw.get("logical_kernel_identity") or raw.get("kernel_identity") or ""
    )
    if not identity:
        raise TaichiRuntimeError(
            "Graph bounded recipe source has no stable compiler identity"
        )
    return identity


def _normalize_dispatch_label(label):
    if label is None:
        return ""
    if not isinstance(label, str):
        raise TypeError("Graph dispatch label must be a string or None")
    return label


def _dispatch_ir_name(kernel_cpp):
    for attribute in ("name", "get_name"):
        value = getattr(kernel_cpp, attribute, None)
        if value is None:
            continue
        if callable(value):
            value = value()
        if value:
            return str(value)
    return type(kernel_cpp).__name__


def _dispatch_ir_node(
    kernel_cpp,
    args,
    *,
    dispatch_packet=None,
    dispatch_label="",
    bounded_domain=None,
):
    effects = []
    bindings = []
    for arg in args:
        tag = getattr(arg, "tag", None)
        kind = str(tag)
        access = (
            GraphAccess.READ
            if tag in (
                ArgKind.SCALAR,
                ArgKind.MATRIX,
                ArgKind.TEXTURE,
                getattr(ArgKind, "TEXTURE_COLLECTION", None),
                getattr(ArgKind, "ACCELERATION_STRUCTURE", None),
            )
            else GraphAccess.READ_WRITE
        )
        effects.append(ResourceEffect(arg.name, access))
        bindings.append(RuntimeBinding(arg.name, kind))
    if dispatch_packet is not None:
        effects.append(ResourceEffect(dispatch_packet.name, GraphAccess.READ))
        bindings.append(RuntimeBinding(dispatch_packet.name, "indirect_dispatch"))
    # Until backend kernel access metadata is attached to this JIT record,
    # ndarray writes remain conservative and the node is not rewriteable.
    return DispatchNode(
        name=dispatch_label or _dispatch_ir_name(kernel_cpp),
        effects=tuple(effects),
        bindings=tuple(bindings),
        opaque=True,
        bounded_domain=bounded_domain,
        dispatch_label=dispatch_label,
    )


def _metadata_symbolic_arg(record, arg_id):
    try:
        path = tuple(int(index) for index in arg_id)
        symbolic_args = tuple(record["symbolic_args"])
    except (KeyError, TypeError, ValueError):
        return None
    if not path or path[0] < 0 or path[0] >= len(symbolic_args):
        return None
    name = symbolic_args[path[0]].get("name")
    return str(name) if name else None


def _metadata_iteration_domain(record):
    domain = record.get("iteration_domain", {})
    kind = domain.get("kind")
    if kind == "constant_range":
        return f"range:{int(domain['begin'])}:{int(domain['end'])}"
    if kind in ("external_tensor", "scalar_argument"):
        name = _metadata_symbolic_arg(record, domain.get("arg_id", ()))
        if name is None:
            return None
        if kind == "external_tensor":
            axis = int(domain.get("axis", -1))
            return f"external_tensor:{name}:axis:{axis}"
        return f"scalar_argument:{name}"
    return None


def _metadata_resource_effect(effect, record):
    kind = effect.get("resource_kind")
    if kind == "argument":
        resource = _metadata_symbolic_arg(record, effect.get("arg_id", ()))
        if resource is None:
            return None
        runtime_bound = True
    elif kind == "snode":
        tree_id = int(effect.get("snode_tree_id", -1))
        snode_id = int(effect.get("snode_id", -1))
        if tree_id < 0 or snode_id < 0:
            return None
        grad = ":grad" if bool(effect.get("is_grad", False)) else ""
        resource = f"snode:{tree_id}:{snode_id}{grad}"
        runtime_bound = False
    else:
        return None
    try:
        access = GraphAccess(str(effect["access"]))
    except (KeyError, ValueError):
        return None
    return ResourceEffect(resource, access, runtime_bound=runtime_bound)


def _compiled_dispatch_ir_nodes(compiled_graph, fallback_nodes):
    fallback_nodes = tuple(fallback_nodes)
    records = getattr(compiled_graph, "_dispatch_ir_metadata", None)
    if records is None:
        records = getattr(compiled_graph, "_dispatch_metadata", None)
    if records is None or len(records) != len(fallback_nodes):
        return fallback_nodes
    result = []
    effect_sets, binding_sets, domains = {}, {}, {}

    def share_effects(effects):
        # Only value-only built-in effects are interchangeable. An extension
        # may attach a hashable but mutable subresource or custom identity.
        if not isinstance(effects, tuple) or any(
            type(effect) is not ResourceEffect
            or type(effect.resource) is not str
            or type(effect.access) is not GraphAccess
            or type(effect.runtime_bound) is not bool
            or effect.subresource is not None
            for effect in effects
        ):
            return effects
        return effect_sets.setdefault(effects, effects)

    def share_bindings(bindings):
        if not isinstance(bindings, tuple) or any(
            type(binding) is not RuntimeBinding
            or type(binding.name) is not str
            or type(binding.kind) is not str
            or type(binding.required) is not bool
            for binding in bindings
        ):
            return bindings
        return binding_sets.setdefault(bindings, bindings)

    for record, fallback in zip(records, fallback_nodes):
        if not isinstance(fallback, DispatchNode):
            # JIT-only provider commands carry their own NativeCallNode IR.
            # Core task metadata is kernel-shaped and must not erase or
            # reinterpret that provider effect/lifetime contract.
            result.append(fallback)
            continue
        side_effects = tuple(str(item) for item in record.get("side_effects", ()))
        raw_logical_dispatch_id = record.get("logical_dispatch_id")
        logical_dispatch_id = (
            fallback.logical_dispatch_id
            if raw_logical_dispatch_id is None
            else f"dispatch:{int(raw_logical_dispatch_id)}"
        )
        logical_kernel_identity = str(
            record.get("logical_kernel_identity") or fallback.logical_kernel_identity
        )
        iteration_domain = _metadata_iteration_domain(record)
        iteration_domain = domains.setdefault(iteration_domain, iteration_domain)
        bindings = share_bindings(fallback.bindings)
        proven = (
            bool(record.get("available", False))
            and not any(
                binding.kind == str(getattr(ArgKind, "ARGPACK", None))
                for binding in fallback.bindings
            )
            and not bool(record.get("opaque", True))
        )
        # Opaque/unavailable metadata cannot replace the conservative effects.
        # Do not construct a second set only to discard it immediately.
        effects = ()
        if proven:
            effects = tuple(
                _metadata_resource_effect(effect, record)
                for effect in record.get("effects", ())
            )
            proven = all(effect is not None for effect in effects)
        if not proven:
            result.append(
                DispatchNode(
                    name=fallback.name,
                    effects=share_effects(fallback.effects),
                    bindings=bindings,
                    synchronization=bool(record.get("synchronization", False)),
                    opaque=True,
                    elementwise=False,
                    side_effects=side_effects,
                    bounded_domain=fallback.bounded_domain,
                    dispatch_label=fallback.dispatch_label,
                    logical_dispatch_id=logical_dispatch_id,
                    logical_kernel_identity=logical_kernel_identity,
                    fusion_blocker=str(record.get("blocker") or "metadata_unavailable"),
                    memory_disjoint_pairs=fallback.memory_disjoint_pairs,
                    memory_layout_requirements=fallback.memory_layout_requirements,
                )
            )
            continue
        result.append(
            DispatchNode(
                name=fallback.name,
                effects=share_effects(effects),
                bindings=bindings,
                iteration_domain=iteration_domain,
                synchronization=bool(record.get("synchronization", False)),
                opaque=False,
                elementwise=bool(record.get("elementwise", False)),
                side_effects=side_effects,
                bounded_domain=fallback.bounded_domain,
                dispatch_label=fallback.dispatch_label,
                logical_dispatch_id=logical_dispatch_id,
                logical_kernel_identity=logical_kernel_identity,
                fusion_blocker=str(record.get("blocker") or ""),
                memory_disjoint_pairs=fallback.memory_disjoint_pairs,
                memory_layout_requirements=fallback.memory_layout_requirements,
            )
        )
    return tuple(result)
