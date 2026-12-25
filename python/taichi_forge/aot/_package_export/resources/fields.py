"""Recognize direct Field declarations; native SNode code owns every byte layout."""

import ast
import copy

from ..sources.types import qualified_kind, resolve_type, type_spec, project_tensor_axes, member_initialization


def field_type_shape(call, role, module, fail):
    names = {
        "field": ("dtype", "shape"),
        "Vector.field": ("n", "dtype", "shape"),
        "Matrix.field": ("n", "m", "dtype", "shape"),
        "Struct.field": ("members", "shape"),
    }[role]
    if len(call.args) > len(names) or any(k.arg not in (*names, "order") for k in call.keywords):
        fail(module, call, "Package Field declarations currently require plain default AOS layout")
    args = dict(zip(names, call.args))
    for keyword in call.keywords:
        if keyword.arg in args:
            fail(module, call, "Duplicate Field factory argument")
        args[keyword.arg] = keyword.value
    if not set(names) <= args.keys():
        fail(module, call, "Field declaration requires its type dimensions, dtype and shape")
    dtype = args["members"] if role == "Struct.field" else args["dtype"]
    if role in ("Vector.field", "Matrix.field"):
        factory = "_forge_package_vector" if role == "Vector.field" else "_forge_package_matrix"
        dimensions = [args["n"]] + ([args["m"]] if role == "Matrix.field" else [])
        dtype = ast.Call(ast.Name(factory, ast.Load()), [*dimensions, dtype], [])
    return dtype, args["shape"]


def field_order(call, rank, module, fail):
    """Only a fixed factory order; model-selected layouts need a separate contract."""
    from taichi_forge.lang.impl import _field_layout_axes

    orders = [keyword.value for keyword in call.keywords if keyword.arg == "order"]
    if not orders:
        return None
    value = orders[0]
    if (
        len(orders) != 1
        or not isinstance(value, ast.Constant)
        or (value.value is not None and type(value.value) is not str)
    ):
        fail(module, value, "Field order requires a literal axis permutation or None")
    try:
        _field_layout_axes((1,) * rank, value.value)
    except (TypeError, ValueError, SyntaxError) as error:
        fail(module, value, str(error))
    return value.value


def field_declarations(module, constructor, kind, fail):
    """Read only a declarative constructor slice, without running user code."""
    if constructor is None:
        return {}
    field_calls = [
        n for n in ast.walk(constructor)
        if isinstance(n, ast.Call) and qualified_kind(n, kind) in ("field", "Vector.field", "Matrix.field")
    ]
    if not field_calls:
        return {}
    first_allocation = min(n.lineno for n in field_calls)
    parameters = {
        a.arg for a in (*constructor.args.posonlyargs, *constructor.args.args, *constructor.args.kwonlyargs)
    } - {"self"}
    aliases, writes = {}, {}
    local_bindings = {}
    for node in ast.walk(constructor):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
            if isinstance(node.ctx, ast.Store):
                writes[node.attr] = writes.get(node.attr, 0) + 1
    for node in constructor.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for part in ast.walk(target):
                    if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store):
                        local_bindings.setdefault(part.id, node.lineno)
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
                and isinstance(node.value, ast.Name)
                and node.value.id in parameters
                and writes[target.attr] == 1
            ):
                aliases[target.attr] = (node.value.id, node.lineno)

    def extent(node, sources):
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value > 0:
            return node.value
        parameter = node.id if isinstance(node, ast.Name) else None
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
            alias = aliases.get(node.attr)
            parameter = alias[0] if alias is not None and alias[1] < first_allocation else None
        if parameter not in parameters:
            fail(
                module,
                node,
                "Field extents require constructor parameters, single-assignment aliases or positive constants",
            )
        # Preserve the actual Host expression, including self aliases. An
        # intervening Host call may mutate an attribute without an AST store in
        # __init__; replacing self.n with n would silently change its shape.
        suffix = "self_" + node.attr if isinstance(node, ast.Attribute) else "arg_" + parameter
        key = "_forge_package_extent_" + suffix
        sources[key] = ast.unparse(node)
        return key

    fields = {}
    for node in ast.walk(constructor):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or not isinstance(node.value, ast.Call):
            continue
        role = qualified_kind(node.value, kind)
        if role not in ("field", "Vector.field", "Matrix.field"):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        target = targets[0]
        if (
            len(targets) != 1
            or not isinstance(target, ast.Attribute)
            or not isinstance(target.value, ast.Name)
            or target.value.id != "self"
            or node not in constructor.body
            or writes[target.attr] != 1
        ):
            fail(module, node, "Field allocation requires one unconditional owner attribute")
        dtype, shape = field_type_shape(node.value, role, module, fail)
        shape = shape.elts if isinstance(shape, (ast.List, ast.Tuple)) else [shape]
        order = field_order(node.value, len(shape), module, fail)
        sources = {}

        def model_axis(axis):
            if (
                isinstance(axis, ast.Name)
                and axis.id in parameters
                or (isinstance(axis, ast.Attribute) and isinstance(axis.value, ast.Name) and axis.value.id == "self")
            ):
                return extent(axis, sources)
            return None

        project_tensor_axes(dtype, kind, model_axis)
        def allocation_extent(axis):
            if isinstance(axis, ast.Name):
                return axis.id not in parameters and local_bindings.get(axis.id, node.lineno) < node.lineno
            return (isinstance(axis, ast.Call) and isinstance(axis.func, ast.Name) and axis.func.id == "len"
                    and len(axis.args) == 1 and not axis.keywords
                    and isinstance(axis.args[0], ast.Name) and axis.args[0].id in parameters)

        allocation_local = any(allocation_extent(axis) for axis in shape)
        axes = []
        for axis_index, axis in enumerate(shape):
            if not allocation_local or isinstance(axis, ast.Constant):
                axes.append(extent(axis, sources))
                continue
            if not allocation_extent(axis):
                extent(axis, {})  # Validate the ordinary argument or self alias.
            # Keep Host evaluation at the allocation, in original axis order.
            key = f"_forge_package_axis_{target.attr}_{axis_index:02d}"
            sources[key] = ast.unparse(axis)
            axes.append(key)
        fields[target.attr] = dict(
            kind="dense_field",
            type_node=dtype,
            shape=axes,
            dimension_sources=sources,
            allocation=[node.lineno, node.col_offset],
            **({"group": f"_forge_package_field_{target.attr}"} if allocation_local else {}),
            **({"order": order} if order is not None else {}),
        )
    return fields


def construct_fields(
    owner, schema, namespace, module, *, field_trees, imported_modules=None, source_dimension=None,
    witnesses=None, witness_scope=None, dimension_witnesses=None, dimensions_only=False,
):
    """Use original FieldsBuilder and DenseField capture, not a layout emulator."""
    import taichi_forge as ti
    from taichi_forge.aot._component import (
        DenseField,
        FixedSNodeField,
        Dimension,
        Record,
        _ConditionalDenseField,
        _ConditionalModelTensorField,
        _ConditionalRecord,
        _ModelTensorField,
        _PlacementNode,
    )
    from taichi_forge_runtime._dimensions import evaluate_extent
    from ..owners.records import read_member, write_member
    from taichi_forge.lang.util import _declaration_traceback

    fields = dict(
        sorted(
            ((name, item) for name, item in schema.items() if item["kind"] == "dense_field"),
            key=lambda pair: pair[1]["allocation"],
        )
    )
    # Field dtype metadata comes from a declared resource type, not a live
    # constructor sample. Resolve aliases before allocating any witness Field.
    type_nodes = {key: item["type_node"] for key, item in schema.items() if "type_node" in item}

    # These private, compile-only fields are never user allocations. Preserve
    # their declaration origin instead of saving thousands of identical producer
    # stacks (one per scalar lane, adjoint and Dense node).
    traceback_token = _declaration_traceback.set(
        f"  AOT layout witness for {module}.{type(owner).__name__}\n"
    )
    try:
        def owner_dtype(expression):
            from taichi_forge_runtime._static_values import read_static_key
            from ..sources.types import producer_static

            path = []
            while isinstance(expression, ast.Attribute):
                path.insert(0, expression.attr)
                expression = expression.value
            spec = next((item for key, item in schema.items() if item.get("path", [key]) == path), {})
            if not spec.get("static_dtype"):
                if spec.get("kind") == "static":
                    # A kernel selector does not define a unique storage ABI.
                    # Report the unresolved Field type at export, without
                    # sampling a selector or restricting ordinary construction.
                    from taichi_forge.aot._package import PackageExportError

                    location = ".".join(witness_scope[:2]) if witness_scope else type(owner).__name__
                    raise PackageExportError(
                        f"{location}.{name}: Field type depends on static selector self.{'.'.join(path)}. "
                        "A tensor axis needs a declared model dimension or a definition constant."
                    )
                return None
            if len(spec["choices"]) != 1:
                raise ValueError("Field layout requires one fixed dtype; numerical dtype choices cannot change its ABI")
            return producer_static(read_static_key(spec["choices"][0]))

        def resolved_dtype_policy(policy, type_namespace):
            from ..sources.types import resolve_scalar_dtype_policy

            return resolve_scalar_dtype_policy(
                policy, {**type_namespace, "_forge_package_scalar": ti}, module, owner_dtype=owner_dtype
            )

        dtype_sources = []

        def resource_dtype(expression, visiting=()):
            from taichi_forge.types._argument_descriptor import describe_element_type

            path = []
            while isinstance(expression, ast.Attribute):
                path.insert(0, expression.attr)
                expression = expression.value
            if not isinstance(expression, ast.Name) or expression.id != "self":
                raise ValueError("Field dtype metadata requires a declared owner resource")
            while True:
                key = next((key for key, spec in schema.items() if spec.get("path", [key]) == path), None)
                if key is None or key in visiting:
                    raise ValueError("Field dtype metadata has an unknown or cyclic resource source")
                visiting = (*visiting, key)
                spec = schema[key]
                if spec["kind"] != "borrowed_field":
                    break
                if any(name in spec for name in ("input_parameter", "input_expression", "source_type")):
                    raise ValueError("Field dtype metadata requires a resolved resource type contract")
                path = spec["source_path"]
            if spec["kind"] not in ("dense_field", "ndarray") or key not in type_nodes:
                raise ValueError("Field dtype metadata requires an explicit scalar or tensor resource type")
            node = type_nodes[key]
            source_namespace = (
                vars(imported_modules[spec.get("type_declaration_module", spec["declaration_module"])])
                if imported_modules is not None and "declaration_module" in spec
                else namespace
            )
            source_namespace = {
                **source_namespace,
                "_forge_package_scalar": ti,
                "_forge_package_vector": ti.types.vector,
                "_forge_package_matrix": ti.types.matrix,
            }
            if "dtype_policy" in spec:
                policy = resolved_dtype_policy(spec["dtype_policy"], source_namespace)
                dtype_sources.append((policy, spec.get("dtype_guards", {})))
            # .dtype means the scalar component type, also for model-sized tensors.
            if isinstance(node, ast.Call):
                from ..sources.factories import _source_value

                factory = _source_value(node.func, source_namespace)
                axes = 1 if factory is ti.types.vector else 2 if factory is ti.types.matrix else 0
                if axes:
                    node = next((k.value for k in node.keywords if k.arg == "dtype"), None) or node.args[axes]
            dtype = resolve_type(
                node, source_namespace, resource_dtype=lambda value: resource_dtype(value, visiting), owner_dtype=owner_dtype
            )
            return describe_element_type(dtype).scalar_type

        declarations = {}
        from types import SimpleNamespace

        # Direct fields retain the Host expression used at allocation. When a
        # model axis comes from an owner scalar, connect that scalar to the same
        # authoritative Dimension relation instead of treating it as an unrelated
        # runtime value (or specializing its construction witness).
        for item in fields.values():
            for node in ast.walk(item["type_node"]):
                axis = getattr(node, "_package_model_extent", None)
                source = item.get("dimension_sources", {}).get(axis)
                if source is None or axis in item.get("dimension_expressions", {}):
                    continue
                expression = ast.parse(source, mode="eval").body
                if (isinstance(expression, ast.Attribute) and isinstance(expression.value, ast.Name)
                        and expression.value.id == "self"):
                    name = expression.attr
                    scalar = schema.get(name, {})
                    if scalar.get("kind") == "value" and scalar.get("dtype") == "i32":
                        schema[name] = {**scalar, "kind": "dimension"}
                    if schema.get(name, {}).get("kind") == "dimension":
                        item.setdefault("dimension_expressions", {})[axis] = ("dim", name)

        for name, item in schema.items():
            if item["kind"] == "record":
                write_member(owner, name, SimpleNamespace(), schema)

        # A unit-sized witness is invalid for a positive Field axis such as
        # width // 2. Propagate that axis's lower bound through aliases and
        # constant divisors before constructing any native tree. These values
        # only size build-owned witnesses; the original dimension expressions
        # remain in the published contract and consumer specialization facts.
        minima = {}
        pending = [(expression, 1, ()) for item in fields.values()
                   for expression in item.get("dimension_expressions", {}).values()]
        while pending:
            expression, minimum, visiting = pending.pop()
            if expression[0] == "dim":
                name = expression[1]
                if name in visiting:
                    raise ValueError(f"Cyclic derived dimension {name!r}")
                spec = schema.get(name, {})
                if spec.get("kind") != "dimension" or "owner_dimension" in spec:
                    continue  # Referenced owner witnesses keep their source layout.
                if spec.get("expression"):
                    pending.append((spec["expression"], minimum, (*visiting, name)))
                else:
                    if minimum > 2**31 - 1:
                        raise ValueError("Declared extent needs a legal symbolic construction witness")
                    minima[name] = max(minima.get(name, 1), minimum)
            elif (expression[0] == "floordiv" and expression[2][0] == "const"
                  and expression[2][1] > 0):
                pending.append((expression[1], minimum * expression[2][1], visiting))
            # Other algebra keeps the existing witness and validation rules.
            # This is not a search over model values or a constraint solver.

        from .layout_witnesses import positive_layout_flags
        layout_witnesses = positive_layout_flags(schema)

        def witness(name, visiting=()):
            if name in visiting:
                raise ValueError(f"Cyclic derived dimension {name!r}")
            if "layout_guard" in schema[name]:
                guard = schema[name]["layout_guard"]
                value = int(layout_witnesses.get(name, schema[guard]["choices"][0][1]))
                write_member(owner, name, value, schema)
                return value
            if "owner_dimension" in schema[name]:
                value = read_member(owner, name, schema)
                if type(value) is not int or not 0 <= value <= 2**31 - 1:
                    raise ValueError("Referenced dimension needs a legal symbolic construction witness")
                return value
            expression = schema[name].get("expression")
            value = (evaluate_extent(expression, lambda key: witness(key, (*visiting, name)))
                     if expression else (dimension_witnesses or {}).get(name, minima.get(name, 1)))
            if not 0 <= value <= 2**31 - 1:
                raise ValueError("Declared dimension needs a legal symbolic construction witness")
            write_member(owner, name, value, schema)
            return value

        for name, item in schema.items():
            if item["kind"] == "dimension":
                declarations[name] = Dimension(kind="active", expression=item.get("expression", ()))
                witness(name)
        if dimensions_only or not fields:
            return declarations
        # Static layout choices are available before ordinary owner members
        # are constructed. Use the same selection for fields and their tree.
        for item in fields.values():
            for key, value in item.get("storage_guards", {}).items():
                if type(value) is int:
                    write_member(owner, key, value, schema)
        typed = []
        for name, item in fields.items():

            def field_extent(extent):
                expression = item.get("dimension_expressions", {}).get(extent, ())
                declarations[extent] = Dimension(expression=expression)
                value = evaluate_extent(expression, lambda key: read_member(owner, key, schema)) if expression else 1
                if "like_source_path" in item:
                    # field_like sources have already been proved against an
                    # allocation declaration. Preserve derived dimensions in the
                    # witness too; an independent default of 1 is not its layout.
                    node = ast.parse(item["dimension_sources"][extent], mode="eval").body
                    parts = []
                    while isinstance(node, ast.Attribute):
                        parts.insert(0, node.attr)
                        node = node.value
                    if not isinstance(node, ast.Name) or node.id != "self" or not parts or source_dimension is None:
                        raise ValueError("field_like dimension requires its proved source owner")
                    value = source_dimension(parts)
                if not 0 < value <= 2**31 - 1:
                    raise ValueError("Declared extent needs a legal symbolic construction witness")
                setattr(owner, extent, value)
                return value

            model_tensors = {}
            declaration_namespace = (
                vars(imported_modules[item.get("type_declaration_module", item["declaration_module"])])
                if imported_modules is not None and "declaration_module" in item
                else namespace
            )
            if "dtype_policy" in item:
                item["dtype_policy"] = resolved_dtype_policy(item["dtype_policy"], declaration_namespace)
            dtype_sources.clear()
            dtype = resolve_type(
                item.pop("type_node"),
                {
                    **declaration_namespace,
                    "_forge_package_scalar": ti,
                    "_forge_package_vector": ti.types.vector,
                    "_forge_package_matrix": ti.types.matrix,
                },
                allow_members=item.get("struct_field", False),
                model_tensors=model_tensors,
                witness=field_extent,
                resource_dtype=resource_dtype,
                owner_dtype=owner_dtype,
            )
            item["element"] = type_spec(dtype, module, model_tensors=model_tensors)
            if dtype_sources:
                policy, guards = dtype_sources[0]
                if item["element"]["kind"] != "scalar" or any(source != (policy, guards) for source in dtype_sources):
                    raise ValueError("Derived Field dtype choices require one scalar source policy")
                item["dtype_policy"] = dict(policy)
                item["dtype_guards"] = dict(guards)
            if "local_type_source" in item and item["element"]["kind"] == "struct":
                item["local_type_order"] = list(item["element"]["members"])
            if "member_initialization_node" in item:
                item["member_initialization"] = member_initialization(
                    item.pop("member_initialization_node"),
                    item["element"].get("members", {}),
                    item.pop("member_initialization_source"),
                )
            if item.get("struct_field"):
                if (
                    item["element"]["kind"] != "struct"
                    or not item["element"]["members"]
                    or any(part["kind"] not in ("scalar", "tensor") for part in item["element"]["members"].values())
                ):
                    raise ValueError("Package Struct Field requires flat scalar/vector/matrix members")
            elif item["element"]["kind"] not in ("scalar", "tensor"):
                raise ValueError("Package Field declaration currently requires scalar/vector/matrix elements")
            concrete = []
            for extent in item["shape"]:
                if isinstance(extent, str):
                    concrete.append(field_extent(extent))
                else:
                    if not 0 < extent <= 2**31 - 1:
                        raise ValueError("Field extents must fit the existing positive i32 dimension contract")
                    concrete.append(extent)
            if item.get("storage_nodes") and any(
                item["storage_guards"][flag] != truth for flag, truth in item.get("conditions", {}).items()
            ):
                declarations[name] = Record(optional=True)
                setattr(owner, name, None)
                continue
            axes = ti.lang.impl.index_nd(len(concrete))
            typed.append((name, item, dtype, concrete, axes))
        # Expected type/rank/extent rejection must not leave an unfinalized
        # FieldsBuilder behind and poison the caller's otherwise valid JIT.
        builders, placements, events, recipes = {}, {}, {}, {}
        from taichi_forge.types._argument_descriptor import describe_element_type

        for ordinal, (name, item, dtype, concrete, axes) in enumerate(typed):
            group = item.get("group", "fields")
            element = (
                tuple((member, describe_element_type(part).structural_key()) for member, part in dtype.members.items())
                if item.get("struct_field") else describe_element_type(dtype).structural_key()
            )
            recipes.setdefault(group, []).append((
                name, element, tuple(concrete), item.get("layout"), item.get("order"),
                tuple(item["allocation"]), tuple(item.get("placement", {}).get("declaration", ())),
                tuple(sorted(item.get("storage_guards", {}).items())),
            ))
            # Several literal member declarations can originate at one source call.
            # Preserve their declaration order instead of replacing earlier members.
            events[(*item["allocation"], ordinal)] = ("field", name, item, dtype, concrete, axes)
            if "placement" in item:
                event = item["placement"]
                events[(*event["declaration"], -1)] = ("placement", name, item, dtype, concrete, axes)
        # A witness contains no model state to back up. Alternative constructor
        # inputs/layout choices may reuse its physical fields while retaining their
        # own declarations and symbolic dimensions below. The owner class, input
        # path and allocation group keep independent slots from becoming aliases.
        keys = {group: (witness_scope, group, tuple(recipe)) for group, recipe in recipes.items()}
        reused, values = {}, {}
        for group, key in keys.items():
            if witnesses is not None and key in witnesses:
                reused[group] = witnesses[key]
            else:
                builders[group] = ti.FieldsBuilder()
                values[group] = {}
        storage = {}
        for position, (kind, name, item, dtype, concrete, axes) in sorted(events.items()):
            group = item.get("group", "fields")
            if group not in reused:
                origin = item.get("declaration_module", module)
                source = (
                    vars(imported_modules[origin])
                    if imported_modules is not None and origin in imported_modules else namespace
                )
                declaring_owner = item.get("declaration_owner", type(owner).__name__)
                _declaration_traceback.set(
                    f'  File "{source.get("__file__", origin)}", line {position[0]}, '
                    f'in AOT layout witness {origin}.{declaring_owner}.{name}\n'
                )
            if kind == "placement":
                if group not in reused:
                    placements[position[:2]] = builders[group].dense(axes, tuple(concrete))
                continue
            if group in reused:
                value = reused[group][0][name]
            else:
                builder = builders[group]
                value = ti.Struct.field(dtype.members) if item.get("struct_field") else ti.field(dtype)
                axis_seq, shape_seq, same_level = ti.lang.impl._field_layout_axes(concrete, item.get("order"))

                def ordinary_placement():
                    return ti.lang.impl._create_snode(axis_seq, shape_seq, same_level, root_node=builder)

                # This is the documented default field(shape=...) placement through
                # the ordinary builder. Even shape=() uses its empty-axis Dense
                # node so tensor lanes remain packed rather than split at root.
                if item.get("storage_nodes") and group not in storage:
                    from .native_storage import create_nodes

                    storage[group] = create_nodes(
                        builder, item["storage_nodes"], lambda key: read_member(owner, key, schema),
                        item["storage_guards"].keys(),
                        vulkan_spirv=module._arch == ti.vulkan and module._artifact_format != "unified-bc-library",
                    )
                parent = (
                    storage[group][0][item["storage_nodes"][-1]["attribute"]]
                    if item.get("storage_nodes") else
                    placements[tuple(item["placement"]["declaration"])]
                    if "placement" in item
                    else None if item.get("layout") == "SOA" else ordinary_placement()
                )
                if item.get("layout") == "SOA":
                    if item.get("struct_field"):
                        members = value.field_dict.values()
                    elif isinstance(value, ti.MatrixField):
                        value._aot_tensor_soa = True
                        members = (value.get_scalar_field(i, j) for i in range(value.n) for j in range(value.m))
                    else:
                        members = (value,)
                    for member in members:
                        ordinary_placement().place(member)
                else:
                    parent.place(value)
                values[group][name] = value
            setattr(owner, name, value)

            if item.get("storage_nodes"):
                from taichi_forge_runtime._dimensions import extent_dependencies

                # Keep a path, never a live SNode or a witness tree ID.
                field_path = (name,)
                if item.get("struct_field"):
                    field_path += (next(iter(value.field_dict)),)
                for depth, level in enumerate(reversed(item["storage_nodes"]), 1):
                    attribute = level["attribute"]
                    if attribute in schema:
                        raise ValueError(f"Storage node {attribute!r} conflicts with an owner declaration")
                    if attribute not in vars(owner):
                        setattr(owner, attribute, _PlacementNode(field_path, depth))

                # Keep finite layout choices static. Only instance-dependent
                # dimensions need a runtime capture when code reads .shape.
                symbolic = {
                    axis for axis, expression in item["dimension_expressions"].items()
                    if extent_dependencies(expression).difference(item["storage_guards"])
                }
                model_shape = tuple(
                    axis if axis in symbolic else size for axis, size in zip(item["shape"], concrete)
                ) if symbolic else ()

            def field_declaration(element, spec):
                if item.get("storage_nodes"):
                    return FixedSNodeField(element, tuple(concrete), group, model_shape=model_shape)
                guards = {**item.get("conditions", {}), **item.get("shape_guards", {}), **item.get("dtype_guards", {})}
                if spec.get("model_tensor"):
                    if guards:
                        return _ConditionalModelTensorField(
                            element.dtype,
                            tuple(item["shape"]),
                            group,
                            tuple(spec["element_shape"]),
                            tuple(sorted(guards.items())),
                        )
                    return _ModelTensorField(element.dtype, tuple(item["shape"]), group, tuple(spec["element_shape"]))
                if guards:
                    return _ConditionalDenseField(element, tuple(item["shape"]), group, tuple(sorted(guards.items())))
                return DenseField(element, tuple(item["shape"]), group)

            def record_declaration(**members):
                return (
                    _ConditionalRecord(sorted(item["conditions"].items()), **members)
                    if item.get("conditions")
                    else Record(**members)
                )

            declarations[name] = (
                record_declaration(
                    **{
                        member: field_declaration(element, item["element"]["members"][member])
                        for member, element in dtype.members.items()
                    }
                )
                if item.get("struct_field")
                else field_declaration(dtype, item["element"])
            )
        new_trees = {}
        for group, builder in builders.items():
            tree = builder._finalize_for_aot()
            # Record each successful allocation immediately, including a prefix
            # whose later group or owner construction fails.
            field_trees.append(tree)
            new_trees[group] = tree
        # Registering sparse clear and transfer kernels materializes the program.
        # Every sibling builder must already have finalized its placements.
        for group, construction in storage.items():
            from .native_storage import register_tree

            item = next(item for item in fields.values() if item.get("group") == group)
            register_tree(module, builders[group], item["storage_nodes"], construction, witness_scope,
                          group, item.get("storage_guards", {}), values[group])
        owner._forge_package_field_trees = [tree for _, tree in reused.values()]
        owner._forge_package_field_trees.extend(new_trees.values())
        if witnesses is not None:
            witnesses.update((keys[group], (values[group], tree)) for group, tree in new_trees.items())
        return declarations
    finally:
        _declaration_traceback.reset(traceback_token)
        # Recursive dtype and dimension resolvers are construction-only. Their
        # cells otherwise retain the owner, schema and source namespaces until
        # cyclic GC, even for a dimension-only owner or a failed allocation.
        resource_dtype = witness = None


def field_environment(declarations, schema):
    """Retain the allocation scope of record dimensions, as from_owner does."""
    from dataclasses import replace
    from taichi_forge.aot._component import FixedSNodeField, _ModelTensorField, _capture_id
    from ..owners.records import record_environment

    environment = record_environment(declarations, schema)
    flattened = dict(environment.declarations)
    for name, item in schema.items():
        if item.get("struct_field"):
            for member in item["element"]["members"]:
                identity = _capture_id((name, member))
                if identity not in flattened and item.get("storage_nodes"):
                    continue
                original = flattened[identity]
                if isinstance(original, FixedSNodeField):
                    continue
                changes = dict(shape=tuple(item["shape"]))
                if isinstance(original, _ModelTensorField):
                    changes["element_shape"] = tuple(item["element"]["members"][member]["element_shape"])
                flattened[identity] = replace(original, **changes)
    environment._set_declarations(flattened)
    environment._derived_attributes = frozenset(
        name for name, item in schema.items() if item["kind"] == "dimension" and item.get("expression")
    )
    return environment


class HostFieldDimensions:
    """Project group extents once. Allocation sites still evaluate them per call."""

    def __init__(self):
        self.schemas = {}
        self.helpers = {}

    def expression(self, owner, name, schema):
        # Target branches and cooperative constructors can select different
        # schemas for the same owner. Keep only its current projection.
        region = self.schemas.get(owner)
        if region is None or region[0] is not schema:
            groups = {}
            for item in schema.values():
                if item["kind"] == "dense_field":
                    groups.setdefault(item.get("group", "fields"), []).append(item)
            region = self.schemas[owner] = (schema, groups, {})
        _, groups, expressions = region
        group = schema[name].get("group", "fields")
        if group not in expressions:
            fields = groups[group]
            value = _field_group_dimensions(fields, schema)
            # Constructor locals and class-mangled attributes need their lexical scope.
            # Only lift compound maps whose inputs all live on the receiver.
            compound = len(value.keys) > 1 or any(isinstance(v, ast.IfExp) for v in value.values)
            if len(fields) > 1 and compound and all(
                not (isinstance(node, ast.Name) and node.id not in ("self", "_forge_package_runtime"))
                and not (isinstance(node, ast.Attribute) and node.attr.startswith("__") and not node.attr.endswith("__"))
                for node in ast.walk(value)
            ):
                key = ast.dump(value)
                helper = self.helpers.get(key)
                if helper is None:
                    symbol = f"_forge_package_field_dimensions_{len(self.helpers)}"
                    helper = ast.parse(f"def {symbol}(self): pass").body[0]
                    helper.body = [ast.Return(value)]
                    self.helpers[key] = helper
                value = ast.Call(ast.Name(helper.name, ast.Load()), [ast.Name("self", ast.Load())], [])
            expressions[group] = value
        return copy.deepcopy(expressions[group])


def field_allocation(owner_key, name, schema, dimensions):
    keywords = []
    if "order_source" in schema[name]:
        keywords.append(ast.keyword("order", schema[name]["order_source"]))
    if "like_source_path" in schema[name]:
        source = ast.Name("self", ast.Load())
        for part in schema[name]["like_source_path"]:
            source = ast.Attribute(source, part, ast.Load())
        keywords.append(ast.keyword("like_source", source))
    if "local_type_source" in schema[name]:
        keywords.append(ast.keyword("declared_type", schema[name]["local_type_source"]))
    if "placement_alias" in schema[name]:
        keywords.append(ast.keyword("placement", ast.Name(schema[name]["placement_alias"], ast.Load())))
    checks = schema[name].get("dimension_alias_checks", {})
    if checks:
        keywords.append(
            ast.keyword(
                "dimension_aliases",
                ast.List(
                    [
                        ast.Tuple(
                            [
                                ast.Constant(alias),
                                ast.Name(alias, ast.Load()),
                                ast.parse(repr(expression), mode="eval").body,
                            ],
                            ast.Load(),
                        )
                        for alias, expression in sorted(checks.items())
                    ],
                    ast.Load(),
                ),
            )
        )

    return ast.Call(
        ast.Attribute(ast.Name("_forge_package_runtime", ast.Load()), "field", ast.Load()),
        [ast.Constant(owner_key), ast.Constant(name), dimensions.expression(owner_key, name, schema)],
        keywords,
    )


def field_allocation_cases(node, name, dimensions, choices):
    """Share identical Host expressions while passing the exact selected owner."""
    selected = "_forge_package_allocation_owner"
    groups = {}
    for owner, schema in choices:
        allocation = field_allocation(owner, name, schema, dimensions)
        # Compare the entire call, including checks and keyword expressions.
        # The first argument alone comes from the validated match subject.
        allocation.args[0] = ast.Name(selected, ast.Load())
        owners, _ = groups.setdefault(ast.dump(allocation), ([], allocation))
        owners.append(owner)

    cases = []
    for owners, allocation in groups.values():
        patterns = [ast.MatchValue(ast.Constant(owner)) for owner in owners]
        if len(owners) == 1:
            pattern = patterns[0]
            allocation.args[0] = ast.Constant(owners[0])
        else:
            pattern = ast.MatchAs(ast.MatchOr(patterns), selected)
        assignment = copy.copy(node)
        assignment.value = allocation
        cases.append(ast.match_case(pattern, None, [assignment]))
    return cases


def _field_group_dimensions(fields, schema):
    sources = {key: expression for item in fields for key, expression in item["dimension_sources"].items()}
    dimensions = sorted(sources)

    def dimension_value(key):
        value = ast.parse(sources[key], mode="eval").body
        for field in fields:
            if (field.get("_device_declarations") and "like_source_path" in field
                    and key in field["shape"]):
                # The originating allocation may have a fixed axis on this
                # device and therefore never publish a named model extent.
                # The bound Field descriptor already owns the selected shape.
                source = ast.Name("self", ast.Load())
                for part in field["like_source_path"]:
                    source = ast.Attribute(source, part, ast.Load())
                value = ast.Subscript(ast.Attribute(source, "shape", ast.Load()),
                                      ast.Constant(field["shape"].index(key)), ast.Load())
                break
        conditions = [
            item.get("placement", {}).get("conditions", item.get("conditions", {}))
            for item in fields
            if key in item["dimension_sources"]
        ]
        if any(not condition for condition in conditions):
            return value
        tests = []
        for condition in conditions:
            terms = []
            for attribute, expected in condition.items():
                declaration = schema[attribute]
                source = ast.Name("self", ast.Load())
                for part in declaration.get("path", (attribute,)):
                    source = ast.Attribute(source, part, ast.Load())
                optional = declaration["kind"] == "record" and declaration.get("optional")
                terms.append(
                    ast.Compare(
                        source,
                        [ast.IsNot() if optional and expected else ast.Is()],
                        [ast.Constant(None if optional else expected)],
                    )
                )
            tests.append(terms[0] if len(terms) == 1 else ast.BoolOp(ast.And(), terms))
        test = tests[0] if len(tests) == 1 else ast.BoolOp(ast.Or(), tests)
        return ast.IfExp(test, value, ast.Constant(None))

    return ast.Dict([ast.Constant(key) for key in dimensions], [dimension_value(key) for key in dimensions])
