"""Project sparse field placement through normal SNode construction."""

import ast


def owner_member(node):
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
        return node.attr
    return None


def read_node(statement, nodes, dimension, qualified, fail):
    if not isinstance(statement, ast.Assign) or len(statement.targets) != 1 or not isinstance(statement.value, ast.Call):
        return None
    name = owner_member(statement.targets[0])
    if name is None:
        return None
    call = statement.value
    root = qualified(call.func)
    if root in ("root.pointer", "root.dynamic", "root.hash", "root.bitmasked"):
        operation, parent = root.split(".")[1], None
    elif (isinstance(call.func, ast.Attribute) and call.func.attr in ("bitmasked", "dynamic", "hash", "dense")
          and owner_member(call.func.value) in nodes):
        operation, parent = call.func.attr, owner_member(call.func.value)
        if nodes[parent]["chain"][-1]["op"] == "dynamic":
            fail(call, "Place list elements directly on the dynamic node")
    else:
        return None
    if name in nodes or not (len(call.args) == 2 or (operation == "dynamic" and len(call.args) == 3)):
        fail(call, "Sparse SNode construction requires a unique named owner member and explicit axes and extents")
    allowed = {"dynamic": {"chunk_size"}, "hash": {"capacity", "max_active", "expected_active", "hash_load_factor"}}
    options = {}
    option_expressions = {}
    arguments = [(option.arg, option.value) for option in call.keywords]
    if len(call.args) == 3:
        arguments.append(("chunk_size", call.args[2]))
    for key, value in arguments:
        if key not in allowed.get(operation, ()) or key in options or key in option_expressions:
            fail(value, "Unexpected sparse SNode option")
        if key != "hash_load_factor" and not isinstance(value, ast.Constant):
            extent = dimension(value)
            if not hasattr(extent, "expression"):
                fail(value, f"Sparse SNode {key} requires a positive integer or a declared static extent")
            option_expressions[key] = extent.expression
            continue
        types = (int, float) if key == "hash_load_factor" else (int,)
        if not isinstance(value, ast.Constant) or type(value.value) not in types or value.value <= 0:
            fail(value, f"Sparse SNode {key} requires a positive numeric literal")
        options[key] = value.value
    axes = qualified(call.args[0])
    if not axes or axes != "".join(axis for axis in "ijkl" if axis in axes):
        fail(call.args[0], "Sparse SNode axes must be a named subset of ti.ijkl")
    outer = nodes[parent]["extents"].copy() if parent is not None else {}
    if operation == "dynamic" and (len(axes) != 1 or axes in outer):
        fail(call.args[0], "A dynamic list requires one independent axis")
    extent = dimension(call.args[1])
    parts = extent if isinstance(extent, tuple) else (extent,) * len(axes)
    if len(parts) != len(axes) or any(not hasattr(value, "expression") for value in parts):
        fail(call.args[1], "Sparse SNode size requires declared dimensions or integer constants")
    local = tuple(value.expression for value in parts)
    chain = nodes[parent]["chain"] if parent is not None else ()
    # SNode.shape is in physical axis order, regardless of which layer
    # first activates an axis. A later split multiplies only that axis.
    for axis, size in zip(axes, local):
        outer[axis] = ("mul", outer[axis], size) if axis in outer else size
    shape = tuple(outer[axis] for axis in sorted(outer))
    node = dict(attribute=name, op=operation, parent=parent, axes=axes,
                shape_expressions=local, declaration=[statement.lineno, statement.col_offset])
    if options:
        node["options"] = options
    if option_expressions:
        node["option_expressions"] = option_expressions
    nodes[name] = dict(shape=shape, group=chain[0]["attribute"] if chain else name, extents=outer, chain=(*chain, node))
    return name


def placement_matches(shape, placement):
    """Compare symbolic axes structurally and constant axes by their exact extent."""
    from taichi_forge_runtime._dimensions import evaluate_extent, extent_dependencies

    if len(shape) != len(placement):
        return False
    for extent, expected in zip(shape, placement):
        actual = extent.expression
        if actual == expected:
            continue
        if (extent_dependencies(actual) or extent_dependencies(expected)
                or evaluate_extent(actual, None) != evaluate_extent(expected, None)):
            return False
    return True


def projected_assignment(statement, schema, runtime_name):
    if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
        return None
    target = statement.targets[0] if isinstance(statement, ast.Assign) else statement.target
    if not isinstance(target, ast.Attribute):
        return None
    site = [statement.lineno, statement.col_offset]
    for name, spec in schema.items():
        if not spec.get("storage_nodes"):
            continue
        method, member = None, None
        if name == target.attr and spec["allocation"] == site:
            method, member = "native_storage_field", name
        else:
            for node in spec["storage_nodes"]:
                if node["attribute"] == target.attr and node["declaration"] == site:
                    method, member = "native_storage_node", target.attr
                    break
        if method is not None:
            statement.value = ast.Call(ast.Attribute(ast.Name(runtime_name, ast.Load()), method, ast.Load()),
                                       [ast.Name("self", ast.Load()), ast.Constant(spec["group"]), ast.Constant(member)], [])
            return statement
    return None


def create_nodes(builder, chain, dimension, fixed=(), *, vulkan_spirv=False):
    from taichi_forge.lang.impl import axes
    from taichi_forge_runtime._dimensions import evaluate_extent, extent_dependencies

    nodes = {}
    params = []
    expressions = {}
    native = builder
    pointer_grid = chain[0]["op"] == "pointer"
    grid_blocks = pointer_grid and all(node["op"] == "bitmasked" for node in chain[1:])
    for record in chain:
        sizes = []
        names = []
        indices = ["ijkl".index(axis) for axis in record["axes"]]
        for axis, expr in zip(indices, record["shape_expressions"]):
            size = evaluate_extent(expr, dimension)
            if not 0 < size <= 2**31 - 1:
                raise ValueError("Sparse SNode axis must be a positive i32 extent")
            sizes.append(size)
            if extent_dependencies(expr).difference(fixed):
                name = f"n{len(nodes)}_axis{axis}"
                names.append((axis, name))
                expressions[name] = expr
        # The pointer slot count is read from the bound buffer. A plain
        # bitmasked chain also carries one runtime stride per block level.
        variable = grid_blocks or (pointer_grid and record is chain[0])
        if (not grid_blocks and not vulkan_spirv) or (names and not variable):
            from taichi_forge.aot._package import PackageExportError

            raise PackageExportError(
                "This sparse layout requires vulkan-spirv and constant or scope.static extents. "
                "A root pointer may also use scope.dim."
            )
        size = sizes[0] if record["op"] == "dynamic" else tuple(sizes)
        options = dict(record.get("options", {}))
        for key, expr in record.get("option_expressions", {}).items():
            # The table mask and list strides are compiled into the shader.
            # Never freeze a runtime dimension to the export witness.
            if extent_dependencies(expr).difference(fixed):
                from taichi_forge.aot._package import PackageExportError

                raise PackageExportError(f"Sparse SNode {key} requires a constant or scope.static extent")
            value = evaluate_extent(expr, dimension)
            if type(value) is not int or not 0 < value <= 2**31 - 1:
                raise ValueError(f"Sparse SNode {key} must be a positive i32 extent")
            options[key] = value
        native = getattr(native, record["op"])(axes(*indices), size, **options)
        if vulkan_spirv and names:
            native.ptr._declare_vulkan_runtime_axes(sum(1 << axis for axis, _ in names))
        nodes[record["attribute"]] = native
        params.extend((native.ptr, axis, name) for axis, name in names)
    return nodes, params, expressions


def register_tree(module, builder, chain, construction, witness_scope, group, guards, fields):
    import json

    from taichi_forge import _kernels, ndarray

    nodes, parameters, expressions = construction
    registry = module.__dict__.setdefault("_package_native_storage_trees", {})
    root = builder.ptr
    tree_id = root.get_snode_tree_id()
    if tree_id in registry:
        return
    package, owner_name, path = witness_scope
    owner_type = package + "." + owner_name
    key = json.dumps([owner_type, list(path), group, sorted(guards.items())], separators=(",", ":"))
    if module._artifact_format == "unified-bc-library":
        slot = module._aot_builder._declare_unified_storage(root, parameters, key)
    else:
        from taichi_forge import vulkan
        from taichi_forge.aot._package import PackageExportError

        if module._arch != vulkan:
            raise PackageExportError("Use unified-bc-library for symbolic sparse placement.")
        # SPIR-V already carries the tree recipes and physical layout.
        # Slots group accessors and numerical entries, independent of tree IDs.
        slot = len(registry)
    paths = {}

    def visit(node, path):
        paths[node.id] = path
        for child in range(node.get_num_ch()):
            visit(node.get_ch(child), [*path, child])

    visit(root, [])
    cache = getattr(module, "_package_storage_cache", None)

    def export(symbol, kernel, args, member=None):
        if symbol in module._exported_kernels:
            return
        if cache is None:
            module.add_kernel(kernel, name=symbol, template_args=args)
            module._aot_builder._seal_kernel_export(symbol)
            return
        if member is None:
            operand = {name: paths[value.ptr.id] for name, value in args.items()}
        else:
            field = args["mat"] if "mat" in args else args["tensor"]
            operand = (member["places"], member["element_shape"], str(field.dtype),
                       len(field.shape), list(field.snode.ptr.offset))
        cache.export_storage_accessor(module, symbol, kernel, args, tree_id, operand)

    deactivation = {}
    for attribute, node in nodes.items():
        symbols = []

        class Deactivations:
            def dispatch(self, kernel, *, template_args):
                symbol = f"storage_{slot}_clear_{attribute}_{len(symbols)}"
                export(symbol, kernel, template_args)
                symbols.append(symbol)

        node.deactivate_all(builder=Deactivations())
        deactivation[attribute] = symbols
    members, arrays = {}, {}
    for name, field in fields.items():
        named = field.field_dict.items() if hasattr(field, "field_dict") else [(None, field)]
        for child, value in named:
            member = name if child is None else f"{name}.{child}"
            matrix = hasattr(value, "n")
            lanes = tuple(value._get_field_members())
            element_shape = ((value.n,) if value.ndim == 1 else (value.n, value.m)) if matrix else ()
            record = dict(places=[paths[lane.ptr.snode().id] for lane in lanes], element_shape=element_shape)
            args = {"mat": value, "as_vector": value.ndim == 1} if matrix else {"tensor": value}
            array_type = value.dtype, len(value.shape) + len(element_shape)
            if array_type not in arrays:
                arrays[array_type] = ndarray(value.dtype, shape=(1,) * array_type[1])
            args["arr"] = arrays[array_type]
            for operation, kernel in (
                ("read", _kernels.matrix_to_ext_arr if matrix else _kernels.tensor_to_ext_arr),
                ("write", _kernels.ext_arr_to_matrix if matrix else _kernels.ext_arr_to_tensor),
            ):
                symbol = f"storage_{slot}_{operation}_{len(members)}"
                export(symbol, kernel, args, record)
                record[operation] = symbol
            members[member] = record
    registry[tree_id] = dict(slot=slot, owner_type=owner_type, owner_path=list(path), group=group,
                             deactivate=deactivation, members=members,
                             conditions=guards, nodes=chain, dimensions=expressions)


def bind_storage_context(module, owner, identity, groups):
    """Associate the actual witness, including reuse, with its typed owner."""
    registry = getattr(module, "_package_native_storage_trees", {})
    for witness in owner._forge_package_field_trees:
        tree = registry.get(witness.id)
        if tree is None:
            continue
        item = groups[tree["group"]]
        if item["storage_nodes"] != tree["nodes"] or item["storage_guards"] != tree["conditions"]:
            raise ValueError("Native storage witness differs from the selected layout or guards")
        tree.setdefault("contexts", set()).add(identity)


def public_groups(module, manifest):
    from taichi_forge_runtime._dimensions import extent_dependencies

    groups = manifest.setdefault("native_storage_groups", {})
    trees = getattr(module, "_package_native_storage_trees", {}).values()
    # Publish bindings only for contexts that actually constructed this tree.
    # The source class may have no standalone contract after input projection.
    for tree, owner_type in ((tree, key) for tree in trees
                             for key in sorted(tree.get("contexts", (tree["owner_type"],)))):
        group = tree["group"]
        # Witnesses for an inherited method are bound to the concrete owner type.
        resources = manifest["owners"].get(owner_type, {})
        fields = {key: item for key, item in resources.items() if item.get("kind") == "fixed_snode_field"
                  and item["group"] == group}
        if not fields:
            continue
        name = owner_type + ":" + group
        result = groups.setdefault(name, dict(
            nodes=[{k: v for k, v in node.items() if k != "declaration"} for node in tree["nodes"]],
            dimensions={
                key: dict(expression=expr, paths={dep: resources[dep].get("path", [dep])
                                                  for dep in extent_dependencies(expr)})
                for key, expr in tree["dimensions"].items()
            },
            members={key: dict(element=field["element"], shape_expressions=field["shape_expressions"],
                               placement=field["storage_nodes"][-1]["attribute"],
                               conditions=field.get("conditions", {})) for key, field in fields.items()},
            slots=[],
        ))
        slot = dict(slot=tree["slot"], conditions=tree["conditions"], deactivate=tree["deactivate"], members=tree["members"])
        if slot not in result["slots"]:
            result["slots"].append(slot)
    if not groups:
        manifest.pop("native_storage_groups")


def entry_storage(module, code):
    registry = getattr(module, "_package_native_storage_trees", {})
    entries = []
    for group, dependency in sorted(code.fixed_dependencies.items()):
        tree = registry.get(dependency[0])
        if tree is None:
            raise ValueError("Numerical SNode dependency has no native storage declaration")
        prefix, _, local = group.rpartition(".")
        entries.append(dict(slot=tree["slot"], owner_path=prefix.split(".") if prefix else [], group=local))
    return entries


def selection(schema, environment, code):
    """An entry depends on the physical shape of each SNode tree it uses."""
    guards = {}
    for group in code.fixed_dependencies:
        *prefix, local = group.split(".")
        for key, item in schema.items():
            if (item.get("storage_nodes") and item["group"] == local
                    and list(environment._paths.get(key, ())[:-1]) == prefix):
                guards.update(item.get("storage_guards", {}))
    return guards
