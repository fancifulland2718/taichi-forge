"""Resolve ordinary owner inheritance without constructing sample models."""

import ast
import copy
import inspect

from ._package_construction import (
    construction_call_sites, construction_early_guards, construction_functions, ordinary_owner_lookup,
)


def resolve_owners(sources, imported, owner_schema, fail):
    classes = {}
    trees = {name: tree for name, _, _, _, tree, *_ in sources}
    definitions = {}
    for name, _, _, _, tree, kind, schemas, entries in sources:
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                cls = vars(imported[name]).get(node.name)
                if inspect.isclass(cls):
                    classes[cls] = (name, node, kind, schemas)
        for entry in entries:
            if entry["owner"] is not None:
                cls = vars(imported[name]).get(entry["owner"])
                definitions[cls, entry["node"].name] = entry

    def needs_following_constructor(cls):
        # object.__init__ cannot receive the forwarded constructor arguments.
        # Such a source class is a cooperative template, not a standalone owner.
        for base in cls.__mro__:
            if base is object or base not in classes:
                return False
            node = classes[base][1]
            constructor = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
            if constructor is None:
                continue
            calls = [
                n
                for n in ast.walk(constructor)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "__init__"
            ]
            if len(calls) != 1:
                return False
            call = calls[0]
            receiver = call.func.value
            if not (
                isinstance(receiver, ast.Call)
                and isinstance(receiver.func, ast.Name)
                and receiver.func.id == "super"
                and not receiver.args
                and not receiver.keywords
                and any(isinstance(n, ast.Expr) and n.value is call for n in constructor.body)
            ):
                return False
            next_base = next(b for b in cls.__mro__[cls.__mro__.index(base) + 1 :] if "__init__" in vars(b))
            if next_base is object:
                return bool(call.args or call.keywords)
        return False

    templates = {
        cls
        for cls, (_, node, _, schemas) in classes.items()
        if (getattr(cls, "_data_oriented", False) or node.name in schemas) and needs_following_constructor(cls)
    }
    for cls in templates:
        name, node, _, schemas = classes[cls]
        schemas.pop(node.name, None)
        node._package_constructor_template = True
        for (owner, _), entry in definitions.items():
            if owner is cls:
                entry["requires_owner"] = True

    shared_allocation_methods = {}

    def inherited_allocation_order(cls, base, methods, overrides):
        """Follow self-only allocation hooks invoked by the effective constructor."""
        replaced = frozenset(overrides)
        local = {method.name: method for method in methods}
        inherited = {}
        for declaring in cls.__mro__:
            if declaring is base or declaring not in classes:
                continue
            origin, owner_node, owner_kind, _ = classes[declaring]
            for method in owner_node.body:
                if (getattr(method, "_package_construction_method", False)
                        and method.name not in local
                        and inspect.getattr_static(cls, method.name, None) is vars(declaring).get(method.name)):
                    inherited[method.name] = (origin, owner_node, owner_kind, method)
        def receiver_calls(method):
            return sorted((call for call in ast.walk(method) if isinstance(call, ast.Call)
                           and isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)
                           and call.func.value.id == "self"), key=lambda call: (call.lineno, call.col_offset))

        if not overrides and (not inherited or not any(
            call.func.attr in inherited for method in methods for call in receiver_calls(method)
        )):
            return methods
        ordered, seen = [], set()
        module = classes[base][0]
        rebound = {part.attr for method in methods for part in ast.walk(method)
                   if isinstance(part, ast.Attribute) and not isinstance(part.ctx, ast.Load)
                   and isinstance(part.value, ast.Name) and part.value.id == "self"}

        def visit(method, origin, conditions):
            if method.name in seen:
                fail(origin, method, "Construction resource methods must have one call site")
            seen.add(method.name)
            ordered.append(method)
            if method in replaced:
                # Python dispatch replaced the entire base body with a
                # proven leaf. Its nested allocations are unreachable.
                return
            sites = construction_call_sites(method, conditions)
            for call in receiver_calls(method):
                name = call.func.attr
                if name in local:
                    child = local[name]
                    visit(child, module, getattr(child, "_package_construction_conditions", {}))
                elif name in inherited:
                    if (name in rebound or not ordinary_owner_lookup(cls) or call.args or call.keywords
                            or id(call) not in sites):
                        fail(origin, call, "Inherited allocation requires an ordinary self-only construction call")
                    source, source_owner, source_kind, body = inherited[name]
                    shared_allocation_methods.setdefault((source, source_owner.name), {})[body.name] = body
                    child = copy.copy(body)
                    child._package_construction_conditions = dict(sites[id(call)])
                    construction_early_guards(child, child._package_construction_conditions)
                    overrides[child] = (source, source_owner, source_kind, child)
                    receivers = getattr(trees[source], "_package_construction_owners", {})
                    receivers.setdefault(source_owner.name, set()).update((
                        source + "." + source_owner.name, classes[cls][0] + "." + classes[cls][1].name,
                    ))
                    trees[source]._package_construction_owners = receivers
                    visit(child, source, child._package_construction_conditions)

        visit(methods[0], module, {})
        return ordered

    bound_hooks = {}
    constructor_receivers = {}

    def constructor_schema(cls, start=0):
        mro = cls.__mro__
        index = next(i for i in range(start, len(mro)) if "__init__" in vars(mro[i]))
        base = mro[index]
        if start == 0 and cls in classes and getattr(classes[cls][1], "_package_inherited_constructor", False):
            base, index = cls, 0
        if base is object:
            return {}
        if base not in classes:
            name, node, _, _ = classes[cls]
            fail(name, node, "inherited constructor is outside the scanned source boundary")
        name, node, kind, schemas = classes[base]
        for method, original in getattr(node, "_package_allocation_methods", {}).items():
            if inspect.getattr_static(cls, method) is not original:
                fail(name, node, "Overridden allocation forwarding requires an explicit construction contract")
        for method, original in getattr(node, "_package_type_methods", {}).items():
            if inspect.getattr_static(cls, method) is not original:
                fail(name, node, "Overridden type construction requires a concrete constructor contract")
        overrides = {}
        for method in node.body:
            if getattr(method, "_package_construction_method", False) and (
                inspect.getattr_static(cls, method.name) is not inspect.getattr_static(base, method.name)
            ):
                origin = next(owner for owner in mro if method.name in vars(owner))
                origin_info = classes.get(origin)
                actual = vars(origin)[method.name]
                if origin_info is None or not ordinary_owner_lookup(cls) or not inspect.isfunction(actual):
                    fail(name, method, "Allocation hook must resolve to an ordinary scanned method")
                override = next((part for part in origin_info[1].body if isinstance(part, ast.FunctionDef)
                                 and part.name == method.name), None)
                if (override is None or override.decorator_list
                        or tuple(inspect.signature(actual).parameters) != ("self",)):
                    fail(name, method, "Allocation hook must have an ordinary bound receiver")
                # A replacement must itself be a leaf. Reconstructing order
                # below drops any children of the displaced base hook.
                if any(isinstance(call, ast.Call) and (
                        isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)
                        and call.func.value.id == "self" or isinstance(call.func, ast.Name) and call.func.id == "super")
                       for call in ast.walk(override)):
                    fail(name, method, "Overridden nested allocation hooks require their own constructor contract")
                if any(isinstance(part, ast.Return) and part is not override.body[-1] for part in ast.walk(override)):
                    fail(name, method, "Overridden allocation hooks require a single construction path")
                replacement = copy.copy(override)
                replacement._package_construction_conditions = getattr(method, "_package_construction_conditions", {})
                overrides[method] = (*origin_info[:3], replacement)
                bound_hooks.setdefault(cls, set()).add((origin, method.name))
        constructor = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
        if constructor is None:
            fail(name, node, "constructor replacement requires an explicit resource contract")
        calls = [
            n
            for n in ast.walk(constructor)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "__init__"
        ]
        inherited = {}
        if calls:
            call = calls[0]
            receiver = call.func.value
            if not (
                len(calls) == 1
                and isinstance(receiver, ast.Call)
                and isinstance(receiver.func, ast.Name)
                and receiver.func.id == "super"
                and not receiver.args
                and not receiver.keywords
                and any(isinstance(n, ast.Expr) and n.value is call for n in constructor.body)
            ):
                fail(name, constructor, "owner construction requires one unconditional super().__init__ call")
            inherited = constructor_schema(cls, index + 1)
        methods = [method for method in construction_functions(node)
                   if not getattr(method, "_package_preparation_method", False)]
        methods = inherited_allocation_order(cls, base, methods, overrides)
        if overrides:
            own = {}
            for method in methods:
                origin, owner_node, owner_kind, body = overrides.get(method, (name, node, kind, method))
                own = owner_schema(origin, owner_node, owner_kind, vars(imported[origin]), functions=[body],
                                   earlier=own, inherited=inherited, owner_class=cls)
        else:
            own = owner_schema(name, node, kind, vars(imported[name]), functions=methods,
                               inherited=inherited, owner_class=cls)
        if any(item.get("owner_dimension", [None])[0] in inherited for item in own.values()):
            node._package_inherited_resource_dependencies = True
        if calls:
            for n in ast.walk(constructor):
                if (
                    isinstance(n, ast.Attribute)
                    and isinstance(n.ctx, ast.Store)
                    and isinstance(n.value, ast.Name)
                    and n.value.id == "self"
                    and n.attr in own
                    and n.lineno < call.lineno
                ):
                    fail(name, n, "declared owner assignments must follow super().__init__")
        for key in inherited.keys() & own.keys():
            left, right = inherited[key], own[key]
            origins = {"scope_allocation", "scope_allocations", "declaration_module", "declaration_owner"}
            if left["kind"] == right["kind"] == "dimension" and (
                {k: v for k, v in left.items() if k not in origins}
                == {k: v for k, v in right.items() if k not in origins}
            ):
                continue
            if (
                left["kind"] != "value"
                or right["kind"] != "value"
                or "type_node" in left
                or "type_node" in right
                or left["dtype"] != right["dtype"]
            ):
                fail(name, constructor, f"inherited resource/type replacement for {key!r} requires further support")
        result = {**inherited, **own}
        from ._package_constants import class_constant, check_constant_slot

        for key, item in result.items():
            if item["kind"] == "constant":
                try:
                    check_constant_slot(cls, key)
                except ValueError as error:
                    fail(name, constructor, str(error))
            if item.get("constant_from_class"):
                if key not in own and any(
                    isinstance(n, ast.Attribute) and n.attr == key and not isinstance(n.ctx, ast.Load)
                    for n in ast.walk(constructor)
                ):
                    fail(name, constructor, "Inherited definition constant has an unproven assignment: " + key)
                try:
                    item["value"] = class_constant(cls, key)
                except (AttributeError, ValueError) as error:
                    fail(name, constructor, f"Definition constant {key!r}: {error}")
        # An inherited allocation helper runs in the calling constructor's
        # managed frame. Only super().__init__ opens a separate frame.
        group_frames, implicit_groups = {}, set()
        for frame, declarations in enumerate((inherited, own)):
            for item in declarations.values():
                if item["kind"] != "dense_field":
                    continue
                group = item.get("group", "fields")
                group_frames.setdefault(group, set()).add(frame)
                if not (item.get("group_builder") or item.get("storage_nodes")):
                    implicit_groups.add(group)
        if any(len(group_frames[group]) > 1 for group in implicit_groups):
            fail(name, constructor, "Fields allocated by multiple constructors require separate native group contracts")
        # An inherited allocation hook alone does not execute the declaring
        # constructor. Keep the exact frame receivers for lexical factories.
        concrete_module, concrete_node, *_ = classes[cls]
        constructor_receivers.setdefault(constructor, set()).add(concrete_module + "." + concrete_node.name)
        # Projection needs the original allocation sites even for a plain
        # resource mixin. This is metadata, not an additional application decorator.
        if base in templates:
            tree = trees[name]
            if not hasattr(tree, "_package_construction_schemas"):
                tree._package_construction_schemas = {}
            if not hasattr(tree, "_package_construction_owners"):
                tree._package_construction_owners = {}
            local = tree._package_construction_schemas.setdefault(node.name, {})

            def description(value):
                if isinstance(value, ast.AST):
                    return ast.dump(value, include_attributes=False)
                if isinstance(value, dict):
                    return {key: description(item) for key, item in value.items()}
                if isinstance(value, (tuple, list)):
                    return [description(item) for item in value]
                return value

            for key, item in own.items():
                previous = local.get(key)
                constant_override = (
                    previous is not None and previous.get("constant_from_class") and item.get("constant_from_class")
                )
                if previous is not None and description(
                    {k: v for k, v in previous.items() if not (constant_override and k == "value")}
                ) != description({k: v for k, v in item.items() if not (constant_override and k == "value")}):
                    fail(name, node, "Cooperative construction has incompatible resource projections: " + key)
                local[key] = copy.deepcopy(item)
            tree._package_construction_owners.setdefault(node.name, set()).add(
                concrete_module + "." + concrete_node.name
            )
        elif base is not cls and own:
            schemas.setdefault(node.name, own)
            # An ordinary inherited constructor also runs on the concrete
            # receiver. Its fixed class definitions may change Field layout;
            # using the base allocation contract silently keeps the old shape.
            tree = trees[name]
            if not hasattr(tree, "_package_construction_owners"):
                tree._package_construction_owners = {}
            tree._package_construction_owners.setdefault(node.name, set()).update(
                (name + "." + node.name, concrete_module + "." + concrete_node.name)
            )
        return result

    pending = []
    for name, _, _, _, tree, _, schemas, entries in sources:
        for node in tree.body:
            cls = vars(imported[name]).get(getattr(node, "name", ""))
            if (
                not isinstance(node, ast.ClassDef)
                or not inspect.isclass(cls)
                or cls in templates
                or not (getattr(cls, "_data_oriented", False) or node.name in schemas)
            ):
                continue
            schema = constructor_schema(cls)
            # Preparation follows effective Python method lookup independently
            # of constructor inheritance. A plain mixin need not have __init__.
            methods = []
            seen_methods = set()
            for base in cls.__mro__:
                for method_name in vars(base):
                    if method_name in seen_methods:
                        continue
                    seen_methods.add(method_name)
                    if base not in classes:
                        continue
                    origin, base_node, base_kind, _ = classes[base]
                    method = next(
                        (m for m in base_node.body if isinstance(m, ast.FunctionDef) and m.name == method_name), None
                    )
                    if ((base, method_name) not in bound_hooks.get(cls, ()) and method is not None
                            and getattr(method, "_package_preparation_method", False)):
                        methods.append((base, origin, base_node, base_kind, method))
            if methods and not ordinary_owner_lookup(cls):
                fail(name, node, "Preparation inheritance requires ordinary owner lookup")
            for base, origin, base_node, base_kind, method in sorted(
                methods, key=lambda item: (-cls.__mro__.index(item[0]), item[4].lineno)
            ):
                schema = owner_schema(
                    origin,
                    base_node,
                    base_kind,
                    vars(imported[origin]),
                    functions=[method],
                    earlier=schema,
                    owner_class=cls,
                )
                if base is not cls:
                    local = {
                        key: item
                        for key, item in schema.items()
                        if item.get("declaration_module") == origin and item.get("declaration_owner") == base_node.name
                    }
                    tree_origin = trees[origin]
                    if not hasattr(tree_origin, "_package_preparation_schemas"):
                        tree_origin._package_preparation_schemas = {}
                        tree_origin._package_preparation_owners = {}
                    tree_origin._package_preparation_schemas.setdefault(base_node.name, {}).update(copy.deepcopy(local))
                    receivers = tree_origin._package_preparation_owners.setdefault(base_node.name, set())
                    receivers.add(name + "." + node.name)
                    if base_node.name in classes[base][3]:
                        receivers.add(origin + "." + base_node.name)
            effective = []
            seen = set()
            for base in cls.__mro__:
                for method in vars(base):
                    if method in seen:
                        continue
                    seen.add(method)
                    entry = definitions.get((base, method))
                    if entry is None:
                        value = vars(base)[method]
                        if getattr(value, "_is_wrapped_kernel", False) or getattr(value, "_is_taichi_function", False):
                            fail(
                                name,
                                node,
                                f"inherited numerical definition {base.__name__}.{method} is outside the scanned source boundary",
                            )
                        continue
                    if base is not cls:
                        effective.append(
                            {
                                **entry,
                                "owner": node.name,
                                "name": node.name + "." + method,
                                "inherited": True,
                                "requires_owner": False,
                            }
                        )
            pending.append((schemas, name, node, schema, entries, effective))

    for constructor, receivers in constructor_receivers.items():
        constructor._package_constructor_receivers = tuple(sorted(receivers))
    del constructor_schema  # Release the recursive walk's MRO and syntax references.

    def group_shared_hooks(schema, module, node):
        origins = {}
        for item in schema.values():
            if item["kind"] != "dense_field":
                continue
            origin = (item["declaration_module"], item["declaration_owner"])
            group = item.get("group", "fields")
            if not (item.get("group_builder") or item.get("storage_nodes")):
                # A borrowed method also runs without its declaring class's
                # constructor. Its tree must depend only on dimensions in
                # this method, for every projection that calls it.
                line = item["allocation"][0]
                for method in shared_allocation_methods.get(origin, {}).values():
                    if method.lineno <= line <= method.end_lineno:
                        group = item["group"] = group + "@" + ".".join((*origin, method.name))
                        break
            if origins.setdefault(group, origin) != origin:
                fail(module, node, "Inherited resource groups have ambiguous allocation identities")

    for tree in trees.values():
        for owner, schema in getattr(tree, "_package_construction_schemas", {}).items():
            group_shared_hooks(schema, owner, tree)
    for schemas, source, node, schema, entries, effective in pending:
        group_shared_hooks(schema, source, node)
        schemas[node.name] = copy.deepcopy(schema)
        entries.extend(effective)
    for cls in templates:
        name, node, *_ = classes[cls]
        if node.name not in getattr(trees[name], "_package_construction_owners", {}):
            fail(name, node, "cooperative constructor has no exported concrete receiver")
    bound_nodes = {
        id(entry["node"])
        for _, _, _, _, _, _, _, entries in sources
        for entry in entries
        if not entry.get("requires_owner")
    }
    for name, _, _, _, _, _, _, entries in sources:
        for entry in entries:
            if (
                entry.get("requires_owner")
                and not entry.get("closure_definition")
                and entry["kind"] in ("kernel", "pyfunc")
                and not entry.get("error_interface")
                and id(entry["node"]) not in bound_nodes
            ):
                fail(name, entry["node"], "numerical mixin has no exported concrete data_oriented receiver")
