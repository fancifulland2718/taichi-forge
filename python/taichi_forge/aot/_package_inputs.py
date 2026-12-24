"""Resolve declared input types from normal constructor calls, without executing them."""

import ast
import copy
import inspect
from functools import lru_cache

from ._package_factories import factory_source


def _inherited_input_calls(owners, inputs, signature):
    """Prove unchanged input forwarding through the concrete Python MRO.

    Resource inheritance has already been checked by resolve_owners. Retain
    the constructor call's source evidence for the base declaration as well;
    no constructor is executed and no type is inferred from a sample owner.
    """
    targets = {}
    parameters = {}
    for owner, (_, cls) in owners.items():
        targets.setdefault(cls, []).append(owner)
    for (owner, _), item in inputs.items():
        parameters.setdefault(owners[owner][1], set()).add(item['input_parameter'])
    for caller, (_, cls) in owners.items():
        defining = next((base for base in cls.__mro__ if '__init__' in vars(base)), object)
        function = vars(defining).get('__init__')
        if not inspect.isfunction(function):
            continue
        # An inherited constructor can also run directly, without super().
        if defining is not cls and defining in parameters:
            arguments = {name: ast.Name(id=name, ctx=ast.Load()) for name in parameters[defining]}
            yield targets[defining], (caller, arguments, {'inherited_input_forward': True})
        # Only this next constructor can receive an ordinary super() call.
        # Skip source inspection when it has no inputs to resolve.
        next_base = next((base for base in cls.__mro__[cls.__mro__.index(defining) + 1:]
                          if '__init__' in vars(base)), object)
        if next_base not in parameters:
            continue
        try:
            tree = factory_source(function)[1].body[0]
        except (OSError, TypeError, SyntaxError):
            continue
        if not isinstance(tree, ast.FunctionDef) or function.__globals__.get('super', super) is not super:
            continue
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == '__init__']
        if len(calls) != 1:
            continue
        call = calls[0]
        receiver = call.func.value
        if not (isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Name)
                and receiver.func.id == 'super' and not receiver.args and not receiver.keywords
                and any(isinstance(node, ast.Expr) and node.value is call for node in tree.body)
                and not any(isinstance(arg, ast.Starred) for arg in call.args)
                and not any(keyword.arg is None for keyword in call.keywords)):
            continue
        try:
            bound = signature(inspect.getattr_static(next_base, '__init__')).bind(
                None, *call.args, **{keyword.arg: keyword.value for keyword in call.keywords})
        except TypeError:
            continue
        parameters_here = signature(function).parameters
        mutated = {node.id for node in ast.walk(tree)
                   if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del))
                   and (node.lineno, node.col_offset) < (call.lineno, call.col_offset)}
        if 'super' in parameters_here or 'super' in mutated:
            continue
        arguments = {name: bound.arguments.get(name) for name in parameters[next_base]}
        if not all(isinstance(value, ast.Name) and value.id in parameters_here
                   and value.id not in mutated for value in arguments.values()):
            continue
        yield targets[next_base], (caller, arguments, {'inherited_input_forward': True})


def default_owner_call(constructor, parameter, before):
    """Prove the ordinary ``if input is None: input = Owner(...)`` fallback.

    The caller checks that this is the parameter's only assignment. No Host
    branch or factory is executed to discover the resource type.
    """
    for statement in constructor.body:
        if statement.lineno >= before or not isinstance(statement, ast.If):
            continue
        test = statement.test
        if not (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Name)
            and test.left.id == parameter
            and len(test.ops) == len(test.comparators) == 1
            and isinstance(test.ops[0], ast.Is)
            and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value is None
            and not statement.orelse
            and len(statement.body) == 1
        ):
            continue
        assignment = statement.body[0]
        if (
            isinstance(assignment, ast.Assign)
            and len(assignment.targets) == 1
            and isinstance(assignment.targets[0], ast.Name)
            and assignment.targets[0].id == parameter
            and isinstance(assignment.value, ast.Call)
        ):
            return assignment.value
    return None


def _scope_sequences(sources, owners, sequences, selected_modules):
    """Defer private sequence elements outside an exact numerical slice.

    Preparation and provisional types are known here. Both ends of an owner
    or borrow edge matter: callers can establish their providers' input types.
    Keep the containers, ordinary members and all module/function discovery.
    """
    from collections import Counter, defaultdict
    from ._package_owner_sequences import constructor_items

    selected = {name for name in owners if name.rpartition(".")[0] in selected_modules}
    if not selected or sequences.keys() <= selected:
        return False
    related = defaultdict(set)
    uses = Counter()

    def connect(owner, target):
        if target:
            related[owner].add(target)
            related[target].add(owner)
            uses[target] += 1

    for owner, (schema, cls) in owners.items():
        for base in cls.__mro__[:-1]:
            identity = base.__module__ + "." + base.__qualname__
            if identity != owner:
                connect(owner, identity)
        for item in constructor_items(schema):
            connect(owner, item.get("owner_type"))
            connect(owner, item.get("source_type"))
        for item in schema.values():
            for target in item.get("owner_types", ()):
                connect(owner, target)

    pending = list(selected)
    while pending:
        for other in related[pending.pop()]:
            if other not in selected:
                selected.add(other)
                pending.append(other)

    skipped = set()
    for owner in sequences.keys() - selected:
        schema = owners[owner][0]
        for key, item in schema.items():
            if item["kind"] != "host_owner_sequence" or len(item["constructors"]) != 1:
                continue
            call = item["constructors"][0]
            child = call["owner_type"]
            if id(call) not in sequences[owner] or uses[child] != 1:
                continue
            if any(r.get("sequence_dimension", {}).get("sequence") == key for r in schema.values()):
                continue
            # No other declaration uses this element. Avoid producing a
            # separate input family per written field just to discard it.
            item["constructors"] = []
            skipped.add(child)
    for identity in skipped:
        module, _, name = identity.rpartition(".")
        sources[module].pop(name)
    return bool(skipped)


def resolve_inputs(sources, imported, *, partial=False, selected_modules=None):
    # Splitting a typed owner or a sequence changes declarations, not module
    # syntax. Keep the source sites and Python signatures for these restarts.
    # A later preparation pass gets a fresh index after Host AST normalization.
    from ._package_factories import _source_value
    from ._package_function_inputs import module_call_sites

    @lru_cache(maxsize=1)
    def constructor_sites():
        sites = []
        for name, _, _, _, tree, *_ in sources:
            namespace = vars(imported[name])
            for node in module_call_sites(tree):
                cls = _source_value(node.func, namespace)
                if inspect.isclass(cls):
                    sites.append(((name, node.lineno, node.col_offset), cls))
        return sites

    signature = lru_cache(maxsize=None)(inspect.signature)
    while _resolve_inputs(sources, imported, partial, constructor_sites, signature, selected_modules):
        pass


def _resolve_inputs(sources, imported, partial, constructor_sites, signature, selected_modules):
    from ._package_factories import _source_value
    from ._package_input_families import (
        owner_annotation_types, source_class, split_constructor_inputs, split_declared_owner_inputs,
    )
    from ._package_owner_sequences import constructor_items, sequence_domain

    owners = {
        name + "." + owner: (schema, getattr(imported[name], source_class(tree, owner)))
        for name, _, _, _, tree, _, schemas, _ in sources
        for owner, schema in schemas.items()
    }
    inputs = {
        (owner, key): item
        for owner, (schema, _) in owners.items()
        for key, item in schema.items()
        if item["kind"] in ("owner_input", "borrowed_field") and "input_parameter" in item
    }
    aliases = {
        (owner, key): item
        for owner, (schema, _) in owners.items()
        for key, item in schema.items()
        if item["kind"] == "owner_input" and "reference_path" in item
    }
    if not inputs and not aliases:
        return
    classes = {cls: name for name, (_, cls) in owners.items()}
    annotated = set()
    declared_domains = {}
    for key, item in inputs.items():
        constructor = owners[key[0]][1].__init__
        parameter = signature(constructor).parameters.get(item["input_parameter"])
        if parameter is None:
            raise ValueError("Inherited owner inputs require a resolved constructor parameter mapping: " + key[0])
        if item["kind"] != "owner_input":
            if item.get("field_obligation") and parameter.default is None and not item.get("optional_capable"):
                raise ValueError("Optional Field helper requires a proven absence declaration: " + key[0])
            if item.get("optional_capable") and parameter.default is None:
                item["optional_input"] = True
            continue
        choices = owner_annotation_types(parameter.annotation, constructor.__globals__)
        if choices is None or choices and len(choices) > 1 and any(choice not in classes for choice in choices):
            raise ValueError('Union owner inputs require declared package owner types: ' + key[0])
        if choices and all(choice in classes for choice in choices):
            identities = tuple(classes[choice] for choice in choices)
            if len(identities) == 1:
                item["owner_type"] = identities[0]
            elif item.get("owner_type") not in identities:
                declared_domains[key] = identities
            annotated.add(key)
        fallback = item.get("default_constructor_call")
        if fallback is not None:
            if key in declared_domains:
                raise ValueError("Union owner inputs require an explicit instance, not default construction: " + key[0])
            default_type = _source_value(fallback.func, constructor.__globals__)
            if parameter.default is not None or not inspect.isclass(default_type) or default_type not in classes:
                raise ValueError("Default owner input requires None and a declared owner constructor: " + key[0])
            if key in annotated and default_type not in choices:
                raise ValueError("Default owner input contradicts its declared source type: " + key[0])
            item["owner_type"] = classes[default_type]
            annotated.add(key)
    sequence_parameters = {}
    for owner, (schema, _) in owners.items():
        for item in constructor_items(schema):
            call = item.get("constructor_call")
            if call and any(getattr(n, "_package_source_sequence_parameter", None) for n in ast.walk(call)):
                sequence_parameters.setdefault(owner, set()).add(id(item))
    if not partial and selected_modules and sequence_parameters and _scope_sequences(
        {row[0]: row[6] for row in sources}, owners, sequence_parameters, selected_modules
    ):
        return True
    targets = {owner for owner, _ in inputs} | sequence_parameters.keys()
    calls = {}
    sequence_sites = {
        id(call): item["constructors"]
        for schema, _ in owners.values()
        for item in schema.values()
        if item["kind"] == "host_owner_sequence"
        for call in item.get("constructors", ())
    }
    declared_sites = set()
    for caller, (schema, _) in owners.items():
        for item in constructor_items(schema):
            if item["kind"] == "owner":
                call = item["constructor_call"]
            elif "default_constructor_call" in item:
                call = item["default_constructor_call"]
            else:
                continue
            if item["owner_type"] not in targets:
                continue
            declared_sites.add(
                (item.get("declaration_module", caller.rpartition(".")[0]), call.lineno, call.col_offset)
            )
            if any(isinstance(arg, ast.Starred) for arg in call.args) or any(k.arg is None for k in call.keywords):
                raise ValueError("Declared constructor inputs require explicit arguments")
            target = item["owner_type"]
            try:
                bound = signature(owners[target][1].__init__).bind(
                    None, *call.args, **{k.arg: k.value for k in call.keywords}
                )
                bound.apply_defaults()
            except TypeError as error:
                raise ValueError("Declared constructor argument mismatch: " + target) from error
            calls.setdefault(target, []).append((caller, bound.arguments, item))
    inherited = []
    for candidates, site in _inherited_input_calls(owners, inputs, signature):
        if len(candidates) == 1:
            calls.setdefault(candidates[0], []).append(site)
        else:
            inherited.append((candidates, site))
    if inherited:
        # One Python class can represent several declared input contracts.
        # Match the entire tuple, including borrowed Field paths, after the
        # forwarding owner's inputs resolve. Never select by insertion order.
        contracts = {
            choice['owner']: choice['inputs']
            for _, _, _, _, tree, *_ in sources
            for family in getattr(tree, '_package_input_families', {}).values()
            for choice in family
        }
    untyped_targets = {owner for owner, name in inputs if (owner, name) not in annotated} | sequence_parameters.keys()
    # Preparation discovery needs provisional input facts, not admission of
    # every ordinary Host constructor call. The complete pass below remains
    # authoritative after preparation declarations and input families exist.
    if not partial and untyped_targets:
        for site, constructor in constructor_sites():
            if site not in declared_sites and classes.get(constructor) in untyped_targets:
                raise ValueError(
                    "Unscoped constructor input requires declared source provenance: " + classes[constructor]
                )

    def origin(item):
        if item["kind"] == "owner_input":
            return (item["owner_type"], ()) if "owner_type" in item else None
        return (item["source_type"], tuple(item["source_member"])) if "source_type" in item else None

    def member_type(owner, path, visited=()):
        if not path:
            return owner, ()
        key, *rest = path
        item = owners.get(owner, ({}, None))[0].get(key, {})
        kind = item.get("kind")
        if kind in ("owner", "owner_input"):
            alternatives = {choice["owner_type"] for choice in item.get("owner_alternatives", ())}
            if len(alternatives) > 1:
                # Keep each implementation identity; only a descendant with
                # identical declared type and Field provenance is shared.
                resolved = {member_type(alternative, rest, visited) for alternative in alternatives}
                if None in resolved or len(resolved) != 1:
                    raise ValueError("Constructor input from a child implementation choice requires a resolved source type")
                return next(iter(resolved))
            return member_type(item["owner_type"], rest, visited) if "owner_type" in item else None
        if kind == "dense_field":
            if not rest or (item.get("struct_field") and len(rest) == 1):
                return owner, tuple(path)
        if kind == "borrowed_field" and not rest and (owner, key) not in visited:
            if "input_parameter" in item:
                return origin(item)
            return member_type(owner, item["source_path"], (*visited, (owner, key)))
        return None

    def input_type(owner, expression):
        projected = getattr(expression, "_package_resource_inventory_origin", None)
        if projected is not None:
            return projected
        forwarded = getattr(expression, '_package_forwarded_resource_source', None)
        if forwarded is not None:
            return input_type(*forwarded)
        path = []
        while isinstance(expression, ast.Attribute):
            path.insert(0, expression.attr)
            expression = expression.value
        if not isinstance(expression, ast.Name):
            return None
        if expression.id != "self":
            references = [
                origin(item) for item in owners[owner][0].values() if item.get("input_parameter") == expression.id
            ]
            if not references or None in references or len(set(references)) != 1:
                return None
            owner, prefix = references[0]
            path = [*prefix, *path]
        return member_type(owner, path)

    def declared_fields(owner, visited=()):
        if owner in visited:
            return set()
        result = set()
        for key, item in owners[owner][0].items():
            kind = item["kind"]
            if kind == "dense_field":
                result.add((owner, (key,)))
                from ._package_field_like import declared_struct_members

                result.update((owner, (key, member)) for member in declared_struct_members(item))
            elif kind == "borrowed_field":
                value = member_type(owner, [key])
                if value is None:
                    return None
                result.add(value)
            elif kind in ("owner", "owner_input", "host_owner_sequence"):
                types = sequence_domain(item) if kind == "host_owner_sequence" else {
                    child.get("owner_type") for child in item.get("owner_alternatives") or (item,)
                }
                for child in types:
                    if child not in owners:
                        return None
                    fields = declared_fields(child, (*visited, owner))
                    if fields is None:
                        return None
                    result.update(fields)
            elif kind == "field_like":
                # These aliases are resolved by the subsequent layout pass.
                # Do not silently omit a possibly written resource.
                return None
        return result

    inventory_cache = {}

    def sequence_sources(owner, parameter, active=()):
        from ._package_source_sequences import SourceSequences

        key = (owner, parameter)
        if key in active or not calls.get(owner):
            raise ValueError('Resource sequence input requires finite declared callers: ' + owner + '.' + parameter)
        projector = SourceSequences(sources, imported)
        result = []
        for caller, arguments, declaration in calls[owner]:
            expression = arguments.get(parameter)
            if isinstance(expression, ast.Name) and expression.id in signature(owners[caller][1].__init__).parameters:
                constructor = factory_source(owners[caller][1].__init__)[1]
                if any(isinstance(node, ast.Name) and node.id == expression.id
                       and isinstance(node.ctx, (ast.Store, ast.Del)) for node in ast.walk(constructor)):
                    raise ValueError('Resource sequence forwarding requires an unchanged parameter')
                result.extend(sequence_sources(caller, expression.id, (*active, key)))
                continue
            namespace = vars(imported[declaration.get('declaration_module', caller.rpartition('.')[0])])
            environment = {name: ast.Name(name, ast.Load())
                           for name in signature(owners[caller][1].__init__).parameters}
            value = projector.value(expression, environment, namespace)
            if not projector.immutable(value):
                raise ValueError('Resource sequence inputs require an immutable source tuple')
            for value in value.values:
                if not isinstance(value, ast.AST):
                    raise ValueError('Resource sequence elements must have a proven Field source')
                result.append((caller, value))
        return result

    def expand_sequence_parameter(caller, arguments, declaration):
        marked = [value for value in arguments.values()
                  if getattr(value, '_package_source_sequence_parameter', None)]
        if not marked:
            return False
        if partial and (not calls.get(caller) or selected_modules and caller.rpartition(".")[0] not in selected_modules):
            # Defer imported source sequences until preparation has contributed
            # all call sites and the selected owner closure can be resolved.
            return False
        if len(marked) != 1 or id(declaration) not in sequence_sites:
            raise ValueError('Resource sequences require one independent Host owner sequence input')
        value = marked[0]
        call = declaration['constructor_call']
        positions = [('args', index) for index, arg in enumerate(call.args) if arg is value]
        positions += [('keywords', index) for index, arg in enumerate(call.keywords) if arg.value is value]
        if len(positions) != 1:
            raise ValueError('Resource sequence element must be forwarded exactly once')
        replacements = []
        for source_owner, source in sequence_sources(caller, value._package_source_sequence_parameter):
            candidate = copy.deepcopy(declaration)
            group, index = positions[0]
            expression = getattr(candidate['constructor_call'], group)[index]
            if group == 'keywords':
                expression = expression.value
            del expression._package_source_sequence_parameter
            expression._package_forwarded_resource_source = (source_owner, source)
            if getattr(source, '_package_written_resource_inventory', None):
                expression._package_written_resource_inventory = source._package_written_resource_inventory
            replacements.append(candidate)
        if not replacements:
            raise ValueError('Resource sequence input has no declared Field input domain')
        sequence = sequence_sites[id(declaration)]
        index = next(index for index, item in enumerate(sequence) if item is declaration)
        sequence[index:index + 1] = replacements
        return True

    def storage_signature(owner, item):
        """Only a fixed, incompatible array ABI can rule out shared storage."""
        from taichi_forge.types._argument_descriptor import describe_element_type
        from ._package_types import resolve_type

        if any(key in item for key in ("dtype_policy", "shape_policy", "struct_field")):
            return None
        module = item.get("declaration_module", owner.rpartition(".")[0])
        try:
            dtype = resolve_type(item["type_node"], vars(imported[module]))
            element = describe_element_type(dtype)
        except (AttributeError, KeyError, TypeError, ValueError):
            return None
        if not element.is_complete or element.category not in ("scalar", "tensor"):
            return None
        rank = item["ndim"] if item["kind"] == "ndarray" else len(item["shape"])
        return rank, str(element.scalar_type), tuple(element.shape)

    def expand_write_inventory(caller, arguments, declaration):
        marked = [value for value in arguments.values() if getattr(value, "_package_written_resource_inventory", False)]
        if not marked:
            return False
        if len(marked) != 1 or id(declaration) not in sequence_sites:
            raise ValueError("Write inventories require one independent Host owner sequence input")
        value = marked[0]
        source = input_type(caller, value)
        if source is None:
            return False
        if source[1]:
            raise ValueError("Write inventory requires an owner, not a Field")
        from ._package_function_inputs import discover

        query = (source[0], value._package_written_resource_inventory)
        if query not in inventory_cache:
            inventory_cache[query] = discover(sources, imported, resource_inventory=query)
        requirements, failures = inventory_cache[query]
        if failures:
            raise ValueError("Write inventory dependency proof failed:\n" + "\n".join(failures))
        fields, sequences, ports = set(), set(), set()
        for owner, path in requirements:
            if not path:
                domain = declared_fields(owner)
                if domain is None:
                    return False
                fields.update(domain)
                continue
            item = owners[owner][0].get(path[0], {})
            if item.get("kind") == "host_owner_sequence":
                sequences.update(sequence_domain(item))
                continue
            if item.get("kind") == "ndarray" and item.get("external"):
                ports.add(storage_signature(owner, item))
                continue
            field = member_type(owner, path)
            if field is None:
                return False
            fields.add(field)
            source_item = owners[field[0]][0][field[1][0]]
            if len(field[1]) == 1 and source_item.get("struct_field"):
                from ._package_field_like import declared_struct_members

                fields.update((field[0], (*field[1], member)) for member in declared_struct_members(source_item))
        # Typed borrows preserve an ABI, not the identity of the backing
        # allocation. Keep compatible sources across the entire sequence,
        # even if the recording never names the private storage directly.
        if ports:
            for kind in sequences:
                domain = declared_fields(kind)
                if domain is None:
                    return False
                for owner, path in domain - fields:
                    signature = storage_signature(owner, owners[owner][0][path[0]])
                    if signature is None or None in ports or signature in ports:
                        fields.add((owner, path))
        if not fields:
            raise ValueError("Write inventory has no declared Field input domain")
        call = declaration["constructor_call"]
        positions = [("args", index) for index, arg in enumerate(call.args) if arg is value]
        positions += [("keywords", index) for index, arg in enumerate(call.keywords) if arg.value is value]
        if len(positions) != 1:
            raise ValueError("Write inventory input must be forwarded exactly once")
        replacements = []
        for field in sorted(fields):
            # A write inventory enumerates possible paths, but a checkpoint
            # can only receive Fields allocated by this target's static domain.
            schema = owners[field[0]][0]
            storage = schema[field[1][0]]
            if any(schema.get(key, {}).get("kind") == "static"
                   and schema[key]["choices"] == [("bool", not expected)]
                   for key, expected in storage.get("conditions", {}).items()
                   if type(expected) is bool):
                continue
            candidate = copy.deepcopy(declaration)
            group, index = positions[0]
            expression = getattr(candidate["constructor_call"], group)[index]
            if group == "keywords":
                expression = expression.value
            del expression._package_written_resource_inventory
            expression._package_resource_inventory_origin = field
            replacements.append(candidate)
        sequence = sequence_sites[id(declaration)]
        index = next(index for index, item in enumerate(sequence) if item is declaration)
        sequence[index : index + 1] = replacements
        return True

    absent = (None, ())

    def input_types(owner, expression):
        if getattr(expression, "_package_written_resource_inventory", False):
            return None
        if expression is None or isinstance(expression, ast.Constant) and expression.value is None:
            return {absent}
        if isinstance(expression, ast.IfExp):
            left, right = input_types(owner, expression.body), input_types(owner, expression.orelse)
            return None if left is None or right is None else left | right
        value = input_type(owner, expression)
        if value is None:
            return None
        optional = any(
            item.get("optional_input")
            and (
                isinstance(expression, ast.Name)
                and item.get("input_parameter") == expression.id
                or isinstance(expression, ast.Attribute)
                and isinstance(expression.value, ast.Name)
                and expression.value.id == "self"
                and key == expression.attr
            )
            for key, item in owners[owner][0].items()
        )
        return {value, absent} if optional else {value}

    try:
        while True:
            changed = False
            inventory_cache.clear()  # Forwarded owner types may have resolved in the previous iteration.
            for (owner, name), item in aliases.items():
                resolved = member_type(owner, item["reference_path"])
                if resolved is None:
                    continue
                source_type, source_member = resolved
                if source_member:
                    raise ValueError(f"Owner reference {owner}.{name} requires an object source")
                if item.get("owner_type") != source_type:
                    item["owner_type"] = source_type
                    changed = True
            pending, inherited = inherited, []
            for candidates, site in pending:
                caller, arguments, _ = site
                actual = {key: input_types(caller, value) for key, value in arguments.items()}
                if any(value is None for value in actual.values()):
                    inherited.append((candidates, site))
                    continue
                matching = [
                    target for target in candidates
                    if contracts.get(target) and all(
                        actual.get(key) == {(source['source_type'], tuple(source['source_member']))}
                        for key, source in contracts[target].items()
                    )
                ]
                if len(matching) != 1:
                    raise ValueError('Inherited constructor inputs require one matching source tuple: ' + caller)
                calls.setdefault(matching[0], []).append(site)
            for sites in calls.values():
                if any(expand_sequence_parameter(*site) for site in sites):
                    return True
                if any(expand_write_inventory(*site) for site in sites):
                    return True
            for (owner, name), item in inputs.items():
                observed_all = {
                    identity
                    for caller, args, _ in calls.get(owner, ())
                    for identity in (input_types(caller, args.get(item["input_parameter"])) or ())
                }
                observed = observed_all - {absent}
                if absent in observed_all and item.get("optional_capable") and not item.get("optional_input"):
                    item["optional_input"] = True
                    changed = True
                domain = declared_domains.get((owner, name))
                accepted = {(kind, ()) for kind in domain} if domain else {origin(item)}
                if (owner, name) in annotated and observed - accepted:
                    raise ValueError(f"Owner input {owner}.{name} contradicts its declared source type")
                if domain:
                    continue
                if len(observed) > 1:
                    if any(site.get('inherited_input_forward') for _, _, site in calls.get(owner, ())):
                        raise ValueError('Inherited constructor inputs require one proven source type: ' + owner)
                    # Another input can still be resolving through a parent or
                    # preparation constructor in this same fixed-point pass.
                    # Build typed contexts only after every argument has a source;
                    # final admission below still rejects an unresolved input.
                    if any(
                        input_types(caller, args.get(parameter['input_parameter'])) is None
                        for (identity, _), parameter in inputs.items() if identity == owner
                        for caller, args, _ in calls.get(owner, ())
                    ):
                        continue
                    split_constructor_inputs(sources, owner, inputs, calls.get(owner, ()), input_types)
                    return True
                if observed and origin(item) is None:
                    source_type, source_member = observed.pop()
                    if item["kind"] == "owner_input":
                        if source_member:
                            raise ValueError(f"Owner input {owner}.{name} requires an object source")
                        item["owner_type"] = source_type
                    else:
                        if not source_member:
                            raise ValueError(f"Field input {owner}.{name} requires a declared allocation member")
                        item.update(source_type=source_type, source_member=list(source_member))
                    changed = True
            if not changed:
                break
        for owner in dict.fromkeys(identity for identity, _ in declared_domains):
            domains = {name: choices for (identity, name), choices in declared_domains.items() if identity == owner}
            if split_declared_owner_inputs(sources, owner, inputs, domains, calls.get(owner, ()), input_types):
                return True
            if not partial:
                raise ValueError('Union owner inputs require resolved declared caller types: ' + owner)
        # Preparation functions may declare additional child constructors. Their
        # receiver discovery needs the input facts already provable from ordinary
        # construction, but admission must wait until those declarations are added.
        # The caller always runs complete resolution before compiling or exporting.
        if partial:
            return
        if inherited:
            raise ValueError('Inherited constructor inputs require a proven source tuple: ' + inherited[0][1][0])
        for (owner, name), item in aliases.items():
            if "owner_type" not in item:
                raise ValueError(f"Owner reference {owner}.{name} requires a resolved declared owner path")
        from ._package_resource_slice import static_choice_clauses

        def static_input(schema, path, reached=None):
            reached = reached or {}
            source = schema.get(path[0], {})
            if source.get("kind") != "owner_input" or "input_parameter" not in source:
                return {}
            for i in range(len(path)):
                if any(reached.get(".".join((*path[:i], n))) is not v
                       for n, v in source.get("conditions", {}).items()):
                    return {}
                if i == len(path) - 1:
                    return source if source.get("kind") == "static" else {}
                if (source.get("kind") not in ("owner_input", "owner")
                        or source.get("optional_input") or source.get("owner_alternatives")):
                    return {}
                source = owners.get(source.get("owner_type"), ({}, None))[0].get(path[i + 1], {})

        for owner, (schema, _) in owners.items():
            for name, item in schema.items():
                for guards, _ in static_choice_clauses(item):
                    reached = {}
                    for guard, required in guards:
                        if "." in guard:
                            source = static_input(schema, guard.split("."), reached)
                            if not source or any(tag != "bool" for tag, _ in source["choices"]):
                                raise ValueError(f"Conditional choices require a present boolean: {owner}.{guard}")
                        reached[guard] = required
                for path, choices in item.get("owner_static_choices", {}).items():
                    source = static_input(schema, [name, *path.split(".")])
                    if not source or not set(choices).issubset(map(tuple, source["choices"])):
                        raise ValueError(f"owner_static must select declared static choices: {owner}.{name}.{path}")
                relation = item.get("sequence_dimension")
                if relation:
                    types = schema[relation["sequence"]].get("owner_types", ())
                    if not types or any(
                        (source := owners.get(kind, ({}, None))[0].get(relation["member"], {})).get("kind") != "dimension"
                        or source.get("conditions")
                        for kind in types
                    ):
                        raise ValueError(f"Sequence dimension on {owner} requires an unconditional member dimension")
                if "owner_dimension" not in item:
                    continue
                reference, dimension = item["owner_dimension"]
                source_type = schema[reference].get("owner_type")
                source = owners.get(source_type, ({}, None))[0].get(dimension, {})
                if source.get("kind") != "dimension" or source.get("conditions") or source.get("owner_dimension"):
                    raise ValueError(
                        f"Referenced dimension {owner}.{reference}.{dimension} requires an unconditional declared source dimension"
                    )
        for (owner, name), item in inputs.items():
            if (owner, name) in annotated:
                continue
            sites = calls.get(owner, ())
            if (
                not sites
                or origin(item) is None
                or any(
                    (actual := input_types(caller, args.get(item["input_parameter"]))) is None
                    or not actual <= ({origin(item), absent} if item.get("optional_input") else {origin(item)})
                    for caller, args, _ in sites
                )
            ):
                raise ValueError(f"Owner input {owner}.{name} requires a proven source at every declared constructor call")
        for (owner, name), item in inputs.items():
            if item["kind"] == "owner_input":
                # Retain a call-site identity proof as well as the input's type.
                # A parent's Child(self) borrows that parent, not another instance
                # whose static choices can vary independently. Other callers still
                # use the child's standalone input contract.
                for caller, arguments, declaration in calls.get(owner, ()):
                    expression = arguments.get(item["input_parameter"])
                    path = []
                    while isinstance(expression, ast.Attribute):
                        path.insert(0, expression.attr)
                        expression = expression.value
                    if (
                        isinstance(expression, ast.Name) and expression.id == "self"
                        and member_type(caller, path) == (item["owner_type"], ())
                        and declaration.get("kind") == "owner"
                    ):
                        declaration.setdefault("input_references", {})[name] = path
            if item["kind"] != "borrowed_field":
                continue
            # A private provenance link exposes the original allocation to the
            # existing Component layout/alias machinery. It creates no runtime state.
            source = "_forge_package_source_" + name
            item["source_path"] = [source, *item["source_member"]]
            if item.get("optional_input") and not item.get("conditions"):
                presence = "_forge_package_input_present_" + item["input_parameter"]
                owners[owner][0][presence] = dict(
                    kind="static",
                    choices=[("bool", False), ("bool", True)],
                    kernel_only=False,
                    presence_parameter=item["input_parameter"],
                    presence_owner=owner,
                    presence_nonnull=True,
                )
                item["conditions"] = {presence: True}
            owners[owner][0][source] = dict(
                kind="owner_input",
                owner_type=item["source_type"],
                field_input=name,
                **({"conditions": item["conditions"]} if item.get("conditions") else {}),
            )
    finally:
        # Recursive local resolvers must not retain the complete source and
        # owner inventory until the next full GC. Results contain plain facts.
        member_type = input_type = declared_fields = sequence_sources = input_types = None
