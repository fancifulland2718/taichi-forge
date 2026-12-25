"""Replay resolved owner declarations for formula-only edits in a frozen package.

A receipt already establishes that the source tree, compiler and Host declarations
are unchanged except for the edited device bodies. Keep only source-derived data
in the producer cache. No live owner, Python callable or device state is saved.
"""
import ast
import base64
import copy
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import zlib


def _encode(value):
    if isinstance(value, ast.expr):
        return {"@expression": ast.unparse(value)}
    raise TypeError(type(value).__name__)


def _decode(value):
    if len(value) == 1 and "@expression" in value:
        return ast.parse(value["@expression"], mode="eval").body
    return value


def _bindings(node, stable, formulas=None, *, standalone_module=None):
    from taichi_forge_build._kernel_edits import formula_calls
    from taichi_forge_build._scalar_ops import bound_literals

    decorator = node.decorator_list[0] if len(node.decorator_list) == 1 else None
    module = (decorator.value.id if isinstance(decorator, ast.Attribute)
              and isinstance(decorator.value, ast.Name) and decorator.value.id in stable else None)
    # Local arithmetic may change. Keep the resource reads, writes, callees,
    # static tests and type annotations visible to declaration resolution.
    args = ast.dump(node.args)
    call_module = standalone_module or module
    local = formula_calls(node, formulas, call_module) if call_module else {}

    def reads(n):
        if n in local:
            return
        if isinstance(n, (ast.Attribute, ast.Call, ast.Import, ast.ImportFrom)):
            # Keep opaque calls whole. Only direct binary bounds can vary,
            # and their literal kinds and exact resource operands must match.
            if module and isinstance(n, ast.Call) and next(bound_literals(n, module), None) is not None:
                try:
                    n = copy.deepcopy(n)
                except RecursionError:
                    pass  # Keep the exact binding for deep operands.
                else:
                    for literal in bound_literals(n, module):
                        literal.value = type(literal.value)(0)
            yield ast.dump(n)
        else:
            for child in ast.iter_child_nodes(n):
                yield from reads(child)

    items = list(reads(node))
    return hashlib.sha256(json.dumps([args, items]).encode()).hexdigest()


def _recording_body(node, stable, candidates):
    """Keep every statement, index and guard except unary arithmetic wrappers."""
    from taichi_forge_build._kernel_edits import formula_calls

    try:
        method = copy.deepcopy(node)
        decorator, = method.decorator_list
        module = decorator.value.id if isinstance(decorator, ast.Attribute) and isinstance(
            decorator.value, ast.Name) else None
        if module not in stable:
            return None
        calls = formula_calls(method, candidates, module)

        class Unwrap(ast.NodeTransformer):
            def visit_Call(self, call):
                # Preserve the actual operand, including the value of literals.
                # Other calls (including scheduling and static tests) stay whole.
                return call.args[0] if call in calls and len(call.args) == 1 else call

        return hashlib.sha256(ast.dump(Unwrap().visit(method)).encode()).hexdigest()
    except (ValueError, RecursionError):
        return None


def _formula_binding(node, namespace=None, *, exact=False):
    """Match coefficient edits syntactically, then resolve intrinsics in the producer."""
    args = node.args
    if (not args.args or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg or args.defaults
            or not node.body or not isinstance(node.body[-1], ast.Return)):
        return None
    value = node.body[-1].value
    if len(node.body) > 1:
        from taichi_forge_build._scalar_ops import parameter_expression

        # At selection we have syntax only. The live namespace check below
        # resolves every call before a declaration can actually be reused.
        if not parameter_expression(value, {arg.arg for arg in args.args}, node.body[:-1],
                                    lambda func: isinstance(func, (ast.Name, ast.Attribute))):
            return None
    else:
        if not isinstance(value, (ast.Call, ast.BinOp, ast.UnaryOp)):
            return None
        # Only a single arithmetic expression. Never mask an index, static
        # condition, type argument, global coefficient or resource access.
        for term in ast.walk(value):
            if isinstance(term, ast.Constant) and type(term.value) in (int, float):
                continue
            if not isinstance(term, (ast.Name, ast.Load, ast.Attribute, ast.BinOp, ast.UnaryOp,
                                       ast.operator, ast.unaryop, ast.Call)):
                return None
            elif isinstance(term, ast.Call) and (len(term.args) != 2 or term.keywords):
                return None
    if namespace is not None:
        from taichi_forge.lang.ast._inline_ir import BOUND_FUNCTIONS, IndependentValueSyntax

        proof = IndependentValueSyntax(ast.Module(body=[node], type_ignores=[]), None)
        dependencies = proof.dependency_key(namespace)
        bounds = {id(op) for op in BOUND_FUNCTIONS}
        if dependencies is None or any(kind != "call" or key[1] not in bounds for _, kind, key in dependencies):
            return None
        if len(node.body) == 1 and not proof.locals.issubset(n.id for n in ast.walk(value) if isinstance(n, ast.Name)):
            return None
    try:
        if exact:
            return hashlib.sha256(ast.dump(node).encode()).hexdigest()
        shape = copy.deepcopy(node)
        for stmt in shape.body:
            for part in ast.walk(stmt.value):
                if isinstance(part, ast.Constant) and type(part.value) in (int, float):
                    part.value = type(part.value)(0)
        return hashlib.sha256(ast.dump(shape).encode()).hexdigest()
    except RecursionError:
        return None  # Optional proof, never impose a new expression depth limit.


def _peer_methods(module, schemas, definitions, function_inputs):
    """Recognize bound template calls with their own separate owner contexts."""
    methods = {(d["owner"], d["function_identity"]): d for d in definitions
               if d.get("owner") and d.get("free_template")}
    peers = {}
    for owner in schemas:
        identity = module + "." + owner
        for call in function_inputs.get(identity, ()):
            target = call["definition"]
            method = methods.get((owner, target))
            inputs = call["owner_inputs"]
            # A free kernel or a field argument can add paths directly to
            # the ordinary receiver witness. Keep discovery for those cases.
            if (not method or method["node"] is not call["node"] or call["field_inputs"]
                    or call["templates"] or call["resources"] or len(inputs) < 2
                    or inputs.get(call["receiver"]) != identity or set(inputs) != set(method["function_templates"])):
                return None
            row = peers.setdefault(method["name"], dict(target=target, receiver=call["receiver"],
                                                        parameters=list(method["function_templates"]), inputs=[]))
            row["inputs"].append(inputs)
    return peers


def record_sources(sources, hosts, function_inputs, factory_calls, imported, inventory):
    """Index resolved schemas before the numerical pass projects or consumes them."""
    from taichi_forge_build._kernel_edits import dsl_modules, formula_kernel_module, local_formulas, scalar_function
    from ..owners.input_families import source_class

    records = {}
    origins = {id(d["node"]): (name, d["name"]) for name, *_, definitions in sources
               for d in definitions if not d.get("inherited")}
    for order, (name, _, relative, _, tree, _, schemas, definitions) in enumerate(sources):
        if not schemas and not definitions:
            continue
        dependencies = set()
        inherited = []
        stable = candidates = None
        unobserved = []
        recorded = {}
        bindings = {}
        formulas = {}
        observed = {}
        for d in definitions:
            if d.get("inherited"):
                origin = origins.get(id(d["node"]))
                if origin is None:
                    break
                dependencies.add(origin[0])
                inherited.append((d["owner"], *origin))
            elif d["kind"] == "kernel" and not d.get("free_template") and not d.get("closure_definition"):
                if stable is None:
                    _, stable = dsl_modules(tree.body)
                    candidates = local_formulas(tree.body, stable)
                standalone = None if d.get("owner") else formula_kernel_module(d["node"], stable)
                bindings[d["name"]] = _bindings(d["node"], stable if d.get("owner") else (), candidates,
                                                standalone_module=standalone)
                if inventory is not None and candidates and standalone:
                    kernel = vars(imported[name]).get(d["name"])
                    if (inspect.isfunction(kernel) and vars(kernel).get("_is_wrapped_kernel") is True
                            and id(kernel) not in inventory):
                        unobserved.append(d["name"])
                        if not d["node"].returns:
                            digest = _recording_body(d["node"], stable, candidates)
                            if digest:
                                recorded[d["name"]] = digest
                elif inventory is not None and candidates and d.get("owner"):
                    cls = vars(imported[name]).get(source_class(tree, d["owner"]))
                    if inspect.isclass(cls):
                        kernel = inspect.getattr_static(cls, d["node"].name, None)
                        if inspect.isfunction(kernel) and vars(kernel).get("_is_wrapped_kernel") is True:
                            if id(kernel) not in inventory:
                                unobserved.append(d["name"])
                            elif digest := _recording_body(d["node"], stable, candidates):
                                recorded[d["name"]] = digest
            elif (inventory is not None and not d.get("owner") and not d.get("closure_definition")
                  and not d.get("error_interface")
                  and (d["kind"] == "func" or d["kind"] == "real_func" and scalar_function(d["node"]))):
                namespace = vars(imported[name])
                if d["name"] in namespace:
                    # Another kernel may already use this formula in a recording.
                    # Only an unchanged definition can gain an independent caller.
                    # Typed functions have a separately published implementation.
                    # Require its exact body, refreshed by typed publications only.
                    consulted = d["kind"] == "real_func" or id(namespace[d["name"]]) in inventory
                    binding = _formula_binding(d["node"], namespace, exact=consulted)
                    if binding:
                        targets = observed if consulted else formulas
                        targets[d["name"]] = binding
        else:
            for schema in schemas.values():
                for item in schema.values():
                    if item.get("declaration_module"):
                        dependencies.add(item["declaration_module"])
                    if item["kind"] in ("owner", "owner_input"):
                        for choice in item.get("owner_alternatives", (item,)):
                            dependencies.add(choice["owner_type"].rpartition(".")[0])
            dependencies.discard(name)
            try:
                raw = json.dumps(schemas, separators=(",", ":"), default=_encode).encode()
            except TypeError:
                continue
            record = dict(order=order, path=relative.as_posix(), dependencies=sorted(dependencies), inherited=inherited,
                          bindings=bindings, schemas=base64.b64encode(zlib.compress(raw, 1)).decode())
            if formulas:
                record["formulas"] = formulas
            if observed:
                record["observed_formulas"] = observed
            if formulas or observed:
                record["unobserved_kernels"] = sorted(unobserved)
                if recorded:
                    record["recorded_kernels"] = recorded
            if getattr(tree, "_package_owner_contexts", None):
                record["contexts"] = tree._package_owner_contexts
            if name in hosts and not any(factory_calls.get(name + "." + k) for k in schemas):
                host, version, only, requirements = hosts[name]
                peers = _peer_methods(name, schemas, definitions, function_inputs)
                if peers is not None and not host.uses_algorithms:
                    families = getattr(tree, "_package_input_families", None)
                    if not record.get("contexts") or families:
                        record["host"] = [host.names, host.offsets, version, only, requirements]
                        if record.get("contexts"):
                            record["input_families"] = families
                    if peers:
                        record["peer_methods"] = peers
            records[name] = record
    return records


def register_formulas(cache, records):
    """Only a verified caller can consume these optional branch proofs."""
    for module, record in records.items():
        # Partial rediscovery can retire the exclusion without retiring the module.
        names = frozenset(record.get("formulas", ())).union(record.get("observed_formulas", ()))
        for method in (*record.get("unobserved_kernels", ()), *record.get("recorded_kernels", ())):
            cache.capture_syntax["formulas", module, method] = names


def owner_sources(records, modules):
    """Keep original declaration order when receivers share a kernel."""
    pending, selected = list(modules), {}
    while pending:
        name = pending.pop()
        if name in selected:
            continue
        if name not in records:
            return None
        selected[name] = records[name]
        pending.extend(records[name]["dependencies"])
    return dict(sorted(selected.items(), key=lambda row: row[1]["order"]))


def select(records, modules, kernels, source_root, manifest, *, helper=None, formula_calls=()):
    """Follow only the owners needed to build the selected implementations."""
    from taichi_forge_build._kernel_edits import _definitions, dsl_modules, formula_kernel_module, local_formulas
    from taichi_forge_build._unified_relink import source_module

    if not records or any("host" not in records.get(m, {}) for m in modules):
        return None
    selected = owner_sources(records, modules)
    if not selected:
        return None
    for name in modules:
        record = selected[name]
        if not record.get("contexts"):
            continue
        # Only reuse sibling constructor variants, never an edited typed
        # receiver. Check every source path against the published family.
        families = record.get("input_families")
        if not formula_calls or not families or any(
                kernel.startswith(name + "." + base + ".") for base in families for kernel in kernels):
            return None
        if any(manifest.get("input_families", {}).get(name + "." + base) != variants
               for base, variants in families.items()):
            return None
        if record["contexts"] != {row["owner"].rpartition(".")[2]: base
                                   for base, variants in families.items() for row in variants}:
            return None
    # Only unchanged, separately bound peers can be left in the baseline.
    # Match every published owner tuple, including inherited receivers.
    peers = [(module, method, row) for module in modules
             for method, row in selected[module].get("peer_methods", {}).items()]
    for module, method, row in peers:
        owner = module + "." + method.rsplit(".", 1)[0]
        descriptor = manifest.get("function_entries", {}).get(row["target"], {})
        cases = descriptor.get("owners", {}).get(owner, ())
        published = sorted(tuple(sorted(case.get("inputs", {}).items())) for case in cases)
        expected = sorted(tuple(sorted(inputs.items())) for inputs in row["inputs"])
        if (descriptor.get("receiver") != row["receiver"] or descriptor.get("templates") != row["parameters"]
                or any(not case.get("context") or case["values"] or case.get("resources") or case.get("fields")
                       for case in cases)
                or published != expected):
            return None
    parsed = {}
    promotions = None
    for kernel in kernels:
        name = source_module(manifest, kernel)
        if name not in selected:
            return None
        key = kernel[len(name) + 1:]
        record = selected[name]
        if name not in parsed:
            tree = ast.parse((source_root / record["path"]).read_bytes())
            _, stable = dsl_modules(tree.body)
            parsed[name] = dict(_definitions(tree.body)), stable, local_formulas(tree.body, stable)
        definitions, stable, candidates = parsed[name]
        node = definitions.get(key)
        if node is None:
            return None
        standalone = None if "." in key else formula_kernel_module(node, stable)
        binding = _bindings(node, stable if "." in key else (), candidates, standalone_module=standalone)
        if binding != record["bindings"].get(key):
            return None
        if formula_calls and "." not in key and not node.returns:
            # Even a kernel excluded from recordings must preserve the
            # whole loop and its accesses when changing an element call.
            prior = record.get("recorded_kernels", {}).get(key)
            if not standalone or not prior or _recording_body(node, stable, candidates) != prior:
                return None
        if formula_calls and key not in record.get("unobserved_kernels", ()):
            prior = record.get("recorded_kernels", {}).get(key)
            if (len(kernels) != 1 or helper or not prior
                    or _recording_body(node, stable, candidates) != prior):
                return None
            # A new graph edge invalidates the helper's previous exclusion.
            # Keep its exact expression for subsequent edits, even on removal.
            promotions = {}
            for callee in set(formula_calls).intersection(record.get("formulas", ())):
                fn = definitions.get(callee)
                if not fn or _formula_binding(fn) != record["formulas"][callee]:
                    return None
                promotions[callee] = _formula_binding(fn, exact=True)
    missing = manifest["dependencies"]["missing_modules"]
    replay = dict(sources=selected, missing={k: missing[k] for k in modules if k in missing})
    if promotions is not None:
        replay["recorded_calls"] = promotions
    if peers:
        replay["peers"] = [(name, method) for name, method, _ in peers]
    if helper:
        name, _, key = helper.rpartition(".")
        if key not in selected.get(name, {}).get("formulas", {}):
            return None
        record = selected[name]
        tree = ast.parse((source_root / record["path"]).read_bytes())
        node = dict(_definitions(tree.body)).get(key)
        if not node or _formula_binding(node) != record["formulas"][key]:
            return None
        replay["formula"] = (name, key)
    return replay


def source_inputs(replay, roots, source_root, arch):
    """Import current code, including the original method of inherited receivers."""
    files, imported = [], {}
    missing = replay["missing"]
    for name, record in replay["sources"].items():
        relative = Path(record["path"])
        path = Path(source_root) / relative
        module = importlib.import_module(name)
        if Path(module.__file__).resolve() != path:
            raise ValueError("Module origin differs from frozen declaration: " + name)
        raw = path.read_bytes()
        if name in missing:
            missing[name] = dict(missing[name], sha256=hashlib.sha256(raw).hexdigest())
        files.append((name, path, relative, raw.decode("utf8").replace("\r\n", "\n").replace("\r", "\n")))
        imported[name] = module
    return files, (), {"missing_modules": missing}, set(imported), imported, arch, roots, {}


def declarations(inputs, cache, replay):
    """Refresh actual code and method resolution without scanning unrelated imports."""
    from taichi_forge.aot._package import _analyze
    from ..owners.contexts import HostContexts
    from taichi_forge_build._numerical_slice import SliceUnavailable

    files, namespaces, discovery, modules, imported, arch, roots, _ = inputs
    sources, local = [], {}
    for name, path, relative, text in files:
        record = replay["sources"][name]
        tree, kind, _, definitions = _analyze(name, text, vars(imported[name]), None,
                                              defer_owners=True, build_cache=cache)
        local[name] = {d["name"]: d for d in definitions}
        if "contexts" in record:
            tree._package_owner_contexts = record["contexts"]
            if "input_families" in record:
                tree._package_input_families = record["input_families"]
        schemas = json.loads(zlib.decompress(base64.b64decode(record["schemas"])), object_hook=_decode)
        sources.append((name, path, relative, text, tree, kind, schemas, definitions))
    checks = list(replay.get("formula_calls", ()))
    if "formula" in replay:
        checks.append(replay["formula"])
    for name, key in checks:
        current = local[name].get(key)
        record = replay["sources"][name]
        exact = key in record.get("observed_formulas", {})
        expected = record["observed_formulas" if exact else "formulas"][key]
        namespace = vars(imported[name])
        if not current or _formula_binding(current["node"], namespace, exact=exact) != expected:
            raise SliceUnavailable(f"Changed numerical expression in {name}.{key}")
        if replay.get("formula_calls"):
            from taichi_forge.lang.kernel_impl import Func

            wrapper = namespace.get(key)
            function = getattr(wrapper, "func", None)
            if (type(function) is not Func or function.func.__globals__ is not namespace
                    or function.func.__qualname__ != key or function.func.__closure__
                    or function.func.__code__.co_firstlineno != current["node"].decorator_list[0].lineno):
                raise SliceUnavailable(f"Changed device call target in {name}.{key}")
    for name, *_, definitions in sources:
        for owner, module, original in replay["sources"][name]["inherited"]:
            base = local[module][original]
            definitions.append(dict(base, owner=owner, name=owner + "." + base["node"].name,
                                    inherited=True, requires_owner=False))
    if replay.get("peers"):
        from ..owners.function_inputs import discover

        # Resolve live descriptors through the normal template binder. Empty
        # owner sets mark unselected methods without materializing their calls.
        peers = [(name, method, replay["sources"][name]["peer_methods"][method]) for name, method in replay["peers"]]
        templates = {row["target"]: dict(receiver=row["receiver"], owners={}) for _, _, row in peers}
        calls, errors = discover(sources, imported, template_calls=templates)
        if calls or errors:
            raise SliceUnavailable("Unexpected template calls during declaration replay")
        bound = {(name, d["name"]): d for name, *_, definitions in sources for d in definitions}
        for name, method, row in peers:
            definition = bound.get((name, method), {})
            if (definition.get("function_identity") != row["target"]
                    or list(definition.get("function_templates", ())) != row["parameters"]):
                raise SliceUnavailable(f"Changed template binding in {name}.{method}")
    if cache is not None:
        register_formulas(cache, replay["sources"])
        cache.capture_syntax["verified_formula_calls"] = set(map(tuple, replay.get("formula_calls", ())))
    return sources, namespaces, discovery, modules, imported, HostContexts(imported), {}, {}, arch, roots
