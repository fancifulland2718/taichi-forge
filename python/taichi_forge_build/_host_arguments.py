"""Project local edits to published Host calls and ordinary kernel bindings."""
import ast
import copy
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from ._kernel_edits import _SCALAR_DTYPES, _definitions, _scope_digest, mentions_binding, source_bodies


def _attribute(node, owner, name):
    return (isinstance(node, ast.Attribute) and node.attr == name
            and isinstance(node.value, ast.Name) and node.value.id == owner)


def _host_nodes(fn):
    pending = list(fn.body)
    while pending:
        node = pending.pop()
        yield node
        # Debug f-strings also render the spelling of the expression.
        if isinstance(node, ast.Lambda):
            pending.append(node.body)
        elif not isinstance(node, ast.JoinedStr):
            pending.extend(ast.iter_child_nodes(node))


def _sites(functions, kernels, vector):
    """Use only unique direct calls in plain Host functions, including their lambdas."""
    sites = {}
    names = Counter(fn.name for fn in functions if isinstance(fn, ast.FunctionDef))
    for fn in functions:
        if not isinstance(fn, ast.FunctionDef) or fn.decorator_list or names[fn.name] != 1:
            continue
        nodes = list(_host_nodes(fn))
        if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.With, ast.AsyncWith, ast.Match))
               for n in nodes):
            continue
        scope = list(ast.walk(fn))
        shadowed = {n.id for n in scope if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))}
        shadowed.update(n.arg for n in scope if isinstance(n, ast.arg))
        shadowed.update(n.asname or n.name.split(".")[0] for n in nodes if isinstance(n, ast.alias))
        shadowed.update(n.name for n in nodes if isinstance(n, ast.ExceptHandler))
        calls = [n for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id in kernels and n.func.id not in shadowed]
        counts = Counter(call.func.id for call in calls)
        for call in calls:
            if counts[call.func.id] != 1 or call.keywords or any(isinstance(a, ast.Starred) for a in call.args):
                continue
            for i, arg in enumerate(call.args):
                if (isinstance(arg, ast.Call) and vector[0] not in shadowed and _attribute(arg.func, *vector)
                        and len(arg.args) == 1 and not arg.keywords and isinstance(arg.args[0], ast.List)):
                    leaves = arg.args[0].elts
                    width = len(leaves)
                else:
                    leaves = [arg]
                    width = 0
                if all(isinstance(n, ast.Constant) and
                       (type(n.value) is int or (type(n.value) is float and math.isfinite(n.value))) for n in leaves):
                    for j, leaf in enumerate(leaves):
                        sites[(fn.name, call.func.id, i, width, j)] = leaf
    return sites


def _spans(raw, sites):
    lines = [0]
    for line in raw.splitlines(keepends=True):
        lines.append(lines[-1] + len(line))
    return {key: (lines[n.lineno - 1] + n.col_offset, lines[n.end_lineno - 1] + n.end_col_offset)
            for key, n in sites.items()}


def _replace(raw, edits):
    parts, cursor = [], 0
    for (start, end), value in sorted(edits):
        parts.extend((raw[cursor:start], value))
        cursor = end
    return b"".join([*parts, raw[cursor:]])


def _kernels(functions):
    bound = Counter()
    for stmt in functions:
        # A conditional or repeated module binding makes the target ambiguous.
        pending = [stmt]
        while pending:
            node = pending.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound[node.name] += 1
            elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                bound[node.id] += 1
            elif isinstance(node, ast.alias):
                if node.name == "*":
                    return {}
                bound[node.asname or node.name.split(".")[0]] += 1
            else:
                pending.extend(ast.iter_child_nodes(node))
    if bound["ti"] != 1 or not any(isinstance(n, ast.Import) and any(
            a.name in ("taichi", "taichi_forge") and a.asname == "ti" for a in n.names) for n in functions):
        return {}
    return {fn.name: fn for fn in functions if isinstance(fn, ast.FunctionDef) and len(fn.decorator_list) == 1
            and bound[fn.name] == 1 and _attribute(fn.decorator_list[0], "ti", "kernel")}


def _direct_import(node):
    if isinstance(node, ast.ImportFrom) and not node.level and len(node.names) == 1:
        item, = node.names
        return item.asname or item.name, node.module + "." + item.name


def kernel_imports(functions):
    """Fingerprint all but free kernel bodies and individually placed imports."""
    if not any(isinstance(n, ast.FunctionDef) and n.decorator_list for n in functions):
        return None
    kernels = _kernels(functions)
    if not kernels:
        return None
    fixed, imports = [], []
    for node in functions:
        binding = _direct_import(node)
        if binding:
            imports.append([len(fixed), *binding])
            continue
        if isinstance(node, ast.FunctionDef) and kernels.get(node.name) is node:
            node = copy.copy(node)
            node.body = []
        fixed.append(node)
    return [_scope_digest(fixed, {}), imports]


def changed_imports(previous, current, before, after):
    """Match import insertions/removals without moving retained declarations."""
    if previous[0] != current[0]:
        return None
    kernels = sorted(k for k in before if before[k] != after[k])
    if not kernels or any("." in k or after[k][0] != "kernel" for k in kernels):
        return None
    old, new = previous[1], current[1]
    left, right = set(map(tuple, old)), set(map(tuple, new))
    if len(left) != len(old) or len(right) != len(new) or left == right:
        return None
    if [r for r in old if tuple(r) in right] != [r for r in new if tuple(r) in left]:
        return None
    added = {name: target for _, name, target in right - left}
    removed = {name: target for _, name, target in left - right}
    if len(added.keys() | removed.keys()) != len(left ^ right):
        return None  # Reordered or rebound a name.
    return dict(kernels=kernels, added=added, removed=removed)


def private_call_imports(source, manifest, module, changes, table):
    """Exclude bindings visible to unselected declarations or direct importers."""
    report = manifest["dependencies"]
    bindings = {**changes["added"], **changes["removed"]}
    if report["wildcard_import_sites"] or any(target not in table for target in bindings.values()):
        return False
    readers = {e["importer"] for e in report["import_edges"] if e["module"] == module and e["importer"]}
    for caller in readers | {module}:
        tree = ast.parse((source / report["missing_modules"][caller]["path"]).read_bytes())
        if caller == module:
            kernels = _kernels(tree.body)
            for k in changes["kernels"]:
                kernels[k].body = []
            tree.body = [n for n in tree.body if _direct_import(n) not in changes["added"].items()]
        if mentions_binding(tree, bindings):
            return False
    return True


def source_arguments(code, functions):
    kernels = _kernels(functions)
    if not kernels:
        return []
    sites = _sites(functions, kernels, ("ti", "Vector"))
    spans = _spans(code, sites)
    # Keep only original literal spellings. The existing module digest checks
    # every other byte, including signatures, declarations, and module scope.
    return [[*key, code[a:b].decode("ascii")] for key, (a, b) in spans.items()]


def _source_digest(raw):
    return hashlib.sha256(raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")).hexdigest()


def kernel_bindings(tree, binding="entry"):
    return {n.targets[0].id: n.value.args[0].value for n in tree if isinstance(n, ast.Assign)
            and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Call)
            and _attribute(n.value.func, "_forge_package_runtime", binding) and len(n.value.args) == 1
            and isinstance(n.value.args[0], ast.Constant)}


def independent_kernel_edit(raw, previous_host, previous_syntax, added):
    """Undo only insertions and permutations of ordinary free kernels, then compare the entire module."""
    tree = ast.parse(raw)
    kernels = _kernels(tree.body)
    prior = kernel_bindings(ast.parse(previous_host).body)
    if not kernels or not prior or not added.issubset(kernels) or added.intersection(prior):
        return None
    groups, group = [], []
    original = []
    order = {name: i for i, name in enumerate(prior)}
    for node in [*tree.body, None]:
        if isinstance(node, ast.FunctionDef) and kernels.get(node.name) is node:
            # Defaults and arbitrary type constructors can observe definition order.
            args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
            annotations = [a.annotation for a in args] + [node.returns]
            if (not node.args.defaults and not node.args.kw_defaults and not node.args.vararg and not node.args.kwarg
                    and all(_ordinary_annotation(a) for a in annotations)):
                group.append(node)
                continue
        if group:
            names = [fn.name for fn in group]
            if any(name not in prior and name not in added for name in names):
                return None
            groups.append(names)
            original.extend(sorted((fn for fn in group if fn.name not in added), key=lambda fn: order[fn.name]))
            group = []
        if node is not None:
            original.append(node)
    tree.body = original
    if added.intersection(n.id for n in ast.walk(tree) if isinstance(n, ast.Name)):
        return None
    if hashlib.sha256(ast.dump(tree).encode()).hexdigest() == previous_syntax:
        return groups
    return None


def _ordinary_annotation(node):
    if node is None or isinstance(node, ast.Name) and node.id in ("int", "float", "bool"):
        return True
    if isinstance(node, ast.Attribute):
        return isinstance(node.value, ast.Name) and node.value.id == "ti" and node.attr in _SCALAR_DTYPES
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("ndarray", "vector", "matrix")
            and _attribute(node.func.value, "ti", "types")
            and all(isinstance(x, ast.Constant) or _ordinary_annotation(x) for x in node.args)
            and all(k.arg and (isinstance(k.value, ast.Constant) or _ordinary_annotation(k.value))
                    for k in node.keywords))


def _project_dimensions(source, host, fn, prior, filename, previous):
    """Prove a leaf Host factory changes only arguments of published dynamic dimensions."""
    def constructor(body):
        if len(body) == 1 and isinstance(body[0], ast.Return):
            call = body[0].value
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name):
                return call
        return None

    new, old = constructor(fn.body), constructor(prior.body)
    if (not new or not old or fn not in source.body or new.func.id != old.func.id
            or len(new.args) != len(old.args) or [k.arg for k in new.keywords] != [k.arg for k in old.keywords]):
        return False
    name = new.func.id
    # Keep the decision local. Do not follow aliases, inherited constructors,
    # shadowed names or calls from other declarations.
    if (mentions_binding(fn.args, {name}) or any(mentions_binding(n, {fn.name}) for n in source.body if n is not fn)
            or any(mentions_binding(n, {name}) for n in source.body if n is not fn and not (
                isinstance(n, ast.ClassDef) and n.name == name))):
        return False
    owners = [n for n in host.body if isinstance(n, ast.ClassDef) and n.name == name]
    if len(owners) != 1:
        return False
    owner, = owners
    if (owner.bases or owner.keywords or len(owner.decorator_list) != 1
            or not _attribute(owner.decorator_list[0], "_forge_package_runtime", "managed_class")):
        return False
    initializers = [n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"]
    if len(initializers) != 1:
        return False
    init, = initializers
    args = init.args
    if init.decorator_list or args.posonlyargs or args.vararg or args.kwarg or not args.args:
        return False
    params = [p.arg for p in args.args[1:]]
    keys = params[:len(new.args)] + [k.arg for k in new.keywords]
    if (len(new.args) > len(params) or len(set(keys)) != len(keys)
            or not set(keys) <= set(params + [p.arg for p in args.kwonlyargs])):
        return False
    changed = set()
    for key, a, b in zip(keys, old.args + [k.value for k in old.keywords], new.args + [k.value for k in new.keywords]):
        if not all(isinstance(v, ast.Constant) and type(v.value) is int and 0 < v.value < 2**31 for v in (a, b)):
            return False
        if a.value != b.value:
            changed.add(key)
    if not changed:
        return False
    members = {}
    for stmt in init.body:
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Attribute)
                and isinstance(stmt.targets[0].value, ast.Name) and stmt.targets[0].value.id == args.args[0].arg
                and isinstance(stmt.value, ast.Name) and stmt.value.id in changed and stmt.value.id not in members):
            members[stmt.value.id] = stmt.targets[0].attr
        elif any(isinstance(n, ast.Name) and n.id in changed for n in ast.walk(stmt)):
            return False
    if members.keys() != changed:
        return False
    from ._indexed import IndexedLibrary

    module = ".".join(Path(filename).with_suffix("").parts).removesuffix(".__init__")
    reader = IndexedLibrary(previous)
    edges = reader.build_metadata()["dependencies"]["import_edges"]
    if any(edge["module"] == module and edge["importer"] for edge in edges):
        return False
    resources = reader.section("resources").get("owners", {}).get(module + "." + name, {})
    if any(resources.get(member, {}).get("kind") != "dimension" for member in members.values()):
        return False
    # The caller verifies the complete source digest with the old literals
    # restored. Only the corresponding published Host site receives the edit.
    fn.body[0].value, prior.body[0].value = old, new
    return True


def _method_value_ports(source, host, reader, module, owner, method):
    """Prove scalar positions using both source parameters and published value ports."""
    identity = f"{module}.{owner}"
    target = f"{identity}.{method}"
    resources = reader.section("resources")
    owners = resources["owners"]
    if (identity not in owners or module in reader.section("host").get("host_contexts", {})
            or any(row["definition"].rpartition(".")[0] == module for row in resources.get("declaration_factories", ()))):
        return set()
    if len(owners) > 1:
        # An inherited Host body may call a different override. Accept a
        # separate leaf model only when no other module imports it and no
        # other receiver in the module can inherit or supply the method.
        deps = reader.build_metadata()["dependencies"]
        if (deps["dynamic_import_sites"] or deps["wildcard_import_sites"] or deps["unresolved_local_imports"]
                or any(e["module"] == module and e["importer"] for e in deps["import_edges"])
                or any(name != identity and name.rpartition(".")[0] == module for name in owners)
                or any(isinstance(n, ast.ClassDef) and (n.bases or n.keywords) for n in ast.walk(source))):
            return set()
    classes = [n for n in host.body if isinstance(n, ast.ClassDef) and n.name == owner]
    declarations = [n for name, n in _definitions(source.body) if name == f"{owner}.{method}"]
    if len(classes) != 1 or len(declarations) != 1:
        return set()
    kernel, = declarations
    args = kernel.args
    if (len(kernel.decorator_list) != 1 or not _attribute(kernel.decorator_list[0], "ti", "kernel")
            or args.vararg or args.kwarg or args.kwonlyargs):
        return set()
    parameters = [*args.posonlyargs, *args.args]
    names = [p.arg for p in parameters]
    body = classes[0].body
    templates = ()
    symbol = kernel_bindings(body).get(method)
    if symbol:
        symbols = {symbol}
    elif kernel_bindings(body, "method_entry").get(method) == target:
        family = reader.section("selection")["function_entries"][target]
        if (not names or family["parameters"] != names or family["receiver"] != names[0]
                or set(family["owners"]) != {identity}):
            return set()
        templates = family["templates"]
        symbols = {case["symbol"] for case in family["owners"][identity]}
        if not symbols:
            return set()
    else:
        return set()
    # Template slots can disappear and shift positional ABI indices. Match
    # every distinct implementation by parameter name before projecting.
    ports = {p.arg: p.annotation.attr for p in parameters[1:]
             if p.arg not in templates and isinstance(p.annotation, ast.Attribute) and p.annotation.attr in _SCALAR_DTYPES
             and _attribute(p.annotation, "ti", p.annotation.attr)}
    if not ports:
        return set()
    # Only the selected interfaces are needed. No admission recipes,
    # unrelated capture lists or numerical units are materialized here.
    for entry in reader._entries(symbols, shared=True).values():
        if entry["definition"] != target:
            return set()
        actual = {a["name"]: a.get("dtype") for a in entry["arguments"]
                  if a["kind"] == "value" and not a.get("element_shape")}
        ports = {name: dtype for name, dtype in ports.items() if actual.get(name) == dtype}
    return set(ports) | {i for i, name in enumerate(names[1:]) if name in ports}


def _changed_scalars(old, new):
    if any(isinstance(a, ast.Starred) for a in new.args) or any(k.arg is None for k in new.keywords):
        return
    pairs = list(enumerate(zip(old.args, new.args)))
    pairs.extend((a.arg, (a.value, b.value)) for a, b in zip(old.keywords, new.keywords) if a.arg == b.arg)
    for position, (left, right) in pairs:
        if (isinstance(left, ast.Constant) and isinstance(right, ast.Constant)
                and type(left.value) is type(right.value) and type(right.value) in (int, float)
                and (type(right.value) is int or math.isfinite(left.value) and math.isfinite(right.value))
                and left.value != right.value):
            yield position, left, right


def projected_kernel_calls(raw, previous, filename, old_syntax):
    """Change only ordinary Host dispatch to entries already present in the published library."""
    source = ast.parse(raw)
    host_root = previous / "host"
    host = ast.parse((host_root / filename).read_bytes())
    local = kernel_bindings(host.body)
    classes = {n.name: kernel_bindings(n.body) for n in host.body if isinstance(n, ast.ClassDef)}
    imported, module_aliases = {}, {}
    for n in host.body:
        if (not isinstance(n, ast.Assign) or len(n.targets) != 1 or not isinstance(n.targets[0], ast.Name)
                or not isinstance(n.value, ast.Call)
                or not all(isinstance(a, ast.Constant) and isinstance(a.value, str) for a in n.value.args)):
            continue
        if _attribute(n.value.func, "_forge_package_runtime", "import_from") and len(n.value.args) == 2:
            imported[n.targets[0].id] = n
        elif _attribute(n.value.func, "_forge_package_runtime", "import_module") and len(n.value.args) == 1:
            module_aliases[n.targets[0].id] = n.value.args[0].value
    external = {}

    def external_symbol(module, member):
        if not all(p.isidentifier() for p in module.split(".")):
            return None
        if module not in external:
            path = host_root.joinpath(*module.split("."))
            file = path.with_suffix(".py")
            if not file.is_file():
                file = path / "__init__.py"
            external[module] = kernel_bindings(ast.parse(file.read_bytes()).body) if file.is_file() else {}
        return external[module].get(member)

    ports = {}
    reader = None
    published = dict(_definitions(host.body))
    names = Counter(name for name, _ in _definitions(source.body))
    import_edges = None
    changed = False
    # A leaf Host script may also keep its call spelled run(x) and switch
    # "from ops import first as run" to another published kernel in ops.
    imports = [s for s in source.body if isinstance(s, ast.ImportFrom) and not s.level and s.module]
    source_names = {a.asname or a.name for s in imports for a in s.names}
    removed = {name: n for name, n in imported.items() if name not in source_names}
    for stmt in imports:
        for alias in stmt.names:
            local_name = alias.asname or alias.name
            binding = imported.get(local_name)
            if binding is None and not alias.asname:
                candidates = [n for name, n in removed.items() if n.value.args[0].value == stmt.module
                              and n.value.args[1].value == name]
                if len(candidates) == 1:
                    binding, = candidates
            if binding is None:
                continue
            old_module, old_member = binding.value.args
            if old_module.value != stmt.module or old_member.value == alias.name:
                continue
            if not all((external_symbol(stmt.module, member) or "").startswith("definition_")
                       for member in (old_member.value, alias.name)):
                return None
            host_functions = [n for n in source.body if isinstance(n, ast.FunctionDef) and not n.decorator_list]
            if any(n not in host_functions and not isinstance(n, (ast.Import, ast.ImportFrom))
                   and not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
                            and isinstance(n.value.value, str)) for n in source.body):
                return None
            uses = {n.func for fn in host_functions for s in fn.body for n in ast.walk(s)
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == local_name}
            if not uses or any(n not in uses for n in ast.walk(source) if isinstance(n, ast.Name) and n.id == local_name):
                return None
            module = ".".join(Path(filename).with_suffix("").parts).removesuffix(".__init__")
            if import_edges is None:
                from ._indexed import build_metadata

                import_edges = build_metadata(previous)["dependencies"]["import_edges"]
            if any(edge["module"] == module and edge["importer"] for edge in import_edges):
                return None
            removed.pop(binding.targets[0].id, None)
            imported[local_name] = binding
            binding.targets[0].id = local_name
            old_member.value, alias.name = alias.name, old_member.value
            changed = True
    for name, fn in _definitions(source.body):
        prior = published.get(name)
        if names[name] != 1 or not prior or fn.decorator_list or prior.decorator_list or ast.dump(prior) == ast.dump(fn):
            continue
        if _project_dimensions(source, host, fn, prior, filename, previous):
            changed = True
            continue
        # Match lexical sites only. A local named like a kernel, a nested
        # function or an overridden template method can have another binding.
        nodes = [node for stmt in fn.body for node in ast.walk(stmt)]
        if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.Match,
                              ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)) for n in nodes):
            continue
        assigned = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))}
        assigned.update(n.name for n in nodes if isinstance(n, ast.ExceptHandler))
        shadowed = assigned | {n.arg for n in ast.walk(fn.args) if isinstance(n, ast.arg)}
        params = [*fn.args.posonlyargs, *fn.args.args]

        def direct(expr):
            if isinstance(expr, ast.Name) and expr.id not in shadowed:
                binding = imported.get(expr.id)
                if binding is not None:
                    module, member = binding.value.args
                    return external_symbol(module.value, member.value)
                return local.get(expr.id)
            if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id not in shadowed:
                if expr.value.id in module_aliases:
                    return external_symbol(module_aliases[expr.value.id], expr.attr)
            if (params and params[0].arg not in assigned and "." in name and isinstance(expr, ast.Attribute)
                    and isinstance(expr.value, ast.Name) and expr.value.id == params[0].arg):
                return classes.get(name.partition(".")[0], {}).get(expr.attr)
            return None

        old_calls = [n for stmt in prior.body for n in ast.walk(stmt) if isinstance(n, ast.Call)]
        new_calls = [n for n in nodes if isinstance(n, ast.Call)]
        if len(new_calls) != len(old_calls):
            continue
        replacements = []
        for old, new in zip(old_calls, new_calls):
            if ast.dump(old.func) != ast.dump(new.func):
                # A family or method_entry may depend on template arguments
                # supplied by this very Host call during Produce.
                if not all((direct(expr) or "").startswith("definition_") for expr in (old.func, new.func)):
                    break
                replacements.append((old, new, "func", old.func, new.func))
            elif ("." in name and not fn.name.startswith("__") and params and params[0].arg not in assigned
                  and isinstance(new.func, ast.Attribute) and _attribute(new.func, params[0].arg, new.func.attr)):
                for position, left, right in _changed_scalars(old, new):
                    key = (name.partition(".")[0], new.func.attr)
                    if key not in ports:
                        if reader is None:
                            from ._indexed import IndexedLibrary

                            reader = IndexedLibrary(previous)
                        module = ".".join(Path(filename).with_suffix("").parts).removesuffix(".__init__")
                        ports[key] = _method_value_ports(source, host, reader, module, *key)
                    if position in ports[key]:
                        replacements.append((left, right, "value", left.value, right.value))
        else:
            if replacements:
                for old, new, attr, original, _ in replacements:
                    setattr(new, attr, original)
                if ast.dump(prior) != ast.dump(fn):
                    return None
                for old, _, attr, _, current in replacements:
                    setattr(old, attr, current)
                changed = True
    if changed and hashlib.sha256(ast.dump(source).encode()).hexdigest() == old_syntax:
        return (ast.unparse(host) + "\n").encode()
    return None


def _project(raw, proof, old_digest, published_digest, host, module, entries, outline):
    functions = ast.parse(raw.decode("utf8")).body
    kernels = _kernels(functions)
    sites = _sites(functions, kernels, ("ti", "Vector"))
    spans = _spans(raw, sites)
    previous = {tuple(row[:-1]): row[-1].encode("ascii") for row in proof}
    if sites.keys() != previous.keys():
        return None
    edits = [(spans[k], v) for k, v in previous.items() if raw[slice(*spans[k])] != v]
    if not edits:
        return None
    with_old_literals = _replace(raw, edits)
    if outline is not None:
        # Numerical edits have their own build actions. Verify the remainder
        # using the same declarations, imports and calls as the scheduler.
        restored = source_bodies(with_old_literals)
        if restored is None or restored[0] != outline:
            return None
    elif hashlib.sha256(with_old_literals).hexdigest() != old_digest or _source_digest(with_old_literals) != published_digest:
        return None
    projected = ast.parse(host.decode("utf8")).body
    bindings = kernel_bindings(projected)
    bound = _sites(projected, bindings, ("_forge_package_runtime", "tensor"))
    offsets = _spans(host, bound)
    replacements = []
    for key, old in previous.items():
        if raw[slice(*spans[key])] == old:
            continue
        _, name, i, width, _ = key
        entry = entries.get(bindings.get(name), {})
        if key not in bound or entry.get("definition") != module + "." + name or i >= len(entry["arguments"]):
            return None
        signature = kernels[name].args
        parameters = [*signature.posonlyargs, *signature.args, *signature.kwonlyargs]
        if [p.arg for p in parameters] != [a["name"] for a in entry["arguments"]]:
            return None
        annotation = parameters[i].annotation
        # A template can yield a scalar-looking ABI in a particular variant.
        # Check that the original declaration actually specified a value port.
        if width:
            if not (isinstance(annotation, ast.Call) and isinstance(annotation.func, ast.Attribute)
                    and annotation.func.attr == "vector" and _attribute(annotation.func.value, "ti", "types")):
                return None
        elif not ((isinstance(annotation, ast.Name) and annotation.id in ("int", "float"))
                  or (isinstance(annotation, ast.Attribute) and annotation.attr in _SCALAR_DTYPES
                      and _attribute(annotation, "ti", annotation.attr))):
            return None
        spec = entry["arguments"][i]
        if width:
            if (spec.get("kind") != "compound" or spec["element"].get("kind") != "tensor"
                    or spec["element"].get("element_shape") != [width]):
                return None
        elif spec.get("kind") != "value" or spec.get("element_shape"):
            return None
        new_value = sites[key].value
        if type(new_value) is not type(bound[key].value) or repr(ast.literal_eval(old.decode())) != repr(bound[key].value):
            return None
        replacements.append((offsets[key], repr(new_value).encode("ascii")))
    return _replace(host, replacements)


def projected_argument_files(previous, root, changes, manifest_digest):
    raw_manifest = (previous / "package.json").read_bytes()
    if hashlib.sha256(raw_manifest).hexdigest() != manifest_digest:
        return None
    from ._indexed import IndexedLibrary, metadata_updates

    document = json.loads(raw_manifest)
    reader = IndexedLibrary(previous, document)
    base = reader.build_metadata()
    base.update(reader.section("host"))
    updates = {}
    for filename, (old_digest, new_digest, proof, outline) in changes.items():
        path = Path(filename)
        module = ".".join(path.with_suffix("").parts).removesuffix(".__init__")
        rel = "host/" + path.as_posix()
        if module not in base["sources"] or rel not in base["files"]:
            return None
        raw = (root / path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != new_digest:
            return None
        dependency = base["dependencies"]["missing_modules"].get(module)
        if "declaration_factories" not in base:
            base["declaration_factories"] = reader.section("resources").get("declaration_factories", ())
        if (module in base.get("host_contexts", {}) or any(row["definition"].rpartition(".")[0] == module
                                                          for row in base.get("declaration_factories", ()))):
            return None
        if proof is None and (any(r.get("module") == module for r in base.get("producer_only", ()))
                              or any(r.get("module") == module for r in base["declaration_factories"])):
            # These records also carry source locations, independent of
            # the import walk. A syntax fingerprint cannot rebind them.
            return None
        if proof is None:
            # FrozenBuildCache compared the complete parsed module. Its published
            # Host projection comes from the same syntax and can be reused as-is.
            base["sources"][module] = _source_digest(raw)
            if dependency is not None:
                if dependency["path"] != path.as_posix():
                    return None
                dependency["sha256"] = new_digest
            continue
        host = (previous / rel).read_bytes()
        if hashlib.sha256(host).hexdigest() != base["files"][rel]:
            return None
        if dependency is not None:
            if dependency != {"path": path.as_posix(), "sha256": old_digest}:
                return None
        elif outline is not None and old_digest != base["sources"][module]:
            return None
        if isinstance(proof, bytes):
            projected = proof
        elif isinstance(proof, dict) and "kernel_order" in proof:
            tree = ast.parse(host)
            for group in proof["kernel_order"]:
                nodes = {name: n for n in tree.body for name in kernel_bindings([n]) if name in group}
                if nodes.keys() != set(group):
                    return None
                ordered = iter(nodes[name] for name in group)
                tree.body = [next(ordered) if n in nodes.values() else n for n in tree.body]
            projected = (ast.unparse(tree) + "\n").encode()
        else:
            # Only the kernel arguments used by this Host file are needed.
            symbols = set(kernel_bindings(ast.parse(host).body).values())
            entries = reader._entries(symbols.intersection(reader._symbols), shared=True)
            projected = _project(raw, proof, old_digest, base["sources"][module], host, module, entries, outline)
        if projected is None:
            return None
        updates[rel] = projected
        base["files"][rel] = hashlib.sha256(projected).hexdigest()
        base["sources"][module] = _source_digest(raw)
        if dependency is not None:
            dependency["sha256"] = new_digest
    updates.update(metadata_updates(document, base, host=bool(updates)))
    return updates
