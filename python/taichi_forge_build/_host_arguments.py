"""Update literal inputs to already bound Host calls in a frozen unified export."""
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from ._kernel_edits import _SCALAR_DTYPES, source_bodies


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
    bindings = {n.targets[0].id: n.value.args[0].value for n in projected if isinstance(n, ast.Assign)
                and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Call)
                and _attribute(n.value.func, "_forge_package_runtime", "entry") and len(n.value.args) == 1
                and isinstance(n.value.args[0], ast.Constant)}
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
    document = json.loads(raw_manifest)
    base = document["base"]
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
        if proof is None:
            # FrozenBuildCache compared the complete parsed module. Its published
            # Host projection comes from the same syntax and can be reused as-is.
            base["sources"][module] = _source_digest(raw)
            if dependency is not None:
                if dependency["path"] != path.as_posix():
                    return None
                dependency["sha256"] = new_digest
            continue
        if (module in base.get("host_contexts", {}) or any(row["definition"].rpartition(".")[0] == module
                                                          for row in base.get("declaration_factories", ()))):
            return None
        host = (previous / rel).read_bytes()
        if hashlib.sha256(host).hexdigest() != base["files"][rel]:
            return None
        if dependency is not None:
            if dependency != {"path": path.as_posix(), "sha256": old_digest}:
                return None
        elif outline is not None and old_digest != base["sources"][module]:
            return None
        projected = _project(raw, proof, old_digest, base["sources"][module], host, module, base["entries"], outline)
        if projected is None:
            return None
        updates[rel] = projected
        base["files"][rel] = hashlib.sha256(projected).hexdigest()
        base["sources"][module] = _source_digest(raw)
        if dependency is not None:
            dependency["sha256"] = new_digest
    updates["package.json"] = json.dumps(document, separators=(",", ":")).encode()
    return updates
