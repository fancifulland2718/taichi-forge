"""Replay resolved owner declarations for formula-only edits in a frozen package.

A receipt already establishes that the source tree, compiler and Host declarations
are unchanged except for the edited device bodies. Keep only source-derived data
in the producer cache. No live owner, Python callable or device state is saved.
"""
import ast
import base64
import hashlib
import importlib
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


def _bindings(node):
    # Local arithmetic may change. Keep the resource reads, writes, callees,
    # static tests and type annotations visible to declaration resolution.
    args = ast.dump(node.args)

    def reads(n):
        if isinstance(n, (ast.Attribute, ast.Call, ast.Import, ast.ImportFrom)):
            yield ast.dump(n)
        else:
            for child in ast.iter_child_nodes(n):
                yield from reads(child)

    items = list(reads(node))
    return hashlib.sha256(json.dumps([args, items]).encode()).hexdigest()


def record_sources(sources, hosts, function_inputs, factory_calls):
    """Index resolved schemas before the numerical pass projects or consumes them."""
    records = {}
    origins = {id(d["node"]): (name, d["name"]) for name, *_, definitions in sources
               for d in definitions if not d.get("inherited")}
    for order, (name, _, relative, _, tree, _, schemas, definitions) in enumerate(sources):
        if not schemas and not definitions:
            continue
        dependencies = set()
        inherited = []
        bindings = {}
        for d in definitions:
            if d.get("inherited"):
                origin = origins.get(id(d["node"]))
                if origin is None:
                    break
                dependencies.add(origin[0])
                inherited.append((d["owner"], *origin))
            elif d["kind"] == "kernel" and not d.get("free_template") and not d.get("closure_definition"):
                bindings[d["name"]] = _bindings(d["node"])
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
            if getattr(tree, "_package_owner_contexts", None):
                record["contexts"] = tree._package_owner_contexts
            if name in hosts and not any(function_inputs.get(name + "." + k) or factory_calls.get(name + "." + k)
                                         for k in schemas):
                host, version, only, requirements = hosts[name]
                if not host.uses_algorithms and not record.get("contexts"):
                    record["host"] = [host.names, host.offsets, version, only, requirements]
            records[name] = record
    return records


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


def select(records, modules, kernels, source_root, manifest):
    """Follow only the owners needed to build the selected implementations."""
    from taichi_forge_build._kernel_edits import _definitions
    from taichi_forge_build._unified_relink import source_module

    if not records or any("host" not in records.get(m, {}) for m in modules):
        return None
    selected = owner_sources(records, modules)
    if not selected:
        return None
    parsed = {}
    for kernel in kernels:
        name = source_module(manifest, kernel)
        if name not in selected:
            return None
        key = kernel[len(name) + 1:]
        record = selected[name]
        if name not in parsed:
            tree = ast.parse((source_root / record["path"]).read_bytes())
            parsed[name] = dict(_definitions(tree.body))
        node = parsed[name].get(key)
        if node is None or _bindings(node) != record["bindings"].get(key):
            return None
    missing = manifest["dependencies"]["missing_modules"]
    return dict(sources=selected, missing={k: missing[k] for k in modules if k in missing})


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
    from ._package import _analyze
    from ._package_contexts import HostContexts

    files, namespaces, discovery, modules, imported, arch, roots, _ = inputs
    sources, local = [], {}
    for name, path, relative, text in files:
        record = replay["sources"][name]
        tree, kind, _, definitions = _analyze(name, text, vars(imported[name]), None,
                                              defer_owners=True, build_cache=cache)
        local[name] = {d["name"]: d for d in definitions}
        if "contexts" in record:
            tree._package_owner_contexts = record["contexts"]
        schemas = json.loads(zlib.decompress(base64.b64decode(record["schemas"])), object_hook=_decode)
        sources.append((name, path, relative, text, tree, kind, schemas, definitions))
    for name, *_, definitions in sources:
        for owner, module, original in replay["sources"][name]["inherited"]:
            base = local[module][original]
            definitions.append(dict(base, owner=owner, name=owner + "." + base["node"].name,
                                    inherited=True, requires_owner=False))
    return sources, namespaces, discovery, modules, imported, HostContexts(imported), {}, {}, arch, roots
