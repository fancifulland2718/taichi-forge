"""Read-only static import audit for an explicit source-hidden host inventory.

Run as a producer script without importing the DSL or application. Findings are
review candidates, not a proof of dynamic reachability or an automatic manifest.
"""

import argparse
import ast
import codecs
from collections import deque
import hashlib
import importlib.util
from io import BytesIO
import json
from pathlib import Path
from tokenize import detect_encoding

if __package__:
    from ._host_build import read_spec
else:
    from _host_build import read_spec


def source_inventory(source_root):
    """Inventory canonical local modules without executing their source."""
    candidate_root = Path(source_root).resolve()
    if not candidate_root.is_dir():
        raise ValueError(f"Missing candidate source root: {candidate_root}")
    candidates = {}
    for path in sorted(candidate_root.rglob("*.py")):
        relative = path.relative_to(candidate_root)
        if not path.resolve().is_relative_to(candidate_root):
            raise ValueError(f"Out-of-root candidate source: {relative}")
        parts = relative.with_suffix("").parts
        package = parts[-1] == "__init__"
        name = ".".join(parts[:-1] if package else parts)
        if not name or not all(part.isidentifier() for part in name.split(".")):
            continue
        if name in candidates:
            raise ValueError(f"Ambiguous module/package candidate: {name}")
        # Exact filename spelling matters even on case-insensitive filesystems:
        # a class named Coupler does not identify a file named coupler.py.
        candidates[name] = dict(source=str(path), relative=relative.as_posix(), package=package)
    return candidates


def audit_imports(filename, *, source_root=None, roots=()):
    frozen_root, selected, aliases, _ = read_spec(filename)
    candidates = source_inventory(source_root if source_root is not None else frozen_root)
    return audit_source_imports(dict(candidates, **selected), roots=roots, selected=selected, aliases=aliases)


def _inactive_type_checking_suites(tree):
    """Skip only proven stdlib TYPE_CHECKING arms, retaining ordinary branches.

    Any rebinding (including a nested argument) makes the name conservative.
    This is import selection, not a general Python constant evaluator.
    """
    if not any(
        isinstance(s, ast.ImportFrom) and s.level == 0 and s.module == 'typing'
        and any(a.name == 'TYPE_CHECKING' for a in s.names)
        or isinstance(s, ast.Import) and any(a.name == 'typing' for a in s.names)
        for s in tree.body
    ):
        return {}
    nodes = tuple(ast.walk(tree))
    bindings = {}
    for node in nodes:
        names = []
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [(a.asname or (a.name.split('.')[0] if isinstance(node, ast.Import) else a.name), a)
                     for a in node.names]
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names = [(node.id, node)]
        elif isinstance(node, ast.arg):
            names = [(node.arg, node)]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [(node.name, node)]
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            names = [(node.name, node)]
        elif isinstance(node, ast.MatchMapping) and node.rest:
            names = [(node.rest, node)]
        for name, site in names:
            bindings.setdefault(name, []).append(site)
    constants, modules = {}, {}
    mutated_attribute = any(isinstance(n, ast.Attribute) and n.attr == 'TYPE_CHECKING'
                            and isinstance(n.ctx, (ast.Store, ast.Del)) for n in nodes)
    if '*' not in bindings and not mutated_attribute:
        for statement in tree.body:
            if not isinstance(statement, (ast.Import, ast.ImportFrom)):
                continue
            for alias in statement.names:
                name = alias.asname or alias.name
                if bindings.get(name) != [alias]:
                    continue
                if (isinstance(statement, ast.ImportFrom) and statement.level == 0
                        and statement.module == 'typing' and alias.name == 'TYPE_CHECKING'):
                    constants[name] = statement.lineno
                elif isinstance(statement, ast.Import) and alias.name == 'typing':
                    modules[name] = statement.lineno
    inactive = {}
    for node in nodes:
        if isinstance(node, ast.If):
            test, negated = node.test, False
            if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
                test, negated = test.operand, True
            line = None
            if isinstance(test, ast.Name):
                line = constants.get(test.id)
            elif (isinstance(test, ast.Attribute) and test.attr == 'TYPE_CHECKING'
                  and isinstance(test.value, ast.Name)):
                line = modules.get(test.value.id)
            if line is not None and line < node.lineno:
                inactive[node] = "orelse" if negated else "body"
    return inactive


def _runtime_import_nodes(tree):
    inactive = _inactive_type_checking_suites(tree)
    if not inactive:
        yield from ast.walk(tree)
        return
    pending = [tree]
    while pending:
        node = pending.pop()
        yield node
        if node in inactive:
            pending.extend(reversed([node.test, *(node.body if inactive[node] == "orelse" else node.orelse)]))
        else:
            pending.extend(reversed(list(ast.iter_child_nodes(node))))


def _lazy_facade_body(tree):
    """A passive package's PEP 562 exports run on explicit member access."""
    getter = None
    for statement in tree.body:
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
            continue
        if isinstance(statement, ast.Assign) and all(isinstance(t, ast.Name) for t in statement.targets):
            try:
                ast.literal_eval(statement.value)
            except (ValueError, TypeError):
                return set()
            continue
        if (isinstance(statement, ast.FunctionDef) and not statement.decorator_list
                and statement.name in ("__dir__", "__getattr__")):
            if statement.name == "__getattr__":
                getter = statement
            continue
        return set()
    return {node for statement in getter.body for node in ast.walk(statement)} if getter else set()


def _import_requests(tree, name, package, *, initializer, runtime_only):
    """Syntax only. A from-import can acquire a local child on a later build."""
    deferred = _lazy_facade_body(tree) if initializer else ()
    nodes = tuple(_runtime_import_nodes(tree) if runtime_only else ast.walk(tree))
    dynamic_names, importlib_names = {"__import__"}, set()
    for node in nodes:
        if isinstance(node, ast.ImportFrom) and node.module == "importlib":
            dynamic_names.update(a.asname or a.name for a in node.names if a.name == "import_module")
        if isinstance(node, ast.Import):
            importlib_names.update(a.asname or "importlib" for a in node.names
                                   if a.name == "importlib" or (a.name.startswith("importlib.") and not a.asname))

    requests = []
    for node in nodes:
        if not isinstance(node, (ast.Import, ast.ImportFrom, ast.Call)):
            continue
        lazy, line = node in deferred, node.lineno
        if isinstance(node, ast.Import):
            for entry in node.names:
                requests.append(("import", entry.name, line, lazy))
                if not entry.asname:
                    parent = entry.name.rpartition(".")[0]
                    while parent:
                        requests.append(("import_parent", parent, line, lazy))
                        parent = parent.rpartition(".")[0]
        elif isinstance(node, ast.ImportFrom):
            if node.level and package is None:
                requests.append(("relative", "." * node.level + (node.module or ""), line, lazy))
                continue
            base = (importlib.util.resolve_name("." * node.level + (node.module or ""), package)
                    if node.level else node.module)
            if base and base != "__future__":
                requests.append(("from", base, line, lazy))
                for entry in node.names:
                    if entry.name == "*":
                        requests.append(("wildcard", base, line, lazy))
                    else:
                        requests.append(("from_member", base + "." + entry.name, line, lazy))
        else:
            called = node.func
            if not (isinstance(called, ast.Name) and called.id in dynamic_names or
                    isinstance(called, ast.Attribute) and called.attr == "import_module"
                    and isinstance(called.value, ast.Name) and called.value.id in importlib_names):
                continue
            requests.append(("dynamic", None, line, lazy))
            if not (node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
                continue
            target = node.args[0].value
            if target.startswith("."):
                if package is None:
                    continue
                anchor = (node.args[1] if len(node.args) > 1 else
                          next((k.value for k in node.keywords if k.arg == "package"), None))
                if isinstance(anchor, ast.Name) and anchor.id in ("__name__", "__package__"):
                    target = importlib.util.resolve_name(target, name if anchor.id == "__name__" else package)
                elif isinstance(anchor, ast.Constant) and isinstance(anchor.value, str):
                    target = importlib.util.resolve_name(target, anchor.value)
                else:
                    continue
            requests.append(("literal_dynamic", target, line, lazy))
    return requests


def audit_source_imports(available, *, roots=(), selected=None, aliases=None, include_type_checking=True,
                         source_snapshots=None, import_index=None):
    """Shared static dependency walk for audits and definition package exports."""
    selected, aliases = selected or {}, aliases or {}
    local_roots = {name.split(".")[0] for name in available} | {name.split(".")[0] for name in aliases}
    namespace_prefixes = set()
    for name in available:
        parent = name.rpartition(".")[0]
        while parent:
            namespace_prefixes.add(parent)
            parent = parent.rpartition(".")[0]
    alias_names = sorted(aliases, key=len, reverse=True)

    def resolve(name):
        for alias in alias_names:
            if name == alias or name.startswith(alias + "."):
                contract = aliases[alias]
                return contract["target"] + name[len(alias) :], contract["registered_by"]
        return name, None

    roots = tuple(sorted(set(roots or selected)))
    for name in roots:
        target, _ = resolve(name)
        if target not in available:
            raise ValueError(f"Audit root is not an inventoried local module: {name}")
    pending = deque((name, None, 0, "root") for name in roots)
    lazy_facades = {}
    seen, edges, external, unresolved, dynamic, wildcard = set(), [], set(), [], [], []
    missing = {}
    while pending:
        requested, importer, line, kind = pending.popleft()
        name, registrar = resolve(requested)
        if registrar is not None:
            pending.append((registrar, importer, line, "alias_registrar"))
        if name not in available:
            if name.split(".")[0] in local_roots:
                # A namespace package has no initializer to compile.
                if name not in namespace_prefixes:
                    unresolved.append(dict(module=name, importer=importer, line=line))
            else:
                external.add(name)
            continue
        edges.append(dict(module=name, requested=requested, importer=importer, line=line, kind=kind))
        if kind != "package_initializer" and name in lazy_facades:
            pending.extend(lazy_facades.pop(name))
        if name in seen:
            continue
        seen.add(name)
        item = available[name]
        data = Path(item["source"]).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if name not in selected:
            missing[name] = dict(path=item["relative"], sha256=digest)
        parent = name.rpartition(".")[0]
        while parent:
            if parent in available and available[parent]["package"]:
                pending.append((parent, name, 0, "package_initializer"))
            parent = parent.rpartition(".")[0]
        package = name if item["package"] else name.rpartition(".")[0]
        # A caller requesting source snapshots consumes the tree in its
        # declaration pass. Import-only discovery needs it only on a miss.
        tree = None
        if source_snapshots is not None:
            tree = ast.parse(data, filename=item["source"])
            # The package compiler reads UTF-8 with universal newlines. A
            # Python encoding cookie can select another codec for the import
            # walk; in that case the compiler must parse its own text.
            encoding, _ = detect_encoding(BytesIO(data).readline)
            text = data.decode("utf8").replace("\r\n", "\n").replace("\r", "\n")
            source_snapshots[name] = text, tree if codecs.lookup(encoding).name in ("utf-8", "utf-8-sig") else None
        runtime_only = not include_type_checking and 'typing' not in local_roots

        def scan():
            syntax = tree if tree is not None else ast.parse(data, filename=item["source"])
            return _import_requests(syntax, name, package, initializer=item["package"], runtime_only=runtime_only)

        requests = (scan() if import_index is None else
                    import_index.query("imports/" + name, f"{digest}/{item['package']}/{runtime_only}", scan))
        for operation, target, line, lazy in requests:
            if operation == "wildcard":
                wildcard.append(dict(module=name, line=line, imported=target))
                continue
            if operation == "dynamic":
                dynamic.append(dict(module=name, line=line))
                continue
            if operation == "from_member" and resolve(target)[0] not in available:
                continue
            if operation == "import_parent":
                if include_type_checking or target not in available:
                    continue
                operation = "import"
            if lazy and not include_type_checking and kind == "package_initializer":
                queue = lazy_facades.setdefault(name, [])
            else:
                queue = pending
            queue.append((target, name, line, operation))
    return dict(
        version=1,
        coverage=("Static syntax only; optional branches may over-report and dynamic imports may be missed."
                  + (" Proven stdlib TYPE_CHECKING arms are excluded." if not include_type_checking else "")),
        roots=list(roots),
        local_roots=sorted(local_roots),
        visited=sorted(seen),
        missing_modules=dict(sorted(missing.items())),
        unresolved_local_imports=unresolved,
        external_imports=sorted(external),
        import_edges=edges,
        dynamic_import_sites=dynamic,
        wildcard_import_sites=wildcard,
    )


def audit_public_imports(consumers, exports, *, retained=(), host_modules=()):
    """Compare absolute consumer imports with one explicit pure AOT distribution.

    Inspect only the consumer files. Imports inside a projected Host module
    use its private closure and must not become public requirements.
    """
    parents = set()
    names = {}
    for public, source in exports.items():
        names.setdefault(source, []).append(public)
        parent = public.rpartition(".")[0]
        while parent:
            parents.add(parent)
            parent = parent.rpartition(".")[0]
    namespaces = parents.difference(exports)
    claimed = {name.partition(".")[0] for name in exports}
    retained, host_modules = set(retained), set(host_modules)
    sites, blocked, review = [], [], []
    for path in consumers:
        tree = ast.parse(Path(path).read_bytes(), filename=str(path))
        requests = _import_requests(tree, None, None, initializer=False,
                                    runtime_only="typing" not in claimed | host_modules)
        for operation, target, line, _ in requests:
            site = dict(file=str(path), line=line, kind=operation, requested=target)
            if operation == "import_parent":
                continue
            if operation in ("dynamic", "relative", "wildcard"):
                review.append(site)
                continue
            if operation == "from_member":
                parent, _, member = target.rpartition(".")
                # Only a synthetic namespace resolves members exclusively
                # as public children. A real module can provide attributes,
                # re-exports and lazy values even without a child route.
                if parent not in namespaces or member.startswith("__"):
                    if parent in exports or parent in namespaces:
                        review.append(site)
                    continue
            site.update(host_file=target in host_modules, retained=target in retained)
            if target in exports:
                site.update(owner="distribution", source=exports[target])
            elif target in namespaces:
                site.update(owner="namespace")
            elif target.partition(".")[0] in claimed:
                site.update(owner="blocked", aliases=sorted(names.get(target, ())))
                blocked.append(site)
                continue
            else:
                # Normal Python import resolution is outside this audit.
                site.update(owner="python")
            sites.append(site)
    return dict(coverage="One explicit pure AOT distribution. Static consumer sites only. "
                         "Optional branches may not run. Check attributes, dynamic imports and Python paths separately.",
                imports=sites, blocked=blocked, review=review)


def _audit_release(spec, directory, consumers):
    from taichi_forge_runtime.aot import open_indexed_library

    library = open_indexed_library(directory)
    base = library.discovery_manifest(library.document["targets"][0])
    contract = base.get("distribution")
    if not contract or contract["visibility"] != "explicit":
        raise ValueError("Expected an explicit indexed distribution")
    _, modules, _, _ = read_spec(spec)
    return audit_public_imports(consumers, contract["exports"], retained=base["application_modules"],
                                host_modules=modules)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--source-root", help="Complete candidate source tree; selected modules use frozen spec bytes")
    parser.add_argument(
        "--root", action="append", default=[], help="Public entry module; default: all selected modules"
    )
    parser.add_argument(
        "--fail-on-missing", action="store_true", help="Return 1 for missing or unresolved local imports"
    )
    parser.add_argument("--library", help="Check consumers against one explicit indexed AOT distribution")
    parser.add_argument("--consumer", action="append", help="Python client file to inspect without running it")
    args = parser.parse_args(argv)
    if args.library or args.consumer:
        if not (args.library and args.consumer) or args.root or args.source_root:
            parser.error("Use --library and --consumer together without --root or --source-root")
        report = _audit_release(args.spec, args.library, args.consumer)
        print(json.dumps(report, indent=2, ensure_ascii=True))
        return int(args.fail_on_missing and bool(report["blocked"]))
    report = audit_imports(args.spec, source_root=args.source_root, roots=args.root)
    print(json.dumps(report, indent=2, ensure_ascii=True))
    return int(args.fail_on_missing and bool(report["missing_modules"] or report["unresolved_local_imports"]))


if __name__ == "__main__":
    raise SystemExit(main())
