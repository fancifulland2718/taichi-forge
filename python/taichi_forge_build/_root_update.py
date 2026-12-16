"""Relink the complete contribution of an isolated source root into a unified package."""
import json
import re
import shutil

from taichi_forge_runtime.aot._package_manifest import entry_headers, with_entry_headers


def belongs(name, root):
    return name == root or name.startswith(root + ".")


def independent_root(roots, discovery, changes):
    matches = [r for r in roots if all(belongs(name, r) for name in changes)]
    if len(matches) != 1:
        return None
    root, = matches
    if any(other != root and belongs(other, root) for other in roots):
        return None
    # An importer in another root can instantiate an inherited method or a
    # template with a different receiver. The public root alone cannot see it.
    if any(e["importer"] and belongs(e["module"], root) and not belongs(e["importer"], root)
           for e in discovery["import_edges"]):
        return None
    return root


def isolated_scope(roots, discovery, changes):
    """A package already exported in full can own an independent subtree."""
    exported = set(discovery["roots"])
    prefix = next(iter(changes))
    while prefix:
        # Only a package can absorb an added sibling. Do not turn a single
        # selected file into an implicit export of its whole parent.
        source = discovery["missing_modules"].get(prefix)
        if (prefix in exported and source and source["path"].endswith("/__init__.py")
                and not any(r != prefix and belongs(r, prefix) for r in roots)
                and independent_root([prefix], discovery, changes)):
            return prefix
        prefix = prefix.rpartition(".")[0]
    return independent_root(roots, discovery, changes)


def discover(source, cache, manifest, root):
    from taichi_forge.tools import _host_inventory as inventory
    from taichi_forge.aot._package_preflight_cache import PreflightIndex

    available = {k: v for k, v in inventory.source_inventory(source).items()
                 if k.partition(".")[0] not in {"taichi", "taichi_forge", "taichi_forge_runtime"}}
    prior = manifest["dependencies"]
    roots = prior["roots"]
    if prior["missing_modules"][root]["path"].endswith("/__init__.py"):
        roots = sorted({n for n in roots if not belongs(n, root)} |
                       {n for n in available if belongs(n, root)})
    with PreflightIndex(cache, inventory.__file__) as index:
        report = inventory.audit_source_imports(available, roots=roots, include_type_checking=False,
                                                import_index=index)

    def shared_imports(graph):
        return {row["module"] for row in graph["import_edges"] if row["importer"]
                and belongs(row["importer"], root) and not belongs(row["module"], root)}

    def outside(graph):
        return {name for name in graph["visited"] if not belongs(name, root)}

    if (report["unresolved_local_imports"] or outside(report) != outside(prior)
            or shared_imports(prior) != shared_imports(report)
            or not independent_root([root], report, {root})):
        raise ValueError("Public source boundary changed")
    return report


def _symbols(manifest, owns):
    owned = set()
    for symbol, record in entry_headers(manifest).items():
        flags = {owns(name) for name in record["definitions"]}
        if len(flags) != 1:
            raise ValueError("Shared entry spans the public root")
        if True in flags:
            owned.add(symbol)
    targets = set(owned)
    links = {s: {r["code"]} for s, r in entry_headers(manifest, "entry_bindings").items()}
    for s, row in manifest.get("entry_families", {}).items():
        links[s] = {r["symbol"] for r in row.get("variants", ())} | set(row.get("owner_inputs", {}).values())
    while True:
        more = {s for s, refs in links.items() if refs & targets} - targets
        if not more:
            break
        targets.update(more)
    if any(links[s] - targets for s in links.keys() & targets):
        raise ValueError("Dispatch family spans the public root")
    for key, row in manifest.get("function_entries", {}).items():
        for owner, cases in row["owners"].items():
            if owns(owner) != owns(key) or any((c["symbol"] in targets) != owns(key) for c in cases):
                raise ValueError("Typed callable spans the public root")
    for key, cases in manifest.get("closure_entries", {}).items():
        if any(owns(key) != (case["symbol"] in targets) for case in cases):
            raise ValueError("Closure spans the public root")
    return owned, targets


def _check_shared_tables(manifest, root):
    # These objects are collected by shared context and native storage builders.
    # Their ownership need not coincide with the defining Python module.
    for table in ("device_resources", "native_storage_groups", "host_contexts"):
        if ('"' + root + '.') in json.dumps(manifest.get(table, {})):
            raise ValueError("Public root uses package-wide " + table)


def complete_method_slice(old, part, actions):
    """Ordinary bound kernels with value arguments need no external template caller."""
    import inspect
    import sys

    names = set(actions)
    for name in names:
        module, cls, method = name.rsplit(".", 2)
        owner = getattr(sys.modules.get(module), cls, None)
        wrapper = inspect.getattr_static(owner, method, None)
        primal = getattr(wrapper, "_primal", None)
        if not getattr(wrapper, "_is_classkernel", False) or primal is None or primal.template_slot_locations != [0]:
            return False
    for view in (old, part):
        m = view.manifest
        if names.intersection(m.get("function_entries", {})) or names.intersection(m.get("closure_entries", {})):
            return False
        observed = set()
        for row in m["entries"].values():
            uses = names.intersection(row["definitions"])
            if uses:
                if any(a["kind"] != "value" for a in row["arguments"]):
                    return False
                observed.update(uses)
        if names - observed:
            return False
    return True


def plan(old, root, deps, definitions=None):
    def owns(name):
        return name in definitions if definitions is not None else belongs(name, root)

    removed, targets = _symbols(old.manifest, owns)
    if not removed.issubset(deps["imports"]):
        raise ValueError("Incomplete native imports for public root")
    if any(owns(name) and not removed.issuperset(users) for name, users in deps["users"].items()):
        raise ValueError("A retained declaration calls into the public root")
    if any(owns(name) and any(not owns(deps["missing"][p]) for p in proofs)
           for name, proofs in deps["rejected"].items()):
        raise ValueError("A retained rejection depends on the public root")
    _check_shared_tables(old.manifest, root)
    # Graphs, value layouts, storage accessors and extensions can also name
    # kernels. The entry linker currently owns only ordinary dispatch records.
    tokens = {s.encode() for s in targets}
    entry_indexes = {"__content__", "unified_abi.json", "value_parameters.json", "unified_absent_inputs.json"}
    for n in old.index["members"].keys() - entry_indexes:
        if n.startswith(("component_entries/", "component_entry_blocks/", "component_contracts/", "signatures/")):
            continue
        if tokens.intersection(re.findall(rb"[A-Za-z_][A-Za-z_0-9]*", old.read(n))):
            raise ValueError("Native shared metadata references a replaced entry: " + n)
    return removed, targets


def _replace(old, new, removed, added):
    """Insert new keys in producer order alongside their retained neighbours."""
    fresh = {k: v for k, v in new.items() if k in added}
    if fresh.keys() & (old.keys() - removed):
        raise ValueError("Replacement collides with a retained record")
    anchors = [k for k in fresh if k in old]
    # If *every* key changed, the first retired slot still locates this module.
    first_retired = next((k for k in old if k in removed), None)
    result = {}
    remaining = iter(fresh.items())
    for key, value in old.items():
        if key not in removed:
            result[key] = value
        elif key in fresh:
            for name, row in remaining:
                result[name] = row
                if name == key:
                    break
            if key == anchors[-1]:
                result.update(remaining)
        elif not anchors and key == first_retired:
            result.update(remaining)
    result.update(remaining)
    return result


def _replace_method_entries(before, after, removed, added):
    # Subclasses can share code, but the producer inserts each unique entry
    # at the first concrete method that emitted it. Other methods may lie
    # between that subclass and its base in the package.
    def groups(table, selected):
        result = {}
        for key in selected:
            result.setdefault(table[key]["definition"], set()).add(key)
        return result

    old_groups, new_groups = groups(before, removed), groups(after, added)
    if new_groups.keys() - old_groups.keys():
        raise ValueError("New concrete receiver needs public-root ordering")
    result = before
    for definition, keys in old_groups.items():
        result = _replace(result, after, keys, new_groups.get(definition, set()))
    return result


def link(old, part, root, report, ownership, deps, current_deps, out, definitions=None):
    from ._unified_relink import _native_metadata, _write_entries, write_linked_manifest

    prior, new = old.manifest, part.manifest

    def owns(name):
        return name in definitions if definitions is not None else belongs(name, root)

    removed, old_targets = ownership
    added, new_targets = _symbols(new, owns)
    if new["entries"].keys() != added or not added.issubset(current_deps["imports"]):
        raise ValueError("Incomplete numerical root records")
    m = dict(dependencies=report, version=max(prior["version"], new["version"]))
    for table in ("entries", "entry_families", "entry_bindings"):
        if table in prior or table in new:
            before, after = entry_headers(prior, table), new.get(table, {})
            if definitions is None:
                m[table] = _replace(before, after, old_targets, new_targets)
            elif table == "entries":
                m[table] = _replace_method_entries(before, after, removed, added)
            else:
                # Keep each receiver's registration at its original position.
                # The replacement table has the producer's declaration order.
                selected = before.keys() & old_targets
                retained = before.keys() - selected
                if not retained:
                    m[table] = after
                    continue
                if not after:
                    m[table] = {k: v for k, v in before.items() if k in retained}
                else:
                    if len(selected) != len(after) or retained & after.keys():
                        raise ValueError("Dispatch registration changed outside existing slots")
                    records = iter(after.items())
                    m[table] = dict(next(records) if k in selected else (k, v) for k, v in before.items())
            m[table] = with_entry_headers(prior.get(table), m[table])
    for table in ("sources", "owners", "field_groups", "function_entries", "closure_entries", "input_families",
                  "target_selections", "preparation_owners", "construction_owners"):
        if table in prior or table in new:
            before, after = prior.get(table, {}), new.get(table, {})
            if definitions is None:
                m[table] = _replace(before, after, set(filter(owns, before)), set(filter(owns, after)))
            elif table == "sources":
                m[table] = {**before, **after}
            else:
                # A kernel body owns its dispatch and captures. The selected
                # producer sees only a subset of the unchanged declarations.
                if any(before.get(k) != v for k, v in after.items()):
                    raise ValueError("Changed declaration outside method family: " + table)
                m[table] = before
    for table in ("jit_dependency_modules", "owner_templates", "error_interfaces", "producer_only", "declaration_factories"):
        if table in prior or table in new:
            if definitions is not None:
                before = prior.get(table, [])
                if any(v not in before for v in new.get(table, ())):
                    raise ValueError("Changed declaration outside method family: " + table)
                m[table] = before
                continue
            # Both producer loops visit modules in sorted module order. Preserve
            # the original order of declarations *within* the contributing module.
            module = (lambda row: row.get("module") or row["definition"]) if table in ("declaration_factories", "producer_only") else (lambda name: name)
            before = [r for r in prior.get(table, ()) if not owns(module(r))]
            after = [r for r in new.get(table, ()) if owns(module(r))]
            # A package subtree is contiguous in source order.
            old_rows = prior.get(table, ())
            pos = next((i for i, r in enumerate(old_rows) if owns(module(r))), None)
            if pos is None:
                pos = next((i for i, r in enumerate(before) if module(r) > root), len(before))
            m[table] = before[:pos] + after + before[pos:]
    _check_shared_tables(new, root)
    for table in ("device_resources", "native_storage_groups", "host_contexts"):
        for key, value in new.get(table, {}).items():
            shared = prior.get(table, {}).get(key)
            if table == "host_contexts" and value.get("application_module") and shared is not None:
                # The full Host module already ships. This producer visited only
                # its callers inside the selected root, so it can request fewer
                # of the same module's declarations.
                if set(value["definitions"]).issubset(shared["definitions"]):
                    value = dict(value, definitions=shared["definitions"])
            if value != shared:
                raise ValueError("Changed shared " + table)
    supported = {"version", "kind", "artifact_format", "target", "target_capabilities", "module_root", "module_roots",
                 "discovery", "entry_module", "dependencies", "application_modules", "files", "runtime_requirements",
                 "device_resources", "native_storage_groups", "host_contexts"}
    if (prior.keys() | new.keys()) - supported - m.keys():
        raise ValueError("Unknown package metadata ownership")
    m = dict(prior, **m)
    for name in ("function_entries", "entry_bindings", "jit_dependency_modules"):
        if name in m and not m[name]:
            del m[name]

    paths = {"host/" + row["path"] for name, row in report["missing_modules"].items()
             if (name in new["sources"] if definitions is not None else owns(name))}
    retired = paths
    if definitions is None:
        retired = {"host/" + row["path"] for name, row in prior["dependencies"]["missing_modules"].items()
                   if owns(name)}
        m["application_modules"] = report["visited"]
    m["files"] = _replace(prior["files"], new["files"], retired, paths)
    if not paths.issubset(m["files"]) or any(prior["files"].get(p) != digest for p, digest in new["files"].items() if p not in paths):
        raise ValueError("Changed shared Host file or asset")
    for path in m["files"]:
        parent = part.path if path in paths else old.path
        src, dst = parent / path, out / path
        if not src.resolve().is_relative_to(parent.resolve()) or not dst.resolve().is_relative_to(out.resolve()):
            raise ValueError("Out-of-tree package member")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)

    roots = dict(sorted(_replace(old.index["entries"], part.index["entries"], removed, added).items()))
    if any(old.index["entries"].get(k) != v for k, v in part.index["entries"].items() if k not in added):
        raise ValueError("Changed shared native entry")

    def abi(view):
        return {r["key"]: r["value"] for r in json.loads(view.read("unified_abi.json"))}

    a, b = abi(old), abi(part)
    signatures = [dict(key=k, value=v) for k, v in sorted(_replace(a, b, removed, added).items())]

    def content(view):
        return view.read("__content__").decode().splitlines()

    lines = sorted({s for s in content(old) if s.partition(":")[2] not in removed} |
                   {s for s in content(part) if s.partition(":")[2] in added})
    entry_records = ("component_entries/", "component_entry_blocks/", "component_contracts/", "signatures/")
    entry_tables = {"value_parameters.json", "unified_absent_inputs.json"}
    for name, key in part.index["members"].items():
        if name in entry_tables or name in ("unified_abi.json", "__content__") or name.startswith(entry_records):
            continue
        if key != old.index["members"].get(name):
            raise ValueError("Changed shared native table " + name)

    def metadata(name):
        if name == "__content__":
            return "\n".join(lines).encode()
        if name in entry_tables:
            return _native_metadata(name, old, part, {}, (), added, retired=removed)
        return None

    _write_entries(old, part, roots, m, removed, added, signatures,
                   metadata, deps, current_deps, out / "code.tcm",
                   extra_tables=entry_tables.intersection(part.index["members"]))
    return write_linked_manifest(old.document, m, out), removed
