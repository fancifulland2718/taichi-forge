"""Relink a source subtree or a closed set of existing modules into a unified package."""
import ast
import json
import re
import shutil

from taichi_forge_runtime.aot._package_manifest import entry_headers, with_entry_headers


def belongs(name, root):
    if isinstance(root, list):
        return any(name == module or name.startswith(module + ".") for module in root)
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
    """Prefer a self-contained subtree, otherwise check the actual compiled users."""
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
    root = independent_root(roots, discovery, changes)
    if root:
        return root
    # A shared Python import need not be a compiled dependency. Existing
    # leaf modules can be replaced together if the capture graph is closed.
    files = discovery["missing_modules"]
    if all(m in files and not files[m]["path"].endswith("/__init__.py") for m in changes):
        return sorted(changes)


def module_scope(source, discovery, changed):
    """Include readers of imported constants and bases absent from device call records."""
    # Import edges already identify the source line. Only inspect importers on
    # the affected path. Host-only calls will resolve against the new Host file.
    incoming = {}
    for edge in discovery["import_edges"]:
        if edge["importer"] and edge["kind"] != "package_initializer":
            incoming.setdefault(edge["module"], []).append((edge["importer"], edge["line"]))

    def bindings(module):
        tree = ast.parse((source / discovery["missing_modules"][module]["path"]).read_bytes())
        imports, reads = {}, set()
        pending = [tree]
        while pending:
            node = pending.pop()
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imports[node.lineno] = node
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                reads.add(node.id)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.decorator_list:
                continue
            pending.extend(ast.iter_child_nodes(node))
        return imports, reads

    modules = set(changed)
    pending = [(m, None) for m in changed]
    visited, facts = set(), {}
    while pending:
        module, member = pending.pop()
        if (module, member) in visited:
            continue
        visited.add((module, member))
        for caller, line in incoming.get(module, ()):
            if caller in modules:
                continue
            if caller not in facts:
                facts[caller] = bindings(caller)
            imports, reads = facts[caller]
            stmt = imports.get(line)
            if stmt is None:
                continue
            for alias in stmt.names:
                if isinstance(stmt, ast.ImportFrom) and member and alias.name not in (member, "*"):
                    continue
                name = alias.asname or alias.name.partition(".")[0]
                if name == "*" or name in reads:
                    if discovery["missing_modules"][caller]["path"].endswith("/__init__.py"):
                        raise ValueError("Changed declaration consumed by a package initializer")
                    modules.add(caller)
                    pending.append((caller, None))
                    break
                # An otherwise unused import can re-export the same binding.
                pending.append((caller, name))
    return sorted(modules)


def discover(source, cache, manifest, root):
    from taichi_forge.tools import _host_inventory as inventory
    from taichi_forge.aot._package_export.compilation.preflight_cache import PreflightIndex

    available = {k: v for k, v in inventory.source_inventory(source).items()
                 if k.partition(".")[0] not in {"taichi", "taichi_forge", "taichi_forge_runtime"}}
    prior = manifest["dependencies"]
    roots = prior["roots"]
    if isinstance(root, str) and prior["missing_modules"][root]["path"].endswith("/__init__.py"):
        roots = sorted({n for n in roots if not belongs(n, root)} |
                       {n for n in available if belongs(n, root)})
    with PreflightIndex(cache, inventory.__file__) as index:
        report = inventory.audit_source_imports(available, roots=roots, include_type_checking=False,
                                                import_index=index)

    if isinstance(root, list):
        if report["unresolved_local_imports"] or set(report["visited"]) != set(prior["visited"]):
            raise ValueError("Changed shared module inventory")
        return report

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


def _empty_family_targets(manifest, owns, package):
    """Recover edge-free dispatch ownership from the registrations that use it."""
    families = manifest.get("entry_families", {})
    empty = {s for s, row in families.items() if row.get("variants") == []}
    if not empty:
        return set()
    # An input dispatch can group several concrete receivers. Its registration
    # and every receiver of an empty case must agree about the cut.
    parents = {s: row["owner_inputs"] for s, row in families.items()
               if empty.intersection(row.get("owner_inputs", {}).values())}
    claims = {s: set() for s in empty.union(parents)}
    for key, row in manifest.get("function_entries", {}).items():
        for owner, cases in row["owners"].items():
            for case in cases:
                if case["symbol"] in claims:
                    claims[case["symbol"]].update((owns(key), owns(owner)))
    for key, cases in manifest.get("closure_entries", {}).items():
        for case in cases:
            if case["symbol"] in claims:
                claims[case["symbol"]].update((owns(key), owns(case["owner_type"])))

    if package is not None:
        # Ordinary (non-template) methods are registered only in the Host
        # projection. Read the generated bindings without importing user code.
        from ._host_arguments import kernel_bindings

        tokens = {s.encode() for s in claims}
        for module, row in manifest["dependencies"]["missing_modules"].items():
            path = package / "host" / row["path"]
            if not path.resolve().is_relative_to(package.resolve()):
                raise ValueError("Out-of-tree Host registration")
            if path.suffix != ".py" or not path.is_file():
                continue
            data = path.read_bytes()
            if not tokens.intersection(re.findall(rb"(?:family|inputs)_[0-9a-f]+", data)):
                continue
            tree = ast.parse(data)
            scopes = [(module, tree.body)]
            scopes.extend((module + "." + n.name, n.body) for n in tree.body if isinstance(n, ast.ClassDef))
            for prefix, body in scopes:
                for name, symbol in kernel_bindings(body).items():
                    if symbol in claims:
                        claims[symbol].add(owns(prefix + "." + name))

    for parent, receivers in parents.items():
        for owner, symbol in receivers.items():
            if symbol in empty:
                claims[symbol].update(claims[parent])
                claims[symbol].add(owns(owner))
    if any(len(flags) != 1 for flags in claims.values()):
        raise ValueError("Ambiguous or shared empty dispatch family")
    return {s for s in empty if True in claims[s]}


def _symbols(manifest, owns, package=None):
    owned = set()
    for symbol, record in entry_headers(manifest).items():
        flags = {owns(name) for name in record["definitions"]}
        if len(flags) != 1:
            raise ValueError("Shared entry spans the public root")
        if True in flags:
            owned.add(symbol)
    # An empty family has no compiled code. Replace its registration and
    # incoming dispatch edges, never add it to the native import inventory.
    targets = owned | _empty_family_targets(manifest, owns, package)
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


def _named_layouts(data):
    """Resolve package-local type numbers before comparing named ndarray layouts."""
    doc = json.loads(data)
    if (not isinstance(doc, dict) or doc.keys() != {"version", "types", "layouts"} or doc["version"] != 1
            or not isinstance(doc["types"], list) or not isinstance(doc["layouts"], list)):
        raise ValueError("Unsupported array layout table")
    result = {}
    used = set()
    for row in doc["layouts"]:
        name, index = row["key"], row["value"]
        if (row.keys() != {"key", "value"} or not isinstance(name, str) or not name or name in result
                or type(index) is not int
                or not 0 <= index < len(doc["types"])):
            raise ValueError("Invalid array layout binding")
        result[name] = doc["types"][index]
        used.add(index)
    if len(used) != len(doc["types"]):
        raise ValueError("Unreferenced array layout type")
    return result


def _check_method_layouts(before, after):
    layouts = _named_layouts(before)
    if any(k not in layouts or layouts[k] != v for k, v in _named_layouts(after).items()):
        raise ValueError("Changed method array layout")


def _check_method_resources(prior, new):
    """Device overrides are ordered edits to owner schemas, across all targets."""
    owners = new.get("owners", {})
    before, after = (m.get("device_resources", {}) for m in (prior, new))
    for target in before.keys() | after.keys():
        expected = [row for row in before.get(target, ()) if row[0][0] in owners]
        if expected != after.get(target, []):
            raise ValueError("Changed method device resources for " + target)


def _check_shared_tables(manifest, root, definitions=None):
    # These objects are collected by shared context and native storage builders.
    # Their ownership need not coincide with the defining Python module.
    for table in ("device_resources", "native_storage_groups", "host_contexts"):
        if table == "native_storage_groups" and definitions is None:
            # Checked against the complete replacement before linking.
            continue
        if table == "device_resources" and definitions is not None:
            # Checked by owner in link, including drops on a whole target.
            continue
        data = json.dumps(manifest.get(table, {}))
        if any(('"' + name + '.') in data for name in (root if isinstance(root, list) else [root])):
            raise ValueError("Public root uses package-wide " + table)


def complete_method_slice(old, part, actions, deps, current_deps, receivers):
    """Check both dispatch tables against this build's method discovery."""
    names = set(actions)
    if not names or not names.issubset(receivers):
        return False
    concrete = None
    for view in (old, part):
        m = view.manifest
        if names.intersection(m.get("function_entries", {})) or names.intersection(m.get("closure_entries", {})):
            return False
        observed = set()
        # Do not expand capture and admission recipes for unrelated kernels.
        for row in entry_headers(m).values():
            uses = names.intersection(row["definitions"])
            if uses:
                if any(a["kind"] != "value" for a in row["arguments"]):
                    return False
                observed.update(uses)
        if concrete is not None and concrete != observed:
            return False
        concrete = observed
    # Captures and rejections name the defining mixin, but dispatch records
    # name the concrete receivers. Verify all of its registered callers in
    # both builds, including the inherited implementation identity.
    for name in names - concrete:
        registered = None
        for view, index in ((old, deps), (part, current_deps)):
            callers = index["origins"].get(name)
            if not callers:
                return False
            observed = set()
            for symbol in callers:
                for receiver in entry_headers(view.manifest)[symbol]["definitions"]:
                    if receiver not in concrete or receiver not in receivers[name]:
                        return False
                    observed.add(receiver)
            if not observed or registered is not None and registered != observed:
                return False
            registered = observed
    return True


def plan(old, root, deps, definitions=None):
    def owns(name):
        return name in definitions if definitions is not None else belongs(name, root)

    removed, targets = _symbols(old.manifest, owns, old.path)
    missing = removed.difference(deps["imports"])
    if missing:
        symbol = min(missing)
        example = entry_headers(old.manifest)[symbol].get("definition", symbol)
        raise ValueError(f"Incomplete native imports for public root ({len(missing)}/{len(removed)} entries, "
                         f"including {example})")
    if any(owns(name) and not removed.issuperset(users) for name, users in deps["users"].items()):
        raise ValueError("A retained declaration calls into the public root")
    if any(owns(name) and any(not owns(deps["missing"][p]) for p in proofs)
           for name, proofs in deps["rejected"].items()):
        raise ValueError("A retained rejection depends on the public root")
    _check_shared_tables(old.manifest, root, definitions)
    # Graphs, value layouts, storage accessors and extensions can also name
    # kernels. The entry linker currently owns only ordinary dispatch records.
    tokens = {s.encode() for s in targets}
    entry_indexes = {"__content__", "unified_abi.json", "value_parameters.json", "unified_absent_inputs.json"}
    for n in old.index["members"].keys() - entry_indexes:
        if n == "unified_storage.json" and definitions is None:
            continue  # The projected storage ABI must match at link time.
        if n.startswith(("component_entries/", "component_entry_blocks/", "component_contracts/", "signatures/")):
            continue
        if tokens.intersection(re.findall(rb"[A-Za-z_][A-Za-z_0-9]*", old.read(n))):
            raise ValueError("Native shared metadata references a replaced entry: " + n)
    return removed, targets


def _root_storage(old, part, owns, removed, added):
    """Replace per-entry tree bindings only when the shared storage ABI agrees."""
    before = old.manifest.get("native_storage_groups", {})
    after = part.manifest.get("native_storage_groups", {}) if part is not None else {}
    selected = {k: row for k, row in before.items() if owns(k.partition(":")[0])}
    if any(after.get(k) != row for k, row in selected.items()):
        raise ValueError("Changed or missing storage group in public root")
    name = "unified_storage.json"
    if name not in old.index["members"]:
        if selected or (part is not None and name in part.index["members"]):
            raise ValueError("Changed native storage inventory")
        return None

    def table(view):
        data = json.loads(view.read(name))
        if (data.keys() != {"entries", "schemas", "trees"} or not isinstance(data["entries"], dict)
                or not isinstance(data["trees"], list)):
            raise ValueError("Unsupported native storage table")
        return data

    prior = table(old)
    bindings = prior["entries"]
    if part is None or name not in part.index["members"]:
        if selected or removed.intersection(bindings):
            raise ValueError("Missing native storage for replaced entries")
        return None
    current = table(part)
    # Tree IDs are package-local. A changed order, schema or accessor would
    # invalidate retained entries even if all affected names look local.
    if prior["trees"] != current["trees"] or prior["schemas"] != current["schemas"]:
        raise ValueError("Changed shared native storage layout")
    for symbol, trees in current["entries"].items():
        if symbol not in added and bindings.get(symbol) != trees:
            raise ValueError("Changed retained storage binding")
        if not isinstance(trees, list) or any(type(i) is not int or not 0 <= i < len(prior["trees"]) for i in trees):
            raise ValueError("Invalid native storage tree index")
    prior["entries"] = _replace(bindings, current["entries"], removed, added)
    return json.dumps(prior, sort_keys=True, separators=(",", ":")).encode()


def _source_versions(manifest):
    versions = manifest.get("source_versions")
    if (not isinstance(versions, dict) or versions.keys() != manifest["sources"].keys()
            or not versions or any(type(v) is not int or v < 1 for v in versions.values())
            or max(versions.values()) != manifest["version"]):
        raise ValueError("Incomplete package version requirements")
    return versions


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


def _merge_order(rows, retained, key):
    """Insert new modules in cold order without reordering existing registrations."""
    ordered = sorted(rows, key=key)
    if [name for name in ordered if name in retained] != list(retained):
        return rows
    return {name: rows[name] for name in ordered}


def link(old, part, root, report, ownership, deps, current_deps, out, definitions=None, *, distribution=None):
    from ._unified_relink import _native_metadata, _write_entries, write_linked_manifest

    prior = old.manifest
    # A cut has no incoming declarations. Reuse the baseline archive as
    # the read source for the surviving shared layouts and native tables.
    incoming_part = part
    if part is None:
        new = dict(entries={}, files={})
        incoming = {}
        part = old
    else:
        new = part.manifest
        incoming = _source_versions(new)

    def owns(name):
        return name in definitions if definitions is not None else belongs(name, root)

    removed, old_targets = ownership
    added, new_targets = _symbols(new, owns, part.path)
    if any(row.get("variants") == [] and s not in new_targets
           for s, row in new.get("entry_families", {}).items()):
        raise ValueError("Unowned empty family in partial package")
    if new["entries"].keys() != added or not added.issubset(current_deps["imports"]):
        raise ValueError("Incomplete numerical root records")
    storage = _root_storage(old, incoming_part, owns, removed, added) if definitions is None else None
    extending = not old_targets and prior["sources"].keys() < report["missing_modules"].keys()
    m = dict(dependencies=report)
    requirements = _source_versions(prior)
    if definitions is None:
        # Only a whole source replacement can retire its old requirement.
        # Preserving the highest historical version would leak removed
        # bindings into subsequent builds of this application.
        requirements = _replace(requirements, incoming, set(filter(owns, requirements)), set(filter(owns, incoming)))
    else:
        # The method slice does not see the other declarations of its owner.
        requirements = requirements.copy()
        for name, version in incoming.items():
            requirements[name] = max(requirements[name], version)
    m["source_versions"] = requirements
    m["version"] = max(requirements.values())
    for table in ("entries", "entry_families", "entry_bindings"):
        if table in prior or table in new:
            before, after = entry_headers(prior, table), new.get(table, {})
            if definitions is None:
                m[table] = _replace(before, after, old_targets, new_targets)
                if extending and table == "entries":
                    from ._unified_relink import source_module

                    def module_key(symbol):
                        view = new if symbol in added else prior
                        return source_module(view, m[table][symbol]["definition"])

                    m[table] = _merge_order(m[table], before, module_key)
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
            # Separate leaves can straddle retained declarations. Replace each
            # contribution in place, never sort methods by qualified name.
            rows = list(prior.get(table, ()))
            for scope in root if isinstance(root, list) else (root,):
                after = [r for r in new.get(table, ()) if belongs(module(r), scope)]
                positions = [i for i, r in enumerate(rows) if belongs(module(r), scope)]
                if len(positions) == len(after):
                    for i, row in zip(positions, after):
                        rows[i] = row
                elif positions:
                    rows = [r for r in rows if not belongs(module(r), scope)]
                    rows[positions[0]:positions[0]] = after
                else:
                    pos = next((i for i, r in enumerate(rows) if module(r) > scope), len(rows))
                    rows[pos:pos] = after
            m[table] = rows
    _check_shared_tables(new, root, definitions)
    if definitions is not None:
        _check_method_resources(prior, new)
    for table in ("device_resources", "native_storage_groups", "host_contexts"):
        if table == "device_resources" and definitions is not None:
            continue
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
        modules = set(report["visited"])
        for name in report["visited"]:
            while "." in name:
                name = name.rpartition(".")[0]
                modules.add(name)
        m["application_modules"] = sorted(modules)
    m["files"] = _replace(prior["files"], new["files"], retired, paths)
    if extending:
        for table in ("files", "sources", "source_versions"):
            m[table] = _merge_order(m[table], prior[table], str)
    _source_versions(m)
    if not paths.issubset(m["files"]) or any(prior["files"].get(p) != digest for p, digest in new["files"].items() if p not in paths):
        raise ValueError("Changed shared Host file or asset")
    for path in m["files"]:
        parent = part.path if path in paths else old.path
        src, dst = parent / path, out / path
        if not src.resolve().is_relative_to(parent.resolve()) or not dst.resolve().is_relative_to(out.resolve()):
            raise ValueError("Out-of-tree package member")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)

    if not m["entries"]:
        raise ValueError("Update removed all public kernels")
    if not removed and not part.index["entries"] and not part.value_edits:
        # A pure Host projection leaves all numerical units and their
        # implementations intact. No archive decode or recompression.
        shutil.copyfile(old.path / "code.tcm", out / "code.tcm")
        return write_linked_manifest(old, m, out), removed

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
        if name == "unified_storage.json" and storage is not None:
            continue
        if key != old.index["members"].get(name):
            if definitions is not None and name == "array_layouts.json" and name in old.index["members"]:
                _check_method_layouts(old.read(name), part.read(name))
                continue
            raise ValueError("Changed shared native table " + name)

    def metadata(name):
        if name == "unified_storage.json":
            return storage
        if name == "__content__":
            return "\n".join(lines).encode()
        if name in entry_tables:
            return _native_metadata(name, old, part, {}, (), added, retired=removed)
        return None

    _write_entries(old, part, roots, m, removed, added, signatures,
                   metadata, deps, current_deps, out / "code.tcm",
                   extra_tables=entry_tables.intersection(part.index["members"]))
    return write_linked_manifest(old, m, out, distribution=distribution), removed
