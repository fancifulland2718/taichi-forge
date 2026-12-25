"""Map shared helper callers and their public dispatch in a partial unified export."""
import ast
from collections import defaultdict
import hashlib
import json

from taichi_forge_runtime.aot._package_manifest import entry_dependencies, entry_headers

from ._numerical_slice import SliceUnavailable
from ._unified_relink import source_module


def affected_entries(manifest, deps, kernels, helpers):
    """Collect the edited implementations and every published caller of an edited helper."""
    entries = entry_headers(manifest)
    symbols = set()
    for helper in helpers:
        callers = entries.keys() & deps["users"].get(helper, ())
        if not callers:
            raise SliceUnavailable("No positive capture for " + helper)
        symbols.update(callers)
    for name in kernels:
        rows = deps["origins"].get(name)
        if not rows or deps["users"].get(name):
            raise SliceUnavailable("Missing or dependent kernel captures for " + name)
        symbols.update(rows)
    if kernels:
        # An inherited public name can refer to an edited implementation.
        short_names = {name.rpartition(".")[2] for name in kernels}
        for symbol in entries.keys() - deps["captures"].keys():
            if any(n.rpartition(".")[2] in short_names for n in entries[symbol]["definitions"]):
                raise SliceUnavailable("Unobserved kernel implementation: " + symbol)
    return {s: entries[s]["definition"] for s in sorted(symbols)}


def unreferenced_helpers(manifest, deps, candidates, *, replaced=(), rechecked=()):
    """Exclude every retained device user, including rejected choices."""
    if not candidates or deps["uncaptured_imports"] != [] or deps["unreplayable_callables"] is None:
        return set()
    remaining = set(candidates).difference(deps["unreplayable_callables"],
                                           manifest.get("function_entries", {}), manifest["closure_entries"])
    remaining = {name for name in remaining if not set(deps["users"].get(name, ())).difference(replaced)
                 and not set(deps["rejected"].get(name, ())).difference(rechecked)}
    for symbol, entry in entry_headers(manifest).items():
        if symbol in replaced:
            continue
        if not remaining or "dependencies" not in entry:
            return set()
        remaining.difference_update(entry["definitions"])
    for dependencies in entry_dependencies(manifest, exclude=replaced):
        remaining.difference_update(".".join(ref[:2]) for refs in dependencies.values() for _, ref in refs)
        if not remaining:
            break
    return remaining


def unused_helper(manifest, deps, name, source, baseline):
    """An unchanged public surface can reuse its code when this device body has no consumers."""
    module, _, leaf = name.rpartition(".")
    if (module not in manifest["sources"] or module in manifest.get("jit_dependency_modules", ())
            or not unreferenced_helpers(manifest, deps, (name,))):
        return False
    # Capture covers device calls, including indirect ones. Also check the
    # Python inputs: declaration/graph discovery can inspect an uncalled body.
    # A mention is sufficient to retain the existing, wider rebuild.
    imports = manifest["dependencies"]
    paths = imports["missing_modules"]
    if (not manifest["sources"].keys() <= paths.keys() or imports["wildcard_import_sites"]
            or any(edge["importer"] and edge["module"] == module and edge["kind"] != "from"
                   for edge in imports["import_edges"])):
        return False
    needle = leaf.encode()
    path = paths[module]["path"]
    if path.endswith("/__init__.py") or "host/" + path not in manifest["files"]:
        return False
    projected = ast.parse((baseline / "host" / path).read_bytes())
    if any((isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == leaf)
           or (isinstance(n, ast.Name) and n.id == leaf) for n in ast.walk(projected)):
        return False
    for mod in manifest["sources"]:
        data = (source / paths[mod]["path"]).read_bytes()
        if mod != module:
            if needle in data:
                return False
            continue
        tree = ast.parse(data)
        aliases = {a.asname or a.name for stmt in tree.body if isinstance(stmt, ast.Import)
                   for a in stmt.names if a.name in ("taichi", "taichi_forge")}
        target = next((stmt for stmt in tree.body if isinstance(stmt, ast.FunctionDef) and stmt.name == leaf), None)
        if target is None or len(target.decorator_list) != 1:
            return False
        decorator = target.decorator_list[0]
        if not (isinstance(decorator, ast.Attribute) and decorator.attr == "func"
                and isinstance(decorator.value, ast.Name) and decorator.value.id in aliases):
            return False
        for stmt in tree.body:
            if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id == "__all__"
                    and isinstance(stmt.value, (ast.List, ast.Tuple))
                    and all(isinstance(x, ast.Constant) and isinstance(x.value, str) for x in stmt.value.elts)):
                continue
            if any((isinstance(n, ast.Name) and n.id == leaf) or (isinstance(n, ast.Attribute) and n.attr == leaf)
                   or (isinstance(n, ast.Constant) and isinstance(n.value, str) and leaf in n.value)
                   for n in ast.walk(stmt)):
                return False
    return True


def numerical_actions(manifest, definitions, deps, changed):
    missing = {deps["missing"][s] for name in changed for s in deps["rejected"].get(name, ())}
    symbols = set(definitions)
    for name in missing:
        symbols.update(deps["rejection_callers"][name])
    entries = entry_headers(manifest)
    actions = missing | {n for s in symbols for n in entries[s]["definitions"]}
    modules = sorted({source_module(manifest, n) for n in actions.union(changed)})
    return modules, sorted(actions), missing


def _family_symbol(name, variants):
    return "family_" + hashlib.sha256(json.dumps([name, variants], sort_keys=True).encode()).hexdigest()


def _public_family_names(manifest, family, variants):
    entries = entry_headers(manifest)
    names = set()
    for variant in variants:
        symbol = variant["symbol"]
        code = entry_headers(manifest, "entry_bindings").get(symbol, {}).get("code", symbol)
        names.update(entries[code]["definitions"])
    return sorted(n for n in names if _family_symbol(n, variants) == family)


def _selection_paths(manifest, symbols):
    """Disambiguate equal capture observations using typed edges, in dispatch order."""
    bindings = {s: manifest["entry_bindings"][s] for s, row in entry_headers(manifest, "entry_bindings").items()
                if row["code"] in symbols}
    needed = symbols | bindings.keys()
    families = {s: row for s, row in manifest["entry_families"].items()
                if any(v["symbol"] in needed for v in row.get("variants", ()))}
    needed = needed | families.keys()
    paths = defaultdict(list)
    for row in manifest["entry_families"].values():
        for owner, target in row.get("owner_inputs", {}).items():
            if target in needed:
                paths[target].append((owner,))
    for s, row in families.items():
        names = _public_family_names(manifest, s, row["variants"])
        for variant in row["variants"]:
            choice = json.dumps([names, variant["selection"]], sort_keys=True)
            paths[variant["symbol"]].extend((*prefix, choice) for prefix in paths.get(s) or [()])
    for s, row in bindings.items():
        admission = json.dumps({k: v for k, v in row.items() if k != "code"}, sort_keys=True)
        paths[row["code"]].extend((*prefix, admission) for prefix in paths.get(s) or [()])
    return paths


def _captured_entries(view, symbols, deps):
    groups = defaultdict(list)
    for symbol in symbols:
        entry = view.manifest["entries"][symbol]
        groups[entry["definition"], tuple(deps["captures"][symbol])].append(symbol)
    ambiguous = {s for variants in groups.values() if len(variants) > 1 for s in variants}
    paths = _selection_paths(view.manifest, ambiguous) if ambiguous else {}
    result = {}
    for key, variants in groups.items():
        if len(variants) == 1:
            result[key] = variants[0]
        else:
            for symbol in variants:
                choice = key, tuple(sorted(paths.get(symbol, ())))
                if choice in result:
                    raise ValueError("Ambiguous capture for " + key[0])
                result[choice] = symbol
    return result


def _redirect(row, targets):
    if "code" in row:
        return dict(row, code=targets.get(row["code"], row["code"]))
    if "variants" in row:
        return dict(row, variants=[dict(v, symbol=targets.get(v["symbol"], v["symbol"])) for v in row["variants"]])
    return dict(row, owner_inputs={owner: targets.get(s, s) for owner, s in row["owner_inputs"].items()})


def _dispatch_rows(manifest, table, targets):
    if table == "entry_bindings":
        # Only redirected code needs a full logical contract.
        return ((s, manifest[table][s]) for s, row in entry_headers(manifest, table).items()
                if row["code"] in targets)
    return manifest.get(table, {}).items()


def _match_dispatch(old, part, mapping):
    # Dispatch goes from owner inputs through a variant and optional resource
    # binding to numerical code. Reconstruct it in reverse dependency order.
    targets = dict(mapping)
    for table, field in (("entry_bindings", "code"), ("entry_families", "variants"), ("entry_families", "owner_inputs")):
        candidates = defaultdict(list)
        for s, row in part.get(table, {}).items():
            if field in row:
                candidates[json.dumps(row, sort_keys=True)].append(s)
        for symbol, row in _dispatch_rows(old, table, targets):
            if field not in row:
                continue
            redirected = _redirect(row, targets)
            if redirected == row:
                continue
            matches = candidates.get(json.dumps(redirected, sort_keys=True), ())
            if len(matches) > 1 and field == "variants":
                # Inherited methods can publish identical tables under separate names.
                matches = [new for name in _public_family_names(old, symbol, row["variants"])
                           for new in matches if _family_symbol(name, redirected["variants"]) == new]
            if len(matches) != 1:
                raise ValueError("Changed or ambiguous dispatch contract: " + symbol)
            new, = matches
            if new != symbol and new in old[table]:
                raise ValueError("Dispatch update collides with an existing public symbol: " + new)
            targets[symbol] = new
    if len(set(targets.values())) != len(targets):
        raise ValueError("Selective update merged distinct exported symbols")
    return targets


def _applied_calls(old, part, mapping):
    """Match a fresh caller to the typed implementation selected at load time."""
    if old.index["version"] != 5 or part.index["version"] != 5:
        return {}
    active = json.loads(old.archive.source.read("value_implementations.json"))
    if not active or json.loads(part.archive.source.read("value_implementations.json")):
        return {}
    previous = json.loads(old.archive.source.read("value_routes.json"))
    current = json.loads(part.archive.source.read("value_routes.json"))

    def calls(routes, implementations):
        result = defaultdict(list)
        for abi, units in routes.items():
            for unit, symbols in units.items():
                for symbol in symbols:
                    result[symbol].append((abi, implementations.get(abi, unit)))
        return result

    matches = defaultdict(set)
    for name, implementations in active.items():
        before = calls(previous.get(name, {}), implementations)
        after = calls(current.get(name, {}), {})
        for symbol, uses in before.items():
            # The new capture must independently prove every ABI and body.
            # An inline call has no complete route and cannot match.
            if (symbol in mapping and any(abi in implementations for abi, _ in uses)
                    and sorted(uses) == sorted(after.get(mapping[symbol], ()))):
                matches[symbol].add(name)
    return matches


def _entry_dependencies(entry, helpers, applied=(), formula_calls=()):
    dependencies = dict(entry.get("dependencies", {}))
    for kind in ("functions", "methods"):
        if kind in dependencies:
            allowed = set(helpers).union(applied) if kind == "functions" else helpers
            dependencies[kind] = [(name, ref[:2] if ".".join(ref[:2]) in allowed else ref)
                                  for name, ref in dependencies[kind]
                                  if not (kind == "functions" and name == ref[1]
                                          and ".".join(ref[:2]) in formula_calls)]
    return dependencies


def matches_active_imports(old, left, right, deps, current_deps):
    """Check every direct, typed edge against the body actually selected before the edit."""
    symbol = left["symbol"]
    visits = current_deps.get("typed_calls", {}).get(right["symbol"])
    if not visits or old.index["version"] != 5:
        return False
    prior = deps["imports"].get(symbol)
    incoming = current_deps["imports"].get(right["symbol"])
    if not prior or not incoming:
        return False
    calls = old.library.implementations(left["definition"], symbol=symbol)[symbol]["calls"]
    active = {c["helper"] for c in calls if c["selected"] != c["original"]}
    # Keep other imports and inline observations exact. Never explain a
    # missing import by a selected body colliding with an unrelated unit.
    original = {c["original"] for c in calls}
    selected = {c["selected"] for c in calls}
    retained = set(prior) - original
    if (not active or not original.issubset(prior) or not retained.isdisjoint(selected)
            or retained | selected != set(incoming)
            or _entry_dependencies(left, (), active) != _entry_dependencies(right, (), active)):
        return False
    expected = sorted((c["helper"], c["signature"], c["selected"]) for c in calls)
    names = {c["helper"] for c in calls}
    bindings = {tuple(ref) for _, ref in right["dependencies"].get("functions", ())
                if ".".join(ref[:2]) in names}
    if names != {".".join(ref[:2]) for ref in bindings}:
        return False
    # Every fresh observation must identify the same source references and
    # typed uses. Matching the set of imported units alone loses multiplicity.
    for observed in visits:
        if {tuple(ref) for ref, _ in observed} != bindings:
            return False
        rows = [(".".join(ref[:2]), abi, unit) for ref, variants in observed for abi, unit in variants]
        if any(not unit for _, _, unit in rows) or sorted(rows) != expected:
            return False
    return True


def _same_call_dependencies(old, part, left, right, helpers, applied=(), formula_calls=()):
    """Compare a rebuilt entry with the implementations its predecessor actually used."""
    prior = _entry_dependencies(left, helpers, applied, formula_calls)
    current = _entry_dependencies(right, helpers, applied, formula_calls)
    if prior == current:
        return True
    # Only a standalone value edit leaves the producer's source observation
    # behind. Keep lexical names, order, receiver bindings and all other facts.
    if (helpers or getattr(part, "sealed_call_sites", None)
            or old.index["version"] != 5 or part.index["version"] != 5):
        return False
    before = prior.pop("functions", ())
    after = current.pop("functions", ())
    if prior != current or len(before) != len(after):
        return False
    changed = set()
    for (alias, a), (other, b) in zip(before, after):
        if alias != other:
            return False
        if a == b:
            continue
        if len(a) != 3 or len(b) != 3 or a[:2] != b[:2]:
            return False
        changed.add(".".join(a[:2]))
    if not changed:
        return False

    def calls(view, entry):
        symbol = entry["symbol"]
        row = view.library.implementations(entry["definition"], symbol=symbol)[symbol]
        return [call for call in row["calls"] if call["helper"] in changed]

    previous = calls(old, left)
    incoming = calls(part, right)
    redirected = {c["helper"] for c in previous if c["original"] != c["selected"]}
    if redirected != changed or any(c["original"] != c["selected"] for c in incoming):
        return False

    def active(rows):
        return sorted((c["helper"], c["signature"], c["selected"]) for c in rows)

    return active(previous) == active(incoming)


def _public_variants(view, definitions, deps, kernels):
    paths = _selection_paths(view.manifest, set(definitions))
    variants = {}
    for symbol, name in definitions.items():
        # A field edit can change capture identity. Only a uniquely observed
        # implementation with an explicit public dispatch route can identify
        # its replacement independently of the resources it reads.
        choices = paths.get(symbol)
        if name not in kernels or not choices or len(deps["captures"][symbol]) != 1:
            return {}
        key = name, tuple(sorted(choices))
        if key in variants:
            return {}
        variants[key] = symbol
    return variants


def _same_field_slots(before, after, schema):
    return len(before) == len(after) and all(
        a == b or (a["kind"] == b["kind"] == "dense_field" and dict(a, name=b["name"]) == b
                   and schema.get(a["name"], {}).get("kind") == "dense_field"
                   and schema[a["name"]] == schema.get(b["name"]))
        for a, b in zip(before, after))


def replacement_symbols(old, part, definitions, deps, current_deps, kernels, helpers, *, formula_calls=(),
                        recorded=False):
    for name in kernels.union(helpers):
        if deps["rejected"].get(name, []) != current_deps["rejected"].get(name, []):
            raise SliceUnavailable("Changed rejected configurations for " + name)
    updated = affected_entries(part.manifest, current_deps, kernels, helpers)
    before = _captured_entries(old, definitions, deps)
    after = _captured_entries(part, updated, current_deps)
    field_edit = before.keys() != after.keys()
    if field_edit:
        if formula_calls:
            raise SliceUnavailable("Changed resource binding alongside a device call")
        before = _public_variants(old, definitions, deps, kernels) if not helpers else {}
        after = _public_variants(part, updated, current_deps, kernels) if before else {}
        if not before or before.keys() != after.keys():
            raise SliceUnavailable("Changed entry selections in the partial export")
        for table in ("owners", "field_groups", "native_storage_groups", "device_resources",
                      "preparation_owners", "construction_owners"):
            prior = old.manifest.get(table, {})
            if any(prior.get(k) != v for k, v in part.manifest.get(table, {}).items()):
                raise SliceUnavailable("Changed resource declarations in " + table)
    mapping = {s: after[k] for k, s in before.items()}
    applied = None
    for s, new in mapping.items():
        left, right = old.manifest["entries"][s], part.manifest["entries"][new]
        replaced = {"symbol", "dependencies"}
        if formula_calls and not recorded:
            # Outlining can change compiler-proven reads to opaque accesses.
            # Publish the fresh effects with the entry. The caller has ruled
            # out inventory observers and checks all other symbol bindings.
            replaced.add("resource_effects")
        if field_edit:
            if left["captures"] == right["captures"] and deps["captures"][s] != current_deps["captures"][new]:
                raise SliceUnavailable("Changed capture inputs for " + left["definition"])
            owner = left["definition"].rpartition(".")[0]
            schema = part.manifest.get("owners", {}).get(owner, {})
            if _same_field_slots(left["captures"], right["captures"], schema):
                replaced.add("captures")
        # A standalone edit leaves the old function reference in the entry.
        # Compare live implementations only for an otherwise unchanged ABI.
        if (applied is None and not field_edit and kernels and not helpers
                and left.get("dependencies") != right.get("dependencies")):
            applied = _applied_calls(old, part, mapping)
        matching = applied.get(s, ()) if applied else ()
        if (left.keys() != right.keys() or any(left[k] != right[k] for k in left.keys() - replaced)
                or new != s and new in old.manifest["entries"]):
            raise SliceUnavailable("Changed entry binding: " + left["definition"])
        if not _same_call_dependencies(old, part, left, right, helpers, matching, formula_calls):
            # The new caller can have fewer physical slots than the previous
            # one. Require the same capture, dispatch and full typed uses.
            if (field_edit or helpers or formula_calls or not kernels
                    or not matches_active_imports(old, left, right, deps, current_deps)):
                raise SliceUnavailable("Changed call dependencies: " + left["definition"])
    return mapping, _match_dispatch(old.manifest, part.manifest, mapping)
