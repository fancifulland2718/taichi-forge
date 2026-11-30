"""Selection and dispatch matching for reference-qualified helper experiments."""
from collections import defaultdict
import hashlib
import json

from taichi_forge_build._unified_relink import (
    View, _capture_signature, _linked_signatures, dependency_index, encoded,
    link_replacements, source_module, standalone_entry,
)


def affected_entries(manifest, deps, helpers):
    result = set()
    for helper in helpers:
        if helper not in deps["users"]:
            raise ValueError("No positive capture for " + helper)
        result.update(deps["users"][helper])
    definitions = {sym: manifest["entries"][sym]["definition"] for sym in sorted(result)}
    return definitions


def numerical_actions(manifest, definitions, deps, helpers):
    missing = {deps["missing"][s] for h in helpers for s in deps["rejected"].get(h, ())}
    symbols = set(definitions)
    for name in missing:
        symbols.update(deps["rejection_callers"][name])
    actions = missing | {n for s in symbols for n in manifest["entries"][s]["definitions"]}
    modules = sorted({source_module(manifest, n) for n in actions.union(helpers)})
    return modules, sorted(actions), bool(missing)


def _family_symbol(name, variants):
    return "family_" + hashlib.sha256(json.dumps([name, variants], sort_keys=True).encode()).hexdigest()


def _public_family_names(manifest, family, variants):
    names = set()
    for variant in variants:
        symbol = variant["symbol"]
        code = manifest.get("entry_bindings", {}).get(symbol, {}).get("code", symbol)
        names.update(manifest["entries"][code]["definitions"])
    return sorted(n for n in names if _family_symbol(n, variants) == family)


def _selection_paths(manifest, symbols):
    """Disambiguate equal capture observations using typed edges, in dispatch order."""
    bindings = {s: row for s, row in manifest.get("entry_bindings", {}).items() if row["code"] in symbols}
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


def _match_dispatch(old, part, mapping):
    # Dispatch goes from owner inputs through a variant and optional resource
    # binding to numerical code. Reconstruct it in reverse dependency order.
    targets = dict(mapping)
    for table, field in (("entry_bindings", "code"), ("entry_families", "variants"), ("entry_families", "owner_inputs")):
        candidates = defaultdict(list)
        for s, row in part.get(table, {}).items():
            if field in row:
                candidates[json.dumps(row, sort_keys=True)].append(s)
        for symbol, row in old.get(table, {}).items():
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


def _entry_dependencies(entry, helpers):
    dependencies = dict(entry.get("dependencies", {}))
    for kind in ("functions", "methods"):
        if kind in dependencies:
            dependencies[kind] = [(name, ref[:2] if ".".join(ref[:2]) in helpers else ref)
                                  for name, ref in dependencies[kind]]
    return dependencies


def _same_array_slots(before, after):
    """The rebuilt standalone entry can replace the element dtype of an existing ndarray argument."""
    if len(before) != len(after):
        return False
    for old, new in zip(before, after):
        if old == new:
            continue
        if old["kind"] != "ndarray" or new["kind"] != "ndarray":
            return False
        old_element, new_element = old["element"], new["element"]
        if old_element["kind"] != "scalar" or "dtype" not in new_element:
            return False
        if dict(new, element={**new_element, "dtype": old_element["dtype"]}) != old:
            return False
    return True


def replacement_symbols(old, part, definitions, deps, current_deps, helpers, *, kernel=None):
    for h in helpers:
        if deps["rejected"].get(h, []) != current_deps["rejected"].get(h, []):
            raise ValueError("Changed rejected configurations for " + h)
    if kernel:
        mapping = {standalone_entry(old.manifest, deps, kernel): standalone_entry(part.manifest, current_deps, kernel)}
    else:
        updated = set().union(*(current_deps["users"].get(h, ()) for h in helpers))
        updated.intersection_update(part.manifest["entries"])
        before = _captured_entries(old, definitions, deps)
        after = _captured_entries(part, updated, current_deps)
        if before.keys() != after.keys():
            raise ValueError("Changed entry selections in the partial export")
        mapping = {s: after[k] for k, s in before.items()}
    for s, new in mapping.items():
        left, right = old.manifest["entries"][s], part.manifest["entries"][new]
        replaced = {"symbol", "dependencies"}
        if kernel and _same_array_slots(left["arguments"], right["arguments"]):
            replaced.add("arguments")
        if (left.keys() != right.keys() or any(left[k] != right[k] for k in left.keys() - replaced)
                or _entry_dependencies(left, helpers) != _entry_dependencies(right, helpers)
                or new != s and new in old.manifest["entries"]):
            raise ValueError("Changed entry binding: " + left["definition"])
    return mapping, _match_dispatch(old.manifest, part.manifest, mapping)


def relink(old, part, definitions, deps, current_deps, helpers, out, *, kernel=None):
    mapping, targets = replacement_symbols(old, part, definitions, deps, current_deps, helpers, kernel=kernel)
    modules = {h.rpartition(".")[0] for h in helpers}
    if kernel:
        modules.add(source_module(old.manifest, kernel))
    return link_replacements(old, part, definitions, mapping, targets, modules, out, deps, current_deps)
