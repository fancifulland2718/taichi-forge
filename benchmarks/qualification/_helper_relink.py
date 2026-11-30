"""Selective unified relink used by the offline reference-qualified helper benchmark."""

import base64
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.parse import quote, unquote
import zipfile
import zlib

from taichi_forge.aot import _unified_package as linker
from taichi_forge_runtime.aot._entry_blocks import ENTRY_PREFIX, pack_entry_blocks, read_entry
from taichi_forge_runtime.aot._package_manifest import decode_manifest, encode_manifest, materialize_manifest


def encoded(value):
    return json.dumps(value, separators=(",", ":")).encode()


class View:
    def __init__(self, path, archive):
        self.path = path
        self.document = json.loads((path / "package.json").read_bytes())
        self.manifest = materialize_manifest(decode_manifest(self.document["base"]))
        self.archive = linker._CompressedMembers(archive)
        self.index = json.loads(archive.read("unified_llvm.json"))
        self._logical = {}

    def read(self, name):
        if name not in self._logical:
            self._logical[name] = self.archive.source.read(self.index["members"][name])
        return self._logical[name]

    def entry_document(self, name):
        return read_entry(name, self.read, self.index["members"].__contains__)


def _capture_signature(facts):
    # Compare observations of two independently compiled definitions. The source
    # inventory and the compiled callables themselves are checked separately.
    # The same call signature, logical callees and guards can be captured
    # with or without native relocation information for a subsequent build.
    inputs = {k: v for k, v in facts.items() if k not in ("sources", "maps", "typed_leaves")}
    maps = dict(facts["maps"])
    for kind in ("functions", "methods"):
        maps[kind] = [[*row[:-1], row[-1][:2]] for row in maps[kind]]
    return hashlib.sha256(json.dumps(dict(inputs, maps=maps), sort_keys=True).encode()).hexdigest()


def dependency_index(raw):
    """Capture records include transitive device calls and unsuccessful choices."""
    from taichi_forge.aot._package_build_cache import _capture_digest

    records = json.loads(raw)
    users, imports, captures = defaultdict(set), {}, defaultdict(set)
    rejected, missing, origins = defaultdict(list), {}, defaultdict(set)
    for section in ("captures", "rejections"):
        for scope, rows in records[section].items():
            for symbol, record in rows.items():
                packed = base64.b64decode(record["object"], validate=True)
                is_capture = section == "captures"
                checksum = record["digest"] if is_capture else symbol
                if _capture_digest(scope, symbol if is_capture else "missing", packed) != checksum:
                    raise ValueError("Damaged producer dependency record")
                result = json.loads(zlib.decompress(packed))
                observed = result[2 if is_capture else 1]
                facts = observed["maps"]
                signature = _capture_signature(observed)
                if is_capture:
                    captures[symbol].add(signature)
                    origins[".".join(observed["entry"][:2])].add(symbol)
                    native = json.loads(result[0])
                    if symbol in imports and imports[symbol] != native["imports"]:
                        raise ValueError("Conflicting unit imports for " + symbol)
                    imports[symbol] = native["imports"]
                else:
                    # Preserve the configuration domain, rejected variant, missing
                    # field and resource observations from the actual preflight.
                    rejection = [scope, record["variant"], result[0], signature, result[2]]
                    signature = hashlib.sha256(encoded(rejection)).hexdigest()
                    missing[signature] = ".".join(observed["entry"][:2])
                targets = [ref for _, _, _, ref in facts["functions"]]
                targets.extend(ref for _, ref in facts["methods"])
                for key in {".".join(ref[:2]) for ref in targets}:
                    if is_capture:
                        users[key].add(symbol)
                    else:
                        rejected[key].append(signature)
    return dict(users={k: sorted(v) for k, v in users.items()}, imports=imports,
                captures={k: sorted(v) for k, v in captures.items()},
                rejected={k: sorted(v) for k, v in rejected.items()}, missing=missing,
                rejection_callers={name: sorted(origins[name]) for name in set(missing.values())})


def affected_entries(manifest, deps, helpers):
    result = set()
    for helper in helpers:
        if helper not in deps["users"]:
            raise ValueError("No positive capture for " + helper)
        result.update(deps["users"][helper])
    definitions = {sym: manifest["entries"][sym]["definition"] for sym in sorted(result)}
    return definitions


def standalone_entry(manifest, deps, kernel):
    rows = [row for row in manifest["entries"].values() if kernel in row["definitions"]]
    if (len(rows) != 1 or rows[0]["definition"] != kernel or rows[0]["definitions"] != [kernel]
            or kernel in deps["missing"].values() or deps["users"].get(kernel)):
        raise ValueError("Expected one independent kernel with no rejected configurations: " + kernel)
    symbol = rows[0]["symbol"]
    if symbol not in deps["captures"]:
        raise ValueError("Missing producer capture for " + kernel)
    return symbol


def source_module(manifest, definition):
    while definition and definition not in manifest["sources"]:
        definition = definition.rpartition(".")[0]
    if not definition:
        raise ValueError("Missing source module for a captured definition")
    return definition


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


def _rename_rows(rows, mapping):
    return sorted((dict(row, key=mapping.get(row["key"], row["key"])) for row in rows), key=lambda r: r["key"])


def _value_types(table):
    return {r["key"]: [(s["indices"], table["types"][s["type"]]) for s in r["value"]] for r in table["kernels"]}


def _rename_values(table, mapping):
    # The C++ writer interns types on first use in the sorted new kernel order.
    types, kernels = {}, []
    for row in _rename_rows(table["kernels"], mapping):
        values = []
        for value in row["value"]:
            ty = encoded(table["types"][value["type"]])
            values.append(dict(value, type=types.setdefault(ty, len(types))))
        kernels.append(dict(row, value=values))
    return dict(table, types=[json.loads(t) for t in types], kernels=kernels)


def _native_metadata(name, old, part, mapping):
    if name == "unified_absent_inputs.json":
        original = json.loads(old.read(name))
        current = json.loads(part.read(name)) if name in part.index["members"] else {}
        for device in original.keys() | current.keys():
            before, after = original.get(device, {}), current.get(device, {})
            if any(before.get(s) != after.get(new) for s, new in mapping.items()):
                raise ValueError("Changed optional input layout for " + device)
        return encoded({device: dict(sorted((mapping.get(s, s), inputs) for s, inputs in rows.items()))
                        for device, rows in original.items()})
    if name == "__content__":
        lines = []
        for line in old.read(name).decode().splitlines():
            kind, sep, sym = line.partition(":")
            lines.append(kind + sep + mapping.get(sym, sym))
        return "\n".join(sorted(lines)).encode()
    if name == "value_parameters.json":
        table = json.loads(old.read(name))
        before = _value_types(table)
        after = _value_types(json.loads(part.read(name))) if name in part.index["members"] else {}
        if any(before.get(a) != after.get(b) for a, b in mapping.items()):
            raise ValueError("Kernel value layout changed")
        return encoded(_rename_values(table, mapping))
    return None


def _units(view):
    return set(view.archive.packed_units) | {
        n[len("code_units/"):-3] for n in view.archive.spans if n.startswith("code_units/") and n.endswith(".bc")}


def _write_units(target, old, part, roots, new_units, retired, directory):
    existing = _units(old)
    with (directory / "units.bin").open("wb") as body, (directory / "units.index").open("w", encoding="ascii") as index:
        for digest in sorted((existing - retired) | new_units):
            if digest in existing:
                index.write(f"{digest} baseline\n")
            else:
                raw = part.archive.read_unit(digest)
                index.write(f"{digest} {body.tell()} {len(raw)}\n")
                body.write(raw)
    return linker._write_units(target, directory, old.archive, roots, old.manifest)


def _entry_records(raw):
    return {"component_contracts/" + digest + ".json" for _, digest in json.loads(raw).get("references", ())}


def _linked_signatures(rows, current, mapping, *, changed_arguments):
    retired = set()
    linked = []
    for row in rows:
        symbol, signature = row["key"], row["value"]
        if symbol in mapping:
            symbol = mapping[symbol]
            if signature != current[symbol]:
                if symbol not in changed_arguments:
                    raise ValueError("Kernel ABI changed")
                retired.add(signature)
                signature = current[symbol]
        linked.append(dict(row, key=symbol, value=signature))
    live = {r["value"] for r in linked}
    return sorted(linked, key=lambda r: r["key"]), live, retired - live


def _write_archive(old, part, mapping, deps, current_deps, out, *, changed_arguments):
    index = old.index
    new_symbols = set(mapping.values())
    roots = dict(sorted((mapping.get(s, s), part.index["entries"][mapping[s]] if s in mapping else unit)
                        for s, unit in index["entries"].items()))
    old_units = {index["entries"][s] for s in mapping}
    old_units.update(unit for s in mapping for unit in deps["imports"][s])
    new_units = {roots[s] for s in new_symbols}
    new_units.update(unit for s in new_symbols for unit in current_deps["imports"][s])
    live = set(roots.values()) | new_units
    live.update(unit for s, units in deps["imports"].items() if s not in mapping for unit in units)
    previous_records = set()
    for symbol in mapping:
        name = ENTRY_PREFIX + quote(symbol, safe="-_.") + ".json"
        raw = old.entry_document(name)
        previous_records.update(_entry_records(raw))
    required_records = set()
    current = {r["key"]: r["value"] for r in json.loads(part.read("unified_abi.json"))}
    signatures, live_signatures, retired = _linked_signatures(
        json.loads(old.read("unified_abi.json")), current, mapping, changed_arguments=changed_arguments)
    required_records.update("signatures/" + s + ".json" for s in live_signatures)
    previous_records.update("signatures/" + s + ".json" for s in retired)

    logical, written = {}, set()
    with zipfile.ZipFile(out, "w") as target:
        def write(name, raw):
            physical = old.index["members"][name] if raw is None else "records/" + hashlib.sha256(raw).hexdigest()
            logical[name] = physical
            if physical not in written and not old.archive.copy_to(target, physical):
                if raw is None:
                    raise ValueError("Missing old member " + name)
                linker._write_member(target, physical, raw)
            written.add(physical)

        def read_entry_document(name):
            symbol = unquote(name[len(ENTRY_PREFIX):-5])
            raw = part.entry_document(name) if symbol in new_symbols else old.entry_document(name)
            required_records.update(_entry_records(raw))
            return raw

        ordered = [ENTRY_PREFIX + quote(s, safe="-_.") + ".json" for s in linker._ordered_entries(old.manifest)]
        for name, raw in pack_entry_blocks(ordered, read_entry_document, level=linker._COMPRESSION_LEVEL):
            write(name, raw)
        names = (index["members"].keys() - (previous_records - required_records)) | required_records
        for name in sorted(names):
            if not name.startswith(("component_entry_blocks/", ENTRY_PREFIX)):
                if name == "unified_abi.json":
                    raw = encoded(signatures)
                elif name in index["members"]:
                    raw = _native_metadata(name, old, part, mapping)
                else:
                    raw = part.read(name)
                write(name, raw)
        with tempfile.TemporaryDirectory(dir=out.parent) as directory:
            blocks = _write_units(target, old, part, roots, new_units, old_units - live, Path(directory))
        result = dict(version=3 if blocks else 2, entries=roots, members=logical)
        if blocks:
            result["unit_blocks"] = blocks
        linker._write_member(target, "unified_llvm.json", encoded(result))


def relink(old, part, definitions, deps, current_deps, helpers, out, *, kernel=None):
    mapping, targets = replacement_symbols(old, part, definitions, deps, current_deps, helpers, kernel=kernel)
    original = old.manifest["entries"]
    changed_arguments = {new for s, new in mapping.items()
                         if original[s]["arguments"] != part.manifest["entries"][new]["arguments"]}
    old.manifest["entries"] = {mapping.get(s, s): part.manifest["entries"][mapping[s]] if s in mapping else row
                               for s, row in original.items()}
    for table in ("entry_bindings", "entry_families"):
        if table in old.manifest:
            old.manifest[table] = {targets.get(s, s): part.manifest[table][targets[s]] if s in targets else row
                                   for s, row in old.manifest[table].items()}
    for table in ("function_entries", "closure_entries"):
        for public, row in old.manifest.get(table, {}).items():
            cases = row["owners"].values() if table == "function_entries" else [row]
            changed = False
            for group in cases:
                for case in group:
                    if case["symbol"] in targets:
                        case["symbol"] = targets[case["symbol"]]
                        changed = True
            if changed and row != part.manifest[table].get(public):
                raise ValueError("Changed callable template or closure contract: " + public)
    changed_modules = {h.rpartition(".")[0] for h in helpers}
    if kernel:
        changed_modules.add(source_module(old.manifest, kernel))
    for module in changed_modules:
        old.manifest["sources"][module] = part.manifest["sources"][module]
        discovery = old.manifest["dependencies"]["missing_modules"]
        if module in discovery:
            discovery[module] = part.manifest["dependencies"]["missing_modules"][module]
    projections = changed_modules | {source_module(old.manifest, d)
                                     for s in definitions for d in original[s]["definitions"]}
    host_paths = {"host/" + m.replace(".", "/") + suffix for m in projections for suffix in (".py", "/__init__.py")}
    for name in old.manifest["files"]:
        src = old.path / name
        if name in host_paths:
            src = part.path / name
            old.manifest["files"][name] = part.manifest["files"][name]
        dest = out / name
        if not dest.resolve().is_relative_to(out.resolve()) or not src.resolve().is_relative_to(
                (part.path if name in host_paths else old.path).resolve()):
            raise ValueError("Out-of-tree package file: " + name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    _write_archive(old, part, mapping, deps, current_deps, out / "code.tcm", changed_arguments=changed_arguments)
    result = dict(old.document, base=encode_manifest(old.manifest),
                  tcm_sha256=hashlib.sha256((out / "code.tcm").read_bytes()).hexdigest())
    (out / "package.json").write_bytes(encoded(result))
    return mapping
