"""Relink replacement entries using the unified archive writer."""
import base64
from collections import defaultdict
import hashlib
from itertools import groupby
import json
from pathlib import Path
import shutil
import tempfile
from urllib.parse import quote
import zipfile
import zlib

from taichi_forge.aot import _unified_package as linker
from taichi_forge_runtime.aot._entry_blocks import BLOCK_LIMIT, ENTRY_PREFIX, entry_location, read_entry
from taichi_forge_runtime.aot._entry_catalog import load_catalog, pack_entries
from taichi_forge_runtime.aot._package_manifest import (
    entry_headers, materialize_manifest, with_entry_headers,
)
from taichi_forge_runtime.aot._indexed_library import IndexedLibrary


def encoded(value):
    return json.dumps(value, separators=(",", ":")).encode()


def write_linked_manifest(view, manifest, out, *, distribution=None):
    from ._indexed import write_production_index

    document = view.document
    return write_production_index(out, manifest, document["targets"], document["target_capabilities"],
                                  prior=view.library, distribution=distribution)


class View:
    value_edits = None
    retired_units = ()

    def __init__(self, path, archive, *, editable=False):
        self.path = path
        self.library = IndexedLibrary(path)
        self.document = self.library.document
        self.manifest = self.library.relink_manifest()
        if editable:
            materialize_manifest(self.manifest)
        self.archive = linker._CompressedMembers(archive)
        self.index = json.loads(archive.read("unified_llvm.json"))
        self.catalog = load_catalog(self.index, archive.read)
        self._logical = {}

    def read(self, name):
        if name not in self._logical:
            self._logical[name] = self.archive.source.read(self.index["members"][name])
        return self._logical[name]

    def entry_document(self, name):
        # Sealed callers are staged after the partial archive was written.
        if name in self._logical:
            return self._logical[name]
        if self.catalog is not None:
            return self.catalog.read(name, self.read)
        return read_entry(name, self.read, self.index["members"].__contains__)


def _capture_signature(facts, formula_calls=()):
    # Compare observations of two independently compiled definitions. The source
    # inventory and the compiled callables themselves are checked separately.
    # The same call signature, logical callees and guards can be captured
    # with or without native relocation information for a subsequent build.
    separate = ("sources", "maps", "typed_leaves", "mixed_value_calls", "shared_value_calls",
                "method_units", "method_calls",
                "inactive_suites", "inactive_inline_operands")
    inputs = {k: v for k, v in facts.items() if k not in separate}
    maps = dict(facts["maps"])
    # Older producers walked set-valued extent dependencies in process hash
    # order. Match only adjacent dimension observations, keeping every guard,
    # argument and resource in place. Do not reorder the actual replay maps.
    used = maps.get("used", ())
    paths = maps.get("capture_paths", ())
    if len(used) == len(paths) and len(used) > 1:
        def dimension(pair):
            (name, schema), (path_name, _) = pair
            return schema[0] == "dimension" and name == path_name

        ordered = []
        for dimensions, group in groupby(zip(used, paths), dimension):
            ordered.extend(sorted(group, key=lambda pair: pair[0][0]) if dimensions else group)
        maps["used"], maps["capture_paths"] = zip(*ordered)
    if formula_calls:
        # Only the direct edge from this edited kernel may appear or disappear.
        # Keep the complete dependency graph for later helper invalidation.
        maps["functions"] = [row for row in maps["functions"]
                             if not (row[:2] == facts["entry"][:2] and row[2] == row[3][1]
                                     and ".".join(row[3][:2]) in formula_calls)]
    for kind in ("functions", "methods"):
        maps[kind] = [[*row[:-1], row[-1][:2]] for row in maps[kind]]
    return hashlib.sha256(json.dumps(dict(inputs, maps=maps), sort_keys=True).encode()).hexdigest()


def load_dependency_rows(directory, state):
    digest = state.get("dependency_rows") if state else None
    if digest:
        try:
            raw = (directory / "dependency-rows.json").read_bytes()
        except OSError:
            return {}
        if hashlib.sha256(raw).hexdigest() == digest:
            return json.loads(raw)
    return {}


def write_dependency_rows(directory, rows):
    packed = encoded(rows)
    (directory / "dependency-rows.json").write_bytes(packed)
    return hashlib.sha256(packed).hexdigest()


_PROJECTION_VERSION = "d2:"


def dependency_key(symbol, record, is_capture):
    # The capture digest binds its scope and observation. Negative visits
    # also depend on a variant stored outside the compressed observation.
    # Rows predating dimension normalization must be projected again from
    # their verified capture, without discarding the native catalog.
    return _PROJECTION_VERSION + (record["digest"] if is_capture else symbol + ":" + encoded(record["variant"]).decode())


def _dependency_row(scope, symbol, record, is_capture, *, compare_body=False, formula_calls=(), typed_calls=None):
    from taichi_forge.aot._package_export.compilation.build_cache import _capture_digest

    packed = base64.b64decode(record["object"], validate=True)
    checksum = record["digest"] if is_capture else symbol
    if _capture_digest(scope, symbol if is_capture else "missing", packed) != checksum:
        raise ValueError("Damaged producer dependency record")
    result = json.loads(zlib.decompress(packed))
    if is_capture and typed_calls is not None:
        # Only the newly compiled slice needs this evidence. Keep all visits,
        # even those with no recorded calls, without retaining the captures.
        facts = result[2]
        calls = [(ref, variants) for ref, _, variants in facts.get("typed_leaves", ())]
        calls.extend(facts.get("shared_value_calls", ()))
        typed_calls[symbol].append(calls)
    imports = json.loads(result[0])["imports"] if is_capture else None
    return dependency_row(scope, record, result, imports, compare_body=compare_body, formula_calls=formula_calls)


def dependency_row(scope, record, result, imports, *, compare_body=False, formula_calls=()):
    """Project decoded capture facts while the producer already owns them."""
    observed = result[2 if imports is not None else 1]
    if compare_body:
        # The edited kernel body acquires a new digest. Compare the original
        # callable identity, its full binding and its resource observations.
        observed["entry"] = observed["entry"][:2]
        # The literal values prove source equivalence during capture replay.
        # They belong to the edited body, not to its argument or resource ABI.
        observed.pop("inactive_thresholds", None)
    maps = observed["maps"]
    targets = [ref for _, _, _, ref in maps["functions"]]
    targets.extend(ref for _, ref in maps["methods"])
    signature = _capture_signature(observed, formula_calls)
    if imports is None:
        rejection = [scope, record["variant"], result[0], signature, result[2]]
        signature = hashlib.sha256(encoded(rejection)).hexdigest()
    return [signature, ".".join(observed["entry"][:2]), sorted({".".join(ref[:2]) for ref in targets}), imports]


def dependency_index(records, *, previous=None, projected=None, edited_kernels=(), edited_helpers=None,
                     formula_calls=(), collect_calls=False):
    """Capture records include transitive device calls and unsuccessful choices."""
    typed_calls = defaultdict(list) if collect_calls and previous is None else None
    if isinstance(records, bytes):
        records = json.loads(records)
    changed = set(edited_kernels).union(edited_helpers) if edited_helpers is not None else None
    users, imports, captures = defaultdict(set), {}, defaultdict(set)
    rejected, missing, origins = defaultdict(list), {}, defaultdict(set)
    rejection_records = {}
    for section in ("captures", "rejections"):
        for scope, rows in records[section].items():
            for symbol, record in rows.items():
                is_capture = section == "captures"
                key = dependency_key(symbol, record, is_capture)
                row = previous.get(key) if previous is not None else None
                if row is None and previous and changed is not None:
                    # The previous projection has identical edges and imports.
                    # Only affected callers need the new comparison signature.
                    # Keep untouched rows under their old key until first use.
                    legacy_key = key.removeprefix(_PROJECTION_VERSION)
                    prior = previous.get(legacy_key)
                    if prior is not None and prior[1] not in changed and changed.isdisjoint(prior[2]):
                        key, row = legacy_key, prior
                if row is None:
                    row = _dependency_row(scope, symbol, record, is_capture, typed_calls=typed_calls)
                if projected is not None:
                    projected[key] = row
                if row[1] in edited_kernels:
                    row = _dependency_row(scope, symbol, record, is_capture, compare_body=True,
                                          formula_calls=formula_calls)
                signature, origin, targets, units = row
                if is_capture:
                    captures[symbol].add(signature)
                    origins[origin].add(symbol)
                    if symbol in imports and imports[symbol] != units:
                        raise ValueError("Conflicting unit imports for " + symbol)
                    imports[symbol] = units
                else:
                    missing[signature] = origin
                    rejection_records.setdefault(signature, []).append((scope, symbol))
                    if origin in edited_kernels:
                        rejected[origin].append(signature)
                for key in targets:
                    if is_capture:
                        users[key].add(symbol)
                    else:
                        rejected[key].append(signature)
    return dict(users={k: sorted(v) for k, v in users.items()}, origins=origins, imports=imports,
                typed_calls=typed_calls or {},
                uncaptured_imports=records.get("uncaptured_imports"),
                unreplayable_callables=records.get("unreplayable_callables"),
                captures={k: sorted(v) for k, v in captures.items()},
                rejected={k: sorted(v) for k, v in rejected.items()}, missing=missing, rejection_records=rejection_records,
                rejection_callers={name: sorted(origins[name]) for name in set(missing.values())})


def standalone_entries(manifest, deps, kernels):
    wanted = set(kernels)
    result = {}
    if wanted.intersection(deps["missing"].values()) or any(deps["users"].get(k) for k in wanted):
        raise ValueError("Kernel has callers or rejected configurations")
    for symbol, row in entry_headers(manifest).items():
        if wanted.isdisjoint(row["definitions"]):
            continue
        name = row["definition"]
        if row["definitions"] != [name] or name in result or symbol not in deps["imports"]:
            raise ValueError("Expected one independently captured entry for " + name)
        result[name] = symbol
    if result.keys() != wanted:
        raise ValueError("Missing independent kernel")
    return result


def _same_array_slots(before, after):
    """Only the scalar element dtype of an existing ndarray slot may change."""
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


def source_module(manifest, definition):
    while definition and definition not in manifest["sources"]:
        definition = definition.rpartition(".")[0]
    if not definition:
        raise ValueError("Missing source module for a captured definition")
    return definition


def _value_types(table):
    return {r["key"]: [(s["indices"], table["types"][s["type"]]) for s in r["value"]] for r in table["kernels"]}


def _rename_values(table, mapping, extra, retired):
    # The C++ writer interns types on first use in the sorted new kernel order.
    rows = {mapping.get(name, name): values for name, values in _value_types(table).items() if name not in retired}
    rows.update(extra)
    types, kernels = {}, []
    for name, values in sorted(rows.items()):
        kernels.append(dict(key=name, value=[dict(indices=i, type=types.setdefault(encoded(t), len(types)))
                                             for i, t in values]))
    return dict(table, types=[json.loads(t) for t in types], kernels=kernels)


def _native_metadata(name, old, part, mapping, sealed, additions, *, retired=()):
    if name == "unified_absent_inputs.json":
        original = json.loads(old.read(name)) if name in old.index["members"] else {}
        current = json.loads(part.read(name)) if name in part.index["members"] else {}
        for device in original.keys() | current.keys():
            before, after = original.get(device, {}), current.get(device, {})
            if any(before.get(s) != after.get(new) for s, new in mapping.items() if s not in sealed):
                raise ValueError("Changed optional input layout for " + device)
        result = {device: dict(sorted((mapping.get(s, s), inputs) for s, inputs in rows.items() if s not in retired))
                  for device, rows in original.items()}
        for device, rows in current.items():
            if any(s in rows for s in additions):
                result.setdefault(device, {}).update((s, rows[s]) for s in sorted(additions) if s in rows)
        result = {d: v for d, v in result.items() if v}
        return json.dumps(result, sort_keys=True, separators=(",", ":")).encode() if result else b""
    if name == "__content__":
        lines = []
        for line in old.read(name).decode().splitlines():
            kind, sep, sym = line.partition(":")
            lines.append(kind + sep + mapping.get(sym, sym))
        if additions:
            lines.extend(line for line in part.read(name).decode().splitlines() if line.partition(":")[2] in additions)
        return "\n".join(sorted(lines)).encode()
    if name == "value_parameters.json":
        table = json.loads((old if name in old.index["members"] else part).read(name))
        if name not in old.index["members"]:
            table["kernels"] = []
        before = _value_types(table)
        after = _value_types(json.loads(part.read(name))) if name in part.index["members"] else {}
        if any(before.get(a) != after.get(b) for a, b in mapping.items() if a not in sealed):
            raise ValueError("Kernel value layout changed")
        table = _rename_values(table, mapping, {s: after[s] for s in additions if s in after}, retired)
        return encoded(table) if table["kernels"] else b""
    return None


def _units(view):
    return set(view.archive.packed_units) | {
        n[len("code_units/"):-3] for n in view.archive.spans if n.startswith("code_units/") and n.endswith(".bc")}


def _stage_units(old, part, new_units, retired, directory, defaults):
    existing = _units(old)
    with (directory / "units.bin").open("wb") as body, (directory / "units.index").open("w", encoding="ascii") as index:
        for digest in sorted((existing - retired) | new_units):
            if digest in existing:
                index.write(f"{digest} baseline\n")
                continue
            raw = defaults.get(digest)
            if raw is None:
                relocated = getattr(part, "relocated_units", None)
                path = relocated / digest if relocated is not None else None
                raw = path.read_bytes() if path is not None and path.is_file() else part.archive.read_unit(digest)
            index.write(f"{digest} {body.tell()} {len(raw)}\n")
            body.write(raw)


def _entry_records(raw):
    return {"component_contracts/" + digest + ".json" for _, digest in json.loads(raw).get("references", ())}


def entry_imports(view):
    """Recover missing evidence from the pinned archive, never from a new symbol."""
    from taichi_forge_runtime.aot._native_records import read_entry_imports

    imports = read_entry_imports(view.archive.source, view.index)
    for symbol in view.library._symbols:
        name = ENTRY_PREFIX + quote(symbol, safe="-_.") + ".json"
        if name not in imports:
            imports[name] = _entry_records(view.entry_document(name))
    return imports


def _entry_span(view, name, indexes):
    members = view.index["members"]
    if view.catalog is None:
        logical, offset, size = entry_location(name, view.read, members.__contains__, indexes)
    else:
        logical, offset, size = view.catalog.location(name)
    physical = members[logical]
    total = view.archive.spans[physical][0].file_size
    if view.catalog is not None and total != view.catalog.sizes[logical]:
        raise ValueError("Invalid retained entry block size")
    if size is not None and (offset + size > total or (logical != name and total > BLOCK_LIMIT)):
        raise ValueError("Invalid packed component entry block")
    return physical.removeprefix("records/"), offset, total if size is None else size, total


def _linked_signatures(rows, current, mapping, *, changed_arguments):
    linked = []
    for row in rows:
        symbol, signature = row["key"], row["value"]
        if symbol in mapping:
            symbol = mapping[symbol]
            if signature != current[symbol]:
                if symbol not in changed_arguments:
                    raise ValueError("Kernel ABI changed")
                signature = current[symbol]
        linked.append(dict(row, key=symbol, value=signature))
    return sorted(linked, key=lambda r: r["key"])


def _write_archive(old, part, mapping, deps, current_deps, out, *, changed_arguments, sealed, additions):
    index = old.index
    new_symbols = set(mapping.values())
    roots = dict(sorted((mapping.get(s, s), part.index["entries"][mapping[s]] if s in mapping else unit)
                        for s, unit in index["entries"].items()))
    current = {r["key"]: r["value"] for r in json.loads(part.read("unified_abi.json"))}
    roots.update((s, part.index["entries"][s]) for s in additions)
    previous = json.loads(old.read("unified_abi.json"))
    for row in previous:
        if row["key"] in sealed:
            current[mapping[row["key"]]] = row["value"]
    signatures = _linked_signatures(previous, current, mapping, changed_arguments=changed_arguments)
    if additions:
        signatures.extend(dict(key=s, value=current[s]) for s in additions)
        signatures.sort(key=lambda row: row["key"])
    extra = {"value_parameters.json", "unified_absent_inputs.json"} & part.index["members"].keys() if additions else ()
    _write_entries(old, part, roots, old.manifest, set(mapping), new_symbols | set(additions), signatures,
                   lambda name: _native_metadata(name, old, part, mapping, sealed, additions), deps, current_deps, out,
                   extra_tables=extra, replacements=mapping)


def _signature_records(old, part, signatures):
    """Retain a verified parameter closure while all its signatures remain live."""
    required = {"signatures/" + row["value"] + ".json" for row in signatures}
    previous = {name for name in old.index["members"] if name.startswith("signatures/")}
    parameters = {name for name in previous if name.startswith("signatures/parameters/")}
    # Changing symbols, order or multiplicity cannot retire a type until the
    # last use of a signature goes away. Only additions need new references.
    if previous - parameters <= required:
        inspect = required - previous
        required.update(parameters)
    else:
        # A removed signature can share types with any surviving signature.
        inspect = required.copy()
    for name in sorted(inspect):
        view = old if name in previous else part
        required.update("signatures/parameters/" + digest + ".json"
                        for digest in json.loads(view.read(name)).get("parameter_types", ()))
    return previous, required


def _write_entries(old, part, roots, manifest, removed, new_symbols, signatures, metadata, deps, current_deps, out,
                   *, extra_tables=(), replacements=None):
    """Seal a complete library from retained and freshly produced entry records."""
    from taichi_forge_runtime.aot._component_storage import reuse_entry_rows
    from taichi_forge_runtime.aot._entry_catalog import entry_name

    index = old.index
    old_units = {index["entries"][s] for s in removed}
    old_units.update(unit for s in removed for unit in deps["imports"][s])
    new_units = {roots[s] for s in new_symbols}
    new_units.update(unit for s in new_symbols for unit in current_deps["imports"][s])
    live = set(roots.values()) | new_units
    live.update(unit for s, units in deps["imports"].items() if s not in removed for unit in units)
    if deps.get("uncaptured_imports") is not None:
        live.update(deps["uncaptured_imports"])
    elif index["entries"].keys() - deps["imports"].keys() and any(
            unit not in live for s in removed for unit in deps["imports"][s]):
        raise ValueError("Missing native import inventory for retained roots")
    previous_records, required_records = _signature_records(old, part, signatures)
    prior = entry_imports(old)
    contract_imports = {}
    for symbol in removed:
        name = ENTRY_PREFIX + quote(symbol, safe="-_.") + ".json"
        previous_records.update(prior[name])

    def records():
        retained, indexes, row_cache = {}, {}, {}
        predecessors = {entry_name(new): entry_name(original) for original, new in (replacements or {}).items()}

        def read_entry_document(name):
            if name in retained:
                return old.entry_document(name)
            raw = part.entry_document(name)
            previous = predecessors.get(name, name)
            if len(raw) >= 1024 and previous in prior and not prior[previous].isdisjoint(required_records):
                raw = reuse_entry_rows(raw, old.entry_document(previous), old.read, required_records, row_cache,
                                       part.read)
            contract_imports[name] = _entry_records(raw)
            required_records.update(contract_imports[name])
            return raw

        headers = entry_headers(manifest)
        for symbol in headers:
            name = ENTRY_PREFIX + quote(symbol, safe="-_.") + ".json"
            if symbol not in new_symbols:
                retained[name] = _entry_span(old, name, indexes)
                contract_imports[name] = prior[name]
                required_records.update(contract_imports[name])
        yield from pack_entries(headers, roots, read_entry_document, retained=retained)
        names = (index["members"].keys() - (previous_records - required_records)) | required_records | set(extra_tables)
        for name in sorted(names):
            if not name.startswith(("component_entry_blocks/", ENTRY_PREFIX)):
                if name == "unified_abi.json":
                    raw = encoded(signatures)
                elif name in index["members"] or name in extra_tables:
                    raw = metadata(name)
                    if raw == b"" and name in ("value_parameters.json", "unified_absent_inputs.json"):
                        continue  # The full producer omits empty parameter tables.
                else:
                    raw = part.read(name)
                yield name, old.index["members"][name].removeprefix("records/") if raw is None else raw

    with tempfile.TemporaryDirectory(dir=out.parent) as directory, zipfile.ZipFile(out, "w") as target:
        directory = Path(directory)
        bindings = {}
        for name, rows in old.index.get("value_bindings", {}).items():
            for slot, digest, symbols in rows:
                retained = [s for s in symbols if s not in removed and s in roots and s not in new_symbols]
                if retained:
                    bindings.setdefault(name, []).append([slot, digest, retained])
        routes, implementations = {}, {}
        first_uses = getattr(part, "first_value_uses", ())
        if old.index["version"] == 5 or first_uses:
            from ._value_functions import merge_routes, value_types

            if old.index["version"] == 5:
                routes = json.loads(old.archive.source.read("value_routes.json"))
                implementations = json.loads(old.archive.source.read("value_implementations.json"))
            routes.update((name, {}) for name in first_uses if name not in routes)
            current_routes = getattr(part, "value_routes", None)
            if current_routes is None:
                current_routes = (json.loads(part.archive.source.read("value_routes.json"))
                                  if part.index["version"] == 5 else {})
            merge_routes(routes, removed | new_symbols, current_routes, new_symbols, implementations,
                         sealed=getattr(part, "sealed_call_sites", (None, {})))
            part.linked_value_types = value_types(routes)
        from taichi_forge_runtime.aot._native_records import read_imports

        # Retain native-only accessors. New and replaced roots must come from
        # the incoming slice, even when an entry keeps the same symbol.
        imports = read_imports(old.archive.source, index["entries"])
        for symbol, unit in roots.items():
            source = current_deps if symbol in new_symbols else deps
            if symbol in source["imports"]:
                imports[unit] = source["imports"][symbol]
        from ._value_functions import restore_direct_units, superseded_units

        fresh, defaults = {}, {}
        if part.value_edits:
            fresh, defaults = part.value_edits.bind(manifest, getattr(part, "linked_value_types", {}), implementations)
        restore_direct_units(routes, implementations, old.archive, defaults)
        retired = superseded_units(roots, imports, routes, implementations)
        # An override can hide a body while its import slot is still live.
        # Only slots without any remaining consumer can lose relocation data.
        old.retired_units = old_units - live
        _stage_units(old, part, (new_units | defaults.keys()) - retired, old.retired_units | retired,
                     directory, defaults)
        linker._write_library(target, old.archive, roots, records(), directory, manifest, value_bindings=bindings,
                              value_routes=routes, implementations=implementations, fresh_values=fresh,
                              root_imports=imports, entry_imports=contract_imports)


def link_replacements(old, part, mapping, targets, changed_modules, out, deps, current_deps, *, sealed=(), additions=()):
    """Replace compiled entries and retain the complete package surrounding them."""
    original = entry_headers(old.manifest)
    changed_arguments = {new for s, new in mapping.items()
                         if original[s]["arguments"] != part.manifest["entries"][new]["arguments"]}
    headers = {mapping.get(s, s): part.manifest["entries"][mapping[s]] if s in mapping else row
               for s, row in original.items()}
    headers.update((s, part.manifest["entries"][s]) for s in sorted(additions))
    old.manifest["entries"] = with_entry_headers(old.manifest["entries"], headers)
    for table in ("entry_bindings", "entry_families"):
        if table in old.manifest:
            rows = {targets.get(s, s): part.manifest[table][targets[s]] if s in targets else row
                    for s, row in entry_headers(old.manifest, table).items()}
            old.manifest[table] = with_entry_headers(old.manifest[table], rows)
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
    for module in changed_modules:
        old.manifest["sources"][module] = part.manifest["sources"][module]
        discovery = old.manifest["dependencies"]["missing_modules"]
        if module in discovery:
            discovery[module] = part.manifest["dependencies"]["missing_modules"][module]
    projections = set(changed_modules) | {source_module(old.manifest, d)
                                          for s in mapping for d in original[s]["definitions"]}
    host_paths = {"host/" + m.replace(".", "/") + suffix for m in projections for suffix in (".py", "/__init__.py")}
    output_root, previous_root, partial_root = out.resolve(), old.path.resolve(), part.path.resolve()
    for name in old.manifest["files"]:
        src = old.path / name
        if name in host_paths:
            src = part.path / name
            old.manifest["files"][name] = part.manifest["files"][name]
        dest = out / name
        if not dest.resolve().is_relative_to(output_root) or not src.resolve().is_relative_to(
                partial_root if name in host_paths else previous_root):
            raise ValueError("Out-of-tree package file: " + name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    _write_archive(old, part, mapping, deps, current_deps, out / "code.tcm",
                   changed_arguments=changed_arguments, sealed=sealed, additions=additions)
    return write_linked_manifest(old, old.manifest, out)
