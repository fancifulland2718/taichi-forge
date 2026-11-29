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


def dependency_index(raw):
    """Capture records include transitive device calls and unsuccessful choices."""
    from taichi_forge.aot._package_build_cache import _capture_digest

    records = json.loads(raw)
    users, imports, rejected = defaultdict(set), {}, set()
    for section in ("captures", "rejections"):
        for scope, rows in records[section].items():
            for symbol, record in rows.items():
                packed = base64.b64decode(record["object"], validate=True)
                is_capture = section == "captures"
                checksum = record["digest"] if is_capture else symbol
                if _capture_digest(scope, symbol if is_capture else "missing", packed) != checksum:
                    raise ValueError("Damaged producer dependency record")
                result = json.loads(zlib.decompress(packed))
                facts = result[2 if is_capture else 1]["maps"]
                if is_capture:
                    native = json.loads(result[0])
                    if symbol in imports and imports[symbol] != native["imports"]:
                        raise ValueError("Conflicting unit imports for " + symbol)
                    imports[symbol] = native["imports"]
                targets = [ref for _, _, _, ref in facts["functions"]]
                targets.extend(ref for _, ref in facts["methods"])
                for ref in targets:
                    key = ".".join(ref[:2])
                    if is_capture:
                        users[key].add(symbol)
                    else:
                        rejected.add(key)
    return dict(users={k: sorted(v) for k, v in users.items()}, imports=imports, rejected=sorted(rejected))


def affected_entries(manifest, deps, helpers):
    result = set()
    for helper in helpers:
        if helper in deps["rejected"] or helper not in deps["users"]:
            raise ValueError("No complete positive capture for " + helper)
        result.update(deps["users"][helper])
    definitions = {sym: manifest["entries"][sym]["definition"] for sym in sorted(result)}
    return definitions


def source_module(manifest, definition):
    while definition and definition not in manifest["sources"]:
        definition = definition.rpartition(".")[0]
    if not definition:
        raise ValueError("Missing source module for a captured definition")
    return definition


def _selections(manifest, symbols):
    """Identify a specialization by its public callers and their actual choices."""
    entries = manifest["entries"]
    choices, families = defaultdict(list), {}
    for family, row in manifest["entry_families"].items():
        variants = row.get("variants", ())
        if not any(v["symbol"] in symbols for v in variants):
            continue
        # An inherited implementation can be exported under several public owners.
        if any(v["symbol"] not in entries for v in variants):
            raise ValueError("Nested entry binding requires ordinary export: " + family)
        names = entries[variants[0]["symbol"]]["definitions"]
        public_names = [n for n in names if _family_symbol(n, variants) == family]
        if len(public_names) != 1 or public_names[0] in families:
            raise ValueError("Cannot uniquely identify public entry family " + family)
        public = public_names[0]
        families[public] = family
        for variant in variants:
            choices[variant["symbol"]].append((public, json.dumps(variant["selection"], sort_keys=True)))
    selected = {}
    for symbol in symbols:
        key = entries[symbol]["definition"], tuple(sorted(choices[symbol]))
        if key in selected:
            raise ValueError("Ambiguous capture for " + key[0])
        selected[key] = symbol
    return selected, families


def _family_symbol(name, variants):
    return "family_" + hashlib.sha256(json.dumps([name, variants], sort_keys=True).encode()).hexdigest()


def replacement_symbols(old, part, definitions, current_deps, helpers):
    updated = set().union(*(current_deps["users"].get(h, ()) for h in helpers))
    updated.intersection_update(part.manifest["entries"])
    before, families = _selections(old.manifest, definitions)
    after, new_families = _selections(part.manifest, updated)
    if before.keys() != after.keys() or families.keys() != new_families.keys():
        raise ValueError("Changed entry selections in the partial export")
    mapping = {s: after[k] for k, s in before.items()}
    for s, new in mapping.items():
        left, right = old.manifest["entries"][s], part.manifest["entries"][new]
        if (left.keys() != right.keys() or any(left[k] != right[k] for k in left.keys() - {"symbol", "dependencies"})
                or new != s and new in old.manifest["entries"]):
            raise ValueError("Changed entry binding: " + left["definition"])
    family_map = {}
    for name, family in families.items():
        row = old.manifest["entry_families"][family]
        variants = [dict(v, symbol=mapping.get(v["symbol"], v["symbol"])) for v in row["variants"]]
        new = new_families[name]
        if dict(row, variants=variants) != part.manifest["entry_families"][new]:
            raise ValueError("Changed public family contract: " + name)
        family_map[family] = new
    return mapping, family_map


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
    if name == "__content__":
        lines = []
        for line in old.read(name).decode().splitlines():
            kind, sep, sym = line.partition(":")
            lines.append(kind + sep + mapping.get(sym, sym))
        return "\n".join(sorted(lines)).encode()
    if name == "unified_abi.json":
        rows = json.loads(old.read(name))
        current = {r["key"]: r["value"] for r in json.loads(part.read(name))}
        if any(current[mapping[r["key"]]] != r["value"] for r in rows if r["key"] in mapping):
            raise ValueError("Kernel ABI changed")
        return encoded(_rename_rows(rows, mapping))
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


def _write_archive(old, part, mapping, deps, current_deps, out):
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
        previous_records.update(_entry_records(old.entry_document(name)))
    required_records = set()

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
            raw = (part if symbol in new_symbols else old).entry_document(name)
            required_records.update(_entry_records(raw))
            return raw

        ordered = [ENTRY_PREFIX + quote(s, safe="-_.") + ".json" for s in linker._ordered_entries(old.manifest)]
        for name, raw in pack_entry_blocks(ordered, read_entry_document, level=linker._COMPRESSION_LEVEL):
            write(name, raw)
        names = (index["members"].keys() - (previous_records - required_records)) | required_records
        for name in sorted(names):
            if not name.startswith(("component_entry_blocks/", ENTRY_PREFIX)):
                write(name, _native_metadata(name, old, part, mapping) if name in index["members"] else part.read(name))
        with tempfile.TemporaryDirectory(dir=out.parent) as directory:
            blocks = _write_units(target, old, part, roots, new_units, old_units - live, Path(directory))
        result = dict(version=3 if blocks else 2, entries=roots, members=logical)
        if blocks:
            result["unit_blocks"] = blocks
        linker._write_member(target, "unified_llvm.json", encoded(result))


def relink(old, part, definitions, deps, current_deps, helpers, out):
    mapping, families = replacement_symbols(old, part, definitions, current_deps, helpers)
    original = old.manifest["entries"]
    old.manifest["entries"] = {mapping.get(s, s): part.manifest["entries"][mapping[s]] if s in mapping else row
                               for s, row in original.items()}
    old.manifest["entry_families"] = {
        families.get(s, s): part.manifest["entry_families"][families[s]] if s in families else row
        for s, row in old.manifest["entry_families"].items()}
    changed_modules = {h.rpartition(".")[0] for h in helpers}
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
    _write_archive(old, part, mapping, deps, current_deps, out / "code.tcm")
    result = dict(old.document, base=encode_manifest(old.manifest),
                  tcm_sha256=hashlib.sha256((out / "code.tcm").read_bytes()).hexdigest())
    (out / "package.json").write_bytes(encoded(result))
    return mapping
