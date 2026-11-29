"""Selective unified relink used by the offline reference-qualified helper benchmark."""

import base64
from collections import defaultdict
import hashlib
import json
import shutil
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
    if any(name.rpartition(".")[0] not in manifest["sources"] for name in definitions.values()):
        raise ValueError("This trial handles free kernel callers")
    return definitions


def replacement_symbols(old, part, definitions):
    by_name = defaultdict(list)
    for sym, entry in part.manifest["entries"].items():
        by_name[entry["definition"]].append(sym)
    mapping = {}
    for sym, definition in definitions.items():
        before = old.manifest["entries"][sym]
        variants = by_name[definition]
        if len(variants) != 1:
            raise ValueError("Partial export must produce one variant of " + definition)
        new = variants[0]
        after = part.manifest["entries"][new]
        if (before["captures"] or after["captures"] or before["arguments"] != after["arguments"]
                or before["definitions"] != [definition] or after["definitions"] != [definition]
                or new in old.manifest["entries"] and new != sym):
            raise ValueError("Changed binding or aliased entry: " + definition)
        mapping[sym] = new
    return mapping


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
    if (old_units | new_units) & old.archive.packed_units.keys():
        raise ValueError("Changing a packed numerical family requires a full link")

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
            return (part if symbol in new_symbols else old).entry_document(name)

        ordered = [ENTRY_PREFIX + quote(s, safe="-_.") + ".json" for s in linker._ordered_entries(old.manifest)]
        for name, raw in pack_entry_blocks(ordered, read_entry_document, level=linker._COMPRESSION_LEVEL):
            write(name, raw)
        for name in sorted(index["members"]):
            if not name.startswith(("component_entry_blocks/", ENTRY_PREFIX)):
                write(name, _native_metadata(name, old, part, mapping))
        for group in index.get("unit_blocks", ()):
            if not old.archive.copy_to(target, "unit_blocks/" + group[0][0] + ".bin"):
                raise ValueError("Missing previous unit block")
        singles = {n[len("code_units/"):-3] for n in old.archive.spans if n.startswith("code_units/")}
        for digest in sorted((singles - (old_units - live)) | new_units):
            name = "code_units/" + digest + ".bc"
            if not old.archive.copy_to(target, name) and not part.archive.copy_to(target, name):
                linker._write_member(target, name, part.archive.read_unit(digest))
        linker._write_member(target, "unified_llvm.json", encoded(dict(index, entries=roots, members=logical)))


def relink(old, part, definitions, deps, current_deps, helpers, out):
    mapping = replacement_symbols(old, part, definitions)
    original = old.manifest["entries"]
    old.manifest["entries"] = {mapping.get(s, s): part.manifest["entries"][mapping[s]] if s in mapping else row
                               for s, row in original.items()}
    changed_modules = {h.rpartition(".")[0] for h in helpers}
    for module in changed_modules:
        old.manifest["sources"][module] = part.manifest["sources"][module]
        discovery = old.manifest["dependencies"]["missing_modules"]
        if module in discovery:
            discovery[module] = part.manifest["dependencies"]["missing_modules"][module]
    projections = changed_modules | {d.rpartition(".")[0] for d in definitions.values()}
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
