"""Read the experimental indexed distribution of a unified LLVM library.

Storage identity is separate from numerical identity. Only the TCM can say
which implementation an entry or typed call uses.
"""
from copy import deepcopy
from functools import cached_property
import hashlib
import json
from pathlib import Path
import re
import zipfile
import zlib

from ._component_storage import _unique_record_fields
from ._package_manifest import _EntryRecords

KIND = "forge_indexed_definition_library"
PARTS = {
    "host": ("files", "host_paths", "application_modules", "entry_module", "host_contexts",
             "jit_dependency_modules", "error_interfaces"),
    "resources": ("owners", "field_groups", "device_resources", "owner_templates",
                  "preparation_owners", "construction_owners", "declaration_factories"),
    "selection": ("entry_families", "entry_bindings", "function_entries", "closure_entries",
                  "input_families", "target_selections"),
    "provenance": ("sources", "dependencies", "discovery", "producer_only"),
    "rules": ("entry_contract_records",),
}
INTERFACE = ("arguments", "captures", "compile_options", "resource_effects")
SECTIONS = {*PARTS, "context", "definitions", "interfaces"}


def encode(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _object(data):
    result = json.loads(data, object_pairs_hook=_unique_record_fields)
    if not isinstance(result, dict):
        raise ValueError("Expected a library object")
    return result


def _restore_provenance(base, section):
    # Runtime imports use local_roots. All other discovery facts can stay
    # compressed until an application explicitly asks for the full manifest.
    if set(section) - set(PARTS["provenance"]) or (set(section) - {"dependencies"}).intersection(base):
        raise ValueError("Misplaced provenance fields")
    details = section.get("dependencies", {})
    if "local_roots" in details or ("dependencies" in section and "dependencies" not in base):
        raise ValueError("Invalid provenance import boundary")
    base.update((k, v) for k, v in section.items() if k != "dependencies")
    if details:
        base["dependencies"].update(details)


class _IndexedEntries(_EntryRecords):
    """Keep shared interfaces in read-only headers until a symbol is used."""

    def __init__(self, entries):
        if isinstance(entries, _EntryRecords):
            self.headers = entries.headers
            self._sections = entries._sections
            self._fragments, self._recipes = entries._fragments, entries._recipes
        else:
            self.headers = entries
            self._sections = ()
            self._fragments, self._recipes = [], []
        self._cache = {}

    def __getitem__(self, symbol):
        if symbol not in self._cache:
            entry = super().__getitem__(symbol)
            for key in INTERFACE:
                if key in entry:
                    entry[key] = deepcopy(entry[key])
        return self._cache[symbol]


class IndexedLibrary:
    """Read independent sections, or restore the full logical contract."""

    def __init__(self, directory, document=None):
        self.directory = Path(directory).resolve(strict=True)
        if document is None:
            document = _object((self.directory / "package.json").read_bytes())
        if (document.get("kind") != KIND or type(document.get("version")) is not int
                or document["version"] not in (1, 2)
                or not isinstance(document.get("sections"), dict)
                or set(document["sections"]) != SECTIONS):
            raise ValueError("Unsupported indexed definition library")
        self.document = document
        self._sections = {}

    def _read(self, name):
        key = self.document["sections"][name]
        if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError("Invalid library object identifier")
        path = (self.directory / "objects" / (key + ".json.z")).resolve(strict=True)
        if self.directory not in path.parents:
            raise ValueError("Library object escapes package")
        data = path.read_bytes()
        if digest(data) != key:
            raise ValueError("Changed library section: " + name)
        return data

    def section(self, name):
        if name not in self._sections:
            data = self._read(name)
            try:
                self._sections[name] = _object(zlib.decompress(data))
            except zlib.error as error:
                raise ValueError("Invalid compressed library section: " + name) from error
        return self._sections[name]

    def _entries(self, selected=None, *, shared=False):
        interfaces = self.section("interfaces")
        for key, value in interfaces.items():
            if not isinstance(value, dict) or set(value) - set(INTERFACE) or digest(encode(value)) != key:
                raise ValueError("Invalid entry interface")
        result = {}
        for definition, variants in self.section("definitions").items():
            if not isinstance(variants, dict):
                raise ValueError("Invalid definition variants")
            for symbol, pair in variants.items():
                if (symbol in result or not isinstance(pair, list) or len(pair) != 2
                        or not isinstance(pair[0], str) or pair[0] not in interfaces
                        or not isinstance(pair[1], dict)
                        or set(pair[1]).intersection(("definition", "symbol", *INTERFACE))):
                    raise ValueError("Invalid definition link")
                if selected is not None and symbol not in selected:
                    continue
                # The public manifest is mutable. No decoded interface can
                # leak changes from one symbol to a different binding.
                result[symbol] = dict(pair[1], symbol=symbol, definition=definition,
                                      **(interfaces[pair[0]] if shared else deepcopy(interfaces[pair[0]])))
        return result

    def runtime_manifest(self, target):
        from ._unified_library import select_manifest

        document = self._document(runtime=True)
        manifest = select_manifest(document, target)
        manifest["entries"] = _IndexedEntries(manifest["entries"])
        restore = None
        if self.document["version"] == 2:
            # Verify at open and retain the checked bytes. A later package
            # replacement must not change an already loaded manifest.
            snapshot = self._read("provenance")

            def restore(base):
                _restore_provenance(base, _object(zlib.decompress(snapshot)))

        return manifest, restore

    def unified_document(self):
        return self._document(runtime=False)

    def _document(self, *, runtime):
        base = dict(self.section("context"))
        for name, fields in PARTS.items():
            if name == "provenance" and self.document["version"] == 2:
                if not runtime:
                    _restore_provenance(base, self.section(name))
                continue
            part = self.section(name)
            if set(part) - set(fields) or set(part).intersection(base):
                raise ValueError("Misplaced library fields: " + name)
            base.update(part)
        if "entries" in base or "module_roots" in base:
            raise ValueError("Duplicate library definitions or exports")
        base.update(entries=self._entries(shared=runtime), module_roots=self.document["exports"])
        return dict(kind="forge_unified_definition_library", version=2, base=base,
                    **{key: self.document[key] for key in ("targets", "target_capabilities", "tcm_sha256")})

    @cached_property
    def _names(self):
        # A single physical symbol can stand for several proven definitions.
        names = {}
        for name, variants in self.section("definitions").items():
            for symbol, (_, row) in variants.items():
                for identity in (name, *row.get("definitions", ())):
                    names.setdefault(identity, set()).add(symbol)
        return names

    def trace(self, definition, target):
        """Trace entry choices without importing Host modules or preparing code."""
        from ._package import _entry_contract
        from ._package_manifest import decode_manifest

        if target not in self.document["targets"]:
            raise ValueError("Unavailable library target")
        variants = self.implementations(definition)
        selection = self.section("selection")
        bindings = {key: row for key, row in selection.get("entry_bindings", {}).items()
                    if row["code"] in variants}
        entries = self._entries(variants)
        projected = decode_manifest(dict(version=self.section("context")["version"], entries=entries,
                                          entry_bindings=bindings, **self.section("rules")))
        contracts = {key: _entry_contract(projected, key) for key in (*entries, *bindings)}
        families = {}
        symbols = set(contracts)
        pending = dict(selection.get("entry_families", {}))
        while pending:
            linked = {key for key, family in pending.items()
                      if any(row["symbol"] in symbols for row in family.get("variants", ()))
                      or not symbols.isdisjoint(family.get("owner_inputs", {}).values())}
            if not linked:
                break
            for key in linked:
                families[key] = pending.pop(key)
            symbols.update(linked)
        return deepcopy(dict(implementations=variants, contracts=contracts, families=families,
                             capabilities=self.document["target_capabilities"].get(target, [])))

    @cached_property
    def _native(self):
        path = (self.directory / "code.tcm").resolve(strict=True)
        if self.directory not in path.parents:
            raise ValueError("Code archive escapes package")
        check = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                check.update(block)
            if check.hexdigest() != self.document["tcm_sha256"]:
                raise ValueError("Package payload changed: code.tcm")
            with zipfile.ZipFile(stream) as archive:
                def read(name):
                    return _object(archive.read(name)) if name in archive.NameToInfo else {}
                return (read("unified_llvm.json")["entries"], read("value_routes.json"),
                        read("value_implementations.json"))

    @cached_property
    def _calls(self):
        _, routes, overrides = self._native
        by_entry, by_helper = {}, {}
        for helper, signatures in routes.items():
            for signature, units in signatures.items():
                for original, users in units.items():
                    selected = overrides.get(helper, {}).get(signature, original)
                    for symbol in users:
                        by_helper.setdefault(helper, set()).add(symbol)
                        by_entry.setdefault(symbol, []).append(dict(helper=helper, signature=signature,
                                                                    original=original, selected=selected))
        return by_entry, by_helper

    def implementations(self, definition):
        """Resolve actual entry units and typed function overrides by symbol."""
        entries, _, _ = self._native
        calls, _ = self._calls
        return {symbol: dict(unit=entries[symbol], calls=deepcopy(calls.get(symbol, [])))
                for symbol in sorted(self._names[definition])}

    def consumers(self, helper):
        """Reverse lookup for the typed routes present in this archive."""
        _, by_helper = self._calls
        symbols = by_helper.get(helper, set())
        return {name: sorted(symbols.intersection(variants))
                for name, variants in self._names.items() if not symbols.isdisjoint(variants)}
