"""Wire format for sharing repeated definition-package rules across kernels.

Version 99 stores admission/dependency objects as indices into a recipe table.
A recipe joins JSON fragments (one named rule or source per fragment). Logical bindings share
the same dictionary as the physical entries, including per-slot capture overrides.
The public manifest and kernel binding layer see the original logical records.
"""

import json
import zlib
from collections.abc import Mapping
from copy import copy


_SECTIONS = ("admission", "dependencies")
_POOL = "entry_contract_records"
_STORAGE_VERSION = 99


# Entry fragments all use the same wire encoding. encode() creates a fresh
# traversal for each value and can reuse these encoder options across entries.
_json = json.JSONEncoder(ensure_ascii=True, separators=(",", ":")).encode


def _array_fragments(records):
    yield "["
    for i, record in enumerate(records):
        if i:
            yield ","
        yield _json(record)
    yield "]"


def _fragments(section):
    # Keep each named input rule or source dependency intact. Punctuation is
    # explicit so original ordering and independent mutable records survive.
    yield "{"
    for i, (name, group) in enumerate(section.items()):
        if i:
            yield ","
        yield _json(name) + ":"
        if isinstance(group, dict):
            yield "{"
            for j, (key, record) in enumerate(group.items()):
                if j:
                    yield ","
                yield _json(key) + ":" + _json(record)
            yield "}"
        elif isinstance(group, list):
            yield from _array_fragments(group)
        else:
            yield _json(group)
    yield "}"


def encode_manifest(manifest):
    """Select compact storage when its table and references pay for themselves."""
    fragments = {}
    recipes = {}
    original = zlib.compressobj(1)
    original_size = 0
    references = []

    def encode_table(records, sections):
        nonlocal original_size
        headers = {}
        lazy = isinstance(records, _EntryRecords)
        for symbol, entry in (records.headers if lazy else records).items():
            if lazy:
                entry = records._cache.get(symbol, entry)
            header = entry.copy()
            for field in sections:
                section = entry.get(field)
                if lazy and type(section) is int:
                    # Retained declarations already have ordered fragments.
                    pieces = records.pieces(section)
                elif isinstance(section, dict) and section:
                    pieces = tuple(_fragments(section))
                elif field == "captures" and section:
                    # A binding often differs at just one layout member.
                    pieces = tuple(_array_fragments(section))
                else:
                    continue
                recipe = tuple(fragments.setdefault(piece, len(fragments)) for piece in pieces)
                index = recipes.setdefault(recipe, len(recipes))
                header[field] = index
                references.append(index)
                original_size += len(original.compress("".join(pieces).encode("ascii")))
            headers[symbol] = header
        return headers

    tables = {"entries": encode_table(manifest["entries"], _SECTIONS)}
    if manifest.get("entry_bindings"):
        tables["entry_bindings"] = encode_table(manifest["entry_bindings"], ("admission", "captures"))
    if not references:
        return materialize_manifest(manifest)
    pool = dict(version=manifest["version"], fragments=list(fragments), recipes=[list(recipe) for recipe in recipes])
    storage_cost = len(zlib.compress(_json({_POOL: pool, "references": references}).encode("ascii"), 1))
    if storage_cost >= original_size + len(original.flush()):
        return materialize_manifest(manifest)
    return {**manifest, **tables, "version": _STORAGE_VERSION, _POOL: pool}


class _EntryRecords(Mapping):
    def __init__(self, headers, pool):
        self._sections = _SECTIONS
        self.headers = headers
        self._cache = {}
        fragments = pool["fragments"]
        if not isinstance(fragments, list) or not all(type(x) is str for x in fragments):
            raise ValueError("Invalid package contract fragments")
        for recipe in pool["recipes"]:
            if not isinstance(recipe, list) or not all(type(i) is int and 0 <= i < len(fragments) for i in recipe):
                raise ValueError("Invalid package contract fragment reference")
        self._fragments = fragments
        self._recipes = pool["recipes"]

    def __contains__(self, symbol):
        return symbol in self.headers

    def __len__(self):
        return len(self.headers)

    def __iter__(self):
        return iter(self.headers)

    def pieces(self, index):
        if type(index) is not int or not 0 <= index < len(self._recipes):
            raise ValueError("Invalid package entry contract reference")
        return tuple(self._fragments[i] for i in self._recipes[index])

    def section(self, index, expected=dict):
        value = json.loads("".join(self.pieces(index)))
        if not isinstance(value, expected):
            raise ValueError("Expected a definition package contract object")
        return value

    def binding_header(self, symbol):
        # Linking needs code and capture slots, but not the admission tree.
        if symbol in self._cache:
            return self._cache[symbol]
        row = self.headers[symbol]
        if not isinstance(row, dict):
            raise ValueError("Invalid logical entry binding")
        if type(row.get("captures")) is int:
            row["captures"] = self.section(row["captures"], list)
        index = row.get("admission")
        if type(index) is int:
            if not 0 <= index < len(self._recipes):
                raise ValueError("Invalid package entry contract reference")
            return {**row, "admission": None}
        return row

    def _field(self, field, value):
        expected = list if field == "captures" else dict
        if type(value) is int:
            return self.section(value, expected)
        if value is not None and not isinstance(value, expected):
            raise ValueError("Invalid package entry contract reference")
        return value

    def __getitem__(self, symbol):
        if symbol in self._cache:
            return self._cache[symbol]
        entry = self.headers[symbol].copy()
        for field in self._sections:
            if field in entry:
                entry[field] = self._field(field, entry[field])
        return self._cache.setdefault(symbol, entry)


def decode_manifest(document):
    if _POOL not in document and document.get("version") != _STORAGE_VERSION:
        return document
    pool = document.get(_POOL)
    if (
        document.get("version") != _STORAGE_VERSION
        or not isinstance(pool, dict)
        or set(pool) != {"version", "fragments", "recipes"}
        or type(pool["version"]) is not int
        or pool["version"] <= 0
        or pool["version"] == _STORAGE_VERSION
        or not isinstance(pool["recipes"], list)
    ):
        raise ValueError("Invalid definition package contract pool")
    document.pop(_POOL)
    document["version"] = pool["version"]
    entries = document["entries"] = _EntryRecords(document["entries"], pool)
    bindings = document.get("entry_bindings")
    if isinstance(bindings, dict) and bindings:
        # Same pool, independent row caches. Do not decode unused bindings on
        # incremental producer reads or when opening a single numerical entry.
        rows = copy(entries)
        rows.headers, rows._cache = bindings, {}
        rows._sections = ("admission", "captures")
        document["entry_bindings"] = rows
    return document


def entry_headers(manifest, table="entries"):
    """Read symbol edges without expanding admission, capture or dependency recipes."""
    entries = manifest.get(table, {})
    return entries.headers if isinstance(entries, _EntryRecords) else entries


def with_entry_headers(entries, headers):
    """Keep the original pool for retained headers beside logical replacements."""
    if not isinstance(entries, _EntryRecords):
        return headers
    result = copy(entries)
    result.headers = headers
    result._cache = {s: row for s, row in entries._cache.items() if headers.get(s) is entries.headers[s]}
    return result


def validation_admissions(records):
    """Check all referenced sections, without retaining unrelated mutable rows."""
    if not isinstance(records, _EntryRecords):
        for row in records.values():
            yield row.get("admission") or {}
        return
    seen = set()
    for symbol, header in records.headers.items():
        row = records._cache.get(symbol, header)
        for field in records._sections:
            value = row.get(field)
            if type(value) is int:
                # The same recipe can appear in different roles. A validated
                # dependency cannot stand in for an admission or capture check.
                key = (field, value)
                if key in seen:
                    continue
                seen.add(key)
            section = records._field(field, value)
            if field == "admission":
                yield section or {}


def entry_dependencies(manifest, exclude=()):
    """Visit each referenced dependency section once, without opening admission records."""
    entries = manifest["entries"]
    seen = set()
    for symbol, header in entry_headers(manifest).items():
        if symbol in exclude:
            continue
        if isinstance(entries, _EntryRecords):
            header = entries._cache.get(symbol, header)
        dependencies = header.get("dependencies")
        if type(dependencies) is int and isinstance(entries, _EntryRecords):
            if dependencies in seen:
                continue
            seen.add(dependencies)
            dependencies = entries.section(dependencies)
        if dependencies:
            yield dependencies


def materialize_manifest(manifest):
    for table in ("entries", "entry_bindings"):
        if isinstance(manifest.get(table), _EntryRecords):
            manifest[table] = dict(manifest[table])
    return manifest
