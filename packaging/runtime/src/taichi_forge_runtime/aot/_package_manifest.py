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
from functools import lru_cache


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
    retained = {}
    references = []

    def encode_table(records, sections):
        headers = {}
        lazy = isinstance(records, _EntryRecords)
        for symbol, entry in (records.headers if lazy else records).items():
            if lazy:
                entry = records._cache.get(symbol, entry)
            header = entry.copy()
            for field in sections:
                section = entry.get(field)
                source = None
                if lazy and type(section) is int:
                    # Entries and logical bindings may share a pool. Independent
                    # relink inputs can also use the same number for different rules.
                    source = (id(records._recipes), section)
                    if source in retained:
                        header[field] = retained[source]
                        references.append(header[field])
                        continue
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
                if source is not None:
                    retained[source] = index
            headers[symbol] = header
        return headers

    tables = {"entries": encode_table(manifest["entries"], _SECTIONS)}
    if manifest.get("entry_bindings"):
        tables["entry_bindings"] = encode_table(manifest["entry_bindings"], ("admission", "captures"))
    if not references:
        return materialize_manifest(manifest)
    pool = dict(version=manifest["version"], fragments=list(fragments), recipes=[list(recipe) for recipe in recipes])
    storage_cost = len(zlib.compress(_json({_POOL: pool, "references": references}).encode("ascii"), 1))
    # Preserve the original, order-sensitive compression comparison. Cache
    # only a small working set of joined rules and stop once compact wins.
    @lru_cache(maxsize=8)
    def encoded(index):
        return "".join(pool["fragments"][i] for i in pool["recipes"][index]).encode("ascii")

    original = zlib.compressobj(1)
    original_size = 0
    for index in references:
        original_size += len(original.compress(encoded(index)))
        if original_size > storage_cost:
            break
    if original_size <= storage_cost and storage_cost >= original_size + len(original.flush()):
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
        limit = len(fragments)
        for recipe in pool["recipes"]:
            if not isinstance(recipe, list):
                raise ValueError("Invalid package contract fragment reference")
            for i in recipe:
                if type(i) is not int or not 0 <= i < limit:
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

    def validation_reader(self, *, check_only=False):
        """Return a reader scoped to one read-only admission scan."""
        return self.section

    def _binding_captures(self, index):
        return self.section(index, list)

    def binding_header(self, symbol):
        # Linking needs code and capture slots, but not the admission tree.
        if symbol in self._cache:
            return self._cache[symbol]
        row = self.headers[symbol]
        if not isinstance(row, dict):
            raise ValueError("Invalid logical entry binding")
        if type(row.get("captures")) is int:
            row["captures"] = self._binding_captures(row["captures"])
        index = row.get("admission")
        if type(index) is int:
            if not 0 <= index < len(self._recipes):
                raise ValueError("Invalid package entry contract reference")
            return {**row, "admission": None}
        return row

    def __getitem__(self, symbol):
        if symbol in self._cache:
            return self._cache[symbol]
        entry = self.headers[symbol].copy()
        for field in self._sections:
            index = entry.get(field)
            if type(index) is int:
                entry[field] = self.section(index, list if field == "captures" else dict)
            elif index is not None and not isinstance(index, list if field == "captures" else dict):
                raise ValueError("Invalid package entry contract reference")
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


def checked_admissions(records, *, check_only=False):
    """Check the same sections as values() without retaining every logical row.

    A pool index is local to the table and may occur with different expected
    types. Decoded or replaced rows always participate with their live values.
    In check-only mode exhaust the scan without yielding admission objects.
    """
    if not isinstance(records, _EntryRecords):
        for row in records.values():
            value = row.get("admission")
            if not check_only:
                yield value
        return
    read = records.validation_reader(check_only=check_only)
    seen = set()
    for symbol, header in records.headers.items():
        if symbol in records._cache:
            value = records._cache[symbol].get("admission")
            if not check_only:
                yield value
            continue
        for field in records._sections:
            value = header.get(field)
            expected = list if field == "captures" else dict
            if type(value) is int:
                key = field, value
                if key in seen:
                    continue
                seen.add(key)
                value = read(value, expected)
            elif value is not None and not isinstance(value, expected):
                raise ValueError("Invalid package entry contract reference")
            if field == "admission" and not check_only:
                yield value


def materialize_manifest(manifest):
    for table in ("entries", "entry_bindings"):
        if isinstance(manifest.get(table), _EntryRecords):
            manifest[table] = dict(manifest[table])
    return manifest
