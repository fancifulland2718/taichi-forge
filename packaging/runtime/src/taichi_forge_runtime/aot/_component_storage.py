"""Lossless storage of repeated compiler and execution call records.

This is a serialization layer, not a code identity or execution mechanism.
Records retain every field. Readers restore the original contract before any
existing semantic, resource, or device admission checks run.
"""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import re
import zlib


_FORMAT = "component_contract_records_v1"
_LAYOUT_FORMAT = "component_contract_records_v2"
_ENTRY_FORMAT = "component_entry_records_v1"
_ENTRY_SECTIONS_FORMAT = "component_entry_records_v2"
_ENTRY_SECTION_TYPES = {"dimensions": dict, "input_requirements": dict, "functions": list, "methods": list}
_LAYOUT_SECTIONS = frozenset(("resources", "groups", "dimensions", "values"))
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf8")


def _record_file(digest, directory="component_contracts"):
    return directory + "/" + digest + ".json"


def _records(contract):
    for index, value in enumerate(contract.get("entries", ())):
        yield ("entries", index), value
    for index, value in enumerate(contract.get("compilation", {}).get("entries", ())):
        yield ("compilation", "entries", index), value

    def control(value, path):
        if isinstance(value, dict):
            if value.get("kind") == "kernel":
                yield path, value
            else:
                for key, child in value.items():
                    yield from control(child, path + (key,))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                yield from control(child, path + (index,))

    yield from control(contract.get("control"), ("control",))


def _layout_records(contract):
    # A local code specialization need not repeat the common resource/ABI
    # contract. Store entire exact sections, without canonicalizing names,
    # dropping guards, or changing the component's semantic identity.
    for key in sorted(_LAYOUT_SECTIONS):
        if contract.get(key):
            yield (key,), contract[key]
    sources = contract.get("compilation", {}).get("input_sources")
    if sources:
        yield ("compilation", "input_sources"), sources


def _all_records(contract):
    yield from _layout_records(contract)
    yield from _records(contract)


def _entry_group_records(entry):
    # Binding names remain local to each entry. Only exact group values are
    # interned; layouts, source paths, guards and effects are never normalized.
    for name, group in entry.get("contract", {}).get("groups", {}).items():
        yield ("contract", "groups", name), group


def _entry_records(entry):
    yield from _entry_group_records(entry)
    contract = entry.get("contract", {})
    for name, record_type in _ENTRY_SECTION_TYPES.items():
        value = contract.get(name)
        if value and isinstance(value, record_type):
            yield ("contract", name), value


_BINDING_ROWS_FORMAT = "component_entry_records_v3"
_ENTRY_ROWS_FORMAT = "component_entry_records_v4"
# Paths and effects are facts, not names to be resolved again on the host.
# Dict keys belong to the row. List order and multiplicity belong to the entry.
_BINDING_FIELDS = {
    "captures": list, "access_paths": dict, "members": dict, "dense_access": list,
    "method_paths": list, "resource_conditions": list, "constants": list, "static": list,
}
# Two different ordered source lists often share almost all their rows.
# A v3 page indexed bindings only, leaving source lists as ordinary values.
_ROW_FIELDS = {**_BINDING_FIELDS, "methods": list, "functions": list}
# An entry wider than a normal page used to evict its neighbours and
# become a singleton that could never share any rows. Keep independent
# size classes so small readers never have to fetch a wide dictionary.
_PAGE_BYTES = 192 * 1024
_PAGE_LIMITS = tuple(n * _PAGE_BYTES for n in range(1, 5))


def _entry_pages(entries):
    """Group neighboring entries by the actual size of their distinct rows."""
    active = {}

    def locality(name):
        # Physical symbols are digests. Group by the names used for binding
        # instead. This affects only placement, never equality or slot order.
        captures = entries[name].get("contract", {}).get("captures", ())
        keys = [row[0] for row in captures if isinstance(row, (tuple, list)) and row
                and isinstance(row[0], str)] if isinstance(captures, (tuple, list)) else []
        return sorted(keys), name

    for name in sorted(entries, key=locality):
        contract = entries[name].get("contract", {})
        columns = {}
        for key, kind in _ROW_FIELDS.items():
            values = contract.get(key)
            if values and isinstance(values, kind):
                rows = sorted(values.items()) if kind is dict else values
                columns[key] = [_json_bytes(row) for row in rows]
        if not columns:
            continue
        rows = [row for values in columns.values() for row in values]
        unique = dict.fromkeys(rows)
        footprint = len(unique) + sum(map(len, unique))
        limit = next((n for n in _PAGE_LIMITS if footprint <= n), None)
        if limit is None:
            continue
        pool, page, size, expanded = active.get(limit, ({}, {}, 0, 0))
        delta = sum(len(row) + 1 for row in unique if row not in pool)
        if page and size + delta > limit:
            if expanded >= 2 * size and len(page) > 1:
                yield pool, page
            pool, page = {}, {}
            size = expanded = 0
        for row in unique:
            if row not in pool:
                pool[row] = len(pool)
                size += len(row) + 1
        expanded += sum(map(len, rows))
        page[name] = {key: [pool[row] for row in values] for key, values in columns.items()}
        active[limit] = pool, page, size, expanded
    for pool, page, size, expanded in active.values():
        if expanded >= 2 * size and len(page) > 1:
            yield pool, page


def _share_entry_rows(entries, documents):
    locations = {}
    for pool, page in _entry_pages(entries):
        payload = b"[" + b",".join(pool) + b"]"
        if len(payload) < 4096:
            continue
        digest = sha256(payload).hexdigest()
        documents[_record_file(digest)] = payload
        for name, columns in page.items():
            locations[name] = digest, columns
    return locations


def _expand_entry_rows(document, read_bytes, cache):
    refs = document.get("references")
    if not isinstance(refs, list) or not refs or not isinstance(refs[0], list) or len(refs[0]) != 2:
        raise ValueError("Missing entry row dictionary")
    path, digest = refs[0]
    if path != ["rows"] or not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
        raise ValueError("Invalid entry row dictionary")
    payload = read_bytes(_record_file(digest))
    if len(payload) > _PAGE_LIMITS[-1] + 1 or sha256(payload).hexdigest() != digest:
        raise ValueError("Invalid entry row dictionary payload")
    rows = cache.get(digest) if cache is not None else None
    if rows is None:
        rows = json.loads(payload, object_pairs_hook=_unique_record_fields)
        if not isinstance(rows, list):
            raise ValueError("Invalid entry rows")
        if cache is not None:
            if len(cache) >= 4:
                del cache[next(iter(cache))]
            cache[digest] = rows
    entry = document.get("entry_contract")
    if not isinstance(entry, dict) or not isinstance(entry.get("contract"), dict):
        raise ValueError("Invalid entry row contract")
    contract = dict(entry["contract"])
    seen = set()
    fields = _BINDING_FIELDS if document["storage_format"] == _BINDING_ROWS_FORMAT else _ROW_FIELDS
    for key, kind in fields.items():
        slots = contract.get(key)
        if not slots:
            continue
        if not isinstance(slots, list) or any(type(i) is not int or not 0 <= i < len(rows) for i in slots):
            raise ValueError("Invalid entry row index")
        # The final deepcopy preserves aliases inside one document. Do
        # not turn two equal logical positions into a single mutable row.
        values = []
        for i in slots:
            values.append(deepcopy(rows[i]) if i in seen else rows[i])
            seen.add(i)
        if kind is dict:
            if any(not isinstance(row, list) or len(row) != 2 or not isinstance(row[0], str) for row in values):
                raise ValueError("Invalid entry mapping row")
            values = _unique_record_fields(values)
        contract[key] = values
    # The ordinary decoder copies the selected records before returning and
    # verifies the complete expanded entry, including every binding and guard.
    return dict(document, storage_format=_ENTRY_SECTIONS_FORMAT, references=refs[1:],
                entry_contract=dict(entry, contract=contract))


_PATH_FORMAT = "input_paths_v1"


def _pack_input_paths(reads, original):
    """Keep all alternatives local to their input section, including guard order."""
    bindings, alternatives, branches, tests = {}, {}, {}, {}
    for name in sorted(reads):
        paths = reads[name]
        if not isinstance(paths, (list, tuple)):
            return original
        choices = []
        for path in paths:
            if not isinstance(path, (list, tuple)):
                return original
            terms = []
            for test in path:
                if not isinstance(test, (list, tuple)) or len(test) != 2:
                    return original
                # Python equality merges 1, 1.0 and True. Keep the exact wire
                # values even for caller and callee guards with similar tests.
                terms.append(tests.setdefault(_json_bytes(test), len(tests)))
            choices.append(branches.setdefault(tuple(terms), len(branches)))
        bindings[name] = alternatives.setdefault(tuple(choices), len(alternatives))
    prefix = _json_bytes([_PATH_FORMAT, bindings, list(alternatives), list(branches)])
    packed = prefix[:-1] + b",[" + b",".join(tests) + b"]]"
    if len(packed) >= len(original) or _zip_cost("", packed, 6) >= _zip_cost("", original, 6):
        return original
    return packed


def _unpack_input_paths(record):
    if (len(record) != 5 or record[0] != _PATH_FORMAT or not isinstance(record[1], dict)
            or not all(isinstance(rows, list) for rows in record[2:])):
        raise ValueError("Invalid input path record")
    _, bindings, alternatives, branches, tests = record
    if any(not isinstance(test, list) or len(test) != 2 for test in tests):
        raise ValueError("Invalid input path test")

    def resolve(rows, values):
        # Each table is numbered on first use. Reject holes, unused tails,
        # boolean/negative indices and indirect or out-of-range references.
        used = 0
        result = []
        for row in rows:
            if not isinstance(row, list):
                raise ValueError("Invalid input path row")
            items = []
            for index in row:
                if type(index) is not int or not 0 <= index <= used or index >= len(values):
                    raise ValueError("Invalid input path reference")
                used += index == used
                items.append(values[index])
            result.append(items)
        if used != len(values):
            raise ValueError("Unused input path record")
        return result

    paths = resolve(branches, tests)
    choices = resolve(alternatives, paths)
    names = sorted(bindings)
    selected, = resolve([[bindings[name] for name in names]], choices)
    # Tests were parsed from JSON, so only arrays and objects need fresh
    # storage. Expand each occurrence separately, even inside a single path.
    def copy_value(value):
        if type(value) is list:
            return [copy_value(item) for item in value]
        if type(value) is dict:
            return {key: copy_value(item) for key, item in value.items()}
        return value

    return {name: [[copy_value(test) for test in path] for path in rows]
            for name, rows in zip(names, selected)}


_DEVICE_TEMPLATE = "device_entry_template_v1"


def _share_device_templates(entries, documents, imports):
    # Small complete ABIs often fall below the section and row cutoffs.
    # Keep the source identity and semantic key local to each catalog slot.
    groups = {}
    for name, entry in entries.items():
        contract = entry.get("contract", {})
        if (imports[name] or not 512 <= len(documents[name]) <= 8192
                or "entry" not in contract or "semantic_key" not in entry):
            continue
        template = dict(entry, contract=dict(contract))
        del template["entry"], template["semantic_key"], template["contract"]["entry"]
        groups.setdefault(_json_bytes(template), []).append(name)

    for body, names in groups.items():
        if len(names) < 8:
            continue
        digest = sha256(body).hexdigest()
        member = _record_file(digest)
        local = {name: _json_bytes(dict(storage_format=_DEVICE_TEMPLATE, template=digest,
                                        source=entries[name]["contract"]["entry"],
                                        semantic_key=entries[name]["semantic_key"],
                                        sha256=sha256(documents[name]).hexdigest())) for name in names}
        # Include the member headers and reserve space for the edge table.
        # Bound the comparison to one entry block even for very large families.
        sample = names[:max(1, (128 * 1024) // len(documents[names[0]]))]
        before = _zip_cost("", b"".join(documents[name] for name in sample))
        after = _zip_cost("", b"".join(local[name] for name in sample))
        if before - after <= _zip_cost(member, body) + 192:
            continue
        documents[member] = body
        documents.update(local)
        for name in names:
            imports[name].add(member)


def encode_entry_documents(entries, *, imports=None, device=False):
    """Preserve every logical entry while sharing exact records in the library."""
    documents = {}
    pages = _share_entry_rows(entries, documents) if imports is not None else {}
    # Layouts are immutable schema strings. The digest is a property of the
    # exact encoded string, independent of its local binding name.
    layouts, input_paths = {}, {}
    for name, entry in entries.items():
        original = _json_bytes(entry)
        references = []
        contract = dict(entry.get("contract", {}))
        groups = None
        columns = pages[name][1] if name in pages else {}
        for path, value in _entry_records(entry):
            if len(path) == 2 and path[1] in columns:
                continue
            if len(path) == 3 and not isinstance(value, str):
                continue
            if type(value) is str and value in layouts:
                digest = layouts[value]
            else:
                payload = _json_bytes(value)
                # A reference adds a filename, digest and separate ZIP record.
                digest = sha256(payload).hexdigest() if len(payload) >= 1024 else None
                if digest is not None:
                    if path == ("contract", "input_requirements"):
                        if digest not in input_paths:
                            input_paths[digest] = _pack_input_paths(value, payload)
                        payload = input_paths[digest]
                        digest = sha256(payload).hexdigest()
                    documents[_record_file(digest)] = payload
                if type(value) is str:
                    layouts[value] = digest
            if digest is None:
                continue
            references.append([list(path), digest])
            if len(path) == 3:
                if groups is None:
                    groups = contract["groups"] = dict(contract["groups"])
                groups[path[2]] = None
            else:
                contract[path[1]] = None
        references.sort()
        if name in pages:
            digest, columns = pages[name]
            contract.update(columns)
            references.insert(0, [["rows"], digest])
        if imports is not None:
            imports[name] = {_record_file(key) for _, key in references}
        documents[name] = _json_bytes({
            "storage_format": _ENTRY_ROWS_FORMAT if name in pages else _ENTRY_SECTIONS_FORMAT,
            "sha256": sha256(original).hexdigest(),
            "entry_contract": {**entry, "contract": contract},
            "references": references,
        }) if references else original
    if device and imports is not None:
        _share_device_templates(entries, documents, imports)
    return documents


def reuse_entry_rows(raw, previous, read_bytes, retained, cache, read_current):
    """Keep an already live dictionary when a one-entry rebuild loses its neighbours.

    The current compiler supplies the entire new document and digest. Only
    the encoding of byte-identical ordered columns can come from the old one.
    """
    document = json.loads(raw, object_pairs_hook=_unique_record_fields)
    if document.get("storage_format") not in (None, _ENTRY_SECTIONS_FORMAT):
        return raw
    prior = json.loads(previous, object_pairs_hook=_unique_record_fields)
    if prior.get("storage_format") != _ENTRY_ROWS_FORMAT:
        return raw
    reference = prior["references"][0]
    if _record_file(reference[1]) not in retained:
        return raw
    expanded = _expand_entry_rows(prior, read_bytes, cache)["entry_contract"]["contract"]
    entry = document.get("entry_contract", document)
    contract = entry["contract"]
    slots = prior["entry_contract"]["contract"]
    replacement = dict(contract)
    references, verified = [], set()
    for path, digest in document.get("references", ()):
        # A standalone rebuild may store the same ordered source list as
        # one section. Verify its complete payload before replacing that edge.
        if path in (["contract", "methods"], ["contract", "functions"]):
            key = path[1]
            payload = read_current(_record_file(digest))
            if (key in verified or key not in contract or contract[key] is not None or not expanded.get(key)
                    or sha256(payload).hexdigest() != digest or payload != _json_bytes(expanded[key])):
                return raw
            replacement[key] = slots[key]
            verified.add(key)
        else:
            references.append([path, digest])
    for key in _ROW_FIELDS:
        if key in verified:
            continue
        if contract.get(key) or expanded.get(key):
            if key not in contract or key not in expanded or _json_bytes(contract[key]) != _json_bytes(expanded[key]):
                return raw
            replacement[key] = slots[key]
    digest = document["sha256"] if "storage_format" in document else sha256(_json_bytes(entry)).hexdigest()
    packed = _json_bytes(dict(storage_format=_ENTRY_ROWS_FORMAT, sha256=digest,
                              entry_contract=dict(entry, contract=replacement),
                              references=[reference, *references]))
    return packed if len(packed) < len(raw) else raw


def _entry_record_type(path):
    if len(path) == 3 and path[:2] == ["contract", "groups"] and isinstance(path[2], str):
        return str
    if len(path) == 2 and path[0] == "contract":
        return _ENTRY_SECTION_TYPES.get(path[1])
    return None


def decode_entry_document(document, read_bytes, *, row_cache=None, symbol=None):
    """Restore the ordinary entry capture before cold preparation/admission."""
    if isinstance(document, dict) and document.get("storage_format") == _DEVICE_TEMPLATE:
        digest = document.get("template")
        if (set(document) != {"storage_format", "template", "source", "semantic_key", "sha256"}
                or not isinstance(symbol, str) or not isinstance(digest, str) or not _DIGEST.fullmatch(digest)):
            raise ValueError("Invalid device entry template")
        key = (_DEVICE_TEMPLATE, digest)
        template = row_cache.get(key) if row_cache is not None else None
        if template is None:
            raw = read_bytes(_record_file(digest))
            if len(raw) > 8192 or sha256(raw).hexdigest() != digest:
                raise ValueError("Changed device entry template")
            template = json.loads(raw, object_pairs_hook=_unique_record_fields)
            if (not isinstance(template, dict) or not isinstance(template.get("contract"), dict)
                    or {"storage_format", "entry", "semantic_key"} & template.keys()
                    or "entry" in template["contract"]):
                raise ValueError("Invalid device entry template body")
            if row_cache is not None:
                if len(row_cache) >= 4:
                    del row_cache[next(iter(row_cache))]
                row_cache[key] = template
        value = deepcopy(template)
        value.update(entry=symbol, semantic_key=document["semantic_key"])
        value["contract"]["entry"] = document["source"]
        if sha256(_json_bytes(value)).hexdigest() != document["sha256"]:
            raise ValueError("Device entry template does not match catalog slot")
        return value
    if isinstance(document, dict) and document.get("storage_format") in (_ENTRY_ROWS_FORMAT, _BINDING_ROWS_FORMAT):
        document = _expand_entry_rows(document, read_bytes, row_cache)
    if isinstance(document, dict) and document.get("storage_format") == _ENTRY_SECTIONS_FORMAT:
        return _decode_document(document, read_bytes, _ENTRY_SECTIONS_FORMAT, "entry_contract", "component_contracts",
                                _entry_record_type, record_type=(str, dict, list),
                                record_type_for_path=_entry_record_type)
    return _decode_document(document, read_bytes, _ENTRY_FORMAT, "entry_contract", "component_contracts",
                            lambda path: len(path) == 3 and path[:2] == ["contract", "groups"]
                            and isinstance(path[2], str), record_type=str)


def _zip_header_size(name):
    # Local and central-directory headers; generated names have no extras.
    return 76 + 2 * len(name.encode("utf8"))


def _zip_cost(name, payload, level=1):
    compressor = zlib.compressobj(level, zlib.DEFLATED, -15)
    compressed = len(compressor.compress(payload) + compressor.flush())
    return compressed + _zip_header_size(name)


def _unique_record_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate stored record field")
        result[key] = value
    return result


def encode_contract_documents(contracts):
    """Return filename -> bytes, using shared records only if the ZIP shrinks.

    Input keys are component document paths. Compatibility is byte-exact JSON
    equality, including target, ABI and static facts: no names are normalized.
    The comparison uses Module.archive's deflate level and includes extra file
    headers. Small contracts may intentionally retain the original representation.
    """
    return _smallest_documents(contracts, "contract", "component_contracts", (
        (_records, _FORMAT, dict), (_layout_records, _LAYOUT_FORMAT, dict), (_all_records, _LAYOUT_FORMAT, dict),
    ))


def _encode_documents(contracts, records, storage_format, content_key, directory, *, record_type=dict):
    return _smallest_documents(contracts, content_key, directory, ((records, storage_format, record_type),))


def _smallest_documents(contracts, content_key, directory, alternatives):
    original = {name: _json_bytes(contract) for name, contract in contracts.items()}
    best, best_size = original, None
    strings = {}
    for records, storage_format, record_type in alternatives:
        candidate = _shared_documents(contracts, original, records, storage_format, content_key, directory,
                                      record_type, strings)
        if candidate is None:
            continue
        if best_size is None:
            best_size = sum(_zip_cost(name, data, 1) for name, data in original.items())
        size = sum(_zip_cost(name, data, 1) for name, data in candidate.items())
        if size < best_size:
            best, best_size = candidate, size
    return best


def _shared_documents(contracts, original, records, storage_format, content_key, directory, record_type, strings):
    counts, payloads, locations = Counter(), {}, {}
    for name, contract in contracts.items():
        paths = locations[name] = {}
        for path, record in records(contract):
            if not isinstance(record, record_type):
                continue
            cached = strings.get(record) if isinstance(record, str) else None
            if cached is None:
                payload = _json_bytes(record)
                digest = sha256(payload).hexdigest()
                if isinstance(record, str):
                    strings[record] = digest, payload
            else:
                digest, payload = cached
            if payloads.setdefault(digest, payload) != payload:
                raise ValueError("Component record digest collision")
            counts[digest] += 1
            paths[path] = digest
    shared = {digest for digest, count in counts.items() if count > 1}
    if not shared:
        return None

    documents, used = {}, set()
    for name, contract in contracts.items():
        references = []
        paths = {path: digest for path, digest in locations[name].items() if digest in shared}
        parents = {path[:depth] for path in paths for depth in range(len(path))}

        def replace(value, path=()):
            digest = paths.get(path)
            if digest is not None:
                references.append([list(path), digest])
                used.add(digest)
                return None
            if path not in parents:
                return value
            if isinstance(value, dict):
                return {key: replace(child, path + (key,)) for key, child in value.items()}
            if isinstance(value, list):
                return [replace(child, path + (index,)) for index, child in enumerate(value)]
            return value

        remainder = replace(contract)
        documents[name] = _json_bytes({
            "storage_format": storage_format,
            "sha256": sha256(original[name]).hexdigest(),
            content_key: remainder,
            "references": references,
        }) if references else original[name]
    documents.update((_record_file(digest, directory), payloads[digest]) for digest in sorted(used))
    return documents


def decode_contract_document(document, read_bytes):
    """Expand one component; referenced records are direct JSON, never programs."""
    if isinstance(document, dict) and document.get("storage_format") == _LAYOUT_FORMAT:
        return _decode_document(document, read_bytes, _LAYOUT_FORMAT, "contract", "component_contracts", _layout_path)
    return _decode_document(document, read_bytes, _FORMAT, "contract", "component_contracts", _contract_path)


def _contract_path(path):
    return (len(path) == 2 and path[0] == "entries" and type(path[1]) is int
            or len(path) == 3 and path[:2] == ["compilation", "entries"] and type(path[2]) is int
            or len(path) > 1 and path[0] == "control")


def _layout_path(path):
    return (_contract_path(path)
            or len(path) == 1 and path[0] in _LAYOUT_SECTIONS
            or path == ["compilation", "input_sources"])


def _decode_document(document, read_bytes, storage_format, content_key, directory, allowed_path, *, record_type=dict,
                     record_type_for_path=None):
    if not isinstance(document, dict):
        raise ValueError("Unsupported component contract")
    if "storage_format" not in document:
        return document
    if (set(document) != {"storage_format", "sha256", content_key, "references"}
            or document["storage_format"] != storage_format
            or not isinstance(document["sha256"], str)
            or not _DIGEST.fullmatch(document["sha256"])
            or not isinstance(document[content_key], dict)
            or not isinstance(document["references"], list)):
        raise ValueError("Unsupported component contract storage")
    contract, records = deepcopy(document[content_key]), {}
    for reference in document["references"]:
        if (not isinstance(reference, list) or len(reference) != 2
                or not isinstance(reference[0], list) or not reference[0]
                or any(not isinstance(part, str) and type(part) is not int for part in reference[0])
                or not isinstance(reference[1], str) or not _DIGEST.fullmatch(reference[1])):
            raise ValueError("Invalid component record reference")
        path, digest = reference
        # Only declared record positions may be shared; identity/header fields
        # remain in the component document and are validated after expansion.
        if not allowed_path(path):
            raise ValueError("Invalid component record path")
        parent = contract
        try:
            for part in path[:-1]:
                if not (isinstance(parent, dict) and isinstance(part, str)
                        or isinstance(parent, list) and type(part) is int and part >= 0):
                    raise ValueError("Invalid component record path")
                parent = parent[part]
            part = path[-1]
            if not (isinstance(parent, dict) and isinstance(part, str)
                    or isinstance(parent, list) and type(part) is int and part >= 0):
                raise ValueError("Invalid component record path")
            if parent[part] is not None:
                raise ValueError("Component record reference must replace an empty slot exactly once")
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Invalid component record path") from exc
        if digest not in records:
            payload = read_bytes(_record_file(digest, directory))
            if sha256(payload).hexdigest() != digest:
                raise ValueError("Component record digest mismatch")
            record = json.loads(payload, object_pairs_hook=_unique_record_fields)
            if not isinstance(record, record_type):
                raise ValueError("Invalid component compiler record")
            records[digest] = record
        if (record_type_for_path is _entry_record_type and path == ["contract", "input_requirements"]
                and isinstance(records[digest], list) and records[digest][:1] == [_PATH_FORMAT]):
            parent[part] = _unpack_input_paths(records[digest])
            continue
        if record_type_for_path is not None and not isinstance(records[digest], record_type_for_path(path)):
            raise ValueError("Invalid component compiler record type for path")
        # Separate logical calls and component instances must never share mutable
        # Python contract dictionaries as a consequence of disk interning.
        parent[part] = deepcopy(records[digest])
    if sha256(_json_bytes(contract)).hexdigest() != document["sha256"]:
        raise ValueError(f"Expanded {content_key} digest mismatch")
    return contract


def _plan_records(plan):
    def visit(value, path):
        if isinstance(value, dict):
            if value.get("kind") == "kernel":
                yield path, value
            else:
                for key, child in value.items():
                    yield from visit(child, path + (key,))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                yield from visit(child, path + (index,))

    for key in ("operations", "initialization"):
        yield from visit(plan.get(key), (key,))


def encode_plan_documents(plans):
    """Share exact kernel call records; keep control, resources and order intact.

    This is an on-disk representation only. Runtime expands the document before
    the ordinary ExecutionPlan parser and native preparation see it.
    """
    return _encode_documents(plans, _plan_records, "execution_plan_records_v1", "plan", "execution_records")


def decode_plan_document(document, read_bytes):
    """Restore a plan before its existing schema and execution-domain checks."""
    return _decode_document(document, read_bytes, "execution_plan_records_v1", "plan", "execution_records",
                            lambda path: len(path) > 1 and path[0] in ("operations", "initialization"))
