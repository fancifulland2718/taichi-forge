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


def encode_entry_documents(entries, *, imports=None):
    """Encode each entry identically when built alone or as part of a library."""
    documents = {}
    for name, entry in entries.items():
        original = _json_bytes(entry)
        references = []
        contract = dict(entry.get("contract", {}))
        groups = None
        for path, value in _entry_records(entry):
            if len(path) == 3 and not isinstance(value, str):
                continue
            payload = _json_bytes(value)
            # Inline small fields; a content reference adds a filename, a
            # digest and a separate ZIP record. No trial compression is needed.
            if len(payload) < 1024:
                continue
            digest = sha256(payload).hexdigest()
            documents[_record_file(digest)] = payload
            references.append([list(path), digest])
            if len(path) == 3:
                if groups is None:
                    groups = contract["groups"] = dict(contract["groups"])
                groups[path[2]] = None
            else:
                contract[path[1]] = None
        if imports is not None:
            imports[name] = {_record_file(key) for _, key in references}
        documents[name] = _json_bytes({
            "storage_format": _ENTRY_SECTIONS_FORMAT,
            "sha256": sha256(original).hexdigest(),
            "entry_contract": {**entry, "contract": contract},
            "references": sorted(references),
        }) if references else original
    return documents


def _entry_record_type(path):
    if len(path) == 3 and path[:2] == ["contract", "groups"] and isinstance(path[2], str):
        return str
    if len(path) == 2 and path[0] == "contract":
        return _ENTRY_SECTION_TYPES.get(path[1])
    return None


def decode_entry_document(document, read_bytes):
    """Restore the ordinary entry capture before cold preparation/admission."""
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
