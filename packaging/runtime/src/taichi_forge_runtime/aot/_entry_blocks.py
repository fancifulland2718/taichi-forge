"""Bounded random access to definition-package entry documents in a TCM.

Neighboring definitions share a Deflate window. The logical JSON bytes and
their existing record validation remain unchanged. A lookup inflates one
hash bucket and at most one block, irrespective of other definitions.
"""
from collections import defaultdict
from hashlib import sha256
import json

from ._component_storage import _unique_record_fields

ENTRY_PREFIX = "component_entries/"
BLOCK_PREFIX = "component_entry_blocks/v1/"
INDEX_PREFIX = BLOCK_PREFIX + "index/"
BLOCK_LIMIT = 256 * 1024
RUNTIME_REQUIREMENT = "component_entry_blocks_v1"


def _index_name(name):
    return INDEX_PREFIX + sha256(name.encode("utf8")).hexdigest()[:2] + ".json"


def _block_name(number):
    return BLOCK_PREFIX + str(number) + ".bin"


def _groups(names, read, retained, *, target=BLOCK_LIMIT):
    group, size = [], 0
    for name in names:
        span = retained.get(name)
        data = None if span else read(name)
        length = span[2] if span else len(data)
        if group and size + length > target:
            yield group
            group, size = [], 0
        group.append((name, data, length))
        size += length
    if group:
        yield group


def _block_payload(group, retained, read):
    # Only a complete contiguous cover in the new order can reuse a record.
    # A split, merge, or edit materializes just the affected group.
    first = retained.get(group[0][0])
    if first:
        key, _, _, total = first
        offset = 0
        for name, _, size in group:
            if retained.get(name) != (key, offset, size, total):
                break
            offset += size
        else:
            if offset == total:
                return key
    return b"".join(read(name) if data is None else data for name, data, _ in group)


def pack_entry_blocks(names, read, *, level, retained=None):
    """Pack in definition order. Verified spans can supply whole record digests."""
    indexes = defaultdict(dict)
    number = 0
    retained = retained or {}
    for group in _groups(names, read, retained):
        payload = _block_payload(group, retained, read)
        if len(group) == 1:
            yield group[0][0], payload
            continue
        yield _block_name(number), payload
        offset = 0
        for name, _, size in group:
            index = _index_name(name)
            indexes[index][name] = [number, offset, size]
            offset += size
        number += 1
    for index, entries in sorted(indexes.items()):
        yield index, json.dumps(entries, separators=(",", ":")).encode("utf8")


def entry_location(name, read, exists, indexes=None):
    """Resolve a logical entry to a direct member or an indexed byte range."""
    index_name = _index_name(name)
    if not exists(index_name):
        return name, 0, None
    if indexes is None:
        indexes = {}
    if index_name not in indexes:
        indexes[index_name] = json.loads(read(index_name), object_pairs_hook=_unique_record_fields)
    index = indexes[index_name]
    if not isinstance(index, dict):
        raise ValueError("Invalid packed component entry index")
    if exists(name):
        if name in index:
            raise ValueError(f"Duplicate logical component entry: {name!r}")
        return name, 0, None
    if name not in index:
        raise ValueError(f"Missing packed component entry: {name!r}")
    record = index[name]
    if (not isinstance(record, list) or len(record) != 3
            or any(type(item) is not int or item < 0 for item in record)):
        raise ValueError("Invalid packed component entry range")
    number, start, size = record
    if not size or start + size > BLOCK_LIMIT:
        raise ValueError("Invalid packed component entry range")
    return _block_name(number), start, size


def read_entry(name, read, exists):
    """Resolve exactly one logical document, including older direct members."""
    key, start, size = entry_location(name, read, exists)
    block = read(key)
    if size is None:
        return block
    if len(block) > BLOCK_LIMIT or start + size > len(block):
        raise ValueError("Invalid packed component entry block")
    return block[start:start + size]


def indexed_entry_names(archive):
    """Enumerate logical entries for offline metadata rewrites only."""
    for name in archive.namelist():
        if name.startswith(INDEX_PREFIX):
            entries = json.loads(archive.read(name), object_pairs_hook=_unique_record_fields)
            if not isinstance(entries, dict):
                raise ValueError("Invalid packed component entry index")
            for entry in entries:
                if not entry.startswith(ENTRY_PREFIX) or not entry.endswith(".json") or _index_name(entry) != name:
                    raise ValueError("Invalid packed component entry name")
                yield entry
