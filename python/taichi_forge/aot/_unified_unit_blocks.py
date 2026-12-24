"""Bounded storage blocks for unified and device LLVM roots."""

from collections import defaultdict
import hashlib
import zlib

from taichi_forge_runtime.aot._native_records import BLOCK_LIMIT, block_name, index_blocks

STRIPE = 1024
SIBLING_LIMIT = 4 * STRIPE


def _sibling_blocks(rows):
    # Split on stable source names, not unit hashes or sorted positions. An
    # insertion can split one leaf without moving all later entries. The key
    # only chooses storage neighbours. Each lane keeps its own full digest.
    pending = [[(int.from_bytes(hashlib.sha256(name.encode()).digest(), "big"), unit)
                for name, unit in rows]]
    while pending:
        group = pending.pop()
        if len(group) <= 4:
            if len(group) > 1:
                yield tuple(unit for _, unit in group)
            continue
        keys = [key for key, _ in group]
        bits = (min(keys) ^ max(keys)).bit_length()
        if not bits:
            continue  # No split possible. Leave these units separate.
        mask = 1 << (bits - 1)
        pending.append([row for row in group if row[0] & mask])
        pending.append([row for row in group if not row[0] & mask])


def block_candidates(entries, roots, sizes, *, sibling_limit=SIBLING_LIMIT):
    # A shared physical root has one deterministic owner even across aliases.
    owners = {}
    for symbol, header in entries.items():
        digest = roots[symbol]
        name = header["definition"]
        if digest not in owners or name < owners[digest]:
            owners[digest] = name
    families = defaultdict(list)
    for digest, name in owners.items():
        if sizes[digest] <= BLOCK_LIMIT:
            families[name].append((digest, sizes[digest]))
    siblings = defaultdict(list)
    for name in sorted(families):
        units = families[name]
        if len(units) == 1:
            # Keep existing variant blocks intact. For small standalone roots
            # use the catalog's module or receiver boundary.
            scope, _, leaf = name.rpartition(".")
            if scope and units[0][1] <= sibling_limit:
                siblings[scope].append((leaf, units[0]))
            continue
        group, total = [], 0
        for digest, size in sorted(units, key=lambda member: (member[1], member[0])):
            if len(group) == 4 or total + size > BLOCK_LIMIT:
                if len(group) > 1:
                    yield tuple(group)
                group, total = [], 0
            group.append((digest, size))
            total += size
        if len(group) > 1:
            yield tuple(group)
    for rows in siblings.values():
        if len(rows) > 1:
            yield from _sibling_blocks(rows)


def stripe_units(units):
    return b"".join(unit[offset:offset + STRIPE]
                    for offset in range(0, max(map(len, units)), STRIPE) for unit in units)


def unpack_units(group, data):
    if len(data) != sum(size for _, size in group):
        raise ValueError("Invalid unified LLVM unit block size")
    result = {digest: bytearray() for digest, _ in group}
    cursor = 0
    for offset in range(0, max(size for _, size in group), STRIPE):
        for digest, size in group:
            if offset < size:
                span = min(STRIPE, size - offset)
                result[digest].extend(data[cursor:cursor + span])
                cursor += span
    return result


def deflate_size(data, level):
    return len(zlib.compress(data, level)) - 6  # exclude the zlib header and Adler32


def verify_unit(digest, data):
    if not data.startswith(b"BC\xc0\xde") or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Invalid unified LLVM unit: {digest}")
    return data


def pack_device_units(directory, entries, *, level):
    """Group device roots within a receiver, leaving imports and aliases alone.

    Compare actual Deflate costs including both ZIP headers, the lane names
    and their integrity records. Hold at most one block of bitcode at a time.
    """
    import json
    import re

    from taichi_forge_runtime.aot._native_records import DEVICE_BLOCKS

    roots = {key: key[11:] for key in entries if re.fullmatch(r"definition_[0-9a-f]{64}", key)
             and (directory / (key + ".bc")).is_file()}
    sizes = {key: (directory / (symbol + ".bc")).stat().st_size for symbol, key in roots.items()}
    rows = {key: entries[key] for key in roots}

    def overhead(name):
        return 76 + 2 * len(name)  # local and central headers, ASCII names

    def encode(data):
        return json.dumps(data, separators=(",", ":")).encode()

    def name(key):
        return "definition_" + key + ".bc"

    savings, groups = 0, []
    for group in block_candidates(rows, roots, sizes, sibling_limit=BLOCK_LIMIT // 4):
        lanes = [(directory / name(key)).read_bytes() for key, _ in group]
        direct = sum(deflate_size(data, level) + overhead(name(key)) for (key, _), data in zip(group, lanes))
        table = [(hashlib.sha256(data).hexdigest(), size, key) for (key, size), data in zip(group, lanes)]
        block = stripe_units(lanes)
        member = block_name(table)
        gain = direct - deflate_size(block, level) - overhead(member)
        if gain <= deflate_size(encode(table), level):
            continue
        path = directory / member
        path.parent.mkdir(exist_ok=True)
        # The same digest may also be the first lane of another candidate.
        if path.exists():
            continue
        path.write_bytes(block)
        groups.append(table)
        savings += gain
    if not groups:
        return set()
    data = encode(groups)
    if savings <= deflate_size(data, level) + overhead(DEVICE_BLOCKS):
        return {block_name(group) for group in groups}
    (directory / DEVICE_BLOCKS).write_bytes(data)
    return {name(key) for group in groups for _, _, key in group}
