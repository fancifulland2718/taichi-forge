"""Bounded storage blocks for unified LLVM roots."""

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


def block_candidates(entries, roots, sizes):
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
            # use the catalog's module or receiver boundary and at most 16 KiB.
            scope, _, leaf = name.rpartition(".")
            if scope and units[0][1] <= SIBLING_LIMIT:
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
