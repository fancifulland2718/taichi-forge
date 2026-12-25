"""Share serialized declaration records between bounded frozen receipts.

Only retired pins may refer to another pin. The producer's latest.json
stays complete and whole-package hits need no reconstruction.
"""
from hashlib import sha256
import io
import json
import re
import struct


_MAGIC = b"\x00FDH1"
_HEADER = struct.Struct("<5sB32s32s")
_COPY = struct.Struct("<QQQ")  # literal length, source offset, copy length


def write_declarations(stream, sections):
    """Write the existing compact JSON without staging a whole engine in memory."""
    text = io.TextIOWrapper(stream, encoding="ascii")
    try:
        json.dump(sections, text, separators=(",", ":"))
    finally:
        text.detach()  # The caller owns the file or ZIP member.


def _chunks(raw):
    # A capture group can move when other declarations change. Use JSON
    # string boundaries only as split hints. All copied bytes compare exactly.
    data = memoryview(raw)
    for match in re.finditer(b'":"([^"]{256,})"', raw):
        start, end = match.span(1)
        yield start, data[start:end]


def _copies(raw, source):
    # Local edits often shift a long run by just a few bytes. Match even
    # small JSON records and punctuation without decoding either document.
    size = 16384
    runs = []
    copied = pos = lower = 0
    for start in range(0, len(raw), size):
        block = raw[start:start + size]
        if not source.startswith(block, pos):
            # A short anchor only suggests a position. Verify the entire
            # block and keep source ranges disjoint, as required by _unpack.
            offset = source.find(block[:64], max(lower, pos - size), pos + size)
            if offset < 0 or not source.startswith(block, offset):
                pos += size
                continue
            pos = offset
        if runs and runs[-1][0] + runs[-1][2] == start and runs[-1][1] + runs[-1][2] == pos:
            runs[-1][2] += len(block)
        else:
            runs.append([start, pos, len(block)])
        copied += len(block)
        pos += len(block)
        lower = pos
    if copied * 10 >= len(raw) * 9:
        yield from runs
        return
    # Reordered captures and large insertions need position-independent matches.
    available = {chunk: pos for pos, chunk in _chunks(source)}
    for start, chunk in _chunks(raw):
        offset = available.pop(chunk, None)
        if offset is not None:
            yield start, offset, len(chunk)


def _pack(raw, source, slot):
    result = bytearray(_HEADER.pack(_MAGIC, slot, sha256(source).digest(), sha256(raw).digest()))
    cursor = 0
    for start, offset, length in _copies(raw, source):
        result.extend(_COPY.pack(start - cursor, offset, length))
        result.extend(raw[cursor:start])
        cursor = start + length
    result.extend(_COPY.pack(len(raw) - cursor, 0, 0))
    result.extend(raw[cursor:])
    return result


def _unpack(data, source):
    _, _, basis, expected = _HEADER.unpack_from(data)
    if sha256(source).digest() != basis:
        raise ValueError("Changed declaration history base")
    raw = bytearray()
    cursor = _HEADER.size
    copied = 0
    while True:
        literal, start, size = _COPY.unpack_from(data, cursor)
        cursor += _COPY.size
        copied += size
        if cursor + literal > len(data) or start + size > len(source) or copied > len(source):
            raise ValueError("Invalid declaration history range")
        raw.extend(data[cursor:cursor + literal])
        cursor += literal
        if size == 0:
            break
        raw.extend(source[start:start + size])
    if cursor != len(data) or sha256(raw).digest() != expected:
        raise ValueError("Incomplete declaration history")
    return raw


def _path(directory, slot):
    return directory / f"producer-{slot}-1"


def _parent(path):
    with path.open("rb") as stream:
        prefix = stream.read(_HEADER.size)
    if prefix.startswith(_MAGIC):
        if len(prefix) != _HEADER.size:
            raise ValueError("Truncated declaration history")
        return _HEADER.unpack(prefix)[1]


def _read(directory, slot, available):
    if slot not in available:
        raise ValueError("Invalid or cyclic declaration history")
    raw = _path(directory, slot).read_bytes()
    if not raw.startswith(_MAGIC):
        return raw
    parent = _HEADER.unpack_from(raw)[1]
    return _unpack(raw, _read(directory, parent, available - {slot}))


def restore(directory, slot, slots, digest, write):
    """Restore only when an edit needs the original producer input."""
    path = _path(directory, slot)
    if _parent(path) is not None:
        try:
            raw = _read(directory, slot, set(slots))
        except struct.error as exc:
            raise ValueError("Truncated declaration history") from exc
        if sha256(raw).hexdigest() != digest:
            raise ValueError("Wrong declaration history for frozen receipt")
        write(path.name, raw)


def detach(directory, retained, slots, write):
    """Remove references to retiring slots before committing the next receipt."""
    for slot in retained:
        path = _path(directory, slot)
        try:
            if path.is_file():
                parent = _parent(path)
                if parent is not None and parent not in retained:
                    write(path.name, _read(directory, slot, set(slots)))
        except (ValueError, struct.error):
            # A damaged pin cannot pass verification on the next edit.
            continue


def compact(directory, previous, current, write):
    """Share bytes only with a freshly pinned complete successor."""
    path = _path(directory, previous)
    base = _path(directory, current)
    if (not path.is_file() or path.stat().st_size < 1024 * 1024 or path.samefile(base)
            or base.stat().st_size < _HEADER.size or _parent(path) is not None or _parent(base) is not None):
        return
    raw = path.read_bytes()
    packed = _pack(raw, base.read_bytes(), current)
    if len(packed) < len(raw):
        write(path.name, packed)
