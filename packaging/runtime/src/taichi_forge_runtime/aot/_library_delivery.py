"""Transport a verified indexed release between two independent installations.

An update references bytes of exactly one previous publication. Installed
directories never contain references to that publication or to a build cache.
"""
import hashlib
import os
from pathlib import Path
import re
import tempfile
import zipfile
from ._archive import Archive, Budget, read_bytes
import zlib

from ._indexed_library import IndexedLibrary, _object, digest, encode
from ._native_records import record_spans


_KIND = "forge_indexed_update"
_BLOCK = 1024 * 1024


def _validate_name(name):
    if not isinstance(name, str) or any(
            part in ("", ".", "..") or part.endswith((" ", ".")) or "\\" in part or ":" in part
            or Path(part).is_reserved() for part in name.split("/")):
        raise ValueError("Invalid indexed payload path")


def _member(directory, name):
    _validate_name(name)
    path = directory / name
    if not path.resolve().is_relative_to(directory):
        raise ValueError("Indexed payload escapes package")
    return path


def _inventory(directory):
    raw = read_bytes(_member(directory, "package.json"))
    lib = IndexedLibrary(directory, _object(raw))
    if lib.document["version"] < 4:
        raise ValueError("Delivery requires indexed library version 4")
    host = lib.section("host")
    files = {}
    for relative, key in host["files"].items():
        name = host.get("host_paths", {}).get(relative, relative)
        if name != relative:
            _validate_name(relative)
        _validate_name(name)
        if name in files or name == "package.json":
            raise ValueError("Duplicate indexed payload")
        files[name] = key
    index = lib.index_files()
    index["code.tcm"] = lib.document["tcm_sha256"]
    if files.keys() & index.keys() or "host/__init__.py" not in host["files"]:
        raise ValueError("Invalid indexed payload inventory")
    for name in index:
        _validate_name(name)
    files.update(index)
    for name, key in files.items():
        if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError("Invalid indexed payload digest")
    return raw, files


def _transfer(source, target=None, length=None, *, check=None):
    while length is None or length:
        chunk = source.read(_BLOCK if length is None else min(length, _BLOCK))
        if not chunk:
            if length:
                raise ValueError("Incomplete update span")
            break
        if check is not None:
            check.update(chunk)
        if target is not None:
            target.write(chunk)
        if length is not None:
            length -= len(chunk)


def _sources(directory, files):
    # The import loader and transport agree about direct Host files. A
    # link, redirected payload or non-Host member still needs resolution.
    from ._unified_library import _host_tree

    tree = dict(_host_tree(directory))
    return {name: tree.get(name) or _member(directory, name) for name in files}


def _verify(paths, files):
    for name, key in files.items():
        check = hashlib.sha256()
        with paths[name].open("rb") as src:
            _transfer(src, check=check)
        if check.hexdigest() != key:
            raise ValueError("Changed indexed payload: " + name)


class _VerifiedBase:
    """Check the base in physical order as the plan visits its records.

    Hash skipped bytes too, including removed units and the old directory.
    A backwards reference rereads only its range, never hashes it twice.
    """

    def __init__(self, source):
        self.source = source
        self.source.seek(0)
        self.checked = 0
        self.digest = hashlib.sha256()

    def seek(self, offset):
        if offset > self.checked:
            self.source.seek(self.checked)
            _transfer(self.source, length=offset - self.checked, check=self.digest)
            self.checked = offset
        else:
            self.source.seek(offset)

    def read(self, size):
        start = self.source.tell()
        data = self.source.read(size)
        if start + len(data) > self.checked:
            self.digest.update(data[self.checked - start:])
            self.checked = start + len(data)
        return data

    def finish(self, expected, name="code.tcm"):
        self.source.seek(self.checked)
        _transfer(self.source, check=self.digest)
        if self.digest.hexdigest() != expected:
            raise ValueError("Changed indexed payload: " + name)


def _parts(data, *, directory=False):
    """Yield candidate runs only. Exact wire bytes decide every match."""
    # Restart markers in deflate tables and local-offset fields in ZIP
    # directory entries are hints, never interpreted as trusted structure.
    marker = b"PK\x01\x02" if directory else b"\x00\x00\xff\xff"
    start = 0
    for match in re.finditer(marker, data):
        end = match.start() + 42 if directory else match.end()
        if end <= start or end + (4 if directory else 0) > len(data):
            continue
        yield start, data[start:end]
        start = end
        if directory:
            yield start, data[start:start + 4]
            start += 4
    if start < len(data):
        yield start, data[start:]


def _table(name, length):
    return (4096 <= length <= 8 * _BLOCK and
            (name.startswith("records/") or name in ("unified_llvm.json", "unit_imports.json")))


def _table_parts(archive, previous, current):
    # A content-addressed table acquires a new physical name on edit. Only
    # index retired records and the two mutable tables, with bounded space.
    budget = 8 * _BLOCK
    parts = {}
    for name, (item, length) in previous.items():
        if name.startswith("records/") and name in current:
            continue
        if not _table(name, length) or length > budget:
            continue
        archive.fp.seek(item.header_offset)
        data = archive.fp.read(length)
        budget -= length
        for start, chunk in _parts(data):
            if len(chunk) >= 128:
                parts[chunk] = item.header_offset + start
    return parts


def _append(plan, offset, count):
    if not count:
        return
    if plan and ((offset is None and plan[-1][0] is None) or
                 (plan[-1][0] is not None and plan[-1][0] + plan[-1][1] == offset)):
        plan[-1][1] += count
    else:
        plan.append([offset, count])


def _directory_runs(plan):
    """Batch adjacent copies separated by four-byte offset replacements.

    Keep the same literal stream. A third field lists the unchanged runs
    preceding each replacement, so installation can read the region once.
    """
    result = []
    i = 0
    while i < len(plan):
        offset, size = plan[i]
        widths = []
        while offset is not None and i + 2 < len(plan) and plan[i + 1] == [None, 4]:
            pos, length = plan[i + 2]
            if pos != offset + size + 4 or size + 4 + length > _BLOCK:
                break
            widths.append(plan[i][1])
            size += 4 + length
            i += 2
        result.append([offset, size, widths] if widths else plan[i])
        i += 1
    return result


def _code_plan(old, new, literals, base_digest, expected):
    """Match complete local records even when their order or offsets changed."""
    plan = []
    check = hashlib.sha256()

    def reuse(data, parts, *, directory=False):
        check.update(data)
        for _, chunk in _parts(data, directory=directory):
            offset = parts.get(chunk)
            _append(plan, offset, len(chunk))
            if offset is None:
                literals.write(chunk)

    budget = Budget()
    with Archive(old, budget=budget) as prior, Archive(new, budget=budget) as current:
        previous = record_spans(prior)
        source = _VerifiedBase(prior.fp)
        records = record_spans(current)
        parts = _table_parts(prior, previous, records)
        for name in reversed(records):
            item, count = records[name]
            start = item.header_offset
            old_item, length = previous.get(name, (None, 0))
            # A filename or CRC cannot prove identity. Compare the actual
            # compressed bytes, including local headers and descriptors.
            current.fp.seek(start)
            if length == count:
                offset = old_item.header_offset
                source.seek(offset)
                # Only commit this prefix if the whole record matches. A
                # mismatch replays it into the literal stream from its start.
                candidate = check.copy()
                remaining = count
                while remaining:
                    n = min(_BLOCK, remaining)
                    data = current.fp.read(n)
                    if len(data) != n or data != source.read(n):
                        break
                    candidate.update(data)
                    remaining -= n
                if not remaining:
                    check = candidate
                    _append(plan, offset, count)
                    continue
                current.fp.seek(start)
            if parts and _table(name, count):
                reuse(current.fp.read(count), parts)
            else:
                _append(plan, None, count)
                _transfer(current.fp, literals, count, check=check)

        # Offset changes need not resend thousands of unchanged names.
        # Keep the original bytes even for unusual headers or ZIP64.
        source.seek(prior.start_dir)
        current.fp.seek(current.start_dir)
        while data := current.fp.read(_BLOCK):
            offset = prior.fp.tell()
            before = source.read(len(data))
            if data == before:
                check.update(data)
                _append(plan, offset, len(data))
            else:
                runs = {chunk: offset + pos for pos, chunk in _parts(before, directory=True) if len(chunk) >= 16}
                reuse(data, runs, directory=True)
        source.finish(base_digest)
    if check.hexdigest() != expected:
        raise ValueError("Changed indexed payload: code.tcm")
    return _directory_runs(plan)


def _fresh(destination, *sources):
    path = Path(destination).absolute()
    if os.path.lexists(path):
        raise FileExistsError(path)
    if any(path.resolve().is_relative_to(root) for root in sources):
        raise ValueError("Use a fresh destination outside the published library")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _section_delta(previous, current, key):
    """Reuse already compressed ranges without requiring the same local zlib."""
    if not (4096 <= current.stat().st_size <= 8 * _BLOCK and previous.stat().st_size <= 8 * _BLOCK):
        return None
    target = current.read_bytes()
    if digest(target) != key:
        raise ValueError("Changed indexed section during publication")
    parts = {chunk: start for start, chunk in _parts(previous.read_bytes()) if len(chunk) >= 128}
    plan, literals = [], bytearray()
    for _, chunk in _parts(target):
        offset = parts.get(chunk)
        _append(plan, offset, len(chunk))
        if offset is None:
            literals.extend(chunk)
    if len(literals) + len(encode(plan)) + 128 < len(target):
        return plan, literals
    return None


def _common_prefix(left, right):
    limit = min(len(left), len(right))
    for start in range(0, limit, 4096):
        end = min(start + 4096, limit)
        a, b = left[start:end], right[start:end]
        if a != b:
            return start + len(os.path.commonprefix((a, b)))
    return limit


def _host_delta(previous, current, key, name):
    # Bound both reads. A changed entry symbol or a Host constant can be
    # the only difference in an otherwise large ordinary Python module.
    if not 1024 <= current.stat().st_size <= _BLOCK or previous.stat().st_size > _BLOCK:
        return None
    base, target = previous.read_bytes(), current.read_bytes()
    if digest(target) != key:
        raise ValueError("Payload changed during publication: " + name)
    start = _common_prefix(base, target)
    tail = _common_prefix(base[start:][::-1], target[start:][::-1])
    if start + tail < 128:
        return None
    literals = target[start:len(target) - tail]
    plan = []
    _append(plan, 0, start)
    _append(plan, None, len(literals))
    _append(plan, len(base) - tail, tail)
    # Both alternatives use one deflated payload. Charge the entire raw
    # descriptor and a margin against actual compressed file savings.
    if len(zlib.compress(literals)) + len(encode({name: plan})) + 32 < len(zlib.compress(target)):
        return plan, literals
    return None


def _object_name(key):
    return "objects/" + key + ".json.z"


def write_update(previous, current, destination):
    """Publish only the files and native records missing from an installed base."""
    previous, current = (Path(p).resolve(strict=True) for p in (previous, current))
    destination = _fresh(destination, previous, current)
    base, before = _inventory(previous)
    target, after = _inventory(current)
    changed = {name for name, key in after.items() if before.get(name) != key}
    old = _sources(previous, before)
    new = _sources(current, after)
    _verify(old, {name: key for name, key in before.items() if name != "code.tcm" or name not in changed})
    # Changed files are verified while streaming the exact delivered bytes.
    _verify(new, {name: key for name, key in after.items() if name not in changed})
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "update"
        with zipfile.ZipFile(stage, "w") as z:
            z.writestr(zipfile.ZipInfo("package.json"), target, compress_type=zipfile.ZIP_DEFLATED)
            plan = []
            if "code.tcm" in changed:
                native = zipfile.ZipInfo("native")
                native.compress_type = zipfile.ZIP_DEFLATED
                with z.open(native, "w", force_zip64=True) as literals:
                    try:
                        plan = _code_plan(old["code.tcm"], new["code.tcm"],
                                          literals, before["code.tcm"], after["code.tcm"])
                    except zipfile.BadZipFile as exc:
                        raise ValueError("Invalid indexed payload: code.tcm") from exc
            sections, host_files = {}, {}
            prior = _object(base)["sections"]
            roles = {key: name for name, key in _object(target)["sections"].items()}
            stored = set()
            for name in sorted(changed - {"code.tcm"}):
                key = after[name]
                if key in stored:
                    _verify(new, {name: key})
                else:
                    item = zipfile.ZipInfo("payload/" + key)
                    if key in roles and name == _object_name(key):
                        role = roles[key]
                        delta = _section_delta(old[_object_name(prior[role])], new[name], key)
                        if delta is not None:
                            sections[role], payload = delta
                            z.writestr(item, payload)
                            stored.add(key)
                            continue
                    if name in before and name.startswith("host/") and name.endswith(".py"):
                        delta = _host_delta(old[name], new[name], key, name)
                        if delta is not None:
                            host_files[name], payload = delta
                            z.writestr(item, payload, compress_type=zipfile.ZIP_DEFLATED)
                            stored.add(key)
                            continue
                    if not name.startswith("objects/"):
                        item.compress_type = zipfile.ZIP_DEFLATED
                    check = hashlib.sha256()
                    with new[name].open("rb") as src, z.open(item, "w", force_zip64=True) as dst:
                        _transfer(src, dst, check=check)
                    if check.hexdigest() != key:
                        raise ValueError("Payload changed during publication: " + name)
                    stored.add(key)
            version = 2 if sections or any(len(span) == 3 for span in plan) else 1
            doc = dict(kind=_KIND, version=version, base=digest(base), target=digest(target), code=plan)
            if sections:
                doc["sections"] = sections
            if host_files:
                doc.update(version=3, host=host_files)
            z.writestr(zipfile.ZipInfo("update.json"), encode(doc), compress_type=zipfile.ZIP_DEFLATED)
        # An atomic no-clobber publication, including when two writers race.
        os.link(stage, destination)
    return dict(base=digest(base), target=digest(target), changed=sorted(changed),
                removed=sorted(before.keys() - after.keys()), size=destination.stat().st_size,
                native_bytes=sum(span[1] if span[0] is None else 4 * len(span[2]) if len(span) == 3 else 0
                                 for span in plan))


def _patched_run(old, literals, length, widths):
    if (length > _BLOCK or not isinstance(widths, list) or not widths or
            any(type(n) is not int or n <= 0 for n in widths) or sum(widths) + 4 * len(widths) >= length):
        raise ValueError("Invalid directory update run")
    data = bytearray(old.read(length))
    offsets = literals.read(4 * len(widths))
    if len(data) != length or len(offsets) != 4 * len(widths):
        raise ValueError("Incomplete directory update run")
    pos = 0
    for i, width in enumerate(widths):
        pos += width
        data[pos:pos + 4] = offsets[4 * i:4 * i + 4]
        pos += 4
    return data


def _restore_ranges(path, base_digest, z, plan, dst, check, *, payload, batched=False):
    with path.open("rb") as handle, z.open(payload) as literals:
        size = os.fstat(handle.fileno()).st_size
        old = _VerifiedBase(handle)
        for span in plan:
            if not isinstance(span, list) or not (len(span) == 2 or batched and len(span) == 3):
                raise ValueError("Invalid update span")
            offset, length = span[:2]
            if type(length) is not int or length <= 0:
                raise ValueError("Invalid update span length")
            z.budget.reserve(length)
            if offset is None and len(span) == 2:
                _transfer(literals, dst, length, check=check)
            else:
                if type(offset) is not int or offset < 0 or offset + length > size:
                    raise ValueError("Invalid update base offset")
                old.seek(offset)
                if len(span) == 3:
                    data = _patched_run(old, literals, length, span[2])
                    check.update(data)
                    dst.write(data)
                else:
                    _transfer(old, dst, length, check=check)
        old.finish(base_digest, path.name)
        if literals.read(1):
            raise ValueError("Trailing update data")


def apply_update(previous, update, destination):
    """Install a trusted update into a new standalone directory. Never import Host."""
    previous = Path(previous).resolve(strict=True)
    destination = _fresh(destination, previous)
    base, before = _inventory(previous)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp, Archive(update) as z:
        if len(set(z.namelist())) != len(z.infolist()):
            raise ValueError("Duplicate update member")
        doc = _object(z.read("update.json"))
        if (doc.get("kind") != _KIND or type(doc.get("version")) is not int or doc["version"] not in (1, 2, 3)
                or doc.get("base") != digest(base) or not isinstance(doc.get("code"), list)):
            raise ValueError("Incompatible update or mismatched base")
        stage = Path(tmp) / "library"
        stage.mkdir()
        raw = z.read("package.json")
        if digest(raw) != doc.get("target"):
            raise ValueError("Changed update descriptor")
        (stage / "package.json").write_bytes(raw)
        target = IndexedLibrary(stage)
        if target.document["version"] < 4:
            raise ValueError("Delivery requires indexed library version 4")
        expected = {"package.json", "update.json"}
        sources = _sources(previous, before)
        directories = {stage}
        plans = doc.get("sections", {})
        if not isinstance(plans, dict) or (plans and doc["version"] < 2):
            raise ValueError("Invalid indexed section update")
        prior = _object(base)["sections"]
        patches = {}
        for role, spans in plans.items():
            if role not in prior or not isinstance(spans, list) or not spans:
                raise ValueError("Invalid indexed section update")
            key = target.document["sections"][role]
            if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key) or key in patches:
                raise ValueError("Invalid indexed section target")
            patches[key] = (_object_name(prior[role]), spans)
        used = set()

        def install(name, key):
            # The private staging tree starts empty. Only regular files
            # with validated inventory names are created in it.
            path = stage / name
            if path.parent not in directories:
                path.parent.mkdir(parents=True, exist_ok=True)
                if stage not in path.parent.resolve(strict=True).parents:
                    raise ValueError("Indexed payload escapes package")
                directories.add(path.parent)
            check = hashlib.sha256()
            with path.open("xb") as dst:
                if before.get(name) == key:
                    with sources[name].open("rb") as src:
                        _transfer(src, dst, check=check)
                elif name == "code.tcm":
                    expected.add("native")
                    _restore_ranges(sources[name], before[name], z, doc["code"], dst, check,
                                    payload="native", batched=doc["version"] >= 2)
                else:
                    payload = "payload/" + key
                    expected.add(payload)
                    if key in patches:
                        original, spans = patches[key]
                        _restore_ranges(sources[original], before[original], z, spans, dst, check, payload=payload)
                        used.add(key)
                    else:
                        with z.open(payload) as src:
                            _transfer(src, dst, check=check)
            if check.hexdigest() != key:
                raise ValueError("Changed indexed payload: " + name)

        # The verified Host section owns the rest of the physical inventory.
        host = target.document["sections"]["host"]
        if not isinstance(host, str) or not re.fullmatch("[0-9a-f]{64}", host):
            raise ValueError("Invalid Host section identifier")
        first = "objects/" + host + ".json.z"
        install(first, host)
        _, after = _inventory(stage)
        host_files = doc.get("host", {})
        if (not isinstance(host_files, dict) or ("host" in doc and not host_files)
                or bool(host_files) != (doc["version"] == 3)):
            raise ValueError("Invalid Host file update")
        for name, spans in host_files.items():
            # Paths are authorized by both verified inventories. A packet
            # cannot name arbitrary files as range sources.
            if (not name.startswith("host/") or not name.endswith(".py") or name not in before
                    or name not in after or before[name] == after[name] or after[name] in patches
                    or not isinstance(spans, list) or not spans):
                raise ValueError("Invalid Host file update")
            patches[after[name]] = (name, spans)
        # _restore_ranges hashes each patched base, including skipped bytes.
        _verify(sources, {name: key for name, key in before.items()
                          if name != "code.tcm" and name not in host_files and after.get(name) != key})
        for name, key in after.items():
            if name != first:
                install(name, key)
        if target.document["version"] >= 5:
            target.discovery_manifest(target.document["targets"][0])
        if used != patches.keys() or expected != set(z.namelist()) or bool(doc["code"]) != ("native" in expected):
            raise ValueError("Unexpected update members")
        if os.path.lexists(destination):
            raise FileExistsError(destination)
        stage.rename(destination)
    return target.document
