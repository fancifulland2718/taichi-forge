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
    raw = _member(directory, "package.json").read_bytes()
    lib = IndexedLibrary(directory, _object(raw))
    if lib.document["version"] != 4:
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

    def finish(self, expected):
        self.source.seek(self.checked)
        _transfer(self.source, check=self.digest)
        if self.digest.hexdigest() != expected:
            raise ValueError("Changed indexed payload: code.tcm")


def _code_plan(old, new, literals, base_digest, expected):
    """Match complete local records even when their order or offsets changed."""
    plan = []
    check = hashlib.sha256()

    def append(offset, count):
        if not count:
            return
        if plan and ((offset is None and plan[-1][0] is None) or
                     (plan[-1][0] is not None and plan[-1][0] + plan[-1][1] == offset)):
            plan[-1][1] += count
        else:
            plan.append([offset, count])

    with zipfile.ZipFile(old) as prior, zipfile.ZipFile(new) as current:
        previous = record_spans(prior)
        source = _VerifiedBase(prior.fp)
        records = record_spans(current)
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
                    append(offset, count)
                    continue
                current.fp.seek(start)
            append(None, count)
            _transfer(current.fp, literals, count, check=check)

        # The directory includes physical offsets. A helper update normally
        # leaves the entire prefix untouched. Never reconstruct ZIP metadata.
        source.seek(prior.start_dir)
        current.fp.seek(current.start_dir)
        while True:
            data = current.fp.read(8192)
            if not data:
                break
            check.update(data)
            offset = prior.fp.tell()
            if data == source.read(len(data)):
                append(offset, len(data))
            else:
                append(None, len(data))
                literals.write(data)
        source.finish(base_digest)
    if check.hexdigest() != expected:
        raise ValueError("Changed indexed payload: code.tcm")
    return plan


def _fresh(destination, *sources):
    path = Path(destination).absolute()
    if os.path.lexists(path):
        raise FileExistsError(path)
    if any(path.resolve().is_relative_to(root) for root in sources):
        raise ValueError("Use a fresh destination outside the published library")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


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
            stored = set()
            for name in sorted(changed - {"code.tcm"}):
                key = after[name]
                if key in stored:
                    _verify(new, {name: key})
                else:
                    item = zipfile.ZipInfo("payload/" + key)
                    if not name.startswith("objects/"):
                        item.compress_type = zipfile.ZIP_DEFLATED
                    check = hashlib.sha256()
                    with new[name].open("rb") as src, z.open(item, "w", force_zip64=True) as dst:
                        _transfer(src, dst, check=check)
                    if check.hexdigest() != key:
                        raise ValueError("Payload changed during publication: " + name)
                    stored.add(key)
            doc = dict(kind=_KIND, version=1, base=digest(base), target=digest(target), code=plan)
            z.writestr(zipfile.ZipInfo("update.json"), encode(doc), compress_type=zipfile.ZIP_DEFLATED)
        # An atomic no-clobber publication, including when two writers race.
        os.link(stage, destination)
    return dict(base=digest(base), target=digest(target), changed=sorted(changed),
                removed=sorted(before.keys() - after.keys()), size=destination.stat().st_size,
                native_bytes=sum(length for offset, length in plan if offset is None))


def _restore_code(path, base_digest, z, plan, dst, check):
    with path.open("rb") as handle, z.open("native") as literals:
        size = os.fstat(handle.fileno()).st_size
        old = _VerifiedBase(handle)
        for span in plan:
            if not isinstance(span, list) or len(span) != 2:
                raise ValueError("Invalid update span")
            offset, length = span
            if type(length) is not int or length <= 0:
                raise ValueError("Invalid update span length")
            if offset is None:
                _transfer(literals, dst, length, check=check)
            else:
                if type(offset) is not int or offset < 0 or offset + length > size:
                    raise ValueError("Invalid update base offset")
                old.seek(offset)
                _transfer(old, dst, length, check=check)
        old.finish(base_digest)
        if literals.read(1):
            raise ValueError("Trailing native update data")


def apply_update(previous, update, destination):
    """Install a trusted update into a new standalone directory. Never import Host."""
    previous = Path(previous).resolve(strict=True)
    destination = _fresh(destination, previous)
    base, before = _inventory(previous)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp, zipfile.ZipFile(update) as z:
        if len(set(z.namelist())) != len(z.infolist()):
            raise ValueError("Duplicate update member")
        doc = _object(z.read("update.json"))
        if (doc.get("kind") != _KIND or type(doc.get("version")) is not int or doc["version"] != 1
                or doc.get("base") != digest(base) or not isinstance(doc.get("code"), list)):
            raise ValueError("Incompatible update or mismatched base")
        stage = Path(tmp) / "library"
        stage.mkdir()
        raw = z.read("package.json")
        if digest(raw) != doc.get("target"):
            raise ValueError("Changed update descriptor")
        (stage / "package.json").write_bytes(raw)
        target = IndexedLibrary(stage)
        if target.document["version"] != 4:
            raise ValueError("Delivery requires indexed library version 4")
        expected = {"package.json", "update.json"}
        sources = _sources(previous, before)
        directories = {stage}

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
                    _restore_code(sources[name], before[name], z, doc["code"], dst, check)
                else:
                    payload = "payload/" + key
                    expected.add(payload)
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
        _verify(sources, {name: key for name, key in before.items()
                          if name != "code.tcm" and after.get(name) != key})
        for name, key in after.items():
            if name != first:
                install(name, key)
        if expected != set(z.namelist()) or bool(doc["code"]) != ("native" in expected):
            raise ValueError("Unexpected update members")
        if os.path.lexists(destination):
            raise FileExistsError(destination)
        stage.rename(destination)
    return target.document
