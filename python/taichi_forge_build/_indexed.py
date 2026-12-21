"""Publish an indexed distribution from a completed unified library."""
from pathlib import Path
import shutil
import tempfile
import zlib

from taichi_forge_runtime.aot._indexed_library import (
    INTERFACE, KIND, PARTS, SLOT_FIELDS, IndexedLibrary, _object, digest, encode, interface_key,
)

from ._digests import file_digest


def _sections(base):
    context = dict(base)
    context.pop("module_roots")
    entries = context.pop("entries")
    for name, fields in PARTS.items():
        part = {key: context.pop(key) for key in fields if key in context}
        if name == "provenance" and "dependencies" in part:
            details = part["dependencies"] = dict(part["dependencies"])
            context["dependencies"] = {k: details.pop(k) for k in ("local_roots",) if k in details}
        yield name, part
    yield "context", context
    definitions, interfaces = {}, {}
    slots, numbers, identities = [], {}, []

    def intern(slot):
        raw = encode(slot)
        if raw not in numbers:
            numbers[raw] = len(slots)
            slots.append(slot)
            identities.append(digest(raw))
        return numbers[raw]

    for symbol, row in entries.items():
        contract = row.copy()
        if contract.pop("symbol") != symbol:
            raise ValueError("Physical entry symbol mismatch")
        definition = contract.pop("definition")
        interface = {key: contract.pop(key) for key in INTERFACE if key in contract}
        for field in SLOT_FIELDS:
            if field in interface:
                interface[field] = [intern(slot) for slot in interface[field]]
        key = interface_key(interface, identities)
        interfaces.setdefault(key, interface)
        definitions.setdefault(definition, {})[symbol] = [key, contract]
    yield "interfaces", dict(rows=interfaces, slots=slots)
    yield "definitions", definitions


def publish_indexed_library(source, destination, *, previous=None):
    """Build a standalone distribution at a fresh path. Leave the input intact."""
    source, destination = Path(source).resolve(strict=True), Path(destination).resolve()
    if destination.exists() or source in destination.parents:
        raise ValueError("Use a fresh destination outside the source package")
    original = _object((source / "package.json").read_bytes())
    if original.get("kind") != "forge_unified_definition_library" or original.get("version") != 2:
        raise ValueError("Expected a version 2 unified definition library")
    base = original["base"]
    try:
        prior = IndexedLibrary(previous) if previous is not None else None
    except (ValueError, OSError):
        prior = None
    sections = {}
    document = dict(kind=KIND, version=3, exports=base["module_roots"], sections=sections,
                    **{key: original[key] for key in ("targets", "target_capabilities", "tcm_sha256")})
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch) / "library"
        objects = stage / "objects"
        objects.mkdir(parents=True)
        for name, part in _sections(base):
            raw = encode(part)
            if prior is not None:
                # Compare the actual serialized contract. Matching names alone
                # cannot authorize reuse. Published objects are immutable.
                try:
                    old = prior._read(name)
                    if zlib.decompress(old) == raw:
                        key = prior.document["sections"][name]
                        path = objects / (key + ".json.z")
                        if not path.exists():
                            path.write_bytes(old)
                        sections[name] = key
                        continue
                except (ValueError, OSError, zlib.error):
                    pass
            data = zlib.compress(raw, 1)
            key = sections[name] = digest(data)
            path = objects / (key + ".json.z")
            if not path.exists():
                path.write_bytes(data)
        (stage / "package.json").write_bytes(encode(document))
        if IndexedLibrary(stage).unified_document() != original:
            raise ValueError("Lossy indexed library projection")
        for relative, checksum in {**base["files"], "code.tcm": original["tcm_sha256"]}.items():
            name = base.get("host_paths", {}).get(relative, relative)
            path = (source / name).resolve(strict=True)
            target = (stage / name).resolve()
            if (source not in path.parents or stage not in target.parents or target.exists()
                    or (target != stage / "code.tcm" and stage / "host" not in target.parents)):
                raise ValueError("Invalid library payload path")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            if file_digest(target) != checksum:
                raise ValueError("Package payload changed: " + relative)
        if not (stage / "code.tcm").is_file() or not (stage / "host/__init__.py").is_file():
            raise ValueError("Incomplete library payload")
        stage.rename(destination)
    return document
