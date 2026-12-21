"""Write indexed distributions from producer records or a completed unified library."""
import json
from pathlib import Path
import shutil
import tempfile
import zlib

from taichi_forge_runtime.aot._indexed_library import (
    INTERFACE, KIND, PARTS, SLOT_FIELDS, IndexedLibrary, _object, _restore_provenance, digest, encode, interface_key,
)

from ._digests import file_digest


def build_metadata(directory, document=None):
    """Read just the declared inputs used by the frozen and Host schedulers."""
    if document is None:
        document = json.loads((directory / "package.json").read_bytes())
    if "base" in document:
        return document["base"]
    reader = IndexedLibrary(directory, document)
    base = dict(reader.section("context"), module_roots=document["exports"])
    if document["version"] == 1:
        base.update(reader.section("provenance"))
    else:
        _restore_provenance(base, reader.section("provenance"))
    return base


def _provenance(base):
    part = {key: base[key] for key in PARTS["provenance"] if key in base}
    if "dependencies" in part:
        part["dependencies"] = {k: v for k, v in part["dependencies"].items() if k != "local_roots"}
    return part


def metadata_updates(document, base, *, host=False):
    """Prepare only revised evidence and Host inventory for a verified copy."""
    updates = {}
    if "base" not in document:
        sections = document["sections"]
        before = set(sections.values())
        parts = {"provenance": _provenance(base)}
        if document["version"] == 1 and "dependencies" in base:
            parts["provenance"]["dependencies"] = base["dependencies"]
        if host:
            parts["host"] = {key: base[key] for key in PARTS["host"] if key in base}
        for name, part in parts.items():
            data = zlib.compress(encode(part), 1)
            key = sections[name] = digest(data)
            if key not in before:
                updates["objects/" + key + ".json.z"] = data
        # Two empty sections may reference the same object. Only retire
        # unreferenced files on the new, still private copy.
        for key in before.difference(sections.values()):
            updates["objects/" + key + ".json.z"] = None
    updates["package.json"] = encode(document)
    return updates


def apply_updates(stage, updates):
    for name, data in updates.items():
        path = stage / name
        if data is None:
            path.unlink()
        else:
            path.write_bytes(data)


def _sections(base):
    context = dict(base)
    context.pop("module_roots")
    entries = context.pop("entries")
    for name, fields in PARTS.items():
        part = {key: context.pop(key) for key in fields if key in context}
        if name == "provenance" and "dependencies" in part:
            details = part["dependencies"]
            context["dependencies"] = {k: details[k] for k in ("local_roots",) if k in details}
            part = _provenance(part)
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


def write_index(stage, base, targets, target_capabilities, tcm_sha256, *, prior=None):
    """Write directly from producer records into a private staging tree."""
    sections = {}
    document = dict(kind=KIND, version=3, exports=base["module_roots"], sections=sections,
                    targets=targets, target_capabilities=target_capabilities, tcm_sha256=tcm_sha256)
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
    return document


def write_production_index(stage, manifest, targets, capabilities):
    from taichi_forge_runtime.aot._package_manifest import encode_manifest

    return write_index(stage, encode_manifest(manifest), targets, capabilities, file_digest(stage / "code.tcm"))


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
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch) / "library"
        document = write_index(stage, base, original["targets"], original["target_capabilities"],
                               original["tcm_sha256"], prior=prior)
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
