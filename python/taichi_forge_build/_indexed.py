"""Write indexed distributions from producer records or a completed library."""
import json
from pathlib import Path
import re
import shutil
import tempfile
import zlib

from taichi_forge_runtime.aot._indexed_library import (
    INTERFACE, KIND, PARTS, SLOT_FIELDS, IndexedLibrary, _object, digest, encode, interface_key,
)

from ._digests import file_digest


def deflate_table(data, level, *, raw=False, inventory=False):
    """Allow exact range reuse across edits of digest-bearing tables."""
    codec = zlib.compressobj(level, zlib.DEFLATED, -15 if raw else 15)
    start = 0
    chunks = []
    # Source and Host inventories carry a digest per file. Resynchronize
    # sooner there, keeping wider windows for repetitive definition records.
    minimum, anchors = (1024, b"048c") if inventory else (4096, b"0")
    for match in re.finditer(rb"[0-9a-f]{64}", data):
        end = match.end()
        if end - start >= minimum and data[end - 1] in anchors:
            chunks.append(codec.compress(data[start:end]) + codec.flush(zlib.Z_FULL_FLUSH))
            start = end
    tail = codec.compress(data[start:])
    if start and not raw:
        # The final Adler-32 changes even when the last run (often the whole
        # import audit) is identical. Keep that checksum outside the run.
        tail += codec.flush(zlib.Z_FULL_FLUSH)
    chunks.append(tail + codec.flush())
    return chunks


def _section_bytes(name, data):
    # Resetting the window in repetitive schemas loses significant sharing.
    # Only split frequently edited inventories with high-entropy keys.
    if name in ("definitions", "host", "provenance") and len(data) >= 8192:
        return b"".join(deflate_table(data, 6, inventory=name != "definitions"))
    return zlib.compress(data, 1)


class CaptureSlots:
    """Own completed physical and logical slot records for one indexed producer."""

    def __init__(self):
        self._slots = {}
        self.references = 0

    def retain(self, entry):
        from copy import deepcopy

        captures = entry.get("captures")
        if not captures:
            return
        result = []
        for slot in captures:
            self.references += 1
            raw = encode(slot)
            stored = self._slots.get(raw)
            if stored is None:
                # Break links back to the evolving schema and its field values.
                stored = self._slots[raw] = deepcopy(slot)
            # Tuples and lists can have the same wire spelling. Do not
            # substitute a different Python record during declaration analysis.
            result.append(stored if stored == slot else slot)
        entry["captures"] = result

    def statistics(self):
        return dict(capture_references=self.references, distinct_capture_records=len(self._slots))


def export_result(directory, descriptor, *, files_only):
    """Preserve the logical export API without persisting a second manifest."""
    reader = IndexedLibrary(directory, descriptor)
    if files_only:
        # Packaging needs the actual payload inventory, never device definitions.
        from ._frozen import manifest_for_files

        base = reader.discovery_manifest(descriptor["targets"][0])
        result = manifest_for_files(reader.unified_header(base))
    else:
        result = reader.unified_document()
    files = dict(result["base"]["files"])
    files.update(reader.index_files())
    result["base"]["files"] = files
    return result


def build_metadata(directory, document=None):
    """Read just the declared inputs used by the frozen and Host schedulers."""
    return IndexedLibrary(directory, document).build_metadata()


def _provenance(base, starts=None):
    part = {key: base[key] for key in PARTS["provenance"] if key in base}
    if "dependencies" in part:
        details = {k: v for k, v in part["dependencies"].items() if k != "local_roots"}
        # Keep the audit walk after the file digests. Changing a discovery
        # start should not invalidate compressed ranges of unchanged inputs.
        # Preserve traversal order within each list, including duplicate edges.
        if starts is not None:
            del part["dependencies"]
            for field in ("missing_modules", "roots", "import_edges"):
                if field in details:
                    details[field] = details.pop(field)
        part["dependencies"] = details
        # A package seed expands to every source below it. Retain the
        # original request only if the import audit cannot supply it.
        if starts is not None and starts != part["dependencies"].get("roots"):
            part["source_roots"] = starts
    return part


def metadata_updates(document, base, *, host=False):
    """Prepare only revised evidence and Host inventory for a verified copy."""
    starts = base["module_roots"] if document["version"] >= 5 else None
    parts = {"provenance": _provenance(base, starts)}
    if host:
        parts["host"] = {key: base[key] for key in PARTS["host"] if key in base}
        if document["version"] >= 5:
            parts["host"].pop("entry_module", None)
    return _section_updates(document, parts)


def publication_updates(library, *, distribution=None, discovery=None):
    """Project verified changes onto an otherwise complete library."""
    from taichi_forge_runtime.aot._distribution import fingerprint, validate

    document = library.document
    updated = dict(document, sections=document["sections"].copy())
    parts = {}
    if discovery is not None:
        starts, report = discovery
        base = library.build_metadata()
        # A local relink must already account for every changed input. A
        # new audit can replace traversal order, never hide a stale source.
        current = base["dependencies"]
        if any(current[key] != report[key] for key in ("visited", "missing_modules", "local_roots")):
            raise ValueError("Discovery differs from the linked sources")
        base["dependencies"] = report
        parts["provenance"] = _provenance(base, starts)
    if distribution is not None:
        base = library.discovery_manifest(document["targets"][0])
        updated["distribution"] = contract = validate(distribution, base)
        parts["context"] = dict(library.section("context"), distribution_sha256=fingerprint(contract))
    return _section_updates(updated, parts)


def _section_updates(document, parts):
    updates = {}
    sections = document["sections"]
    before = set(sections.values())
    for name, part in parts.items():
        data = _section_bytes(name, encode(part))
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


def _definition_order(entries):
    # The catalog restores one definition at a time. Assign interface slots
    # in that same order on the first export too. Interleaved variants then
    # keep their slot ordinals across a relink. Preserve first occurrence
    # of definitions and the original variant order within each definition.
    groups = {}
    for symbol, row in entries.items():
        groups.setdefault(row["definition"], []).append((symbol, row))
    for group in groups.values():
        yield from group


def _sections(base, *, shared=False, distribution=None):
    context = dict(base)
    context.pop("module_roots")
    if distribution is not None:
        from taichi_forge_runtime.aot._distribution import fingerprint

        context.pop("module_root")
        context.pop("entry_module")
        context["distribution_sha256"] = fingerprint(distribution)
    entries = context.pop("entries")
    for name, fields in PARTS.items():
        part = {key: context.pop(key) for key in fields if key in context}
        if name == "provenance" and "dependencies" in part:
            details = part["dependencies"]
            context["dependencies"] = {k: details[k] for k in ("local_roots",) if k in details}
            part = _provenance(part, base["module_roots"] if distribution else None)
        yield name, part
    yield "context", context
    definitions, interfaces = {}, {}
    slots, numbers, identities = [], {}, []

    # Retained slots are owned by the input tables for this entire pass.
    # Object identity avoids serializing the same live record repeatedly.
    # Newly produced copies still require a byte-for-byte comparison.
    visited = {}

    def intern(slot):
        if shared and id(slot) in visited:
            return visited[id(slot)]
        raw = encode(slot)
        if raw not in numbers:
            numbers[raw] = len(slots)
            slots.append(slot)
            identities.append(digest(raw))
        if shared:
            visited[id(slot)] = numbers[raw]
        return numbers[raw]

    for symbol, row in _definition_order(entries):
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


def write_index(stage, base, targets, target_capabilities, tcm_sha256, *, prior=None, shared=False,
                distribution=None, device=False):
    """Write directly from producer records into a private staging tree."""
    sections = {}
    document = dict(kind=KIND, sections=sections, targets=targets,
                    target_capabilities=target_capabilities, tcm_sha256=tcm_sha256)
    if distribution is not None:
        document.update(version=5, distribution=distribution)
    else:
        document.update(version=6 if device else 4, exports=base["module_roots"])
    objects = stage / "objects"
    objects.mkdir(parents=True)
    for name, part in _sections(base, shared=shared, distribution=distribution):
        if name == "definitions":
            from taichi_forge_runtime.aot._library_catalog import pack

            tree, part = pack(base, part)
            catalog = (json.dumps(tree, indent=2, ensure_ascii=False) + "\n").encode()
            document["catalog_sha256"] = digest(catalog)
            (stage / "catalog.json").write_bytes(catalog)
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
        data = _section_bytes(name, raw)
        key = sections[name] = digest(data)
        path = objects / (key + ".json.z")
        if not path.exists():
            path.write_bytes(data)
    (stage / "package.json").write_bytes(encode(document))
    return document


def write_device_index(stage, manifest):
    """Keep a single physical manifest. Small packages can stay inline."""
    from taichi_forge_runtime.aot._package_manifest import encode_manifest

    base = dict(encode_manifest(manifest))
    target = base["target"]
    caps = base.pop("target_capabilities")
    base["files"] = dict(base["files"])
    checksum = base["files"].pop("code.tcm")
    # For large packages the repeated symbol strings alone pay for the
    # index. Avoid expanding a full flat JSON document just to discard it.
    lower_bound = sum(2 * len(name) for name in base["entries"])
    with tempfile.TemporaryDirectory(dir=stage) as tmp:
        candidate = Path(tmp)
        descriptor = write_index(candidate, base, [target], {target: caps}, checksum, shared=True, device=True)
        inventory = IndexedLibrary(candidate, descriptor).index_files()
        # Charge both ZIP headers and object paths for every additional file.
        cost = (candidate / "package.json").stat().st_size + sum(
            (candidate / key).stat().st_size + 76 + 2 * len(key) for key in inventory)
        if cost >= lower_bound:
            flat = encode(dict(base, target_capabilities=caps, files=manifest["files"]))
            if cost >= len(flat):
                (stage / "package.json").write_bytes(flat)
                return
        for path in candidate.iterdir():
            path.replace(stage / path.name)
        manifest["files"].update(inventory)


def _extend_pool(pool, seen, edits):
    """Keep live ordinals and fill abandoned ones with genuinely new rules."""
    from taichi_forge_runtime.aot._package_manifest import _array_fragments, _fragments

    fragments = {piece: i for i, piece in enumerate(pool["fragments"])}
    if len(fragments) != len(pool["fragments"]):
        return None
    recipes = pool["recipes"]
    known = {tuple(recipe): i for i, recipe in enumerate(recipes)}
    additions = {}
    for header, field in edits:
        value = header[field]
        pieces = _array_fragments(value) if field == "captures" else _fragments(value)
        recipe = tuple(fragments.setdefault(piece, len(fragments)) for piece in pieces)
        if recipe in known:
            index = header[field] = known[recipe]
            seen.add(index)
        else:
            additions.setdefault(recipe, []).append((header, field))

    free = [i for i in range(len(recipes)) if i not in seen]
    if len(free) > len(additions):
        # A shrinking pool may no longer pay for itself. Let the general
        # encoder reconsider compact storage rather than carry dead rules.
        return None
    if not additions:
        return pool
    updated = recipes.copy()
    for i, (recipe, users) in enumerate(additions.items()):
        if i < len(free):
            index = free[i]
            updated[index] = list(recipe)
        else:
            index = len(updated)
            updated.append(list(recipe))
        for header, field in users:
            header[field] = index
    if free:
        # Fragment numbers are private to this object. Drop retired input
        # facts without disturbing references in definitions or bindings.
        live = {i for recipe in updated for i in recipe}
        if len(live) != len(fragments):
            remap = {old: new for new, old in enumerate(sorted(live))}
            updated = [[remap[i] for i in recipe] for recipe in updated]
            fragments = [s for s, i in fragments.items() if i in live]
    return dict(pool, fragments=list(fragments), recipes=updated)


def _retained_pool(manifest, prior):
    """Reconcile changed logical rules against the verified input dictionary."""
    from taichi_forge_runtime.aot._package_manifest import _EntryRecords, _POOL, _STORAGE_VERSION

    pool = prior.section("rules").get(_POOL)
    if not pool or pool["version"] != manifest["version"]:
        return None
    seen, edits = set(), []
    prior_bindings = prior.section("selection").get("entry_bindings", {})
    result = dict(manifest, version=_STORAGE_VERSION)
    for table in ("entries", "entry_bindings"):
        records = manifest.get(table)
        if not records:
            if table in result:
                result[table] = {}
            continue
        if not isinstance(records, _EntryRecords) or records._recipes is not pool["recipes"]:
            return None
        headers = result[table] = {}
        for symbol, original in records.headers.items():
            row = records._cache.get(symbol)
            current = original if row is None else row.copy()
            for field in records._sections:
                index = original.get(field)
                value = current.get(field)
                if type(index) is int:
                    if not 0 <= index < len(pool["recipes"]):
                        raise ValueError("Invalid retained recipe reference")
                    if row is None or encode(value) == "".join(records.pieces(index)).encode():
                        if row is not None:
                            current[field] = index
                        seen.add(index)
                        continue
                elif table == "entry_bindings" and original is prior_bindings.get(symbol):
                    if row is None or encode(value) == encode(index):
                        continue
                if value:
                    if not isinstance(value, list if field == "captures" else dict):
                        return None
                    if current is original:
                        current = original.copy()
                    edits.append((current, field))
            headers[symbol] = current
    if not edits:
        if len(seen) != len(pool["recipes"]):
            return None
    else:
        pool = _extend_pool(pool, seen, edits)
        if pool is None:
            return None
    result[_POOL] = pool
    return result


def write_production_index(stage, manifest, targets, capabilities, *, prior=None, distribution=None, partial=False):
    from taichi_forge_runtime.aot._package_manifest import encode_manifest

    if not partial and "application_modules" in manifest:
        from taichi_forge_runtime.aot._distribution import publication

        if prior is not None and distribution is None:
            distribution = prior.distribution
        distribution = publication(manifest, distribution)
    base = _retained_pool(manifest, prior) if prior is not None else None
    if base is None:
        base = encode_manifest(manifest)
    return write_index(stage, base, targets, capabilities, file_digest(stage / "code.tcm"),
                       prior=prior, shared=True, distribution=distribution)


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
        if "distribution" in base:
            from taichi_forge_runtime.aot._distribution import validate

            base = base.copy()
            distribution = validate(base.pop("distribution"), base)
            base["module_roots"] = base.pop("source_roots", base["dependencies"]["roots"])
        else:
            distribution = None
        document = write_index(stage, base, original["targets"], original["target_capabilities"],
                               original["tcm_sha256"], prior=prior, distribution=distribution)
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
