"""Build independent entries together against a complete frozen unified library."""
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import BadZipFile, ZipFile

from ._unified_relink import View, _same_array_slots, dependency_index, encoded, link_replacements, standalone_entries


def _commit_declarations(before, after, mapping):
    # The ordinary producer indexed only selected actions. Keep every
    # unvisited scope, including its negative and layout proofs.
    for rows in before["captures"].values():
        for old in rows.keys() & mapping.keys():
            del rows[old]
    for key, rows in after["captures"].items():
        before["captures"].setdefault(key, {}).update(rows)
    for group in ("entry_families", "method_inputs", "layouts", "module_syntax",
                  "toolchain_files", "call_offsets", "objects"):
        before[group].update(after[group])
    if after["rejections"]:
        raise ValueError("Changed entry has rejected configurations")
    retired = {old for old, new in mapping.items() if old != new}
    if retired and after["entry_projections"]:
        # Projection keys include a capture digest. Retire the superseded
        # projection when replacing it, instead of accumulating edit history.
        import base64
        import zlib

        projections = before["entry_projections"]
        for key, record in list(projections.items()):
            entry, _, _ = json.loads(zlib.decompress(base64.b64decode(record["payload"])))
            if entry["symbol"] in retired:
                del projections[key]
    before["entry_projections"].update(after["entry_projections"])
    return before


def _independent(view, deps, kernels):
    entries = standalone_entries(view.manifest, deps, kernels)
    symbols = set(entries.values())
    if (any(view.manifest["entries"][s]["captures"] for s in symbols)
            or any(row["code"] in symbols for row in view.manifest.get("entry_bindings", {}).values())):
        raise ValueError("Kernel uses captured resources or indirect dispatch")
    for family in view.manifest["entry_families"].values():
        if (any(row["symbol"] in symbols for row in family.get("variants", ()))
                or not symbols.isdisjoint(family.get("owner_inputs", {}).values())):
            raise ValueError("Kernel participates in a dispatch family")
    # Other tables can bind a symbol through a graph, a storage tree or
    # an extension. Leave those to the complete producer.
    needles = [s.encode() for s in symbols]
    for key, value in view.manifest.items():
        if key not in ("entries", "entry_bindings", "entry_families"):
            raw = encoded(value)
            if any(s in raw for s in needles):
                raise ValueError("Additional use of a standalone symbol")
    for name in view.index["members"]:
        if (not name.startswith(("component_", "signatures/"))
                and name not in ("__content__", "unified_abi.json", "value_parameters.json")
                and any(s in view.read(name) for s in needles)):
            raise ValueError("Additional native binding of a standalone symbol")
    return entries


def rebuild(work, request):
    from taichi_forge.aot._unified_package import export_library

    baseline, cache, source = (Path(request[key]) for key in ("previous", "cache", "source"))
    kernels = request["kernels"]
    modules = sorted({kernel.rpartition(".")[0] for kernel in kernels})
    raw, declarations = [(cache / rel).read_bytes() for rel in ("unified/latest.json", "portable/declarations/latest.json")]
    if [hashlib.sha256(data).hexdigest() for data in (raw, declarations)] != request["records"]:
        return False
    state = json.loads(raw)
    local = work / "cache"
    catalog = local / "unified"
    catalog.mkdir(parents=True)
    for field in ("catalog", "helpers", "calls"):
        if field in state:
            digest = state[field]
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                return False
            name = digest + ".tcb"
            shutil.copyfile(cache / "unified" / name, catalog / name)
    (catalog / "latest.json").write_bytes(raw)
    records = local / "portable/declarations/latest.json"
    records.parent.mkdir(parents=True)
    records.write_bytes(declarations)
    sys.path.insert(0, str(source))
    compiled = work / "partial"
    with ZipFile(baseline / "code.tcm") as archive:
        old = View(baseline, archive)
        if Path(state["output"]) != baseline or state.get("tcm_sha256") != old.document["tcm_sha256"]:
            return False
        deps = dependency_index(declarations)
        original = _independent(old, deps, kernels)
        export_library([importlib.import_module(m) for m in modules], compiled, old.document["targets"],
                       old.document["target_capabilities"], source, local,
                       numerical_slice=dict(baseline=str(baseline), modules=modules, definitions=kernels))
        partial_state = json.loads((catalog / "latest.json").read_bytes())
        if any(partial_state[k] != state[k] for k in ("context", "native_context")):
            return False
        current = records.read_bytes()
        current_deps = dependency_index(current)
        with ZipFile(compiled / "code.tcm") as partial_archive:
            part = View(compiled, partial_archive)
            updated = _independent(part, current_deps, kernels)
            if (not set(part.manifest.get("runtime_requirements", ())).issubset(old.manifest.get("runtime_requirements", ()))
                    or set(part.manifest["entries"]) != set(updated.values())):
                return False
            mapping = {original[k]: updated[k] for k in kernels}
            for symbol, new in mapping.items():
                row = old.manifest["entries"][symbol]
                edited = part.manifest["entries"][new]
                if (not _same_array_slots(row["arguments"], edited["arguments"])
                        or dict(row, symbol=new, arguments=edited["arguments"]) != edited
                        or (symbol != new and new in old.manifest["entries"])
                        or deps["imports"][symbol] != current_deps["imports"][new]):
                    return False
            stage = work / "complete"
            stage.mkdir()
            link_replacements(old, part, mapping, mapping, modules, stage, deps, current_deps)
    records.write_bytes(encoded(_commit_declarations(json.loads(declarations), json.loads(current), mapping)))
    # The native root catalog extends the seed. Helper and relocation catalogs
    # emitted by this partial action cover only its imports. Keep the complete
    # baseline catalogs; newly captured root call offsets live in declarations.
    selection = {"rebuilt_kernel": kernels[0]} if len(kernels) == 1 else {"rebuilt_kernels": kernels}
    state.update(catalog=partial_state["catalog"], produce=dict(partial_state["produce"], **selection),
                 tcm_sha256=json.loads((stage / "package.json").read_bytes())["tcm_sha256"])
    state.pop("link", None)
    (work / "next.json").write_bytes(encoded(state))
    return True


if __name__ == "__main__":
    work = Path(sys.argv[1])
    try:
        success = rebuild(work, json.loads((work / "request.json").read_bytes()))
    except (OSError, ValueError, KeyError, TypeError, BadZipFile, subprocess.CalledProcessError):
        # An unavailable or incompatible optional result uses ordinary export.
        success = False
    sys.exit(0 if success else 3)
