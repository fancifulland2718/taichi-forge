"""Build one independent entry against a complete frozen unified library."""
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import BadZipFile, ZipFile

from ._unified_relink import View, dependency_index, encoded, link_replacements, standalone_entry


def _commit_declarations(before, after, old, new):
    # The ordinary producer indexed a single selected action. Keep every
    # unvisited scope, including its negative and layout proofs.
    for rows in before["captures"].values():
        rows.pop(old, None)
    for key, rows in after["captures"].items():
        before["captures"].setdefault(key, {}).update(rows)
    for group in ("entry_families", "method_inputs", "layouts", "module_syntax",
                  "toolchain_files", "call_offsets", "objects"):
        before[group].update(after[group])
    if after["rejections"]:
        raise ValueError("Changed entry has rejected configurations")
    if new != old and after["entry_projections"]:
        # Projection keys include a capture digest. Retire the superseded
        # projection when replacing it, instead of accumulating edit history.
        import base64
        import zlib

        projections = before["entry_projections"]
        for key, record in list(projections.items()):
            entry, _, _ = json.loads(zlib.decompress(base64.b64decode(record["payload"])))
            if entry["symbol"] == old:
                del projections[key]
    before["entry_projections"].update(after["entry_projections"])
    return before


def _independent(view, deps, kernel):
    symbol = standalone_entry(view.manifest, deps, kernel)
    entry = view.manifest["entries"][symbol]
    if entry["captures"] or any(row["code"] == symbol for row in view.manifest.get("entry_bindings", {}).values()):
        raise ValueError("Kernel uses captured resources or indirect dispatch")
    for family in view.manifest["entry_families"].values():
        if (any(row["symbol"] == symbol for row in family.get("variants", ()))
                or symbol in family.get("owner_inputs", {}).values()):
            raise ValueError("Kernel participates in a dispatch family")
    # Other tables can bind a symbol through a graph, a storage tree or
    # an extension. Leave those to the complete producer.
    for key, value in view.manifest.items():
        if key not in ("entries", "entry_bindings", "entry_families") and symbol.encode() in encoded(value):
            raise ValueError("Additional use of a standalone symbol")
    for name in view.index["members"]:
        if (not name.startswith(("component_", "signatures/"))
                and name not in ("__content__", "unified_abi.json", "value_parameters.json")
                and symbol.encode() in view.read(name)):
            raise ValueError("Additional native binding of a standalone symbol")
    return symbol


def rebuild(work, request):
    from taichi_forge.aot._unified_package import export_library

    baseline, cache, source = (Path(request[key]) for key in ("previous", "cache", "source"))
    kernel = request["kernel"]
    module = kernel.rpartition(".")[0]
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
        old_symbol = _independent(old, deps, kernel)
        export_library(importlib.import_module(module), compiled, old.document["targets"],
                       old.document["target_capabilities"], source, local,
                       numerical_slice=dict(baseline=str(baseline), modules=[module], definitions=[kernel]))
        partial_state = json.loads((catalog / "latest.json").read_bytes())
        if any(partial_state[k] != state[k] for k in ("context", "native_context")):
            return False
        current = records.read_bytes()
        current_deps = dependency_index(current)
        with ZipFile(compiled / "code.tcm") as partial_archive:
            part = View(compiled, partial_archive)
            new = _independent(part, current_deps, kernel)
            row = old.manifest["entries"][old_symbol]
            if (not set(part.manifest.get("runtime_requirements", ())).issubset(old.manifest.get("runtime_requirements", ()))
                    or dict(row, symbol=new) != part.manifest["entries"][new]
                    or set(part.manifest["entries"]) != {new}
                    or (old_symbol != new and new in old.manifest["entries"])
                    or deps["imports"][old_symbol] != current_deps["imports"][new]):
                return False
            stage = work / "complete"
            stage.mkdir()
            mapping = {old_symbol: new}
            link_replacements(old, part, {old_symbol: kernel}, mapping, mapping, {module}, stage, deps, current_deps)
    records.write_bytes(encoded(_commit_declarations(json.loads(declarations), json.loads(current), old_symbol, new)))
    # The native root catalog extends the seed. Helper and relocation catalogs
    # emitted by this partial action cover only its imports. Keep the complete
    # baseline catalogs; newly captured root call offsets live in declarations.
    state.update(catalog=partial_state["catalog"], produce=dict(partial_state["produce"], rebuilt_kernel=kernel),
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
