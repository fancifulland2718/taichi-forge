"""Update independently outlined value functions using their recorded typed call contracts."""
import hashlib
import importlib
import inspect
import json
import shutil
import zipfile
from taichi_forge_runtime.aot._archive import Archive
from collections import defaultdict
from pathlib import Path

from ._sealed_callers import _payload


def _call_projection(scope, record, payload, capture, project, saved=None):
    from ._unified_relink import dependency_row

    facts = payload[2 if capture else 1]
    native = json.loads(payload[0]) if capture else None
    imports = native["imports"] if capture else None
    uses = {".".join(ref[:2]) for *_, ref in facts["maps"]["functions"]}
    leaves = {".".join(ref[:2]): variants for ref, _, variants in facts.get("typed_leaves", ())}
    row = saved or (dependency_row(scope, record, payload, imports) if project else None)
    return native["unit"] if capture else None, imports, uses - leaves.keys(), leaves, row


def project_capture(projections, scope, symbol, record, payload):
    """Take publication facts before compression discards the decoded capture."""
    from ._unified_relink import dependency_key, encoded

    capture = "digest" in record
    key = dependency_key(symbol, record, capture)
    unit, _, untyped, leaves, row = _call_projection(scope, record, payload, capture, True)
    # Keep a compact snapshot, independent of mutable frontend objects. The
    # dependency row already contains the ordered imports. Never pin the ABI
    # maps or the full capture until the final manifest is available.
    projections[key] = encoded((unit, sorted(untyped), leaves, row))


def value_function_index(records, manifest, exclusions=None, *, dependency_rows=None, prior_rows=None,
                         root_imports=None, projections=None):
    """Record typed outlined uses at publication. Missing or inlined uses need their callers."""
    from taichi_forge_runtime.aot._package_manifest import decode_manifest

    from ._unified_relink import dependency_key

    entries = decode_manifest(dict(manifest))["entries"]
    blocked = set(records.get("unreplayable_callables", ()))
    rows = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    seen = set()
    owners = {}
    for section in ("captures", "rejections"):
        for scope, group in records[section].items():
            for symbol, record in group.items():
                capture = section == "captures"
                if capture and symbol not in entries:
                    continue
                # Fold in declaration order, after the manifest selects the
                # published symbols. Restored records may have no live projection.
                key = dependency_key(symbol, record, capture)
                packed = projections.get(key) if projections is not None else None
                if packed is not None:
                    unit, untyped, leaves, row = json.loads(packed)
                    imports = row[3]
                else:
                    saved = prior_rows.get(key) if prior_rows else None
                    unit, imports, untyped, leaves, row = _call_projection(
                        scope, record, _payload(record), capture, dependency_rows is not None, saved
                    )
                if capture and root_imports is not None:
                    if root_imports.setdefault(unit, imports) != imports:
                        raise ValueError("Conflicting imports for native root " + unit)
                if dependency_rows is not None:
                    dependency_rows[key] = row
                blocked.update(untyped)
                if capture:
                    seen.add(symbol)
                    observed = defaultdict(set)
                    for name, variants in leaves.items():
                        for abi, digest in variants:
                            observed[digest].add((name, abi))
                    for digest in imports:
                        names = observed.get(digest, set())
                        key = symbol, digest
                        previous = owners.setdefault(key, names)
                        if len(names) > 1 or names != previous:
                            blocked.update(name for name, _ in names | previous)
                for name, variants in leaves.items():
                    for abi, digest in variants:
                        if capture and digest:
                            rows[name][abi][digest].add(symbol)
                        elif capture or not rows[name].get(abi):
                            blocked.add(name)
    for symbol in entries.keys() - seen:
        for refs in entries[symbol].get("dependencies", {}).values():
            blocked.update(".".join(ref[:2]) for _, ref in refs)
    if exclusions is not None:
        exclusions.update(blocked)
    return {name: {abi: {digest: sorted(symbols) for digest, symbols in units.items()}
                   for abi, units in variants.items()}
            for name, variants in rows.items() if name not in blocked and variants}


def value_types(routes):
    """Keep only concrete ABIs and their base implementations in the scheduler."""
    return {name: {abi: sorted(units) for abi, units in variants.items()}
            for name, variants in routes.items()}


def merge_routes(routes, removed, partial, incoming, implementations, *, sealed):
    """Entry replacement changes call sites. Ordinary value edits never enter here."""
    edited_helper, sealed_symbols = sealed
    for name, variants in list(routes.items()):
        for abi, units in list(variants.items()):
            for slot, symbols in list(units.items()):
                kept = set(symbols) - removed
                if name != edited_helper:
                    # Sealing redirects one callee. The other call sites retain
                    # their original slots, including any active implementation.
                    kept.update(sealed_symbols[s] for s in symbols if s in sealed_symbols)
                if kept:
                    units[slot] = sorted(kept)
                else:
                    del units[slot]
            if not units:
                del variants[abi]
                implementations.get(name, {}).pop(abi, None)
        for abi, units in partial.get(name, {}).items():
            for slot, symbols in units.items():
                selected = incoming.intersection(symbols)
                if selected:
                    by_slot = variants.setdefault(abi, {})
                    by_slot[slot] = sorted(set(by_slot.get(slot, ())) | selected)
        if not variants:
            del routes[name]
        if not implementations.get(name):
            implementations.pop(name, None)


def init_compiler(request):
    import taichi_forge as ti

    options = dict(request.get("options") or {})
    for key in ("default_fp", "default_ip"):
        if key in options:
            options[key] = getattr(ti, options[key])
    ti.init(arch=ti.cpu, enable_fallback=False, **options)


def _needs_callers(request, table):
    """A single incompatible ABI defeats a standalone replacement of this helper."""
    import ast
    from ._kernel_edits import scalar_result_changed

    name, = request["helpers"]
    if name in request.get("interface_edits", ()):
        return True
    module, _, attr = name.rpartition(".")
    path = Path(request["source"]) / Path(*module.split(".")).with_suffix(".py")
    try:
        statements = ast.parse(path.read_bytes()).body
    except (OSError, SyntaxError, ValueError, RecursionError):
        return False
    return scalar_result_changed(statements, attr, map(json.loads, table[name]))


def compile_values(request, table):
    """First compile the edited functions themselves. A changed interface needs its users."""
    from taichi_forge._lib import core
    from taichi_forge.aot._component import _definition
    from taichi_forge.aot._package_export.compilation.capture_cache import _annotation, _syntax
    from taichi_forge.aot._package_export.compilation.helper_relink import value_proof
    from taichi_forge.lang import impl
    from taichi_forge.aot._function_unit import emit_function_unit, parameter_type
    from taichi_forge.lang._function_library import outlined_function, resolves_tensor_constructor
    from taichi_forge.lang.exception import _UnsupportedValueReturn
    from taichi_forge.lang.kernel_impl import KernelArgument
    from ._kernel_edits import formula_return, independent_value_body

    # Avoid importing user code and consuming the fresh Program just to
    # discard the result. The caller build still lowers the actual function.
    if len(request["helpers"]) == 1 and _needs_callers(request, table):
        return {}, {}

    init_compiler(request)
    rt = impl.get_runtime()
    rt.materialize()
    result, proofs = {}, {}
    for name in request["helpers"]:
        if name not in table or name in request.get("interface_edits", ()):
            continue
        module, _, attr = name.rpartition(".")
        if not (Path(request["source"]) / Path(*module.split(".")).with_suffix(".py")).is_file():
            continue
        wrapper = getattr(importlib.import_module(module), attr)
        source = getattr(wrapper, "func", None)
        if not hasattr(source, "_definition"):
            continue
        tree, _ = source._definition.acquire(cache=True)
        node = tree.body[0]
        returned = formula_return(node)
        known = returned is not None and resolves_tensor_constructor(source, returned.value)
        if not independent_value_body(source, tree, tensor_constructor=known):
            continue
        typed = {}
        for abi in table[name]:
            opt, inputs, output = json.loads(abi)
            if opt is not None:
                break
            args = [parameter_type(descriptor) for descriptor in inputs]
            if len(args) != len(source.arguments) or any(a is None for a in args):
                break
            if any(a.annotation is not inspect.Parameter.empty and
                   json.loads(json.dumps(_annotation(a.annotation))) != inp for a, inp in zip(source.arguments, inputs)):
                break
            arguments = [KernelArgument(t, a.name, a.default) for t, a in zip(args, source.arguments)]
            fn = outlined_function(source, arguments, source.return_type, infer_value=source.return_type is None)
            fn._ensure_real_function_cache_current_program()
            before = rt.inside_kernel
            rt.inside_kernel = True
            try:
                inferred = fn.do_compile(core.FunctionKey(attr, fn.func_id, len(typed)), [None] * len(args), [None] * len(args))
            except _UnsupportedValueReturn:
                # The edited helper needs the caller's ordinary return handling.
                break
            finally:
                rt.inside_kernel = before
            ret = source.return_type or inferred
            if isinstance(ret, (list, tuple)):
                if len(ret) != 1:
                    break
                ret = ret[0]
            if json.loads(json.dumps(_annotation(ret))) != output:
                break
            typed[abi] = emit_function_unit(fn, len(typed))
        else:
            result[name] = typed
            syntax, _ = _syntax(source._definition, {}, portable=True)
            proofs[name] = value_proof(_definition(source.func), syntax,
                                       {abi: hashlib.sha256(body).hexdigest() for abi, body in typed.items()})
    return result, proofs


def superseded_units(roots, imports, routes, implementations):
    """Find slots fully served by the separately stored selected bodies."""
    redirected = defaultdict(set)
    for name, variants in implementations.items():
        for abi in variants:
            for slot, symbols in routes[name][abi].items():
                # A newly joined caller may already import the selected digest.
                # The loader uses the same value record even for that caller.
                if symbols:
                    redirected[slot].update(symbols)
    if not redirected:
        return set()
    # Two symbols sharing the same root can select different implementations.
    # Include native-only entries and imports that have no editable route.
    for symbol, root in roots.items():
        if root not in imports:
            return set()
        redirected.pop(root, None)
        for slot in imports[root]:
            users = redirected.get(slot)
            if users is not None:
                if symbol in users:
                    users.remove(symbol)
                else:
                    del redirected[slot]
    # A route without a matching import is not evidence for removal.
    return {slot for slot, users in redirected.items() if not users}


def restore_direct_units(routes, implementations, archive, defaults):
    """Retire an override when every surviving slot imports its selected digest."""
    for name, variants in list(implementations.items()):
        for abi, selected in list(variants.items()):
            if routes[name][abi].keys() == {selected}:
                # Its last old caller can disappear in a different module. The
                # incoming slice need not contain the surviving caller's body.
                if "code_units/" + selected + ".bc" not in archive.spans and selected not in defaults:
                    defaults[selected] = archive.source.read("value_functions/" + selected + ".bc")
                del variants[abi]
        if not variants:
            del implementations[name]


def _copy_with_defaults(members, dst, retained, defaults):
    """Reinsert freshly compiled default bodies in the normal unit order."""
    from taichi_forge.aot._unified_package import _write_member

    pending = sorted((("code_units/" + key + ".bc", data) for key, data in defaults.items()
                      if "code_units/" + key + ".bc" not in members.spans and key not in members.packed_units),
                     reverse=True)
    if not pending:
        members.copy_retained(dst, retained)
        return
    group = []
    for name in retained:
        # The unit range can be empty if all roots are packed.
        if not name.startswith(("records/", "unit_blocks/")):
            while pending and pending[-1][0] < name:
                members.copy_retained(dst, group)
                group.clear()
                _write_member(dst, *pending.pop())
        group.append(name)
    members.copy_retained(dst, group)
    for name, data in reversed(pending):
        _write_member(dst, name, data)


def publish_values(baseline, stage, table, compiled, source_root, *, install_routes=None, modules=None,
                   formula_updates=None):
    from taichi_forge.aot._unified_package import _CompressedMembers, _bytes, _write_member, _write_table
    from ._digests import file_digest

    stage.mkdir()
    for p in baseline.iterdir():
        if p.is_dir():
            shutil.copytree(p, stage / p.name)
        elif p.name not in ("code.tcm", "package.json"):
            shutil.copyfile(p, stage / p.name)
    with Archive(baseline / "code.tcm") as src, zipfile.ZipFile(stage / "code.tcm", "w") as dst:
        # A bound method installs its recorded call sites on first edit. Later
        # edits only replace the per-function implementations.
        first_routes = False
        changed = {"value_implementations.json"}
        if install_routes:
            index = json.loads(src.read("unified_llvm.json"))
            if index["version"] == 5:
                routes = json.loads(src.read("value_routes.json"))
            else:
                if index["version"] not in (2, 3):
                    raise ValueError("Incompatible unified helper bindings")
                first_routes = True
                index.update(version=5, unit_blocks=index.get("unit_blocks", []))
                _write_table(dst, "unified_llvm.json", _bytes(index))
                changed.add("unified_llvm.json")
                routes = {}
            routes.update(install_routes)
            _write_member(dst, "value_routes.json", _bytes(routes, sort_keys=True))
            changed.add("value_routes.json")
        implementations = {} if first_routes else json.loads(src.read("value_implementations.json"))
        members = _CompressedMembers(src)
        units, defaults = select_implementations(table, compiled, implementations)
        # No import scan for further coefficient edits to already retired slots.
        if any("code_units/" + slot + ".bc" in members.spans
               for name, variants in compiled.items() for abi in variants
               if abi in implementations.get(name, {}) for slot in table[name][abi]):
            from taichi_forge_runtime.aot._native_records import read_imports

            if not install_routes:
                index = json.loads(src.read("unified_llvm.json"))
                routes = json.loads(src.read("value_routes.json"))
            roots = index["entries"]
            retired = superseded_units(roots, read_imports(src, roots), routes, implementations)
            changed.update("code_units/" + slot + ".bc" for slot in retired)

        # Keep the contract index in the same trailing position as a full
        # link, including when the final override is removed.
        changed.add("entry_imports.json")
        retained = (name for name in src.namelist() if name not in changed and not name.startswith("value_functions/"))
        _copy_with_defaults(members, dst, retained, defaults)
        write_implementations(dst, members, implementations, units)
        members.copy_to(dst, "entry_imports.json")
    from ._indexed import apply_updates, build_metadata, metadata_updates

    doc = json.loads((baseline / "package.json").read_bytes())
    base = build_metadata(baseline, doc)
    refresh_sources(base, source_root, compiled, modules, formula_updates)
    doc["tcm_sha256"] = file_digest(stage / "code.tcm")
    apply_updates(stage, metadata_updates(doc, base))
    return doc


def refresh_sources(base, source_root, compiled, modules=None, formula_updates=None):
    from ._host_arguments import _source_digest

    for module in modules or {name.rpartition(".")[0] for name in compiled}:
        dependency = base["dependencies"]["missing_modules"].get(module)
        relative = dependency["path"] if dependency else Path(*module.split(".")).with_suffix(".py")
        raw = (source_root / relative).read_bytes()
        if formula_updates is not None:
            # Record only expressions covered by this typed publication.
            # Replay still checks the live binding and the entire caller.
            import ast
            from taichi_forge.aot._package_export.compilation.declaration_replay import _formula_binding

            updates = {name for name in compiled if name.rpartition(".")[0] == module}
            for name in updates:
                formula_updates.pop(name, None)
            try:
                body = ast.parse(raw).body
            except (SyntaxError, RecursionError):
                body = ()  # Leave this optional proof unavailable.
            for node in body:
                if isinstance(node, ast.FunctionDef) and (name := module + "." + node.name) in updates:
                    if digest := _formula_binding(node, exact=True):
                        formula_updates[name] = digest
        if module in base["sources"]:
            base["sources"][module] = _source_digest(raw)
        if dependency is not None:
            dependency["sha256"] = hashlib.sha256(raw).hexdigest()


def select_implementations(table, compiled, implementations):
    """Select overrides against the live call sites and drop redundant bodies."""
    units, defaults = {}, {}
    for name, variants in compiled.items():
        selected = implementations.setdefault(name, {})
        for abi, body in variants.items():
            digest = hashlib.sha256(body).hexdigest()
            if table[name][abi] == [digest]:
                selected.pop(abi, None)
                defaults[digest] = body
            else:
                selected[abi] = digest
                units[digest] = body
        if not selected:
            del implementations[name]
    return units, defaults


class ValueEdits:
    """Functions compiled independently of a simultaneous entry replacement."""

    def __init__(self, source, compiled, exclusions):
        self.source = source
        self.compiled = compiled
        self.exclusions = set(exclusions)

    def bind(self, manifest, table, implementations):
        from ._numerical_slice import NeedsCallerBuild

        # Replaced entries may have introduced a new ABI, eliminated the
        # last use, or made some uses ineligible for independent updates.
        used = {}
        for name, bodies in self.compiled.items():
            if name in self.exclusions or name not in table or table[name].keys() - bodies.keys():
                raise NeedsCallerBuild("Value function coverage changed in the rebuilt callers")
            used[name] = {abi: bodies[abi] for abi in table[name]}
        refresh_sources(manifest, self.source, used)
        return select_implementations(table, used, implementations)


def write_implementations(archive, previous, implementations, fresh):
    from taichi_forge.aot._unified_package import _bytes, _write_member

    for digest in sorted({digest for variants in implementations.values() for digest in variants.values()}):
        member = f"value_functions/{digest}.bc"
        if not previous.copy_to(archive, member):
            _write_member(archive, member, fresh[digest])
    _write_member(archive, "value_implementations.json", _bytes(implementations, sort_keys=True))
