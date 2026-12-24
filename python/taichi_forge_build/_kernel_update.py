"""Build independent entries together against a complete frozen unified library."""
from contextlib import ExitStack
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
from zipfile import BadZipFile
from taichi_forge_runtime.aot._archive import Archive as ZipFile

from taichi_forge_runtime.aot._package_manifest import entry_dependencies, entry_headers

from . import _root_update
from ._declaration_history import write_declarations
from ._helper_relink import (
    _entry_dependencies, affected_entries, numerical_actions, replacement_symbols, unreferenced_helpers, unused_helper,
)
from ._numerical_slice import NeedsCallerBuild, SliceUnavailable
from ._sealed_callers import SealedCallers
from ._unified_relink import (
    View, _same_array_slots, dependency_index, encoded, link_replacements, load_dependency_rows,
    source_module, standalone_entries, write_dependency_rows,
)


def _retire_declarations(before, mapping, retired_units):
    for unit in retired_units:
        before["call_offsets"].pop(unit, None)
    for rows in before["captures"].values():
        for old in rows.keys() & mapping.keys():
            del rows[old]
    retired = {old for old, new in mapping.items() if old != new}
    if retired:
        # Projection keys include a capture digest. Retire the superseded
        # projection when replacing it, instead of accumulating edit history.
        import base64
        import zlib

        projections = before["entry_projections"]
        for key, record in list(projections.items()):
            if "symbol" not in record:
                # Upgrade older private cache records once. The payload is
                # still validated by previous_projection before consumption.
                entry, _, _ = json.loads(zlib.decompress(base64.b64decode(record["payload"])))
                record["symbol"] = entry["symbol"]
            if record["symbol"] in retired:
                del projections[key]


def _commit_declarations(before, after, mapping, removed_rejections, new_rejections, *, retired_units=()):
    # The ordinary producer indexed only selected actions. Keep every
    # unvisited scope, including its negative and layout proofs.
    _retire_declarations(before, mapping, retired_units)
    for key, rows in after["captures"].items():
        before["captures"].setdefault(key, {}).update(rows)
    for group in ("entry_families", "method_inputs", "layouts", "module_syntax",
                  "toolchain_files", "call_offsets", "objects"):
        before[group].update(after[group])
    # A matched negative visit can acquire a new digest through its callee.
    # Other records in that scope can belong to unvisited variants.
    for scope, previous in removed_rejections:
        del before["rejections"][scope][previous]
    for scope, current in new_rejections:
        before["rejections"].setdefault(scope, {})[current] = after["rejections"][scope][current]
    for scope, rows in after["rejections"].items():
        prior = before["rejections"].get(scope, {})
        if any(prior.get(key) != row for key, row in rows.items()):
            raise ValueError("New or changed resource rejection")
    if "unreplayable_callables" in before:
        before["unreplayable_callables"] = sorted(set(before["unreplayable_callables"]).union(after["unreplayable_callables"]))
    before["entry_projections"].update(after["entry_projections"])
    return before


def _restore_scalar_imports(view, deps, objects, selected):
    # Scalar kernels may have a complete object record instead of a capture.
    # Use its native imports only for the exact currently published root.
    from taichi_forge.lang._build_cache import value_digest

    for key, record in objects.items():
        if "native" in record:
            # Storage accessor records have no public entry or call bindings.
            continue
        native, entry, _ = record["payload"]
        symbol = entry["symbol"]
        if (symbol not in deps["imports"] and selected(entry["definition"])
                and entry == view.manifest["entries"].get(symbol) and not entry["captures"]
                and not any(entry["dependencies"].values()) and record["digest"] == value_digest((key, record["payload"]))):
            native = json.loads(native)
            if native["unit"] == view.index["entries"][symbol]:
                deps["imports"][symbol] = native["imports"]


def _standalone_formula_entry(view, deps, symbol, formulas):
    """Remove only verified direct arithmetic edges from a standalone ABI comparison."""
    from ._helper_relink import _entry_dependencies

    entry = view.manifest["entries"][symbol]
    arrays = [arg for arg in entry["arguments"] if arg["kind"] != "value"]
    if arrays and (entry.get("resource_effects", {}).get("precision") != "compiler_proven"
                   or any(arg["kind"] != "ndarray" or arg["ndim"] != 1
                          or arg["element"]["kind"] != "scalar" for arg in arrays)):
        raise SliceUnavailable("Expected scalar values or verified array elements for a formula edit")
    remaining = _entry_dependencies(entry, (), formula_calls=formulas)
    if any(remaining.values()):
        raise SliceUnavailable("Additional dependencies in a standalone formula caller")
    # A leaf without calls can be an object rather than a capture. In
    # either representation account for every import by its actual slot.
    routes = json.loads(view.archive.source.read("value_routes.json")) if view.index["version"] == 5 else {}
    slots = {unit for name in formulas for variants in routes.get(name, {}).values()
             for unit, users in variants.items() if symbol in users}
    if slots != set(deps["imports"][symbol]):
        raise SliceUnavailable("Unverified numerical import in a standalone formula caller")
    return dict(entry, dependencies=remaining)


def _matches_active_imports(old, left, right, prior, incoming, current):
    """Check every direct, typed edge against the body actually selected before the edit."""
    from ._sealed_callers import _payload

    if old.index["version"] != 5 or not prior or not incoming:
        return False
    symbol = left["symbol"]
    calls = old.library.implementations(left["definition"], symbol=symbol)[symbol]["calls"]
    active = {c["helper"] for c in calls if c["selected"] != c["original"]}
    if (not active or {c["original"] for c in calls} != set(prior)
            or {c["selected"] for c in calls} != set(incoming)
            or _entry_dependencies(left, (), active) != _entry_dependencies(right, (), active)):
        return False
    expected = sorted((c["helper"], c["signature"], c["selected"]) for c in calls)
    bindings = {tuple(ref) for _, ref in right["dependencies"].get("functions", ())}
    if {c["helper"] for c in calls} != {".".join(ref[:2]) for ref in bindings}:
        return False
    # Every fresh observation must identify the same source references and
    # typed uses. Matching the set of imported units alone loses multiplicity.
    found = False
    for group in current["captures"].values():
        record = group.get(right["symbol"])
        if record is None:
            continue
        facts = _payload(record)[2]
        observed = [(ref, variants) for ref, _, variants in facts.get("typed_leaves", ())]
        observed.extend(facts.get("shared_value_calls", ()))
        if {tuple(ref) for ref, _ in observed} != bindings:
            return False
        rows = [(".".join(ref[:2]), abi, unit) for ref, variants in observed for abi, unit in variants]
        if any(not unit for _, _, unit in rows) or sorted(rows) != expected:
            return False
        found = True
    return found


def _independent(view, deps, kernels, objects):
    if not kernels:
        return {}
    _restore_scalar_imports(view, deps, objects, set(kernels).__contains__)
    entries = standalone_entries(view.manifest, deps, kernels)
    symbols = set(entries.values())
    if (any(view.manifest["entries"][s]["captures"] for s in symbols)
            or any(row["code"] in symbols for row in entry_headers(view.manifest, "entry_bindings").values())):
        raise ValueError("Kernel uses captured resources or indirect dispatch")
    for family in view.manifest["entry_families"].values():
        if (any(row["symbol"] in symbols for row in family.get("variants", ()))
                or not symbols.isdisjoint(family.get("owner_inputs", {}).values())):
            raise ValueError("Kernel participates in a dispatch family")
    _check_other_bindings(view, symbols, {"entries", "entry_bindings", "entry_families"})
    return entries


def _check_independent_callers(old, part, deps, current_deps, callers, helpers):
    """Only the shared helper's implementation may change at these other callers."""
    if not callers:
        return
    for view in (old, part):
        if callers.intersection(view.manifest.get("function_entries", {})) or callers.intersection(
                view.manifest.get("closure_entries", {})):
            raise ValueError("External dispatch for a shared helper caller")
    before = _independent(old, deps, callers, {})
    after = _independent(part, current_deps, callers, {})
    for name, symbol in before.items():
        left = old.manifest["entries"][symbol]
        right = part.manifest["entries"][after[name]]
        if (dict(left, symbol=after[name], dependencies=right["dependencies"]) != right
                or _entry_dependencies(left, helpers) != _entry_dependencies(right, helpers)):
            raise ValueError("Changed independent caller binding: " + name)


def _check_other_bindings(view, symbols, handled_tables):
    # A graph, storage tree or extension may bind the old symbol too.
    by_prefix = {}
    for symbol in symbols:
        name = symbol.encode()
        prefix, separator, _ = name.partition(b"_")
        by_prefix.setdefault(prefix + separator, []).append(name)
    if not by_prefix:
        return

    def contains_reference(raw):
        # Most members mention none of the affected symbol families. Rule
        # them out once even when hundreds of callers changed together.
        return any(prefix in raw and any(name in raw for name in names)
                   for prefix, names in by_prefix.items())

    for key, value in view.manifest.items():
        if key not in handled_tables and contains_reference(encoded(value)):
            raise ValueError("Unsupported symbol reference in " + key)
    for name in view.index["members"]:
        if (not name.startswith(("component_", "signatures/"))
                and name not in ("__content__", "unified_abi.json", "value_parameters.json", "unified_absent_inputs.json")
                and contains_reference(view.read(name))):
            raise ValueError("Unsupported native symbol reference in " + name)


def _retry_with_callers(exc_type, error, traceback):
    from taichi_forge.aot._package import PackageExportError

    if (isinstance(error, (AttributeError, KeyError, TypeError, ValueError, BadZipFile))
            and not isinstance(error, PackageExportError)):
        raise NeedsCallerBuild(str(error)) from error


def _publish_functions(work, request, state, table, compiled, log, *, routes=None, modules=None):
    from ._value_functions import publish_values

    if log:
        log.stage("publish function implementations")
    result = publish_values(Path(request["previous"]), work / "complete", table, compiled,
                            Path(request["source"]), install_routes=routes, modules=modules,
                            formula_updates=state.setdefault("value_formulas", {}) if modules is None else None)
    names = sorted(compiled)
    emissions = sum(len(variants) for variants in compiled.values())
    state.update(tcm_sha256=result["tcm_sha256"],
                 produce=dict(rebuilt_helpers=names, standalone_value_functions=names, value_function_emissions=emissions,
                              compiled_definitions=[], rebuilt_kernels=[], unified_root_emissions=0,
                              helper_caller_relinks=0, sealed_caller_relinks=0, helper_rejection_reuses=0))
    state.pop("link", None)
    (work / "next.json").write_bytes(encoded(state))
    if log:
        log.write(f"compiled {emissions} typed implementations; reused all caller entries")
        log.finish()
    return True


def _publish_bound(work, request, state, plan, routes, log):
    from taichi_forge.aot._package import PackageExportError
    from ._bound_functions import compile_bound

    name, = request["helpers"]
    try:
        compiled = compile_bound(request, plan, log)
    except (AttributeError, KeyError, TypeError, ValueError, PackageExportError) as error:
        # A scoped declaration can lack a receiver supplied by the calling
        # package. The affected-entry action owns the final diagnostic.
        if log:
            log.write(f"rebuilding callers of {name}: {error}")
        return False
    if compiled is None:
        return False
    state["bound_function"] = plan
    return _publish_functions(work, request, state, {name: plan["bases"]}, {name: compiled}, log,
                              routes=routes, modules=[plan["ident"][0]])


def _producer_roots(source, roots, origins, local_roots):
    """Resolve the selected files without importing any application code."""
    from taichi_forge.lang import impl

    if not roots or impl.get_runtime().prog is not None or any(name in sys.modules for name in local_roots):
        return None
    files = []
    for name in roots:
        if name not in origins or name.partition(".")[0] in sys.modules:
            return None
        path = (source / origins[name]["path"]).resolve()
        if not path.is_relative_to(source) or not path.is_file():
            return None
        files.append((name, str(path)))
    return files


def _selected_worker(request, previous):
    """Run one compiler in the disposable linker, with normal producer GC."""
    import gc
    from taichi_forge.aot._unified_package import _worker

    gc.enable()
    try:
        # Keep the ordinary wire representation and isolate mutable inputs.
        _worker(json.loads(encoded(request)), previous_declarations=previous)
    finally:
        gc.disable()


def rebuild(work, request, recovery):
    from taichi_forge.aot._unified_package import export_library
    from ._build_log import build_log

    log = build_log("incremental")
    if log:
        log.stage("load baseline and select affected definitions")
    baseline, cache, source = (Path(request[key]) for key in ("previous", "cache", "source"))
    kernels, helpers = request["kernels"], request.get("helpers", [])
    added_kernels = set(request.get("added_kernels", ()))
    state_digest, declarations_digest = request["records"]
    state_file, declarations_file = map(Path, request["record_files"])
    raw = state_file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != state_digest:
        raise ValueError("Native cache record does not belong to the frozen baseline")
    state = json.loads(raw)
    if (state.get("preflight_without_kernels") is not True
            or Path(state["output"]) != Path(request.get("producer_output", baseline))):
        raise ValueError("Baseline has a different producer output or import-time kernel execution")
    table = state.get("value_types", {})
    changes = request.get("helper_changes")
    calls = request.get("call_imports") if not request.get("structural") else None
    bound_edit = (not changes and len(helpers) == 1 and not kernels and request.get("body_only") and not request.get("structural")
                  and not request.get("interface_edits") and not request.get("method_family_edits"))
    saved = state.pop("bound_function", None)
    attempted = bound_edit and saved is not None and ".".join(saved["ident"]) == helpers[0]
    if attempted:
        sys.path.insert(0, str(source))
        if _publish_bound(work, request, state, saved, None, log):
            return True
    standalone = {}
    if (not changes and table.keys() & set(helpers) and not request.get("structural") and request.get("body_only", True)):
        from taichi_forge.lang.exception import TaichiCompilationError
        from ._value_functions import ValueEdits, compile_values
        sys.path.insert(0, str(source))
        try:
            standalone, proofs = compile_values(request, table)
        except TaichiCompilationError as error:
            # A speculative lowering lacks the caller's context. Diagnose
            # the edit in fresh affected callers before widening the build.
            raise NeedsCallerBuild(str(error)) from error
        helpers = sorted(set(helpers) - standalone.keys())
        if not helpers and not kernels:
            state.setdefault("value_proofs", {}).update(proofs)
            return _publish_functions(work, request, state, table, standalone, log)
        # The remaining helpers require an ordinary caller build, including
        # those whose standalone ABI was ruled out before initialization.
        request["body_only"] = False

    def verified_declarations():
        raw = declarations_file.read_bytes()
        if hashlib.sha256(raw).hexdigest() != declarations_digest:
            raise ValueError("Declaration cache record does not belong to the frozen baseline")
        return raw

    local = work / "cache"
    catalog = local / "unified"
    records = local / "portable/declarations/latest.json"
    # Drop the verified byte buffer before JSON allocates the declaration
    # graph. Most edits replay in this process and never need a second copy.
    before = json.loads(verified_declarations().decode("utf8"))
    # Standalone builds do not rewrite the (potentially large) declaration
    # file. Fold their exact definitions into existing observations only.
    for name, digest in state.pop("value_formulas", {}).items():
        module, _, key = name.rpartition(".")
        observed = (before.get("resolved_sources") or {}).get(module, {}).get("observed_formulas", {})
        if name in table and key in observed:
            observed[key] = digest
    sys.path.insert(0, str(source))
    compiled = work / "partial"
    with ZipFile(baseline / "code.tcm") as archive:
        old = View(baseline, archive)
        if changes:
            from ._kernel_edits import private_helpers

            if not private_helpers(source, old.manifest, changes):
                raise SliceUnavailable("Changed helper name visible outside the selected device bodies")
        names = {name: source_module(old.manifest, name) for name in kernels + helpers}
        changed_modules = sorted(set(names.values()))
        functions = old.manifest.get("function_entries", {})
        # A free template kernel can dispatch through its receiver just like
        # a method. Its published calls identify the concrete owners to rebuild.
        # A single numerical definition can supply several release names.
        # Match their typed captures, even with no receiver dispatch table.
        named = old.manifest.get("discovery") == "named_numerical_exports"
        dispatch = named or bool(helpers) or any(
            name in functions or "." in name[len(names[name]) + 1:] for name in kernels
        )
        if state.get("tcm_sha256") != old.document["tcm_sha256"]:
            return False
        prior_rows = load_dependency_rows(cache / "unified", state)
        rows = {}
        edited = set(kernels) if dispatch else set()
        formula_calls = set()
        recorded = False
        structural = request.get("structural")
        call_replay = None
        if request.get("formula_calls") and not structural:
            # Changed direct calls require a declaration proof even if they
            # lower to the same code. Check the edited owner before projecting
            # dependencies: a wider build must keep the full call graph.
            if len(kernels) == 1 and not helpers:
                from taichi_forge.aot._package_export.compilation.declaration_replay import select

                call_replay = select(before.get("resolved_sources"), changed_modules, kernels, source,
                                     old.manifest, formula_calls=request["formula_calls"])
                if not call_replay:
                    structural = _root_update.isolated_scope(old.manifest["module_roots"],
                                                             old.manifest["dependencies"], changed_modules)
                    if not structural:
                        raise SliceUnavailable("Missing declaration evidence for changed calls")
                    if log:
                        log.write(f"Missing declaration evidence for changed calls; rebuilding source scope {structural}")
            if not structural:
                formula_calls = {names[kernels[0]] + "." + key for key in request["formula_calls"]}
        deps = dependency_index(before, previous=prior_rows, projected=rows, edited_kernels=edited,
                                edited_helpers=helpers, formula_calls=formula_calls)
        if (request.get("check_unused_helper") and not request.get("structural") and request.get("body_only")
                and len(helpers) == 1 and not kernels
                and unused_helper(old.manifest, deps, helpers[0], source, baseline)):
            if log:
                log.write(f"no published or rejected callers of {helpers[0]}; reusing the numerical library")
                log.finish()
            (work / "unused-helper").write_text(helpers[0], encoding="utf8")
            return True
        selection = {}
        family_root = family_definitions = None
        if calls and dispatch:
            raise SliceUnavailable("Shared imports need independent free kernels")
        if added_kernels and dispatch and not structural:
            raise SliceUnavailable("Additional standalone entries need an independent declaration scope")
        selected_templates = None
        sealed = None
        if dispatch and not structural:
            callees = set(helpers) | edited
            try:
                if deps["unreplayable_callables"] is None or set(helpers).intersection(deps["unreplayable_callables"]):
                    raise SliceUnavailable("Missing failed-configuration dependency information for this edit")
                original = affected_entries(old.manifest, deps, edited, helpers)
                if bound_edit and not attempted:
                    from ._bound_functions import bound_plan
                    plan = bound_plan(old, before, helpers[0], names[helpers[0]], original)
                    if plan and _publish_bound(work, request, state, *plan, log):
                        return True
            except SliceUnavailable as error:
                # The root planner also checks retained device callers and
                # rejected configurations before starting the compiler.
                public = old.manifest["module_roots"]
                structural = _root_update.isolated_scope(public, old.manifest["dependencies"], changed_modules)
                if not structural:
                    raise ValueError(str(error)) from error  # No wider isolated root.
                if log:
                    log.write(f"{error}; rebuilding source scope {structural}")
        if structural:
            if isinstance(structural, list) and not request.get("boundary"):
                structural = _root_update.module_scope(source, old.manifest["dependencies"], structural)

            def in_scope(name):
                return _root_update.belongs(name, structural)

            _restore_scalar_imports(old, deps, before["objects"], in_scope)
            ownership = _root_update.plan(old, structural, deps)
            if request.get("boundary"):
                old.manifest["module_roots"], report = request["boundary"]
                if not set(structural).intersection(report["visited"]):
                    tail = state["produce"].get("declaration_tail", [])
                    removed, targets = ownership
                    if (not removed or removed != targets or tail[-len(structural):] != structural
                            or any(in_scope(origin) for origin in deps["missing"].values())):
                        raise ValueError("Missing independent declaration proof")
                    stage = work / "complete"
                    stage.mkdir()
                    document, _ = _root_update.link(old, None, structural, report, ownership, deps,
                                                    {"imports": {}}, stage, distribution=request.get("distribution"))
                    for module in structural:
                        before["module_syntax"].pop(module, None)
                        before.get("resolved_sources", {}).pop(module, None)
                    before.update(key=None, inputs={})
                    _retire_declarations(before, dict.fromkeys(removed), old.retired_units)
                    records.parent.mkdir(parents=True)
                    with records.open("wb") as stream:
                        write_declarations(stream, before)
                    state.pop("link", None)
                    state.pop("host_queries", None)
                    state.update(tcm_sha256=document["tcm_sha256"],
                                 produce=dict(retired_modules=structural, unified_root_emissions=0,
                                              declaration_tail=tail[:-len(structural)]))
                    (work / "next.json").write_bytes(encoded(state))
                    if log:
                        log.write(f"retired {len(removed)} independent entries without production")
                        log.finish()
                    return True
            else:
                report = _root_update.discover(source, cache, old.manifest, structural)
            selection["retained_functions"] = old.manifest.get("function_entries", {})
            selection["package_roots"] = old.manifest["module_roots"]
            selection["source_root"] = str(source)
            roots = structural if isinstance(structural, list) else [structural]
            modules = [m for m in report["visited"] if _root_update.belongs(m, structural)]
            actions = None  # Include inherited and newly declared definitions.
        elif dispatch:
            revisit = edited.intersection(deps["unreplayable_callables"])
            for dependencies in entry_dependencies(old.manifest, original):
                if any(".".join(ref[:2]) in callees for refs in dependencies.values() for _, ref in refs):
                    return False
            modules, actions, rejected_origins = numerical_actions(old.manifest, original, deps, callees)
            all_actions = actions
            # A predicate or a primitive argument edit can change dispatch
            # and ABI. Re-enumerate the complete receiver families without
            # replaying the previous signature or assuming a one-to-one map.
            if request.get("method_family_edits"):
                if (not request.get("body_only", True) or len(kernels) != 1 or helpers
                        or set(actions) & (functions.keys() | old.manifest["closure_entries"].keys())
                        or any(a["kind"] != "value" for s in original
                               for a in old.manifest["entries"][s]["arguments"])
                        or any(n.rsplit(".", 1)[-1] != kernels[0].rsplit(".", 1)[-1] for n in actions)):
                    raise SliceUnavailable("Changed method family needs a wider receiver scope")
                family_root = _root_update.independent_root(
                    old.manifest["module_roots"], old.manifest["dependencies"], changed_modules)
                if not family_root or not all(_root_update.belongs(n, family_root) for n in actions):
                    raise SliceUnavailable("Changed method family crosses a public root")
                family_definitions = set(actions) | edited
                try:
                    ownership = _root_update.plan(old, family_root, deps, family_definitions)
                except ValueError as error:
                    raise SliceUnavailable(str(error)) from error
                revisit = edited
            if (not changes and len(helpers) == 1 and not kernels and request.get("body_only", True)
                    and not old.manifest["closure_entries"].keys() & actions):
                candidate = SealedCallers(old, before, deps, helpers[0], original, actions)
                if candidate.positive and candidate.actions:
                    sealed = candidate
                    recovery.push(_retry_with_callers)
                    actions = sealed.actions
                    if request.get("host_query_builds"):
                        selection["host_query_builds"] = request["host_query_builds"]
                        selection["edited_helper"] = helpers[0]
                    # Keep the original declaration roots. An uncompiled importer can
                    # supply a concrete receiver for a remaining numerical action.
                    rejected_origins &= set(actions)
                    if log:
                        log.write(f"compile {len(actions)} of {len(all_actions)} definitions; "
                                  f"relink {len(sealed.positive)} sealed caller records")
            templates = functions.keys() & actions
            # Successful captures of the same definition supply its concrete
            # callers. Replay their choices, then compare every rejection in
            # replacement_symbols before publishing the result.
            if revisit:
                # A failed visit without a layout cannot be replayed. Enumerate
                # the kernel's configurations again, including inherited uses in
                # importers, even when the baseline had no successful variant.
                if any(name[len(names[name]) + 1:].count(".") != 1 for name in revisit):
                    raise ValueError("A failed configuration has no bound method family to enumerate")
                selection["receiver_families"] = sorted(revisit)
                selection["external_calls"] = bool(
                    templates or helpers or old.manifest["closure_entries"].keys() & actions
                    or any(not deps["rejection_callers"][name] for name in rejected_origins))
                roots = [family_root] if family_root else old.manifest["module_roots"]
                if log:
                    log.write("enumerating configurations for " + ", ".join(sorted(revisit)))
            elif (old.manifest["closure_entries"].keys() & actions
                    or any(not deps["rejection_callers"][name] for name in rejected_origins)):
                # An exclusively rejected definition has no published caller.
                roots = old.manifest["module_roots"]
            else:
                selected_templates = templates
                roots = modules
                if templates:
                    owners = {owner for name in templates for owner in functions[name]["owners"]}
                    modules = sorted(set(modules) | {source_module(old.manifest, owner) for owner in owners})
                    inputs = {kind for name in templates for cases in functions[name]["owners"].values()
                              for case in cases for kind in case.get("inputs", {}).values()}
                    roots = sorted(set(modules) | {source_module(old.manifest, kind) for kind in inputs})
        else:
            original = _independent(old, deps, set(kernels) - added_kernels, before["objects"])
            roots = modules = changed_modules
            actions = kernels
            if calls:
                from ._host_arguments import private_call_imports

                module, = modules
                if not private_call_imports(source, old.manifest, module, calls, table):
                    raise SliceUnavailable("Unverified shared import binding")
                family_root, family_definitions = modules, set(kernels)
                ownership = _root_update.plan(old, family_root, deps, family_definitions)
            if added_kernels:
                selection["added_entries"] = True
            if functions.keys().isdisjoint(kernels):
                selected_templates = ()
        if sealed:
            # Discovery uses all declaration roots, but only the residual
            # modules need their owners visited and their Host projected.
            modules = sorted({source_module(old.manifest, n) for n in (*actions, *helpers)})
            if selected_templates:
                modules = sorted(set(modules) | {source_module(old.manifest, owner) for name in selected_templates
                                                 for owner in functions[name]["owners"]})
        formula = helpers[0] if sealed and bound_edit else None
        if ((formula or kernels and not helpers) and not (named or structural or family_root or added_kernels or selected_templates)
                and request.get("body_only") and not request.get("method_family_edits")
                and selection.keys() <= {"host_query_builds", "edited_helper"}
                and set(actions).isdisjoint(old.manifest["closure_entries"])):
            from taichi_forge.aot._package_export.compilation.declaration_replay import select

            replay = call_replay if call_replay and modules == changed_modules else select(
                before.get("resolved_sources"), modules, kernels, source, old.manifest,
                helper=formula, formula_calls=request.get("formula_calls"))
            if replay:
                selection["replay"] = replay
        if not structural and request.get("formula_calls"):
            # A matching numerical implementation cannot certify Host discovery.
            # Check the recording body or an inventory exclusion, plus live bindings.
            replay = selection.get("replay")
            module = source_module(old.manifest, kernels[0])
            record = replay["sources"][module] if replay else {}
            targets = set(record.get("formulas", ())).union(record.get("observed_formulas", ()))
            if helpers or not set(request["formula_calls"]) <= targets:
                raise SliceUnavailable("Missing declaration evidence for changed calls")
            recorded = "recorded_calls" in replay
            # The selected sources share the baseline records. Publish the
            # promotion only when the partial build and relink both succeed.
            for key, digest in replay.get("recorded_calls", {}).items():
                del record["formulas"][key]
                record.setdefault("observed_formulas", {})[key] = digest
            replay["formula_calls"] = [(module, key) for key in request["formula_calls"]]
        if selected_templates is not None and functions:
            # A sibling kernel may get all its template arguments from a Host
            # caller outside the slice. Keep its known declaration; only the
            # selected templates need their concrete cases in this worker.
            selection["template_calls"] = {
                name: dict(receiver=row["receiver"], owners=row["owners"] if name in selected_templates else {})
                for name, row in functions.items()
            }
        if log:
            log.stage("build selected definitions")
        catalog.mkdir(parents=True)
        for field in ("catalog", "helpers", "calls"):
            if field in state:
                digest = state[field]
                if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                    return False
                name = digest + ".tcb"
                shutil.copyfile(cache / "unified" / name, catalog / name)
        # Only a selected build needs a writable copy of the producer records.
        state["output"] = str(baseline)
        (catalog / "latest.json").write_bytes(encoded(state))

        # Editing a method and its inlined helper together still needs
        # just one compiler. A typed helper attempt, even one that emitted
        # nothing, may already have initialized an application or Program.
        mixed = kernels and helpers
        single_pass = (not structural and request.get("body_only") and not changes
                       and not selected_templates and not table.keys() & set(helpers))
        # Planning sealed callers reads records only. Their compiler is
        # initialized later, in complete(), after the selected build.
        fresh = (__name__ == "__main__" and not (attempted or standalone)
                 and (not mixed or single_pass))

        def build_selected():
            nonlocal fresh
            numerical_slice = dict(baseline=str(baseline), modules=modules, definitions=actions, **selection)
            numerical_slice["context_imports"] = {
                name: row for name, row in old.manifest.get("host_contexts", {}).items()
                if row.get("application_module")
            }
            contract = old.library.distribution
            if contract and contract["visibility"] == "explicit":
                numerical_slice["explicit_publication"] = True
            if fresh:
                from taichi_forge.aot._unified_package import _produce

                # The import audit supplies origins even when the edit
                # invalidates owner replay. The producer still imports the
                # current code after init, checks samefile and runs discovery.
                audit = report if structural else old.manifest["dependencies"]
                replay = selection.get("replay")
                origins = replay["sources"] if replay else audit["missing_modules"]
                files = _producer_roots(source, roots, origins, audit["local_roots"])
                if files:
                    fresh = False
                    if log:
                        log.write("replay declarations in isolated linker" if replay else
                                  "discover selected declarations in isolated linker")
                    prefix = None
                    if request.get("boundary"):
                        prefix = _producer_roots(source, old.manifest["module_roots"], origins, audit["local_roots"])
                        if not prefix:
                            raise SliceUnavailable("Cannot prove application import order")
                    _produce(compiled, files, old.document["targets"], old.document["target_capabilities"],
                             request.get("options") or {}, source, local, numerical_slice,
                             run_worker=lambda req: _selected_worker(dict(req, import_prefix=prefix), before))
                    return
            if request.get("boundary"):
                raise SliceUnavailable("Source extension requires a fresh application")
            if not records.exists():
                records.parent.mkdir(parents=True, exist_ok=True)
                # A separate producer needs the exact original bytes. Check
                # the pin again, even if its pathname has not changed.
                records.write_bytes(verified_declarations())
            export_library([importlib.import_module(m) for m in roots], compiled, old.document["targets"],
                           old.document["target_capabilities"], source, local, options=request.get("options"),
                           numerical_slice=numerical_slice)

        try:
            build_selected()
        except SliceUnavailable as error:
            if not structural and request.get("formula_calls"):
                raise
            if selection.pop("replay", None):
                # A Host slot may have moved since the original receipt.
                # Rediscover this same selection, without widening the build.
                if log:
                    log.write(f"refreshing selected declarations: {error}")
                fresh = False
                build_selected()
            elif structural:
                raise ValueError(str(error)) from error
            else:
                raise
        if log:
            log.stage("verify replacements and relink package")
        partial_state = json.loads((catalog / "latest.json").read_bytes())
        if partial_state.get("preflight_without_kernels") is not True:
            if log:
                log.write("Selected build lacks an execution-free preflight")
            return False
        for key in ("context", "native_context"):
            if partial_state[key] != state[key]:
                if log:
                    log.write(f"Selected build differs from the baseline in {key}")
                return False
        current = json.loads(records.read_bytes())
        with ZipFile(compiled / "code.tcm") as partial_archive:
            part = View(compiled, partial_archive, editable=True)
            if sealed:
                sealed.complete(old, part, current, work, request.get("options") or {})
                if old.index["version"] == 5 or part.index["version"] == 5:
                    # The sealed entries are added after the worker wrote its
                    # archive. Include their actual typed call records at link.
                    from ._value_functions import value_function_index

                    excluded = set(partial_state.get("value_exclusions", ()))
                    part.value_routes = value_function_index(current, part.manifest, excluded)
                    part.sealed_call_sites = (".".join(sealed.ident), sealed.symbols)
                    partial_state["value_exclusions"] = sorted(excluded)
                direct_targets = sealed.bind_dispatch(old, part)
                sealed.bind_host(old, part, direct_targets)
            current_deps = dependency_index(current, projected=rows, edited_kernels=edited,
                                            formula_calls=formula_calls)
            method_receivers = partial_state.get("method_receivers", {})
            if structural:
                _restore_scalar_imports(part, current_deps, current["objects"], in_scope)
            elif family_root and dispatch and any(old.manifest["entries"][s]["arguments"] for s in original):
                if not _root_update.complete_method_slice(old, part, actions, deps, current_deps, method_receivers):
                    raise SliceUnavailable("Incomplete method family after scalar or guard edit")

            new_names = set(partial_state.get("value_types", ())).difference(
                table, partial_state.get("value_exclusions", ()))

            def new_routes(replaced, rechecked=()):
                # A typed route can return only if no retained caller or
                # unverified rejection depends on the previous implementation.
                if old.index["version"] == 4:
                    return set()
                return unreferenced_helpers(old.manifest, deps, new_names, replaced=replaced, rechecked=rechecked)

            part.first_value_uses = set()
            if not set(part.manifest.get("runtime_requirements", ())).issubset(old.manifest.get("runtime_requirements", ())):
                return False
            if standalone:
                part.value_edits = ValueEdits(source, standalone, partial_state.get("value_exclusions", ()))
            stage = work / "complete"
            stage.mkdir()
            if dispatch and not (structural or family_root):
                if (current_deps["unreplayable_callables"] is None
                        or (callees - revisit).intersection(current_deps["unreplayable_callables"])):
                    return False
                # An extracted or renamed helper changes the call graph.
                # Relink the complete method families in the selected build.
                replace_family = bool(changes)
                if not replace_family:
                    try:
                        mapping, targets = replacement_symbols(old, part, original, deps, current_deps, edited, helpers,
                                                               formula_calls=formula_calls, recorded=recorded)
                    except SliceUnavailable:
                        replace_family = True
                if replace_family:
                    # A new capture can change the ABI of an ordinary method.
                    # Replace its complete registration instead of pairing
                    # different captures or compiling the enclosing module.
                    direct = (len(kernels) == 1 and not changes and not standalone
                              and (edited <= set(actions) if helpers else edited == set(actions))
                              and not revisit and not rejected_origins and not current_deps["missing"]
                              and not selection.get("replay"))
                    if (sealed or not (direct or helpers and not kernels) or selected_templates
                            or request.get("interface_edits") or not request.get("body_only", True)):
                        raise SliceUnavailable("Changed binding outside an ordinary method family")
                    # The ordinary producer just built every selected method, including
                    # its rejected configurations. A change in their partition can
                    # replace these families together without compiling them again.
                    family_definitions = set(actions) | set(helpers)
                    # Helpers may live next to a public module or in an
                    # inherited implementation. Only the concrete receivers
                    # register these bound methods in the public package.
                    receivers = {n for row in part.manifest["entries"].values() for n in row["definitions"]}
                    public = [r for r in old.manifest["module_roots"]
                              if all(_root_update.belongs(n, r) for n in receivers)]
                    methods = actions
                    if direct:
                        # The receiver may be imported by several public roots.
                        # Prove extra callers of a co-edited helper separately,
                        # without treating them as methods of this receiver.
                        if receivers != set(actions):
                            raise SliceUnavailable("Changed registrations for the edited method")
                        public = [names[kernels[0]]]
                        methods = edited
                    elif changes:
                        if any(not current_deps["users"].get(n) for n in changes["added"]):
                            raise SliceUnavailable("New helper without a captured caller")
                        family_definitions.update(changes["added"])
                        # A registered receiver may be imported by several public roots.
                        # Only one concrete module and fully observed families may link.
                        public = sorted({source_module(old.manifest, n) for n in receivers})
                    if not receivers or len(public) != 1:
                        raise SliceUnavailable("No unique owner for the selected methods")
                    family_root = sorted(set(modules) | set(public))
                    try:
                        if direct:
                            _check_independent_callers(old, part, deps, current_deps, receivers - edited, helpers)
                        if not _root_update.complete_method_slice(old, part, methods, deps, current_deps, method_receivers):
                            raise SliceUnavailable("Incomplete ordinary method families in the selected build")
                        ownership = _root_update.plan(old, family_root, deps, family_definitions)
                    except ValueError as error:
                        raise SliceUnavailable(str(error)) from error
                    if log:
                        log.write(f"relinking {len(methods)} affected method families from the selected build")
            if structural or family_root:
                if calls:
                    updated = _independent(part, current_deps, kernels, current["objects"])
                    for side, view, entries in (("added", part, updated), ("removed", old, original)):
                        used = {(name, ".".join(ref[:2])) for symbol in entries.values()
                                for name, ref in view.manifest["entries"][symbol]["dependencies"]["functions"]}
                        if not calls[side].items() <= used:
                            raise SliceUnavailable("Imported helper lacks a direct captured caller")
                    if not set(calls["added"].values()) <= set(partial_state.get("value_types", ())):
                        raise SliceUnavailable("New caller lacks complete typed imports")
                if family_root and (changes or calls):
                    report = _root_update.discover(source, cache, old.manifest, changed_modules)
                elif family_root:
                    # Refresh the edited methods or helpers from the producer's import audit.
                    report = dict(old.manifest["dependencies"])
                    sources = dict(report["missing_modules"])
                    for module in changed_modules:
                        sources[module] = part.manifest["dependencies"]["missing_modules"][module]
                    report["missing_modules"] = sources
                part.first_value_uses = new_routes(ownership[0])
                try:
                    file_manifest, removed_symbols = _root_update.link(
                        old, part, structural or family_root, report, ownership, deps, current_deps, stage, family_definitions)
                except NeedsCallerBuild:
                    raise
                except ValueError as error:
                    if family_root:
                        raise SliceUnavailable(str(error)) from error
                    raise
            elif dispatch:
                handled = {"entries", "entry_bindings", "entry_families", "function_entries", "closure_entries"}
                _check_other_bindings(old, targets, handled)
                _check_other_bindings(part, targets.values(), handled)
                absent = "unified_absent_inputs.json"
                if absent in part.index["members"] and absent not in old.index["members"]:
                    return False
                # An earlier inline use can have removed the helper's routes.
                # Reinstall only after matching every caller and verifying
                # that no retained or rejected use lies outside this build.
                recovered = new_names.intersection(helpers)
                rechecked = set()
                if formula_calls:
                    # Removing the last inline call can restore the typed route.
                    # replacement_symbols matched these negative visits as well.
                    recovered.update(new_names.intersection(formula_calls))
                    rechecked.update(deps["rejected"].get(kernels[0], ()))
                if recovered and not sealed and not changes and old.index["version"] != 4:
                    part.first_value_uses.update(unreferenced_helpers(
                        old.manifest, deps, recovered, replaced=mapping, rechecked=rechecked))
                retained = part.manifest["entries"].keys() - mapping.values()
                if any(part.manifest["entries"][s] != old.manifest["entries"].get(s)
                       or part.index["entries"][s] != old.index["entries"].get(s) for s in retained):
                    return False
            else:
                updated = _independent(part, current_deps, kernels, current["objects"])
                if set(part.manifest["entries"]) != set(updated.values()):
                    return False
                targets = mapping = {sym: updated[k] for k, sym in original.items()}
                additions = {updated[k] for k in added_kernels}
                if additions.intersection(old.manifest["entries"]):
                    raise SliceUnavailable("New kernel collides with an existing entry")
                for symbol, new in mapping.items():
                    row = old.manifest["entries"][symbol]
                    replacement = part.manifest["entries"][new]
                    if formula_calls:
                        row = _standalone_formula_entry(old, deps, symbol, formula_calls)
                        replacement = _standalone_formula_entry(part, current_deps, new, formula_calls)
                        if dict(row, symbol=new) != replacement or (symbol != new and new in old.manifest["entries"]):
                            raise SliceUnavailable("Changed standalone caller contract")
                        continue
                    if (not _same_array_slots(row["arguments"], replacement["arguments"])
                            or dict(row, symbol=new, arguments=replacement["arguments"],
                                    dependencies=replacement["dependencies"]) != replacement
                            or (symbol != new and new in old.manifest["entries"])):
                        return False
                    prior, incoming = deps["imports"][symbol], current_deps["imports"][new]
                    if prior == incoming and row["dependencies"] == replacement["dependencies"]:
                        continue
                    if (row["arguments"] != replacement["arguments"]
                            or not _matches_active_imports(old, row, replacement, prior, incoming, current)):
                        return False
            if not (structural or family_root):
                part.first_value_uses.update(new_routes(mapping))
                file_manifest = link_replacements(old, part, mapping, targets, changed_modules, stage, deps, current_deps,
                                                  sealed=sealed.symbols if sealed else (),
                                                  additions=additions if added_kernels else ())
    if log:
        log.stage("write updated dependency records")
    if structural or family_root:
        # Family visits refer to either a successful capture digest or a
        # rejected configuration. Retire both when replacing the entire scope.
        retired = {row["digest"] for group in before["captures"].values()
                   for symbol, row in group.items() if symbol in removed_symbols}
        removed = [pair for proof, origin in deps["missing"].items()
                   if (origin in family_definitions if family_root else _root_update.belongs(origin, structural))
                   for pair in deps["rejection_records"][proof]]
        retired.update(key for _, key in removed)
        before["entry_families"] = {k: v for k, v in before["entry_families"].items()
                                    if all(visit[2] not in retired for visit in v["visits"])}
        added = [pair for pairs in current_deps["rejection_records"].values() for pair in pairs]
        mapping = dict.fromkeys(removed_symbols)
        before["uncaptured_imports"] = sorted(set(before["uncaptured_imports"]) | set(current["uncaptured_imports"]))
        before.update(key=None, inputs={})
    else:
        rechecked = {proof for name in edited.union(helpers) for proof in deps["rejected"].get(name, ())}
        removed = [r for p in rechecked for r in deps["rejection_records"][p]]
        added = [r for p in rechecked for r in current_deps["rejection_records"][p]]
    if structural or family_root or added_kernels:
        # A caller reaching a retired owner will rediscover its declarations.
        # Independent roots can keep using their own receipts.
        records_by_module = before.get("resolved_sources", {})
        for name in list(records_by_module):
            if name in changed_modules or structural and _root_update.belongs(name, structural):
                del records_by_module[name]
    if not selection.get("replay"):
        # Rediscovery can introduce a new inventory consumer in another
        # module. A partial query cannot re-certify the original exclusions.
        for record in (before.get("resolved_sources") or {}).values():
            record.pop("formulas", None)
            record.pop("observed_formulas", None)
    committed = _commit_declarations(before, current, mapping, removed, added, retired_units=old.retired_units)
    with records.open("wb") as stream:
        write_declarations(stream, committed)
    excluded = set(partial_state.get("value_exclusions", ()))
    state["value_types"] = {name: variants for name, variants in getattr(part, "linked_value_types", table).items()
                            if (name in table or name in part.first_value_uses) and name not in excluded}
    if "value_proofs" in state:
        state["value_proofs"] = {name: proof for name, proof in state["value_proofs"].items()
                                 if name in state["value_types"]}
    # Only the last transition is retained. The next build collects rows for
    # its live captures again, dropping any obsolete rows from this transition.
    state["dependency_rows"] = write_dependency_rows(catalog, rows)
    # The native root catalog extends the seed. Helper and relocation catalogs
    # emitted by this partial action cover only its imports. Keep the complete
    # baseline catalogs; newly captured root call offsets live in declarations.
    selection = {"rebuilt_kernel": kernels[0]} if len(kernels) == 1 else {"rebuilt_kernels": kernels}
    if isinstance(structural, list):
        selection = {"rebuilt_modules": structural}
    elif structural:
        selection = {"rebuilt_public_root": structural}
    elif helpers:
        selection = dict(rebuilt_helpers=helpers, rebuilt_kernels=all_actions)
        if changes:
            selection.update(added_helpers=changes["added"], removed_helpers=changes["removed"])
        if sealed:
            selection.update(compiled_definitions=actions, sealed_caller_relinks=len(sealed.symbols),
                             sealed_rejections=len(sealed.negative),
                             helper_caller_relinks=partial_state["produce"]["helper_caller_relinks"] + len(sealed.symbols),
                             helper_rejection_reuses=partial_state["produce"]["helper_rejection_reuses"] + len(sealed.negative))
    state.update(catalog=partial_state["catalog"], produce=dict(partial_state["produce"], **selection),
                 tcm_sha256=file_manifest["tcm_sha256"])
    if standalone:
        state["produce"]["standalone_value_functions"] = sorted(standalone)
        state["produce"]["value_function_emissions"] = sum(len(variants) for variants in standalone.values())
    state.pop("host_queries", None)
    if "host_queries" in partial_state:
        state["host_queries"] = partial_state["host_queries"]
    state.pop("link", None)
    (work / "next.json").write_bytes(encoded(state))
    if log:
        log.finish()
    return True


if __name__ == "__main__":
    import gc
    from taichi_forge.aot._package import PackageExportError

    # This one-shot linker builds large acyclic JSON trees. Scanning their
    # live containers for cycles repeatedly costs more than decoding them.
    # Selected production temporarily restores the producer's normal GC.
    gc.disable()
    work = Path(sys.argv[1])
    try:
        with ExitStack() as recovery:
            if not rebuild(work, json.loads((work / "request.json").read_bytes()), recovery):
                raise ValueError("The selected entries do not cover the required bindings")
    except PackageExportError as error:
        (work / "export-error.txt").write_text(str(error), encoding="utf8")
        sys.exit(1)
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as error:
        from ._build_log import build_log
        log = build_log("incremental")
        if log:
            log.write(str(error))
        sys.exit(5 if isinstance(error, NeedsCallerBuild) else 4 if isinstance(error, SliceUnavailable) else 3)
