"""Compile a resource-bound function from the typed uses in a frozen unified library."""
from collections import defaultdict
import importlib
import json
from pathlib import Path

from taichi_forge_runtime.aot._package_manifest import entry_dependencies

from ._sealed_callers import _payload


def bound_plan(old, records, name, module, callers):
    """Install slots only when every published use identifies its outlined leaf."""
    if old.index["version"] not in (2, 3, 5) or not callers:
        return None
    ident = [module, name[len(module) + 1:]]
    if "." not in ident[1]:
        return None
    for dependencies in entry_dependencies(old.manifest, callers):
        if any(ref[:2] == ident for refs in dependencies.values() for _, ref in refs):
            return None
    plans = {}
    slots = defaultdict(lambda: defaultdict(set))
    observed = {}
    for group in records["captures"].values():
        for symbol in group.keys() & callers.keys():
            native, _, facts = _payload(group[symbol])
            uses = [(abi, unit) for ref, _, variants in facts.get("method_units", ())
                    if ref[:2] == ident for abi, unit in variants]
            native = json.loads(native)
            if (native["unit"] != old.index["entries"][symbol] or not uses
                    or not {unit for _, unit in uses}.issubset(native["imports"])):
                return None
            if len({unit for _, unit in uses}) != len(uses):
                return None
            if observed.setdefault(symbol, uses) != uses:
                return None
            for abi, unit in uses:
                recipe = facts.get("method_calls", {}).get(abi)
                if not recipe:
                    return None
                plans.setdefault(abi, [recipe, facts["entry"][:2], facts["maps"]["static"], facts["signature"]])
                slots[abi][unit].add(symbol)
    if observed.keys() != callers.keys():
        return None
    routes = {abi: {unit: sorted(symbols) for unit, symbols in units.items()} for abi, units in slots.items()}
    prior = (json.loads(old.archive.source.read("value_routes.json")) if old.index["version"] == 5 else {})
    by_unit = defaultdict(set)
    for units in slots.values():
        for unit, sites in units.items():
            by_unit[unit].update(sites)
    unknown = records.get("uncaptured_imports")
    if unknown is None or not by_unit.keys().isdisjoint(unknown):
        return None
    for other, variants in prior.items():
        if other == name:
            # Newly captured users can acquire a different physical implementation.
            # Keep a live slot only if its original ABI and scope still agree.
            if any(not set(symbols).issubset(slots.get(abi, {}).get(unit, ()))
                   for abi, units in variants.items() for unit, symbols in units.items()):
                return None
        elif any(unit in by_unit and not by_unit[unit].isdisjoint(symbols)
                 for units in variants.values() for unit, symbols in units.items()):
            return None
    plan = dict(ident=ident, plans=plans, bases={abi: sorted(units) for abi, units in slots.items()})
    if records.get("resolved_sources"):
        from taichi_forge.aot._package_export.compilation.declaration_replay import owner_sources

        roots = {recipe[1][0][0][2] for recipe, *_ in plans.values()}
        sources = owner_sources(records["resolved_sources"], roots)
        if sources:
            plan["resolved_sources"] = sources
    return plan, {name: routes} if prior.get(name) != routes else None


def compile_bound(request, plan, log):
    import taichi_forge as ti
    from taichi_forge.aot._function_unit import compile_bound_unit
    from taichi_forge.aot._package import _preflight_package
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation
    from taichi_forge.aot._package_export.compilation.helper_relink import _callable, _coefficient_shape
    from taichi_forge.aot._package_export.owners.owner_graph import OwnerGraph
    from taichi_forge.aot._package_export.owners.records import read_member, write_member
    from taichi_forge.aot._package_export.compilation.static import StaticPreparation
    from taichi_forge.aot._package_export.sources.types import producer_static
    from taichi_forge.lang._build_cache import value_digest
    from taichi_forge_runtime._static_values import read_static_key

    from ._value_functions import init_compiler

    if log:
        log.stage("load function and resolve its receiver declarations")
    init_compiler(request)
    importlib.import_module(plan["ident"][0])
    function = _callable(*plan["ident"]).func
    shape = _coefficient_shape(function)
    plans = plan["plans"]
    if any(recipe[0] != shape for recipe, *_ in plans.values()):
        return None
    roots = sorted({recipe[1][0][0][2] for recipe, *_ in plans.values()})
    modules = [importlib.import_module(m) for m in roots]
    if plan.get("resolved_sources"):
        from taichi_forge.aot._package_export.compilation import declaration_replay as replay

        snapshot = dict(sources=plan["resolved_sources"], missing={})
        inputs = replay.source_inputs(snapshot, modules, request["source"], ti.cpu)
        declarations = replay.declarations(inputs, None, snapshot)
    else:
        declarations = _preflight_package(modules, arch=ti.cpu, source_root=Path(request["source"]), portable=True)
    sources, _, _, _, imported, *_ = declarations
    result = {}
    if log:
        log.stage("compile typed bound function bodies")
    with PackageCompilation(portable=True) as compilation:
        module = ti.aot.Module(artifact_format="unified-bc-library")
        compilation.attach(module, function_library=True)
        compilation.array_descriptor_arguments = True
        graph = OwnerGraph(sources, imported, module, field_trees=compilation.field_trees)
        preparation = StaticPreparation(sources, method_implementations=graph.method_implementations,
                                        portable=True, imported_modules=imported)
        for abi, (recipe, entry, static, signature) in plans.items():
            operands = recipe[1]
            identity = ".".join(operands[0][0][2:])
            kernel = compilation.entry(_callable(*entry))._primal
            owner, _, environment, schema = graph.context(identity)
            paths = graph.entry_query_paths(identity, kernel.func.__name__, schema, environment._paths)
            environment, schema, _ = preparation.project(environment, schema, kernel, query_paths=paths,
                                                         owner_type=identity)
            previous = [(name, read_member(owner, name, schema)) for name, _ in static]
            try:
                for name, value in static:
                    write_member(owner, name, producer_static(read_static_key(value)), schema)
                body = compile_bound_unit(function, operands, environment, owner, kernel, signature,
                                          lambda key: value_digest((kernel.opt_level, key, shape, [])) == abi)
            finally:
                for name, value in previous:
                    write_member(owner, name, value, schema)
            if body is None:
                return None
            result[abi] = body
    return result
