"""Update independently outlined value functions using their recorded typed call contracts."""
import ast
import copy
import hashlib
import importlib
import inspect
import json
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path
from types import ModuleType

from ._sealed_callers import _payload


def value_function_index(records, manifest, exclusions=None):
    """Record typed outlined uses at publication. Missing or inlined uses need their callers."""
    from taichi_forge_runtime.aot._package_manifest import decode_manifest

    entries = decode_manifest(dict(manifest))["entries"]
    blocked = set(records.get("unreplayable_callables", ()))
    rows = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    seen = set()
    owners = {}
    for section in ("captures", "rejections"):
        for group in records[section].values():
            for symbol, record in group.items():
                capture = section == "captures"
                if capture and symbol not in entries:
                    continue
                payload = _payload(record)
                facts = payload[2 if capture else 1]
                uses = {".".join(ref[:2]) for *_, ref in facts["maps"]["functions"]}
                leaves = {".".join(ref[:2]): variants for ref, _, variants in facts.get("typed_leaves", ())}
                blocked.update(uses - leaves.keys())
                if capture:
                    seen.add(symbol)
                    observed = defaultdict(set)
                    for name, variants in leaves.items():
                        for abi, digest in variants:
                            observed[digest].add((name, abi))
                    for digest in json.loads(payload[0])["imports"]:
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


def _parameter(ti, descriptor):
    if isinstance(descriptor, str):
        return getattr(ti, descriptor, None)
    if not isinstance(descriptor, list) or len(descriptor) != 3:
        return None
    structure = descriptor[0]
    if structure[0] != "matrix" or structure[1][0] != "tensor":
        return None
    _, dtype, shape, _ = structure[1]
    if len(shape) == 1:
        return ti.types.vector(shape[0], getattr(ti, dtype))
    if len(shape) == 2:
        return ti.types.matrix(*shape, getattr(ti, dtype))
    return None


def compile_values(request, table):
    """First compile the edited functions themselves. A changed interface needs its users."""
    import taichi_forge as ti
    from taichi_forge._lib import core
    from taichi_forge.aot._package_capture_cache import _annotation
    from taichi_forge.lang import impl
    from taichi_forge.lang.kernel_impl import KernelArgument
    from ._kernel_edits import value_formula_interface

    options = dict(request.get("options") or {})
    for key in ("default_fp", "default_ip"):
        if key in options:
            options[key] = getattr(ti, options[key])
    ti.init(arch=ti.cpu, enable_fallback=False, **options)
    rt = impl.get_runtime()
    rt.materialize()
    result = {}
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
        returned = node.body[-1]
        call = returned.value if isinstance(returned, ast.Return) else None
        ctor = call.func if isinstance(call, ast.Call) else None
        known = False
        if isinstance(ctor, ast.Attribute) and isinstance(ctor.value, ast.Name):
            owner = source.func.__globals__.get(ctor.value.id)
            constructor = vars(owner).get(ctor.attr) if isinstance(owner, ModuleType) else None
            shadowed = (ctor.value.id in {arg.name for arg in source.arguments} or any(
                isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store) and item.id == ctor.value.id
                for item in ast.walk(node)))
            known = not shadowed and (constructor is ti.Vector or constructor is ti.Matrix)
        if isinstance(call, ast.Call) and not known:
            continue
        if value_formula_interface(node, known_tensor_constructor=known) is None:
            continue
        typed = {}
        for abi in table[name]:
            opt, inputs, output = json.loads(abi)
            if opt is not None:
                break
            args = [_parameter(ti, descriptor) for descriptor in inputs]
            if len(args) != len(source.arguments) or any(a is None for a in args):
                break
            if any(a.annotation is not inspect.Parameter.empty and
                   json.loads(json.dumps(_annotation(a.annotation))) != inp for a, inp in zip(source.arguments, inputs)):
                break
            fn = copy.copy(source)
            fn.arguments = [KernelArgument(t, a.name, a.default) for t, a in zip(args, source.arguments)]
            fn.is_real_function = fn._copy_value_arguments = True
            fn._infer_tensor_return = source.return_type is None
            fn.compiled, fn.taichi_functions = {}, {}
            before = rt.inside_kernel
            rt.inside_kernel = True
            try:
                inferred = fn.do_compile(core.FunctionKey(attr, source.func_id, len(typed)), [None] * len(args), [None] * len(args))
            finally:
                rt.inside_kernel = before
            ret = source.return_type or inferred
            if isinstance(ret, (list, tuple)):
                if len(ret) != 1:
                    break
                ret = ret[0]
            if json.loads(json.dumps(_annotation(ret))) != output:
                break
            simplify = not impl.current_cfg().debug and impl.current_cfg().llvm_opt_level > 0 and (
                impl.current_cfg().advanced_optimization or
                core._get_compile_option_sources(impl.current_cfg()).get("compile_tier") == "frontend_default"
                and core._get_compile_option_sources(impl.current_cfg()).get("advanced_optimization") == "derived")
            typed[abi] = fn.taichi_functions[len(typed)]._emit_unified_value_function(simplify)
        else:
            result[name] = typed
    return result


def publish_values(baseline, stage, table, compiled, source_root):
    from taichi_forge.aot._unified_package import _CompressedMembers
    from ._frozen import manifest_for_files
    from ._host_arguments import _source_digest
    from ._unified_relink import encoded, file_digest

    stage.mkdir()
    for p in baseline.iterdir():
        if p.is_dir():
            shutil.copytree(p, stage / p.name)
        elif p.name not in ("code.tcm", "package.json"):
            shutil.copyfile(p, stage / p.name)
    with zipfile.ZipFile(baseline / "code.tcm") as src, zipfile.ZipFile(stage / "code.tcm", "w") as dst:
        # The cold linker installed the immutable call-site table. Only this
        # small per-function implementation directory changes on a body edit.
        implementations = json.loads(src.read("value_implementations.json"))
        members = _CompressedMembers(src)
        units = {}
        for name, variants in compiled.items():
            selected = implementations.setdefault(name, {})
            for abi, body in variants.items():
                digest = hashlib.sha256(body).hexdigest()
                if table[name][abi] == [digest]:
                    selected.pop(abi, None)
                else:
                    selected[abi] = digest
                    units[digest] = body
            if not selected:
                del implementations[name]
        for member in src.namelist():
            if member != "value_implementations.json" and not member.startswith("value_functions/"):
                members.copy_to(dst, member)
        write_implementations(dst, members, implementations, units)
    doc = json.loads((baseline / "package.json").read_bytes())
    base = doc["base"]
    for module in {name.rpartition(".")[0] for name in compiled}:
        relative = Path(*module.split(".")).with_suffix(".py")
        raw = (source_root / relative).read_bytes()
        if module in base["sources"]:
            base["sources"][module] = _source_digest(raw)
        dependency = base["dependencies"]["missing_modules"].get(module)
        if dependency is not None:
            dependency["sha256"] = hashlib.sha256(raw).hexdigest()
    doc["tcm_sha256"] = file_digest(stage / "code.tcm")
    (stage / "package.json").write_bytes(encoded(doc))
    return manifest_for_files(doc)


def write_implementations(archive, previous, implementations, fresh):
    from taichi_forge.aot._unified_package import _bytes, _write_member

    for digest in sorted({digest for variants in implementations.values() for digest in variants.values()}):
        member = f"value_functions/{digest}.bc"
        if not previous.copy_to(archive, member):
            _write_member(archive, member, fresh[digest])
    _write_member(archive, "value_implementations.json", _bytes(implementations, sort_keys=True))
