"""Relink completed callers after a frozen, value-only helper edit."""
import ast
import base64
import hashlib
import importlib
import json
import sys
from types import SimpleNamespace
import zlib

from taichi_forge_runtime.aot._package_manifest import entry_headers

from ._helper_relink import _dispatch_rows, _family_symbol, _public_family_names, _redirect
from ._numerical_slice import SliceUnavailable
from ._unified_relink import encoded, source_module


def _payload(record):
    return json.loads(zlib.decompress(base64.b64decode(record["object"])))


class SealedCallers:
    def __init__(self, old, previous, deps, helper, symbols, actions):
        module = source_module(old.manifest, helper)
        self.ident = (module, helper[len(module) + 1:])
        self.previous = previous
        self.positive = []
        self.negative = []
        # The ordinary producer supplies at least one current observation for
        # each old ABI. A mixed caller must rebuild for its inline use,
        # but may also produce the same outlined unit as a sealed caller.
        mixed = {}
        seeds = {}
        old_units = {}
        ordinary = set(actions) & (old.manifest.get("function_entries", {}).keys()
                                    | old.manifest.get("closure_entries", {}).keys())
        groups = old.manifest["entries"]
        for scope, rows in previous["captures"].items():
            for symbol in rows.keys() & symbols.keys():
                record = rows[symbol]
                _, _, facts = _payload(record)
                leaves = [variant for ref, _, variants in facts.get("typed_leaves", ())
                          if tuple(ref[:2]) == self.ident for variant in variants]
                names = groups[symbol]["definitions"]
                if not leaves or any(not unit or any(arg in (None, "inferred", "template") for arg in json.loads(abi)[1])
                                     for abi, unit in leaves):
                    ordinary.update(names)
                    for ref, _, variants in facts.get("mixed_value_calls", ()):
                        if tuple(ref[:2]) == self.ident:
                            for abi, unit in variants:
                                if unit:
                                    mixed.setdefault(abi, set()).add(unit)
                    continue
                for abi, unit in leaves:
                    old_units.setdefault(abi, set()).add(unit)
                    seeds.setdefault(abi, set()).update(names)
                self.positive.append((scope, symbol, record))
        for proof in set(deps["rejected"].get(helper, ())):
            name = deps["missing"][proof]
            for scope, key in deps["rejection_records"][proof]:
                record = previous["rejections"][scope][key]
                facts = _payload(record)[1]
                if not any(tuple(ref[:2]) == self.ident for ref, _, _ in facts.get("typed_leaves", ())):
                    ordinary.add(name)
                    for sym in deps["rejection_callers"][name]:
                        ordinary.update(groups[sym]["definitions"])
                self.negative.append((scope, key, name, record))
        for abi, names in seeds.items():
            if len(old_units[abi]) != 1:
                ordinary.update(names)
            elif ordinary.isdisjoint(names) and old_units[abi].isdisjoint(mixed.get(abi, ())):
                ordinary.add(min(names))
        # Keep aliases and all visits to one implementation on the same side.
        families = [set(groups[symbol]["definitions"]) for symbol in symbols]
        for name in {row[2] for row in self.negative}:
            families.append({name} | {n for sym in deps["rejection_callers"][name] for n in groups[sym]["definitions"]})
        while True:
            size = len(ordinary)
            for family in families:
                if not ordinary.isdisjoint(family):
                    ordinary.update(family)
            if len(ordinary) == size:
                break
        self.actions = sorted(ordinary.intersection(actions))
        self.positive = [row for row in self.positive if ordinary.isdisjoint(groups[row[1]]["definitions"])]
        self.negative = [row for row in self.negative if row[2] not in ordinary]
        self.symbols = {}

    def complete(self, old, part, current, work, options):
        import taichi_forge as ti
        from taichi_forge.aot._component import _ComponentCode
        from taichi_forge.aot._package_export.compilation.build_cache import _capture_digest, _map_entry_layouts
        from taichi_forge.aot._package_export.compilation.capture_cache import _callable, _source_facts
        from taichi_forge.aot._package_export.compilation.compiler import definition_symbol
        from taichi_forge.aot._package_export.compilation.helper_relink import HelperRelinker, _syntax_key
        from taichi_forge.lang._build_cache import value_digest
        from taichi_forge_runtime.aot._component_storage import encode_entry_documents

        options = dict(options)
        for key in ("default_ip", "default_fp"):
            if key in options:
                options[key] = getattr(ti, options[key])
        ti.init(arch=ti.cpu, enable_fallback=False, **options)
        relocator = HelperRelinker(work, {}, None)
        relocator.baseline = old.archive
        (work / "bodies").mkdir(exist_ok=True)
        for rows in current["captures"].values():
            for record in rows.values():
                facts = _payload(record)[2]
                # Recheck the new definition, syntax, ABI and native unit.
                # Missing or ambiguous observations retry with the callers.
                for ref, syntax, variants in (*facts.get("typed_leaves", ()), *facts.get("mixed_value_calls", ())):
                    if tuple(ref[:2]) == self.ident:
                        for abi, unit in variants:
                            key = tuple(ref), _syntax_key(syntax), abi
                            if unit and relocator.compiled.setdefault(key, unit) != unit:
                                raise SliceUnavailable("Ambiguous helper implementation for this ABI")

        sources = {}
        lexical_rows = {}
        successors = {}

        def ensure_imported(module):
            if module not in sys.modules:
                importlib.import_module(module)
                # Importing application code may rebind an already loaded global.
                lexical_rows.clear()
                sources.clear()

        def update(facts):
            maps = facts["maps"]
            bindings = {(m, q, k): tuple(ref) for m, q, k, ref in maps["functions"]}
            code = SimpleNamespace(functions=bindings)
            for ref, _, _ in facts["typed_leaves"]:
                ensure_imported(ref[0])
            change = relocator.changes(facts, code)
            if change is None or set(change[0]) != {self.ident}:
                raise SliceUnavailable("Helper ABI was not reproduced by the selected caller")
            # The frozen recipe proves all caller, receiver and Host sources
            # unchanged. Recheck the lexical inputs (globals included) and
            # derive the successor proof without constructing a resource owner.
            root = tuple(facts["entry"][:2])
            refs = {root}
            for kind in ("functions", "methods"):
                refs.update(tuple(row[-1][:2]) for row in maps[kind])
            for kind in ("functions", "constants", "struct_types"):
                refs.update(tuple(row[:2]) for row in maps[kind])
            key = root, frozenset(refs), facts["sources"]
            if key not in sources:
                for module, _ in refs:
                    ensure_imported(module)
                kernel = _callable(*root)._primal
                # The frozen capture has already resolved method receivers. Give
                # the normal source digester their canonical lexical targets.
                lexical = SimpleNamespace(functions={(kernel.func, i): ref for i, ref in enumerate(refs)},
                                          constants={}, struct_types={}, methods={})
                new, prior = _source_facts(kernel, lexical, relocator.syntax, None, None,
                                           portable=True, prior_syntax=change[0], frozen_rows=lexical_rows)
                if prior != facts["sources"]:
                    raise SliceUnavailable("Caller lexical bindings changed")
                sources[key] = new
            facts["sources"] = sources[key]
            return change[1], sorted([k, list(ref)] for (_, _, k), ref in bindings.items())

        def store(scope, key, items, record, symbol=None):
            raw = zlib.compress(encoded(items), 1)
            digest = _capture_digest(scope, symbol or "missing", raw)
            new = dict(record, object=base64.b64encode(raw).decode("ascii"))
            if symbol:
                new["digest"] = digest
            table = current["captures" if symbol else "rejections"].setdefault(scope, {})
            if table.setdefault(symbol or digest, new) != new:
                raise SliceUnavailable("Conflicting sealed caller record")
            successors[key] = symbol, digest

        for scope, symbol, record in self.positive:
            raw, entry, facts = _payload(record)
            native = json.loads(raw)
            replacements, functions = update(facts)
            entry["contract"]["functions"] = functions
            expanded = _map_entry_layouts(entry, self.previous["layouts"].__getitem__)
            kernel = _callable(*facts["entry"][:2])._primal
            digest = _ComponentCode.contract_key(expanded["contract"])
            new = definition_symbol(SimpleNamespace(kernel=kernel, semantic_key=digest))
            if not relocator.relocate(native, replacements, self.previous, symbol, new, facts):
                raise SliceUnavailable("Caller has no independent relocatable unit")
            entry.update(semantic_key=digest, entry=new)
            expanded.update(semantic_key=digest, entry=new)
            relocator.retain(native, self.previous, current["call_offsets"])
            store(scope, record["digest"], (encoded(native).decode(), entry, facts), record, new)
            if new in part.manifest["entries"] and self.symbols.get(symbol) != new:
                raise SliceUnavailable("Sealed and rebuilt callers resolve to the same symbol")
            if self.symbols.setdefault(symbol, new) != new:
                raise SliceUnavailable("One caller has incompatible bindings")
            header = old.manifest["entries"][symbol]
            part.manifest["entries"][new] = dict(header, symbol=new, dependencies=dict(header["dependencies"], functions=functions))
            part.index["entries"][new] = native["unit"]
            documents = encode_entry_documents({"component_entries/" + new + ".json": expanded})
            part._logical.update(documents)
            part.index["members"].update(dict.fromkeys(documents))
        for scope, key, _, record in self.negative:
            missing, facts, contract = _payload(record)
            update(facts)
            store(scope, key, (missing, facts, contract), record)
        for key, family in self.previous["entry_families"].items():
            if any(d in successors for _, _, d in family["visits"]):
                visits = [(delta, *successors.get(d, (s, d))) for delta, s, d in family["visits"]]
                if key in current["entry_families"]:
                    raise SliceUnavailable("A configuration family spans both build actions")
                current["entry_families"][key] = dict(visits=visits, digest=value_digest((key, visits)))
        part.relocated_units = work / "bodies/relinked"

    def bind_dispatch(self, old, part):
        targets = dict(self.symbols)
        owners = {case["owner"]: public for public, cases in old.manifest.get("input_families", {}).items()
                  for case in cases}
        for table, key in (("entry_bindings", "code"), ("entry_families", "variants"), ("entry_families", "owner_inputs")):
            for symbol, row in _dispatch_rows(old.manifest, table, targets):
                if key not in row:
                    continue
                updated = _redirect(row, targets)
                if updated == row:
                    continue
                if key == "code":
                    new = "binding_" + hashlib.sha256(json.dumps(updated, sort_keys=True).encode()).hexdigest()
                elif key == "variants":
                    names = _public_family_names(old.manifest, symbol, row[key])
                    if len(names) != 1:
                        raise SliceUnavailable("Unknown public configuration family")
                    new = _family_symbol(names[0], updated[key])
                else:
                    def identity(name, methods):
                        return "inputs_" + hashlib.sha256(json.dumps([name, methods], sort_keys=True).encode()).hexdigest()
                    # The producer records the public class and its concrete
                    # owners. Recover the method name from a published case.
                    owner, target = next(iter(row[key].items()))
                    variants = old.manifest["entry_families"].get(target, {}).get("variants")
                    if variants:
                        target = variants[0]["symbol"]
                    code = entry_headers(old.manifest, "entry_bindings").get(target, {}).get("code", target)
                    names = [owners[owner] + n[len(owner):] for n in old.manifest["entries"][code]["definitions"]
                             if n.startswith(owner + ".")]
                    names = [n for n in names if identity(n, row[key]) == symbol]
                    if len(names) != 1:
                        raise SliceUnavailable("Unknown receiver dispatch")
                    new = identity(names[0], updated[key])
                targets[symbol] = new
                part.manifest.setdefault(table, {})[new] = updated
        return targets

    def bind_host(self, old, part, targets):
        modules = {source_module(old.manifest, n) for s in self.symbols for n in old.manifest["entries"][s]["definitions"]}
        for module in modules:
            stem = "host/" + module.replace(".", "/")
            path, = (n for n in (stem + ".py", stem + "/__init__.py") if n in old.manifest["files"])
            output = part.path / path
            data = (output if output.exists() else old.path / path).read_bytes()
            lines = data.splitlines(keepends=True)
            # AST columns are UTF-8 byte offsets. Symbol hashes have fixed width.
            for call in ast.walk(ast.parse(data)):
                if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                        and isinstance(call.func.value, ast.Name) and call.func.value.id == "_forge_package_runtime"
                        and call.func.attr == "entry" and len(call.args) == 1
                        and isinstance(call.args[0], ast.Constant) and call.args[0].value in targets):
                    slot = call.args[0]
                    line = lines[slot.lineno - 1]
                    lines[slot.lineno - 1] = line[:slot.col_offset] + repr(targets[slot.value]).encode() + line[slot.end_col_offset:]
            data = b"".join(lines)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(data)
            part.manifest["files"][path] = hashlib.sha256(data).hexdigest()
