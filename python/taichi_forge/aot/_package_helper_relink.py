"""Producer-only relocation of captured callers of typed, value-only helpers."""

import ast
import hashlib
import json
import zipfile
from collections import defaultdict
from functools import cached_property

from ._component import _definition
from ._package_capture_cache import _annotation, _callable, _syntax


def _local_formula(function):
    """The outlined constructor is known. Its arithmetic may only read value arguments and locals."""
    source = function._definition
    tree, _ = source.acquire(cache=True)
    body = tree.body[0].body
    names = {arg.name for arg in function.arguments}

    def expression(node):
        if isinstance(node, ast.Name):
            return node.id in names
        if isinstance(node, ast.Constant):
            return type(node.value) in (int, float)
        if isinstance(node, (ast.Tuple, ast.List)):
            return all(map(expression, node.elts))
        if isinstance(node, ast.Subscript):
            return expression(node.value) and isinstance(node.slice, ast.Constant) and type(node.slice.value) is int
        if isinstance(node, ast.UnaryOp):
            return isinstance(node.op, (ast.UAdd, ast.USub)) and expression(node.operand)
        return (isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult))
                and expression(node.left) and expression(node.right))

    for stmt in body[:-1]:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or not expression(stmt.value):
            return False
        target = stmt.targets[0]
        targets = target.elts if isinstance(target, (ast.List, ast.Tuple)) else [target]
        if not all(isinstance(t, ast.Name) for t in targets):
            return False
        names.update(t.id for t in targets)
    result = body[-1].value
    return isinstance(result, ast.Call) and len(result.args) == 1 and not result.keywords and expression(result.args[0])


def _map(pairs):
    return {row["key"]: row["value"] for row in pairs}


class HelperRelinker:
    def __init__(self, workspace, syntax, files):
        self.workspace = workspace
        self.syntax = syntax
        self.files = files
        self.formulas = {}
        self.compiled = {}
        self.offsets = {}
        self.relocated = {}
        self.restores = 0
        self.rejections = 0

    def observe(self, code, outlined, inlined, native=None):
        functions = _map(native.pop("producer_functions", ())) if native is not None else {}
        if native is not None:
            for digest, rows in _map(native.pop("producer_offsets", ())).items():
                self.offsets[digest] = _map(rows)
        observed = defaultdict(list)
        referenced = {ref[:2] for ref in code.functions.values()}
        for function, instance, result in outlined:
            src = function.func
            ident = (src.__module__, src.__qualname__)
            if src in inlined or ident not in referenced:
                continue
            wrapper = getattr(_callable(*ident), "func", None)
            if getattr(wrapper, "func", None) is not src:
                continue
            if src not in self.formulas:
                self.formulas[src] = _local_formula(function)
            if not self.formulas[src]:
                continue
            abi = json.dumps([code.kernel.opt_level, [_annotation(a.annotation) for a in function.arguments],
                              _annotation(result)], sort_keys=True)
            handle = f"{src.__name__}_{function.func_id}_{instance}"
            observed[ident].append((handle, abi, functions.get(handle)))
        records = []
        for ident, calls in observed.items():
            if native is not None:
                owned = {handle for handle, _, _ in calls}
                units = {digest for _, _, digest in calls}
                # Two logical helpers may share the same physical implementation.
                if None in units or any(d in units and key not in owned for key, d in functions.items()):
                    continue
            wrapper = _callable(*ident).func
            source, _ = _syntax(wrapper._definition, self.syntax, portable=True)
            ref = _definition(wrapper.func)
            variants = sorted({(abi, digest) for _, abi, digest in calls})
            for abi, digest in variants:
                if digest:
                    key = ref, source, abi
                    if self.compiled.setdefault(key, digest) != digest:
                        self.compiled[key] = None
            records.append([ref, source, variants])
        return sorted(records)

    def changes(self, facts, code):
        """A normal capture must already have compiled each new typed leaf in this build."""
        prior, replacements = {}, {}
        for row in facts.get("typed_leaves", ()):
            old, syntax, variants = row
            ident = tuple(old[:2])
            wrapper = _callable(*ident)
            new = _definition(wrapper)
            current_syntax, _ = _syntax(wrapper.func._definition, self.syntax, portable=True)
            if new == tuple(old) and current_syntax == syntax:
                continue
            for variant in variants:
                abi, unit = variant
                current = self.compiled.get((new, current_syntax, abi)) if isinstance(current_syntax, str) else None
                if current is None or unit and unit in replacements and replacements[unit] != current:
                    return None
                if unit:
                    replacements[unit] = current
                    variant[1] = current
            for key, definition in code.functions.items():
                if definition == tuple(old):
                    code.functions[key] = new
            for entry in facts["maps"]["functions"]:
                if entry[-1] == old:
                    entry[-1] = list(new)
            prior[ident] = syntax
            row[:2] = new, current_syntax
        return (prior, replacements) if prior else None

    @cached_property
    def baseline(self):
        from ._unified_package import _CompressedMembers

        return _CompressedMembers(self.files.enter_context(zipfile.ZipFile(self.workspace / "baseline.tcm")))

    def relocate(self, native, replacements, previous, old_symbol, new_symbol):
        units = [native["unit"], *native["imports"]]
        if not replacements.keys() <= set(native["imports"]):
            return False
        # Both native ABI records index a single kernel by its exported name.
        # Its parameter types, physical slots and origin layouts stay intact.
        for field in ("values", "origins"):
            if native[field]:
                artifact = json.loads(native[field])
                kernel, = artifact["kernels"]
                if kernel["key"] != old_symbol:
                    return False
                kernel["key"] = new_symbol
                native[field] = json.dumps(artifact, separators=(",", ":"))
        updated = dict(replacements)
        pending = set()

        def visit(unit):
            if unit in updated:
                return updated[unit]
            if unit in pending:
                raise ValueError("Circular helper references")
            pending.add(unit)
            checksum, offsets = previous["call_offsets"][unit]
            if checksum != _offset_key(unit, offsets):
                raise ValueError("Invalid helper relocations")
            edits = {key: visit(key) for key in offsets}
            changes = tuple((key, new) for key, new in edits.items() if key != new)
            result = unit
            if changes:
                cached = (unit, changes)
                result = self.relocated.get(cached)
                if result is None:
                    raw = bytearray(self.baseline.read_unit(unit))
                    if hashlib.sha256(raw).hexdigest() != unit:
                        raise ValueError("Invalid helper unit")
                    for key, new in changes:
                        offset = offsets[key]
                        if offset < 9 or raw[offset-9:offset+64] != ("forge.fn." + key).encode():
                            raise ValueError("Invalid helper reference")
                        raw[offset:offset+64] = new.encode()
                    result = hashlib.sha256(raw).hexdigest()
                    target = self.workspace / "bodies" / "relinked"
                    target.mkdir(exist_ok=True)
                    (target / result).write_bytes(raw)
                    self.offsets[result] = {edits[key]: offset for key, offset in offsets.items()}
                    self.relocated[cached] = result
            updated[unit] = result
            pending.remove(unit)
            return result

        for unit in units:
            visit(unit)
        if len(set(updated.values())) != len(updated):
            return False  # Coalescing declarations requires ordinary LLVM emission.
        native["unit"] = updated[native["unit"]]
        native["imports"] = sorted(updated[u] for u in native["imports"])
        return True

    def retain(self, native, previous, current):
        for unit in (native["unit"], *native["imports"]):
            if unit in current:
                continue
            if unit in self.offsets:
                offsets = self.offsets[unit]
                current[unit] = [_offset_key(unit, offsets), offsets]
            elif unit in previous.get("call_offsets", {}):
                current[unit] = previous["call_offsets"][unit]


def _offset_key(unit, offsets):
    return hashlib.sha256(json.dumps([unit, offsets], sort_keys=True).encode()).hexdigest()
