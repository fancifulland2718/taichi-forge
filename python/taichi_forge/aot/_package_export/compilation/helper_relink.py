"""Producer-only relocation of captured callers of separately emitted helpers."""

import ast
import hashlib
import json
import math
from taichi_forge_runtime.aot._archive import Archive
from collections import defaultdict
from functools import cached_property

from taichi_forge.lang._build_cache import value_digest
from taichi_forge.lang._function_library import _global_callable, resolves_tensor_constructor

from taichi_forge.aot._component import _definition
from .capture_cache import _annotation, _callable, _syntax


def _local_formula(function):
    from taichi_forge_build._kernel_edits import formula_return, independent_value_body

    tree, _ = function._definition.acquire(cache=True)
    returned = formula_return(tree.body[0])
    tensor = returned is not None and resolves_tensor_constructor(function, returned.value)
    return independent_value_body(function, tree, tensor_constructor=tensor)


def _map(pairs):
    return {row["key"]: row["value"] for row in pairs}


def _syntax_key(syntax):
    return syntax if isinstance(syntax, str) else json.dumps(syntax, separators=(",", ":"))


def _coefficient_shape(function):
    """Ignore a scale on a floating DSL local inside an ordinary numerical assignment."""
    from taichi_forge.lang import ops
    from taichi_forge.types import primitive_types

    tree, _ = function._definition.acquire(cache=True)  # Private AST; never mutate the cached template.
    locals_ = set()

    def arithmetic(node):
        if isinstance(node, ast.BinOp):
            node.left, node.right = arithmetic(node.left), arithmetic(node.right)
            if isinstance(node.op, ast.Mult):
                for factor, value in ((node.left, node.right), (node.right, node.left)):
                    if (isinstance(factor, ast.Constant) and type(factor.value) is float
                            and math.isfinite(factor.value) and factor.value != 0
                            and isinstance(value, ast.Name) and value.id in locals_):
                        return value
        elif isinstance(node, ast.Call):
            callee = _global_callable(function, node.func)
            if callee is ops.min or callee is ops.max:
                node.args = [arithmetic(arg) for arg in node.args]
        return node

    for stmt in tree.body[0].body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            stmt.value = arithmetic(stmt.value)
            name, value = stmt.targets[0].id, stmt.value
            locals_.discard(name)
            if (isinstance(value, ast.Call) and _global_callable(function, value.func) is ops.cast
                    and len(value.args) == 2 and any(_global_callable(function, value.args[1]) is dtype
                                                     for dtype in (primitive_types.f32, primitive_types.f64))):
                locals_.add(name)
    return value_digest(ast.dump(tree))


def method_call_key(function, args, context, state):
    """Describe one concrete owner call, including the callee's transitive reads and hidden argument order."""
    from .capture_cache import _LEXICAL_MAPS, _MAPS, Unavailable
    from taichi_forge.lang.matrix import MatrixType
    from taichi_forge.types import primitive_types

    deps = state["dependencies"]
    if (not function.classfunc or not function.return_type or state["recursive"] or state["local_index"] is not None
            or deps.lexical or deps.fixed_groups or deps.resource_templates or deps.model_static_ranges or deps.model_blocks
            or any(name not in context.component.declarations for name in state["captures"])):
        return None
    slots = []
    for i in function.template_slot_locations:
        value = args[i]
        path = context._receiver_path(value)
        if path is not None:
            slots.append(("owner", path, type(value).__module__, type(value).__qualname__))
        elif type(value) in (bool, int, float):
            slots.append((type(value).__name__, value))
        else:
            return None
    if not slots:
        return None
    types = [arg.annotation for i, arg in enumerate(function.arguments) if i not in function.template_slot_locations]
    if any(id(t) not in primitive_types.type_ids and not isinstance(t, MatrixType) for t in (*types, *function.return_type)):
        return None
    maps = {key: list(getattr(deps, key).items()) for key in (*_MAPS, "capture_paths", "dense_access", "field_metadata")}
    for key in _LEXICAL_MAPS:
        maps[key] = [(fn.__module__, fn.__qualname__, name, value) for (fn, name), value in getattr(deps, key).items()]
    try:
        inputs = [_annotation(arg.annotation) for arg in function.arguments]
        key = value_digest((slots, inputs, [_annotation(t) for t in function.return_type],
                            maps, state["captures"], sorted(deps.record_equalities), sorted(deps.static_templates),
                            {k: sorted(v) for k, v in state["input_requirements"].items()},
                            {k: sorted(v) for k, v in state.get("static_assertions", {}).items()}))
        # The producer needs these typed operands to compile the function without a kernel expression.
        # Retain the normal capture path for nested receivers and caller-owned operands.
        replay = None
        if (slots[0][:2] == ("owner", ()) and all(slot[0] != "owner" for slot in slots[1:])
                and not getattr(function, "_infer_value_return", False)):
            replay = _syntax_key((slots, inputs, getattr(function, "_copy_value_arguments", False),
                                  getattr(function, "_backend_inline_function", False),
                                  context.kernel._package_compilation.thread_local_call))
        return key, replay
    except (TypeError, Unavailable):
        return None


def value_proof(ref, syntax, variants):
    """Bind one independent definition to all its published typed units."""
    return value_digest((ref, _syntax_key(syntax), sorted(variants.items())))


class HelperRelinker:
    def __init__(self, workspace, syntax, files, *, value_proofs=None):
        self.value_proofs = value_proofs.copy() if isinstance(value_proofs, dict) else {}
        self.workspace = workspace
        self.syntax = syntax
        self.files = files
        self.formulas = {}
        self.compiled = {}
        self.method_shapes = {}
        self.method_calls = {}
        self.method_formula_edits = {}
        self.offsets = {}
        self.relocated = {}
        self.restores = 0
        self.rejections = 0

    def observe(self, code, outlined, inlined, facts, native=None):
        functions = _map(native.pop("producer_functions", ())) if native is not None else {}
        if native is not None:
            for digest, rows in _map(native.pop("producer_offsets", ())).items():
                self.offsets[digest] = _map(rows)
        observed = defaultdict(list)
        mixed = set()
        methods = defaultdict(list)
        incomplete = set()
        referenced = {ref[:2] for ref in code.functions.values()}
        bound = {ref[:2] for ref in code.methods.values()}
        inline_arms = vars(code).pop("_inline_arms", None) if native is not None else None
        if inline_arms:
            from .branch_inputs import inactive_operands

            # An outlined use can be shared with other callers and has
            # separate dependency records. Keep mixed calls conservative.
            standalone = {fn.func for fn, _, _ in outlined}
            # A cached real function can contribute a second expansion
            # without revisiting its AST. Include its transitive decisions.
            visits = defaultdict(lambda: defaultdict(set))
            for wrapper, line, column, outcome in inline_arms:
                visits[wrapper][line, column].add(outcome)
            inactive = []
            for wrapper, arms in visits.items():
                fn = wrapper.func
                ident = fn.__module__, fn.__qualname__
                if (fn not in inlined or fn in standalone or ident not in referenced
                        or "." in ident[1] or getattr(_callable(*ident), "func", None) is not wrapper):
                    continue
                values = inactive_operands(wrapper._definition, arms, self.syntax)
                if values:
                    inactive.append([_definition(fn), values])
            if inactive:
                facts["inactive_inline_operands"] = sorted(inactive)
        for function, instance, result in outlined:
            src = function.func
            ident = (src.__module__, src.__qualname__)
            contextual = function.classfunc
            if ident not in (bound if contextual else referenced):
                continue
            if src in inlined:
                if contextual or native is None:
                    continue
                mixed.add(ident)
            wrapper = getattr(_callable(*ident), "func", None)
            if getattr(wrapper, "func", None) is not src:
                continue
            handle = f"{src.__name__}_{function.func_id}_{instance}"
            if contextual:
                if result is None or handle not in functions:
                    incomplete.add(ident)
                    continue
                unit = functions[handle]
                if unit not in self.offsets:
                    incomplete.add(ident)
                    continue
                if src not in self.method_shapes:
                    self.method_shapes[src] = _coefficient_shape(function)
                key, replay = result
                shape = self.method_shapes[src]
                abi = value_digest((code.kernel.opt_level, key, shape, sorted(self.offsets[unit])))
                if replay and code.kernel.opt_level is None and not self.offsets[unit]:
                    self.method_calls[abi] = [shape, json.loads(replay)]
                methods[ident].append((handle, abi, unit))
                continue
            if src not in self.formulas:
                self.formulas[src] = _local_formula(function)
            if not self.formulas[src]:
                continue
            abi = json.dumps([code.kernel.opt_level, [_annotation(a.annotation) for a in function.arguments],
                              _annotation(result)], sort_keys=True)
            observed[ident].append((handle, abi, functions.get(handle)))
        records, method_records = [], []
        for ident, calls in (*observed.items(), *methods.items()):
            if ident in incomplete:
                continue
            wrapper = _callable(*ident).func
            ref = _definition(wrapper.func)
            if native is not None:
                owned = {handle for handle, _, _ in calls}
                units = {digest for _, _, digest in calls}
                # Two logical helpers may share the same physical implementation.
                if None in units:
                    continue
                if any(d in units and key not in owned for key, d in functions.items()):
                    # Keep the fresh call evidence for comparing a recompiled
                    # caller. A shared slot cannot be independently relocated.
                    if ident in observed and ident not in mixed:
                        variants = sorted({(abi, unit) for _, abi, unit in calls})
                        facts.setdefault("shared_value_calls", []).append([ref, variants])
                    continue
            source, _ = _syntax(wrapper._definition, self.syntax, portable=True)
            variants = sorted({(abi, digest) for _, abi, digest in calls})
            self._remember_variants(ref, source, variants)
            if ident in mixed:
                # This caller embeds an inline use and must be compiled again.
                # Its independently lowered calls can still supply code to
                # other callers. Never expose these as replaceable leaves.
                facts.setdefault("mixed_value_calls", []).append([ref, source, variants])
            else:
                (method_records if ident in methods else records).append([ref, source, variants])
        for group in ("mixed_value_calls", "shared_value_calls"):
            if group in facts:
                facts[group].sort()
        if method_records:
            facts["method_units"] = sorted(method_records)
            self._record_method_calls(facts)
        return sorted(records)

    def _remember_variants(self, ref, source, variants):
        for abi, digest in variants:
            if digest:
                key = tuple(ref), _syntax_key(source), abi
                if self.compiled.setdefault(key, digest) != digest:
                    self.compiled[key] = None

    def _record_method_calls(self, facts):
        calls = {abi: self.method_calls[abi] for _, _, variants in facts.get("method_units", ())
                 for abi, _ in variants if abi in self.method_calls}
        if calls:
            facts.setdefault("method_calls", {}).update(calls)

    def compile_method(self, source, abi, recipe, code, binding):
        """Recompile an outlined leaf using its recorded arguments and the current resource declarations."""
        from taichi_forge.aot._function_unit import compile_bound_unit

        if recipe is None or code.kernel.opt_level is not None:
            return None
        shape, operands = recipe
        if source.func not in self.method_shapes:
            self.method_shapes[source.func] = _coefficient_shape(source)
        if self.method_shapes[source.func] != shape:
            return None
        component, owner, signature, layouts = binding
        if not layouts.matches_static(code):
            return None
        body = compile_bound_unit(source, operands, component, owner, code.kernel, signature,
                                  lambda key: value_digest((code.kernel.opt_level, key, shape, [])) == abi)
        if body is None:
            return None
        digest = hashlib.sha256(body).hexdigest()
        if digest not in self.offsets:
            directory = self.workspace / "bodies" / "relinked"
            directory.mkdir(exist_ok=True)
            (directory / digest).write_bytes(body)
            self.offsets[digest] = {}
        return digest

    def _reuse_published(self, ref, syntax):
        name = ".".join(ref[:2])
        proof = self.value_proofs.get(name)
        if not proof or not (self.workspace / "baseline.tcm").is_file():
            return
        if "value_implementations.json" not in self.baseline.spans:
            return
        variants = self._published.get(name)
        if variants and proof == value_proof(ref, syntax, variants):
            self._remember_variants(ref, syntax, variants.items())
            del self.value_proofs[name]

    @cached_property
    def _published(self):
        return json.loads(self.baseline.source.read("value_implementations.json"))

    def changes(self, facts, code, binding=None):
        """Commit substitutions only when every edited callee has a compatible implementation."""
        if not self.compiled and binding is None:
            return None
        edits, prior, replacements = [], {}, {}
        methods = facts.get("method_units", ()) if hasattr(code, "methods") else ()
        for row in (*facts.get("typed_leaves", ()), *methods):
            old, syntax, variants = row
            ident = tuple(old[:2])
            wrapper = _callable(*ident)
            new = _definition(wrapper)
            current_syntax, _ = _syntax(wrapper.func._definition, self.syntax, portable=True)
            current_key = _syntax_key(current_syntax)
            if new == tuple(old) and current_key == _syntax_key(syntax):
                continue
            if self.value_proofs and binding is not None and row not in methods:
                self._reuse_published(new, current_syntax)
            successors = []
            for variant in variants:
                abi, unit = variant
                key = new, current_key, abi
                current = self.compiled.get(key)
                if key not in self.compiled and binding is not None and row in methods:
                    recipe = facts.get("method_calls", {}).get(abi)
                    current = self.compile_method(wrapper.func, abi, recipe, code, binding)
                    if current is not None:
                        self.compiled[key] = current
                if current is None or unit and unit in replacements and replacements[unit] != current:
                    return None
                if unit:
                    replacements[unit] = current
                successors.append([abi, current if unit else unit])
            edits.append((row, old, new, (current_syntax, successors)))
            prior[ident] = syntax
        if facts.get("inactive_inline_operands"):
            from .branch_inputs import prior_inline_syntax

            for row in facts["inactive_inline_operands"]:
                old, values = row
                ident = tuple(old[:2])
                wrapper = _callable(*ident)
                new = _definition(wrapper)
                if new == tuple(old):
                    continue
                proof = prior_inline_syntax(wrapper.func._definition, old, values, self.syntax)
                if not proof:
                    return None
                prior[ident], current = proof
                edits.append((row, old, new, (current,)))
        for row, old, new, payload in edits:
            if row in methods and tuple(old) != new:
                # The matched method ABI includes its coefficient-normalized
                # body. This source change also preserves the resource reads
                # of failed configurations, which have no native unit.
                self.method_formula_edits[tuple(old)] = new, prior[tuple(old[:2])]
            for key, definition in code.functions.items():
                if definition == tuple(old):
                    code.functions[key] = new
            for entry in facts["maps"]["functions"]:
                if entry[-1] == old:
                    entry[-1] = list(new)
            for key, definition in getattr(code, "methods", {}).items():
                if definition == tuple(old):
                    code.methods[key] = new
            for entry in facts["maps"]["methods"]:
                if entry[-1] == old:
                    entry[-1] = list(new)
            row[:] = new, *payload
        if prior:
            self._record_method_calls(facts)
            return prior, replacements
        return None

    def rejected_changes(self, facts, observed):
        """Update callable identities. The failed prefix still checks its own bindings and missing resource."""
        changes = self.changes(facts, observed)
        prior = changes[0] if changes else {}
        if self.method_formula_edits:
            for binding in facts["maps"]["methods"]:
                name, old = binding
                edit = self.method_formula_edits.get(tuple(old))
                if edit is not None:
                    new, syntax = edit
                    observed.methods[name] = new
                    binding[1] = list(new)
                    prior[tuple(old[:2])] = syntax
        return prior or None

    @cached_property
    def baseline(self):
        from taichi_forge.aot._unified_package import _CompressedMembers

        return _CompressedMembers(self.files.enter_context(Archive(self.workspace / "baseline.tcm")))

    def relocate(self, native, replacements, previous, old_symbol, new_symbol, facts):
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
        if not replacements and facts.get("inactive_inline_operands"):
            # An inactive inline edit changes only the exported symbol.
            return True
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
        # A parent of the edited function now has different child units. Its
        # old contextual call record cannot seed another incremental edit.
        if facts.get("method_units"):
            facts["method_units"] = [row for row in facts["method_units"]
                                     if all(updated.get(unit, unit) == unit for _, unit in row[2])]
            if "method_calls" in facts:
                active = {abi for _, _, variants in facts["method_units"] for abi, _ in variants}
                facts["method_calls"] = {abi: call for abi, call in facts["method_calls"].items() if abi in active}
        return True

    def retain(self, native, previous, current, *, restored_leaves=()):
        # A validated restored caller proves the same independent value bodies
        # as a freshly emitted one. Never infer a contextual method from it.
        for ref, source, variants in restored_leaves:
            if all(unit in native["imports"] for _, unit in variants):
                self._remember_variants(ref, source, variants)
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
