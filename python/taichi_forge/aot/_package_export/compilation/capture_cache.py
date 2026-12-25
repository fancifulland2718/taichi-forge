"""Portable, owner-free dependency facts for the producer package object cache."""

import ast
import functools
import inspect
import json
import sys
from types import ModuleType, SimpleNamespace
from typing import NamedTuple

from taichi_forge.lang._build_cache import value_digest
from taichi_forge.lang.matrix import MatrixType
from taichi_forge.lang.struct import StructType
from taichi_forge.types._argument_descriptor import describe_annotation
from taichi_forge.types.annotations import Template

from taichi_forge.aot._component import _ComponentCode, _capture_id, _code_definition, _function, _module_path, _static_value
from ..sources.errors import error_interface_reference, resolves_error_interface
from ..sources.targets import BACKEND_NAMES, prepare_condition, target_condition


class Unavailable(ValueError):
    """This input cannot be reconstructed across producer processes."""


def _tuples(value):
    return tuple(map(_tuples, value)) if isinstance(value, list) else value


def _callable(module, name):
    # The ordinary frontend imports its matrix intrinsics at the first matrix
    # expression. A recovered first entry never executes that expression.
    if module == "taichi_forge.lang.matrix_ops":
        from taichi_forge.lang import matrix_ops as obj
    else:
        if module not in sys.modules and module.startswith("taichi_forge.geometry."):
            # A unified-cache hit can need a helper's lexical owner before
            # replaying its caller. Load the fixed API, never a name from disk.
            from taichi_forge.geometry import _api  # noqa: F401
        obj = sys.modules[module]
    for part in name.split("."):
        obj = inspect.getattr_static(obj, part)
    return obj


def _body(obj):
    return obj._primal.func if getattr(obj, "_is_wrapped_kernel", False) else _function(obj)


def _annotation(value):
    from taichi_forge._lib import core
    from taichi_forge.types.ndarray_type import NdarrayType
    from taichi_forge.types.ray_type import AccelerationStructureType
    from taichi_forge.types.texture_type import RWTextureType, TextureCollectionType, TextureType

    if value is inspect.Parameter.empty:
        return "inferred"
    if value is None or isinstance(value, Template):
        return None if value is None else "template"
    if isinstance(value, core.DataType):
        return str(value)
    if value is int or value is float or value is bool:
        return value.__name__
    if isinstance(value, (StructType, MatrixType, NdarrayType)):
        return (describe_annotation(value).structural_key(), str(getattr(value, "layout", None)),
                str(getattr(value, "boundary", None)))
    if isinstance(value, (TextureType, RWTextureType, TextureCollectionType, AccelerationStructureType)):
        return (describe_annotation(value).structural_key(), value.lod if isinstance(value, RWTextureType) else None)
    raise Unavailable("annotation")


def _frontend_module(value):
    forge = sys.modules["taichi_forge"]
    if value is forge or value.__name__.startswith("taichi_forge.") and value is sys.modules.get(value.__name__):
        return True
    # The legacy shim can share the same frontend object.
    return (value.__name__ == "taichi" and value is sys.modules.get("taichi")
            and vars(value).get("__file__") == forge.__file__ and vars(value).get("lang") is forge.lang)


def _module_calls(definition, name, memo):
    """Only literal, qualified callee paths may stand in for a module read."""
    from taichi_forge.lang.kernel_impl import _SOURCE_TEMPLATE_CACHE

    key = definition, definition.function.__code__, name
    if key not in memo:
        tree, _ = definition.acquire(cache=_SOURCE_TEMPLATE_CACHE and definition.cached_template is not None)
        pending = list(tree.body[0].body)
        paths = set()
        while pending:
            node = pending.pop()
            if isinstance(node, ast.Call):
                path = _module_path(node.func)
                if len(path) > 1 and path[0] == name:
                    paths.add(path[1:])
                    pending.extend(node.args)
                    pending.extend(node.keywords)
                    continue
            if isinstance(node, ast.Name) and node.id == name:
                # Mixed uses (including passing the module as an argument)
                # cannot be covered by the identity of its device helpers.
                raise Unavailable("external module")
            pending.extend(ast.iter_child_nodes(node))
        if not paths:
            raise Unavailable("external module")
        memo[key] = sorted(paths)
    return memo[key]


def _module_binding(module, paths):
    # Cache syntax only. Re-resolve every slot on replay, including aliases
    # and calls in static arms that did not produce a function capture.
    bindings = []
    for path in paths:
        value = module
        for part in path:
            if type(value) is not ModuleType or sys.modules.get(value.__name__) is not value:
                raise Unavailable("external module")
            value = vars(value).get(part)
        if not inspect.isfunction(value) or not getattr(value, "_is_taichi_function", False):
            raise Unavailable("external module")
        bindings.append((path, _binding(value)))
    return ("module_calls", bindings)


def _binding(value):
    from taichi_forge._lib import core

    if isinstance(value, ModuleType):
        if _frontend_module(value):
            return ("module", value.__name__)
        raise Unavailable("external module")
    if isinstance(value, (MatrixType, StructType, core.DataType)):
        return ("type", _annotation(value))
    if inspect.isfunction(value) or inspect.isbuiltin(value) or inspect.isclass(value):
        fn = _body(value)
        if getattr(value, "_is_taichi_function", False):
            if _callable(fn.__module__, fn.__qualname__) is not value:
                raise Unavailable("local helper")
        elif not (fn is functools.reduce or fn.__module__ == "builtins" or fn.__module__.startswith("taichi_forge.")):
            raise Unavailable("host callable")
        return ("callable", fn.__module__, fn.__qualname__)
    return ("value", _static_value(value))


def _name_plan(nodes):
    """Partition lexical reads at potential target guards once per definition."""
    names, branches = set(), []
    pending = list(nodes)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            names.add(node.id)
        elif isinstance(node, ast.If) and isinstance(node.test, ast.Call):
            test = node.test
            if (len(test.args) == 1 and not test.keywords
                    and isinstance(test.args[0], (ast.Compare, ast.BoolOp, ast.UnaryOp))):
                arms = tuple((_name_plan(stmts), error_interface_reference(stmts))
                             for stmts in (node.body, node.orelse))
                branches.append((test, _name_plan((test,))[0], arms))
                continue
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # A nested lexical scope can shadow the enclosing globals.
            names.update(use.id for use in ast.walk(node) if isinstance(use, ast.Name) and isinstance(use.ctx, ast.Load))
            continue
        pending.extend(ast.iter_child_nodes(node))
    return names, branches


def _target_guard(test, function, locals_, config, portable):
    from taichi_forge._lib import core
    from taichi_forge.lang import impl

    def resolve(node):
        if isinstance(node, ast.Name) and node.id not in locals_:
            return function.__globals__.get(node.id)
        if isinstance(node, ast.Attribute):
            parent = resolve(node.value)
            if type(parent) is ModuleType and _frontend_module(parent):
                # Read ordinary module slots only. The public cfg accessor is
                # the sole dynamic slot in the supported target grammar.
                if node.attr == "cfg" and parent is sys.modules["taichi_forge"]:
                    return parent.cfg
                return vars(parent).get(node.attr)
        return None

    if resolve(test.func) is not impl.static:
        return None
    if portable:
        def kind(node):
            value = resolve(node)
            if value is impl.current_cfg:
                return "lang.impl.current_cfg"
            if value is config:
                return "cfg"
            if type(value) is core.Arch and value.name in BACKEND_NAMES:
                return value.name
            return None

        return prepare_condition(test.args[0], kind)
    operands = []

    def value(node):
        if isinstance(node, ast.Attribute) and node.attr == "arch":
            base = node.value
            if (resolve(base) is config or isinstance(base, ast.Call) and not base.args
                    and not base.keywords and resolve(base.func) is impl.current_cfg):
                operands.append(("target", config.arch.name))
                return config.arch.name
        arch = resolve(node)
        if type(arch) is core.Arch and arch.name in BACKEND_NAMES:
            operands.append(("constant", arch.name))
            return arch.name
        return None

    taken = target_condition(test.args[0], value)
    return None if taken is None else (taken, operands)


def _syntax(definition, memo, portable=False):
    # Cache only immutable source/code analysis for this export. Live globals,
    # signatures and bound method implementations are checked for each use.
    from taichi_forge.lang.kernel_impl import _SOURCE_TEMPLATE_CACHE

    key = definition, definition.function.__code__
    if key not in memo:
        tree, _ = definition.acquire(cache=_SOURCE_TEMPLATE_CACHE and definition.cached_template is not None)
        node = tree.body[0]
        names, branches = _name_plan(node.body)
        if not branches:
            names = sorted(names.difference(key[1].co_varnames, key[1].co_cellvars))
        memo[key] = value_digest((ast.dump(node), _code_definition(key[1]))), (names, branches)
    digest, (names, branches) = memo[key]
    if not branches:
        return digest, names
    locals_ = key[1].co_varnames + key[1].co_cellvars

    from taichi_forge.lang import impl

    config = impl.current_cfg()
    names = set(names)
    decisions = []

    def visit(guards):
        for test, test_names, arms in guards:
            decision = _target_guard(test, definition.function, locals_, config, portable)
            selected = (0, 1)
            if decision is None:
                names.update(test_names)
            elif not portable:
                selected = (0,) if decision[0] else (1,)
            elif decision[0] == "target_mask":
                if decision[1] in (0, 7):
                    selected = (0,) if decision[1] else (1,)
                else:
                    # Match ASTTransformer.build_If. A terminal error arm is
                    # encoded as a device requirement. All numerical arms
                    # that can execute at prepare still contribute bindings.
                    for i in (1, 0):
                        ref = arms[i][1]
                        if ref is not None and resolves_error_interface(ref, definition.function.__globals__):
                            selected = (1 - i,)
                            break
            decisions.append((decision, selected))
            for i in selected:
                reads, children = arms[i][0]
                names.update(reads)
                visit(children)

    visit(branches)
    return (digest, decisions), sorted(names.difference(locals_))


class PriorValueSyntax(NamedTuple):
    syntax: object
    names: tuple

    def previous_bindings(self, module, bindings):
        # A proven scalar edit may introduce or remove a frontend namespace
        # (e.g. x * x -> ti.sqrt(x)). Recheck the actual module object. New
        # application globals, resources and user call edges remain ineligible.
        prior = dict(bindings)
        for name in set(self.names).symmetric_difference(prior):
            if name in prior:
                binding = prior.pop(name)
            else:
                binding = prior[name] = _binding(vars(sys.modules[module])[name])
            if binding[0] != "module":
                raise Unavailable("changed binding outside the frontend")
        return sorted(prior.items())


class PriorFormulaSyntax(NamedTuple):
    syntax: object
    added: set
    removed: set

    def previous_bindings(self, module, bindings):
        """Rebuild only the proven call edges of a statically excluded suite."""
        prior = dict(bindings)
        for name in self.added | self.removed:
            expected = ("callable", module, name)
            if name in self.added:
                if prior.pop(name, None) != expected:
                    raise Unavailable("new call target differs from its declaration")
            else:
                if name in prior or _binding(vars(sys.modules[module])[name]) != expected:
                    raise Unavailable("removed call target differs from its declaration")
                prior[name] = expected
        return sorted(prior.items())


def _source_facts(kernel, code, memo, component, owner, *, portable=False, prior_syntax=None,
                  frozen_rows=None):
    root = kernel.func.__module__, kernel.func.__qualname__
    factory_entry = getattr(kernel, "_package_factory_entry", False)
    refs = {root}
    refs.update(definition[:2] for definition in (*code.functions.values(), *code.methods.values()))
    for mapping in (code.functions, code.constants, code.struct_types):
        for fn, _ in mapping:
            if not (factory_entry and fn is kernel.func) and _body(_callable(fn.__module__, fn.__qualname__)) is not fn:
                raise Unavailable("noncanonical lexical owner")
            refs.add((fn.__module__, fn.__qualname__))
    for name, (module, qualified, _) in code.methods.items():
        path = code.method_paths[name]
        receiver = component.read(owner, _capture_id(path[:-1])) if len(path) > 1 else owner
        actual = inspect.getattr_static(receiver, path[-1])
        if actual is not _callable(module, qualified):
            raise Unavailable("noncanonical receiver method")
    result = []
    for module, qualified in sorted(refs):
        if frozen_rows is not None and (module, qualified) in frozen_rows:
            result.append(frozen_rows[module, qualified])
            continue
        local_entry = factory_entry and (module, qualified) == root
        if local_entry:
            fn, wrapper = kernel.func, kernel
        else:
            obj = _callable(module, qualified)
            fn = _body(obj)
            wrapper = getattr(obj, "_primal", None) or getattr(obj, "func", None)
        if (fn.__module__, fn.__qualname__) != (module, qualified):
            raise Unavailable("rebound definition")
        # Frontend intrinsics belong to the toolchain. Numerical definitions,
        # including helpers shipped with Forge, use the application's guards.
        if (not local_entry and module.startswith("taichi_forge.")
                and not getattr(obj, "_is_wrapped_kernel", False)
                and not getattr(obj, "_is_taichi_function", False)):
            continue
        if fn.__closure__ or fn.__globals__ is not vars(sys.modules[module]):
            raise Unavailable("non-module lexical environment")
        if wrapper is None or (not local_entry and wrapper._definition.compiled is not None):
            raise Unavailable("untracked callable")
        syntax, names = _syntax(wrapper._definition, memo, portable)
        bindings = []
        for name in names:
            scope = fn.__globals__ if name in fn.__globals__ else fn.__builtins__
            if name not in scope:
                continue
            value = scope[name]
            if type(value) is ModuleType and not _frontend_module(value):
                binding = _module_binding(value, _module_calls(wrapper._definition, name, memo))
            else:
                binding = _binding(value)
            bindings.append((name, binding))
        args = [_annotation(arg.annotation) for arg in wrapper.arguments]
        returns = [_annotation(ann) for ann in wrapper.return_type or ()]
        result.append((module, qualified, syntax, bindings, args, returns,
                       getattr(wrapper, "opt_level", None), getattr(wrapper, "is_real_function", None),
                       getattr(wrapper, "pyfunc", None), _static_value(fn.__defaults__),
                       [(k, _static_value(v)) for k, v in (fn.__kwdefaults__ or {}).items()]))
        if frozen_rows is not None:
            frozen_rows[module, qualified] = result[-1]
    current = value_digest(result)
    if prior_syntax is None:
        return current
    # Compare all other source inputs, including this helper's global
    # bindings, annotations, defaults and decorator options, as usual.
    previous = []
    for m, q, syntax, bindings, *rest in result:
        prior = prior_syntax.get((m, q), syntax)
        if isinstance(prior, (PriorFormulaSyntax, PriorValueSyntax)):
            bindings = prior.previous_bindings(m, bindings)
            prior = prior.syntax
        previous.append((m, q, prior, bindings, *rest))
    return current, value_digest(previous)


# These maps contain strings, numbers and tuple-valued capture facts. Preserve
# insertion order: an outer presence guard must precede a conditional member.
_MAPS = ("used", "static", "objects", "resource_conditions",
         "record_field_keys", "owner_sequence_lengths", "methods", "method_paths", "groups", "member_paths",
         "resource_templates")
_LEXICAL_MAPS = ("functions", "constants", "struct_types")


def _freeze_inputs(code, memo, component, owner, portable):
    if (code.fixed_groups and not portable) or code.lexical:
        raise Unavailable("physical storage or lexical binding")
    maps = {name: list(getattr(code, name).items()) for name in _MAPS}
    maps["capture_paths"] = [(name, component._paths[name]) for name in code.used]
    for name in _LEXICAL_MAPS:
        maps[name] = [(fn.__module__, fn.__qualname__, key, val)
                      for (fn, key), val in getattr(code, name).items()]
    facts = dict(maps=maps, sources=_source_facts(code.kernel, code, memo, component, owner, portable=portable),
                 entry=code.entry_definition,
                 equalities=sorted(code.record_equalities), templates=sorted(code.static_templates))
    if portable:
        from .branch_inputs import inactive_thresholds

        thresholds = inactive_thresholds(code, memo, facts)
        if thresholds:
            facts["inactive_thresholds"] = thresholds
    return facts


def freeze(code, memo, component, owner, *, portable):
    if not portable and code.contract.get("model_blocks"):
        raise Unavailable("target-specific model block")
    facts = _freeze_inputs(code, memo, component, owner, portable)
    facts["maps"]["capture_source_paths"] = list(code.capture_source_paths.items())
    if code.source_selectors:
        facts["source_selectors"] = code.source_selectors
    return dict(facts, signature=code.call_signature, dynamic=code.dynamic)


def freeze_missing(context, memo, *, portable):
    from taichi_forge_runtime._dimensions import extent_dependencies
    from taichi_forge.aot._component import _used_template_signature

    # The prefix has no completed kernel or workspace ABI. Only replay it when
    # the ordinary dependency matcher covers everything observed before failure.
    if context.model_static_ranges or context.shared_arrays or context.fixed_groups:
        raise Unavailable("task-local lowering")
    # A private local tensor's extents size storage at prepare. The source
    # matcher covers its construction, including the dtype, while the owner
    # matcher must cover every input to the lane count and element shape.
    if context.workspaces and (not portable or any(
            not extent_dependencies(axis).issubset(context.used)
            for spec in context.workspaces.values() for axis in spec["shape"])):
        raise Unavailable("untracked local tensor workspace")
    # Unified block width is a launch annotation resolved by prepare. It
    # cannot select a different frontend path to the missing resource. Replay
    # only when the normal matcher covers every input to the annotation.
    if context.model_blocks and (not portable or any(
            not extent_dependencies(expr).issubset(context.used) for expr in context.model_blocks)):
        raise Unavailable("untracked model block")
    component = context.component
    facts = _freeze_inputs(context, memo, component, context.owner, portable)
    facts["signature"] = _used_template_signature(context.call_signature, context.static_templates)
    contract = dict(declaration_sources={name: component._sources[name] for name in context.used
                                         if name in component._sources}, dense_access=list(context.dense_access.items()))
    if context.workspaces:
        contract["workspace_names"] = list(context.workspaces)
    return facts, contract


def _restore_inputs(code, facts, kernel):
    code.kernel = kernel
    for name in (*_MAPS, "capture_paths"):
        setattr(code, name, {_tuples(k): _tuples(v) for k, v in facts["maps"][name]})
    def lexical_owner(module, qualified):
        if (module, qualified) == (kernel.func.__module__, kernel.func.__qualname__):
            return kernel.func
        return _body(_callable(module, qualified))

    for name in _LEXICAL_MAPS:
        setattr(code, name, {(lexical_owner(module, qualified), k): _tuples(v)
                             for module, qualified, k, v in facts["maps"][name]})
    code.call_signature = _tuples(facts["signature"])
    code.entry_definition = _tuples(facts["entry"])
    code.record_equalities = frozenset(map(_tuples, facts["equalities"]))
    code.static_templates = frozenset(map(_tuples, facts["templates"]))
    for name in ("fixed_groups", "fixed_dependencies", "fixed_members", "lexical"):
        setattr(code, name, {})


def thaw_missing(facts, kernel):
    observed = SimpleNamespace()
    _restore_inputs(observed, facts, kernel)
    return observed


class _SealedPackageEntry:
    """Producer dependency view of an already linked entry. No callable argument frame."""

    matches = _ComponentCode.matches
    dependency_mismatch = _ComponentCode.dependency_mismatch
    validate_bindings = _ComponentCode.validate_bindings
    contract = _ComponentCode.contract
    contract_key = staticmethod(_ComponentCode.contract_key)

    def rebind_dense_slots(self, component, owner, *, layouts):
        # Only a later alias with a different allocation needs a mutable
        # capture. Its physical symbol and kernel key still belong to the
        # previously linked entry.
        capture = _ComponentCode.__new__(_ComponentCode)
        vars(capture).update(vars(self))
        return capture.rebind_dense_slots(component, owner, layouts=layouts)


def thaw(facts, kernel, key, entry, *, sealed=False):
    code = _SealedPackageEntry() if sealed else _ComponentCode.__new__(_ComponentCode)
    _restore_inputs(code, facts, kernel)
    code.runtime, code.key = kernel.runtime, key
    code.source_selectors = tuple(facts.get("source_selectors", ()))
    code.capture_source_paths = {name: _tuples(path) for name, path in facts["maps"]["capture_source_paths"]}
    code.dynamic = tuple(facts["dynamic"])
    contract = entry["contract"]
    code.fixed_groups = contract.get("fixed_groups", {})
    code.fixed_members = {name: _tuples(member) for name, member in contract.get("fixed_members", {}).items()}
    code.model_static_ranges = tuple(map(_tuples, contract.get("model_static_ranges", ())))
    code.workspaces = contract.get("local_tensor_workspaces", {})
    code._function_states = {}
    code.semantic_key = entry["semantic_key"]
    # The producer already owns this decoded contract in its sealed entry.
    code._contract = contract
    return code


def matches_variant(variant, signature, resources, layouts):
    from taichi_forge.aot._component import _used_template_signature

    templates, expected_signature, resource_slots, static = variant
    used = frozenset(map(_tuples, templates))
    return (_used_template_signature(signature, used) == _tuples(expected_signature)
            and all(resources.get(_tuples(slot)) == name for slot, name in resource_slots)
            and all(layouts.static_value(name) == _tuples(expected) for name, expected in static))


def matches(code, facts, contract, memo, component, owner, signature, resources, layouts, *, portable=False,
            allocation_updates=None, fixed_bindings=None, prior_syntax=None):
    from taichi_forge.aot._component import _Capture, _used_template_signature

    if (code.call_signature != _used_template_signature(signature, code.static_templates)
            or any(resources.get(slot) != name for slot, name in code.resource_templates.items())
            or any(component._paths.get(name) != path for name, path in code.capture_paths.items())
            or not layouts.matches_static(code)
            or _Capture.dependency_mismatch(code, component, owner, layouts=layouts,
                                            allocation_updates=allocation_updates, fixed_bindings=fixed_bindings) is not None):
        return False
    sources = _source_facts(code.kernel, code, memo, component, owner, portable=portable, prior_syntax=prior_syntax)
    if prior_syntax is None:
        if facts["sources"] != sources:
            return False
    else:
        current, previous = sources
        if facts["sources"] != previous:
            return False
        facts["sources"] = current
    if contract["declaration_sources"] != {
        name: component._sources[name] for name in code.used if name in component._sources
    }:
        return False
    return layouts.matches_dense_access(contract)
