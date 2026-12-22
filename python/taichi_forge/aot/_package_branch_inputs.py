"""Proof for reusing a portable capture after an inactive threshold edit."""

import ast
import __future__
from types import CodeType, ModuleType

from taichi_forge_build._scalar_ops import bound_literals

from taichi_forge.lang._build_cache import value_digest
from ._component import _code_definition, _digest, _definition


def _tree(definition):
    from taichi_forge.lang.kernel_impl import _SOURCE_TEMPLATE_CACHE

    return definition.acquire(cache=_SOURCE_TEMPLATE_CACHE and definition.cached_template is not None)[0]


def _bound_modules(definition):
    from ._package_capture_cache import _frontend_module

    fn = definition.function
    locals_ = set(fn.__code__.co_varnames + fn.__code__.co_cellvars + fn.__code__.co_freevars)
    return {name for name in fn.__code__.co_names if name not in locals_
            and type(module := fn.__globals__.get(name)) is ModuleType and _frontend_module(module)}


def _thresholds(tree, modules):
    # Stable positions in the exact syntax tree, independent of line shifts.
    # A bound assigned to a local value can be skipped only when the actual
    # static decisions exclude the assignment. Never look through an outer
    # call (a type, asset, loop bound or execution policy can use a number).
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            for arg in (node.test.left, *node.test.comparators):
                if isinstance(arg, ast.Constant) and type(arg.value) in (int, float):
                    yield arg
        elif (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
              and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
              and isinstance(node.value.func.value, ast.Name) and node.value.func.value.id in modules):
            yield from bound_literals(node.value, node.value.func.value.id)


def inactive_thresholds(code, memo):
    arms = getattr(code, "_static_arms", None)
    if not arms:
        return ()
    definition = code.kernel._definition
    key = "thresholds", definition, definition.function.__code__
    if key not in memo:
        tree = _tree(definition)
        modules = _bound_modules(definition)
        numbers = {id(n): (i, n.value) for i, n in enumerate(_thresholds(tree, modules))}
        groups = {}
        if numbers:
            for node in ast.walk(tree):
                if isinstance(node, ast.If):
                    for taken, body in ((True, node.orelse), (False, node.body)):
                        values = [numbers[id(n)] for stmt in body for n in _thresholds(stmt, modules)]
                        if values:
                            groups[node.lineno, node.col_offset, taken] = values
        memo[key] = groups
    result = {}
    for (line, col, taken), values in memo[key].items():
        # Static unrolling can visit the same if with different arguments.
        if arms.get((line, col)) == {taken}:
            result.update(values)
    return sorted(result.items())


def _compiled(tree, actual):
    flags = actual.co_flags & __future__.annotations.compiler_flag
    module = compile(tree, "<capture>", "exec", flags=flags, dont_inherit=True)
    body, = (v for v in module.co_consts if isinstance(v, CodeType))
    return _code_definition(body)


def _reconstruct(definition, actual, previous):
    tree = _tree(definition)
    # Never execute the source. Require a round trip to the live bytecode,
    # including constants, signatures and scope. Closures, class name mangling
    # and noncanonical wrappers can simply miss this optimization.
    if _compiled(tree, actual) != _code_definition(actual):
        return None
    numbers = list(_thresholds(tree, _bound_modules(definition)))
    current = []
    for index, value in previous:
        node = numbers[index]
        if type(node.value) is not type(value):
            return None
        current.append((index, node.value))
        node.value = value
    prior = _compiled(tree, actual)
    return _digest(prior), value_digest((ast.dump(tree.body[0]), prior)), current


def restore_inactive(code, facts, memo):
    """Prove the previous root before running all ordinary dependency checks."""
    from ._package_capture_cache import _syntax

    if not facts.get("inactive_thresholds"):
        return None
    kernel = code.kernel
    active = _definition(kernel.func)
    if active == code.entry_definition or active[:2] != code.entry_definition[:2]:
        return None
    definition = kernel._definition
    old = tuple(map(tuple, facts["inactive_thresholds"]))
    key = "prior_thresholds", definition, kernel.func.__code__, old
    if key not in memo:
        try:
            memo[key] = _reconstruct(definition, kernel.func.__code__, old)
        except (IndexError, SyntaxError, ValueError, TypeError, OverflowError):
            memo[key] = None
    proof = memo[key]
    if not proof or proof[0] != code.entry_definition[2]:
        return None
    syntax, _ = _syntax(definition, memo, portable=True)
    # Keep the current target decisions. The regular source digest must
    # still match every binding, transitive dependency and option.
    previous = (proof[1], syntax[1]) if isinstance(syntax, tuple) else proof[1]
    facts["inactive_thresholds"] = proof[2]
    facts["entry"] = code.entry_definition = active
    return {active[:2]: previous}
