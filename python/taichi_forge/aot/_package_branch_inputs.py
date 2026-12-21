"""Proof for reusing a portable capture after an inactive threshold edit."""

import ast
import __future__
from types import CodeType

from taichi_forge.lang._build_cache import value_digest
from ._component import _code_definition, _digest, _definition


def _tree(definition):
    from taichi_forge.lang.kernel_impl import _SOURCE_TEMPLATE_CACHE

    return definition.acquire(cache=_SOURCE_TEMPLATE_CACHE and definition.cached_template is not None)[0]


def _thresholds(tree):
    # Stable positions in the exact syntax tree, independent of line shifts.
    # Exclude call arguments, bounds and declaration inputs. Only the literal
    # operands of a direct comparison controlling an if are candidates.
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            for arg in (node.test.left, *node.test.comparators):
                if isinstance(arg, ast.Constant) and type(arg.value) in (int, float):
                    yield arg


def inactive_thresholds(code, memo):
    arms = getattr(code, "_static_arms", None)
    if not arms:
        return ()
    definition = code.kernel._definition
    key = "thresholds", definition, definition.function.__code__
    if key not in memo:
        tree = _tree(definition)
        numbers = {id(n): (i, n.value) for i, n in enumerate(_thresholds(tree))}
        groups = {}
        if numbers:
            for node in ast.walk(tree):
                if isinstance(node, ast.If):
                    for taken, body in ((True, node.orelse), (False, node.body)):
                        values = [numbers[id(n)] for stmt in body for n in _thresholds(stmt)]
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
    numbers = list(_thresholds(tree))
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
