"""Proofs for reusing portable captures after inactive numeric edits."""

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


def _formulas(definition, memo):
    fn = definition.function
    return memo.get(("formulas", fn.__module__, fn.__qualname__), ())


def _suite_projection(definition, index, taken, memo):
    """Identify one excluded suite, retaining the condition and all lexical bindings."""
    actual = definition.function.__code__
    key = "inactive suite", definition, actual, index, taken
    if key not in memo:
        memo[key] = None
        try:
            tree = _tree(definition)
            if _compiled(tree, actual) != _code_definition(actual):
                return None
            guard = [n for n in ast.walk(tree) if isinstance(n, ast.If)][index]
            body = guard.orelse if taken else guard.body
            modules = _bound_modules(definition)
            numbers = {id(n): (i, n.value) for i, n in enumerate(_thresholds(tree, modules))}
            values = [numbers[id(n)] for stmt in body for n in _thresholds(stmt, modules)]
            # A non-AST marker keeps this location distinct even from an empty arm.
            body[:] = [None]
            # Local formula names have a separate, live-checked binding below.
            candidates = _formulas(definition, memo)
            names = tuple(name for name in actual.co_names if name not in candidates)
            digest = value_digest((ast.dump(tree), names, actual.co_varnames,
                                   actual.co_cellvars, actual.co_freevars, actual.co_flags))
            memo[key] = digest, sorted(values)
        except (IndexError, SyntaxError, ValueError, TypeError, OverflowError, RecursionError):
            pass  # No proof for a noncanonical source or a different control structure.
    return memo[key]


def _record_suite(definition, index, taken, memo, facts):
    from ._package_capture_cache import _syntax

    projection = _suite_projection(definition, index, taken, memo)
    if projection:
        syntax, names = _syntax(definition, memo, portable=True)
        digest = syntax[0] if isinstance(syntax, tuple) else syntax
        uses = sorted(set(names).intersection(_formulas(definition, memo)))
        facts.setdefault("inactive_suites", []).append((index, taken, projection[0], digest, uses))


def inactive_thresholds(code, memo, facts):
    arms = getattr(code, "_static_arms", None)
    if not arms:
        return ()
    return _inactive_values(code.kernel._definition, arms, memo, _thresholds, facts)


def inactive_operands(definition, arms, memo):
    """Numeric operands skipped by every expansion of this helper."""
    return _inactive_values(definition, arms, memo, _numeric_operands)


def _inactive_values(definition, arms, memo, literals, facts=None):
    key = literals, definition, definition.function.__code__
    if key not in memo:
        tree = _tree(definition)
        modules = _bound_modules(definition)
        numbers = {id(n): (i, n.value) for i, n in enumerate(literals(tree, modules))}
        groups = {}
        if numbers:
            candidates = facts is not None and _formulas(definition, memo)
            for i, node in enumerate(n for n in ast.walk(tree) if isinstance(n, ast.If)):
                for taken, body in ((True, node.orelse), (False, node.body)):
                    values = [numbers[id(n)] for stmt in body for n in literals(stmt, modules)]
                    if values:
                        groups[node.lineno, node.col_offset, taken] = values, i if candidates else None
        memo[key] = groups
    result = {}
    for (line, col, taken), (values, index) in memo[key].items():
        # Static unrolling can visit the same if with different arguments.
        if arms.get((line, col)) == {taken}:
            result.update(values)
            if index is not None:
                _record_suite(definition, index, taken, memo, facts)
    return sorted(result.items())


def _compiled(tree, actual):
    flags = actual.co_flags & __future__.annotations.compiler_flag
    module = compile(tree, "<capture>", "exec", flags=flags, dont_inherit=True)
    body, = (v for v in module.co_consts if isinstance(v, CodeType))
    return _code_definition(body)


def _numeric_operands(tree, _modules):
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp):
            operands = (node.left, node.right)
        elif isinstance(node, ast.Compare):
            operands = (node.left, *node.comparators)
        else:
            continue
        for arg in operands:
            if isinstance(arg, ast.Constant) and type(arg.value) in (int, float):
                yield arg


def _reconstruct(definition, actual, previous, literals=_thresholds):
    tree = _tree(definition)
    # Never execute the source. Require a round trip to the live bytecode,
    # including constants, signatures and scope. Closures, class name mangling
    # and noncanonical wrappers can simply miss this optimization.
    if _compiled(tree, actual) != _code_definition(actual):
        return None
    numbers = list(literals(tree, _bound_modules(definition)))
    current = []
    for index, value in previous:
        node = numbers[index]
        if type(node.value) is not type(value):
            return None
        current.append((index, node.value))
        node.value = value
    prior = _compiled(tree, actual)
    return _digest(prior), value_digest((ast.dump(tree.body[0]), prior)), current


def prior_inline_syntax(definition, old, values, memo):
    """Rebuild the old syntax. The caller still verifies all live bindings."""
    actual = definition.function.__code__
    key = "prior inline", definition, actual, tuple(map(tuple, values))
    if key not in memo:
        try:
            memo[key] = _reconstruct(definition, actual, values, _numeric_operands)
        except (IndexError, SyntaxError, ValueError, TypeError, OverflowError):
            memo[key] = None
    proof = memo[key]
    if not proof or proof[0] != old[2]:
        return None
    from ._package_capture_cache import _syntax

    syntax, _ = _syntax(definition, memo, portable=True)
    previous = (proof[1], syntax[1]) if isinstance(syntax, tuple) else proof[1]
    return previous, proof[2]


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
    suites = facts.pop("inactive_suites", ())
    verified = memo.get("verified_formula_calls")
    if verified:
        from ._package_capture_cache import PriorFormulaSyntax

        # Only an inventory-checked call edit may change the syntax inside a
        # skipped suite. Compare the rest of the tree before restoring either
        # a completed capture or a prefix ending at a missing resource.
        for record in suites:
            if len(record) != 5:
                continue
            index, taken, expected, digest, uses = record
            projection = _suite_projection(definition, index, taken, memo)
            if projection and projection[0] == expected:
                syntax, names = _syntax(definition, memo, portable=True)
                now = set(names).intersection(_formulas(definition, memo))
                changed = now.symmetric_difference(uses)
                if any((active[0], name) not in verified for name in changed):
                    continue
                previous = (digest, syntax[1]) if isinstance(syntax, tuple) else digest
                if changed:
                    previous = PriorFormulaSyntax(previous, now - set(uses), set(uses) - now)
                facts["inactive_thresholds"] = projection[1]
                facts["entry"] = code.entry_definition = active
                _record_suite(definition, index, taken, memo, facts)
                return {active[:2]: previous}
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
