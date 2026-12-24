import ast

from taichi_forge.lang.ast._inline_ir import InlineSyntax, scalar_key


def test_inline_ir_rejects_shadowed_captures_and_attribute_writes():
    shadowed = InlineSyntax(ast.parse("def f(x):\n    x += gain\n    gain = 2\n    return x\n"))
    assert shadowed.dependency_key({"gain": 1}) is None
    assignment = InlineSyntax(ast.parse("def f(x):\n    module.value = x\n    return x\n"))
    assert not assignment.safe


def test_inline_ir_distinguishes_missing_and_none_captures():
    syntax = InlineSyntax(ast.parse("def f(x):\n    return x if flag is None else x + 1\n"))
    assert syntax.dependency_key({"flag": None}) is not None
    assert syntax.dependency_key({}) is None
    assert scalar_key(-0.0) != scalar_key(0.0)


def test_inline_ir_never_executes_attribute_descriptors():
    class Capture:
        @property
        def value(self):
            raise AssertionError("candidate checks must not execute Python callbacks")

    syntax = InlineSyntax(ast.parse("def f(x):\n    return x + capture.value\n"))
    assert syntax.dependency_key({"capture": Capture()}) is None


def test_inline_ir_bound_requires_a_device_operand_and_resolved_operations():
    from types import SimpleNamespace

    from taichi_forge.lang import ops
    from taichi_forge.lang._function_library import _parameter_bound

    def formula(x, y):
        return ops.min(x, y)

    scope = {"ops": ops, "lower": ops.max}
    source = SimpleNamespace(func=formula, _definition=SimpleNamespace(scope=lambda: scope))

    def eligible(expression):
        return _parameter_bound(source, ast.parse(expression, mode="eval").body, {"x", "y"})

    assert eligible("ops.min(lower(x, 0.0), y)")
    assert not eligible("ops.min(1.0, 2.0)")
    assert not eligible("ops.min(x, 1.0)")  # y could be the only device argument.
    assert not eligible("ops.min(x, y, 1.0)")
    assert not eligible("ops.min(x, y=y)")
    assert not eligible("x.min(x, y)")
    def local(body):
        fn = ast.parse("def f(x, y): " + body).body[0]
        return _parameter_bound(source, fn.body[-1].value, {"x", "y"}, fn.body[:-1])

    assert local("t = x * 0.5; u = t + y; return ops.min(u, 1.0)")
    assert not local("t = x * 0.5; return y")
    assert not local("t = x; t = y; return t + x")
    assert not local("t = x * gain; return t + y")
    assert not local("t = x[0]; return t + y")
    scope["lower"] = min
    assert not eligible("ops.min(lower(x, 0.0), y)")
