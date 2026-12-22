"""Scalar scheduling operations shared with frontend-free source discovery.

Names identify candidates only. The AST transformer resolves the actual
functions and capture still compiles and validates every edited entry.
"""

import ast


BOUND_OPS = ("min", "max")
SCALAR_OPS = (*BOUND_OPS, "cast", "abs")


def bound_literals(call, module):
    """Visit numeric leaves of binary DSL bounds, stopping at opaque operands."""
    if not (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)
            and call.func.value.id == module and call.func.attr in BOUND_OPS
            and not call.keywords and len(call.args) == 2):
        return
    for arg in call.args:
        if isinstance(arg, ast.Constant) and type(arg.value) in (int, float):
            yield arg
        elif isinstance(arg, ast.Call):
            yield from bound_literals(arg, module)
