"""Scalar scheduling operations shared with frontend-free source discovery.

Names identify candidates only. The AST transformer resolves the actual
functions and capture still compiles and validates every edited entry.
"""

import ast


BOUND_OPS = ("min", "max")
SCALAR_OPS = (*BOUND_OPS, "cast", "abs")
ARITHMETIC_SUFFIXES = {"Add": ast.Add, "Sub": ast.Sub, "Mult": ast.Mult}


def scalar_suffix(node):
    return (isinstance(node, ast.BinOp) and type(node.op).__name__ in ARITHMETIC_SUFFIXES
            and isinstance(node.right, ast.Constant) and type(node.right.value) in (int, float))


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


def parameter_expression(value, parameters, statements, is_bound):
    """Check the same value flow during declaration replay and typed lowering."""
    origins = {name: {name} for name in parameters}

    def operands(expr):
        pending = [expr]
        seen = set()
        while pending:
            node = pending.pop()
            if isinstance(node, ast.Name) and node.id in origins:
                seen.update(origins[node.id])
            elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                pending.extend((node.left, node.right))
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                pending.append(node.operand)
            elif isinstance(node, ast.Call) and not node.keywords and len(node.args) == 2:
                if not is_bound(node.func):
                    return None
                pending.extend(node.args)
            elif not (isinstance(node, ast.Constant) and type(node.value) in (int, float)):
                return None
        return seen

    # A new DSL local keeps its initializer's dtype. Reassignment can
    # introduce a conversion, and a branch can select a different producer.
    for stmt in statements:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            return False
        target, = stmt.targets
        if not isinstance(target, ast.Name) or target.id in origins:
            return False
        inputs = operands(stmt.value)
        if not inputs:
            return False
        origins[target.id] = inputs
    return bool(parameters) and operands(value) == parameters
