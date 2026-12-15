"""Shared bounded dimension declarations; no DSL or application evaluation."""

import operator
from dataclasses import dataclass


PORTABLE_TARGETS = ("x64", "cuda", "vulkan")


def validate_extent(expression):
    remaining = 1024

    def visit(node, depth):
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > 32 or not isinstance(node, (tuple, list)) or not node:
            raise ValueError("A dimension expression must be a bounded declaration")
        op, *args = node
        if op == "dim":
            valid = len(args) == 1 and isinstance(args[0], str) and args[0].isidentifier()
        elif op == "const":
            valid = len(args) == 1 and type(args[0]) is int and 0 <= args[0] <= 2**31 - 1
        elif op == "target_mask":
            valid = len(args) == 1 and type(args[0]) is int and 0 < args[0] < 1 << len(PORTABLE_TARGETS)
        elif op in ("ceil_pow2", "exp2"):
            valid = len(args) == 1
            if valid:
                visit(args[0], depth + 1)
        else:
            valid = (op in ("select", "if_layout") and len(args) == 3) or (
                op in ("add", "sub", "mul", "max", "min", "floordiv", "cmp_lt", "cmp_le",
                       "cmp_gt", "cmp_ge", "cmp_eq", "cmp_ne", "logical_and", "logical_or") and len(args) == 2)
            if valid:
                for argument in args:
                    visit(argument, depth + 1)
        if not valid:
            raise ValueError(f"Invalid dimension expression {op!r}")

    try:
        visit(expression, 0)
    finally:
        visit = None  # Break the recursive closure without waiting for cyclic GC.


def freeze_extent(expression):
    validate_extent(expression)

    def freeze(node):
        op, *args = node
        return (op, *args) if op in ("dim", "const", "target_mask") else (op, *(freeze(arg) for arg in args))

    try:
        return freeze(expression)
    finally:
        freeze = None


def evaluate_extent(expression, resolve, *, max_value=2**63 - 1, min_value=0, arch=None):
    validate_extent(expression)

    def evaluate(node):
        op, *args = node
        if op == "dim":
            result = operator.index(resolve(args[0]))
        elif op == "const":
            result = args[0]
        elif op == "target_mask":
            target = "x64" if arch == "cpu" else arch
            if target not in PORTABLE_TARGETS:
                raise ValueError("A portable device condition requires the prepare target")
            result = int(bool(args[0] & (1 << PORTABLE_TARGETS.index(target))))
        elif op == "ceil_pow2":
            minimum = evaluate(args[0])
            if minimum < 0:
                raise ValueError("A power-of-two dimension minimum must be nonnegative")
            result = 1 << (max(1, minimum) - 1).bit_length()
        elif op == "exp2":
            exponent = evaluate(args[0])
            # Bound *before* shifting, including for untrusted serialized input.
            if not 0 <= exponent <= 30:
                raise ValueError("Dimension exp2 requires an exponent in [0, 30]")
            result = 1 << exponent
        elif op == "if_layout":
            result = evaluate(args[1] if evaluate(args[0]) else args[2])
        elif op == "select":
            # Match the scalar select emitted by the numerical compiler: both
            # value operands are pure expressions and retain overflow checks.
            condition, yes, no = (evaluate(arg) for arg in args)
            result = yes if condition else no
        else:
            result = evaluate_binary(op, *(evaluate(arg) for arg in args))
        if not min_value <= result <= max_value:
            width = "i64" if max_value == 2**63 - 1 else "i32"
            domain = "nonnegative" if min_value == 0 else "signed"
            raise ValueError(f"Dimension expression exceeds its {domain} {width} intermediate range")
        return result

    def evaluate_binary(op, left, right):
        if op == "add":
            result = left + right
        elif op == "sub":
            result = left - right
        elif op == "mul":
            result = left * right
        elif op == "max":
            result = max(left, right)
        elif op == "min":
            result = min(left, right)
        elif op == "floordiv" and right > 0:
            result = left // right
        elif op.startswith("cmp_"):
            result = int(getattr(operator, op[4:])(left, right))
        elif op == "logical_and":
            result = int(bool(left) and bool(right))
        elif op == "logical_or":
            result = int(bool(left) or bool(right))
        else:
            raise ValueError("A dimension divisor must be positive")
        return result

    try:
        return evaluate(expression)
    finally:
        # The recursive evaluator also owns the caller's dimension resolver.
        evaluate = None


def check_model_static_ranges(expressions, resolve, *, arch=None):
    """Preserve static iteration counts within the existing i32 loop ABI."""
    for expression in expressions:
        evaluate_extent(expression, resolve, min_value=-(2**31), max_value=2**31 - 1, arch=arch)


def local_workspace_shape(expressions, resolve, *, arch=None):
    """Validate the i32 scalar-array ABI before allocating per-call storage."""
    shape = tuple(evaluate_extent(item, resolve, max_value=2**31 - 1, arch=arch) for item in expressions)
    if len(shape) not in (2, 3) or any(size <= 0 for size in shape[1:]):
        raise ValueError("Model local tensor axes must be positive")
    # An empty parallel range executes no local allocation. The ABI still
    # receives a valid descriptor; it need not allocate a model-sized payload.
    if shape[0] == 0:
        return (1,) * len(shape)
    count = 1
    for size in shape:
        count *= size
        if count > 2**31 - 1:
            raise ValueError("Model local workspace exceeds the i32 scalar indexing range")
    return shape


def extent_dependencies(expression):
    validate_extent(expression)
    dependencies = set()
    pending = [expression]
    while pending:
        op, *args = pending.pop()
        if op == "dim":
            dependencies.add(args[0])
        elif op not in ("const", "target_mask"):
            pending.extend(args)
    return dependencies


def validate_constraints(constraints, dimensions, triggers):
    """Validate declared inequalities without limiting component composition.

    Each expression is independently bounded and checked below. The number of
    relations grows with legitimate resource borrowing, not an ABI capacity.
    """
    if not isinstance(constraints, dict):
        raise ValueError("Invalid component dimension constraints")
    for name, spec in constraints.items():
        if (
            not isinstance(name, str)
            or not name.isidentifier()
            or not isinstance(spec, dict)
            or set(spec) != {"left", "right", "when"}
            or not isinstance(spec["when"], str)
            or spec["when"] not in triggers
        ):
            raise ValueError(f"Invalid dimension constraint {name!r} or unused trigger")
        dependencies = extent_dependencies(spec["left"]) | extent_dependencies(spec["right"])
        if not dependencies or not dependencies <= dimensions:
            raise ValueError(f"Dimension constraint {name!r} requires declared dimensions")


def check_constraints(constraints, resolve, sources=None, *, entry=None):
    for name, spec in constraints.items():
        left, right = (evaluate_extent(spec[side], resolve) for side in ("left", "right"))
        if left > right:
            source = (sources or {}).get(name)
            location = f" (declared at {source[0]}:{source[1]})" if source else ""
            context = f"Component {entry!r}: " if entry else ""
            raise ValueError(
                context + f"Dimension constraint {name!r} for {spec['when']!r} failed: {left} > {right}{location}"
            )


@dataclass(frozen=True)
class Extent:
    expression: tuple

    def __post_init__(self):
        object.__setattr__(self, "expression", freeze_extent(self.expression))

    def _binary(self, op, other):
        if isinstance(other, Extent):
            expression = other.expression
        elif type(other) is int:
            expression = ("const", other)
        else:
            raise TypeError("Dimension expressions accept declared dimensions or integer constants")
        return Extent((op, self.expression, expression))

    def __add__(self, other):
        return self._binary("add", other)

    __radd__ = __add__

    def __sub__(self, other):
        return self._binary("sub", other)

    def __mul__(self, other):
        return self._binary("mul", other)

    __rmul__ = __mul__

    def __floordiv__(self, other):
        return self._binary("floordiv", other)

    def exp2(self):
        """Return 2**self in the nonnegative i32 extent domain."""
        expression = ("exp2", self.expression)
        if self.expression[0] == "const":
            # A recorded plan keeps the ordinary constant constraint ABI.
            return Extent(("const", evaluate_extent(expression, None)))
        return Extent(expression)

    def maximum(self, other):
        return self._binary("max", other)

    def minimum(self, other):
        return self._binary("min", other)

    def __bool__(self):
        raise TypeError("A declared extent is not a Python condition; use the normal model value")
