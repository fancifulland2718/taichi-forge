"""Identify kernel implementation edits and arithmetic edits to shared functions."""
import ast
import hashlib
import io
import tokenize
from collections import Counter


_SCALAR_DTYPES = frozenset("i8 i16 i32 i64 u8 u16 u32 u64 f16 f32 f64".split())


def _array_dtypes(fn):
    for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
        annotation = arg.annotation
        if not isinstance(annotation, ast.Call):
            continue
        constructor = annotation.func
        if not (isinstance(constructor, ast.Attribute) and constructor.attr == "ndarray"
                and isinstance(constructor.value, ast.Attribute) and constructor.value.attr == "types"):
            continue
        for keyword in annotation.keywords:
            dtype = keyword.value
            if (keyword.arg == "dtype" and isinstance(dtype, ast.Attribute) and dtype.attr in _SCALAR_DTYPES
                    and ast.dump(dtype.value) == ast.dump(constructor.value.value)):
                yield dtype


def _value_operands(expr):
    """Keep reads and calls in evaluation order, across ordinary arithmetic."""
    if isinstance(expr, ast.BinOp) and not isinstance(expr.op, ast.MatMult):
        yield from _value_operands(expr.left)
        yield from _value_operands(expr.right)
    elif isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub, ast.Invert)):
        yield from _value_operands(expr.operand)
    elif not (isinstance(expr, ast.Constant) and type(expr.value) in (int, float)):
        yield expr


def value_formula_interface(fn, *, known_tensor_constructor=False):
    """Describe the result of straight-line local arithmetic, before types are known."""
    names = {arg.arg for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)}

    def local(expr):
        if isinstance(expr, ast.Name):
            return expr.id in names
        if isinstance(expr, ast.Constant):
            return type(expr.value) in (int, float)
        if isinstance(expr, (ast.List, ast.Tuple)):
            return all(map(local, expr.elts))
        if isinstance(expr, ast.Subscript):
            return local(expr.value) and isinstance(expr.slice, ast.Constant) and type(expr.slice.value) is int
        if isinstance(expr, ast.UnaryOp):
            return isinstance(expr.op, (ast.UAdd, ast.USub)) and local(expr.operand)
        return (isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub, ast.Mult))
                and local(expr.left) and local(expr.right))

    for stmt in fn.body[:-1]:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or not local(stmt.value):
            return None
        target, = stmt.targets
        targets = target.elts if isinstance(target, (ast.List, ast.Tuple)) else (target,)
        if not all(isinstance(item, ast.Name) for item in targets):
            return None
        names.update(item.id for item in targets)

    if not isinstance(fn.body[-1], ast.Return):
        return None
    result = fn.body[-1].value
    if not isinstance(result, ast.Call):
        return "value" if not isinstance(result, (ast.Tuple, ast.List)) and local(result) else None
    if len(result.args) != 1 or result.keywords:
        return None
    literal, = result.args
    if not isinstance(literal, (ast.Tuple, ast.List)) or not local(literal):
        return None
    if not known_tensor_constructor and not (
        isinstance(result.func, ast.Attribute) and result.func.attr in ("Vector", "Matrix")
        and isinstance(result.func.value, ast.Name) and result.func.value.id not in names
        and len(fn.decorator_list) == 1 and isinstance(fn.decorator_list[0], ast.Attribute)
        and ast.dump(result.func.value) == ast.dump(fn.decorator_list[0].value)
    ):
        return None
    # The producer resolves the constructor and the actual element dtype.
    def shape(node):
        return tuple(shape(item) for item in node.elts) if isinstance(node, (ast.Tuple, ast.List)) else 0

    return (ast.dump(result.func), shape(literal))


def _definitions(nodes):
    for node in nodes:
        if isinstance(node, ast.FunctionDef):
            yield node.name, node
        elif isinstance(node, ast.ClassDef):
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef):
                    yield f"{node.name}.{fn.name}", fn


def _kernel_source_inputs(node):
    # Keep definitions, imports and calls visible to package discovery
    # (including calls that name assets). Recompile local control flow and
    # addressing in the edited root, then compare its actual binding at link.
    if isinstance(node, (ast.Call, ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        yield ast.dump(node).encode()
    else:
        for child in ast.iter_child_nodes(node):
            yield from _kernel_source_inputs(child)


def _call_parameters(args):
    """Names, binding kinds and defaults affect how existing calls bind."""
    return [[a.arg for a in args.posonlyargs], [a.arg for a in args.args],
            args.vararg.arg if args.vararg else None, [a.arg for a in args.kwonlyargs],
            args.kwarg.arg if args.kwarg else None, [ast.dump(x) for x in args.defaults],
            [ast.dump(x) if x is not None else None for x in args.kw_defaults]]


def _local_signature(fn):
    # Arbitrary Python calls in annotations can run at module import. Only
    # ignore spelling changes in simple type references.
    annotations = [arg.annotation for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)]
    defaults = (*fn.args.defaults, *fn.args.kw_defaults)
    if any(x is not None and not isinstance(x, ast.Constant) for x in defaults):
        return False
    return all(isinstance(node, (ast.Name, ast.Attribute, ast.Load, ast.Constant))
               for expr in (*annotations, fn.returns) if expr is not None for node in ast.walk(expr))


def module_bodies(path, expected_digest, *, host_arguments=None, helper_scope=None, syntax=None):
    raw = path.read_bytes()
    if syntax is None and not any(tag in raw for tag in (b".kernel", b".func", b".real_func")):
        return None
    if hashlib.sha256(raw).hexdigest() != expected_digest:
        return None
    return source_bodies(raw, host_arguments=host_arguments, helper_scope=helper_scope, syntax=syntax)


def source_bodies(raw, *, host_arguments=None, helper_scope=None, syntax=None):
    try:
        text = raw.decode("utf-8-sig")
        functions = ast.parse(text).body
        projected_utf8 = syntax is not None and tokenize.detect_encoding(io.BytesIO(raw).readline)[0] in (
            "utf-8", "utf-8-sig")
    except (SyntaxError, ValueError, UnicodeError):
        return None
    if projected_utf8:
        # Capture the original syntax before deriving the numerical outline below.
        # A coding cookie can change how the interpreter imports the same bytes.
        syntax.append(hashlib.sha256(ast.dump(ast.Module(body=functions, type_ignores=[])).encode()).hexdigest())
    code = text.encode("utf8")
    if host_arguments is not None and code == raw:
        from ._host_arguments import source_arguments

        host_arguments.extend(source_arguments(code, functions))
    offsets = [0]
    for line in code.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    outside = hashlib.sha256()
    bodies = {}
    helper_outline = hashlib.sha256()
    helper_cursor = 0
    headers = {}
    cursor = 0
    # A redefined method cannot be identified by its qualified name alone.
    # Leave both definitions in the enclosing source fingerprint; their
    # unambiguous neighbours can still be updated independently.
    counts = Counter(name for name, _ in _definitions(functions))
    for name, fn in _definitions(functions):
        if counts[name] != 1 or len(fn.decorator_list) != 1:
            continue
        decorator, = fn.decorator_list
        if not isinstance(decorator, ast.Attribute) or decorator.attr not in ("kernel", "func", "real_func"):
            continue
        formula = value_formula_interface(fn) if decorator.attr != "kernel" else None
        if decorator.attr == "real_func" and formula is None:
            continue
        method = "." in name
        start = offsets[fn.body[0].lineno - 1] + fn.body[0].col_offset
        end = offsets[fn.end_lineno - 1] + fn.end_col_offset
        for dtype in _array_dtypes(fn) if decorator.attr == "kernel" and not method else ():
            stop = offsets[dtype.end_lineno - 1] + dtype.end_col_offset
            outside.update(code[cursor:stop - len(dtype.attr)])
            outside.update(b"\0dtype\0")
            cursor = stop
        outside.update(code[cursor:start])
        outside.update(b"\0")
        definition_start = offsets[fn.lineno - 1] + fn.col_offset
        kind = "kernel" if decorator.attr == "kernel" else "func"
        definition = ast.dump(fn).encode() if projected_utf8 else code[definition_start:end]
        bodies[name] = [kind, hashlib.sha256(definition).hexdigest()]
        # This identifies a candidate. The producer still compiles the exact
        # edited body and compares its bindings, requirements and imports.
        if formula is not None:
            if helper_scope is not None:
                helper_outline.update(code[helper_cursor:definition_start])
                helper_outline.update(b"\0" + name.encode() + b"\0")
                helper_cursor = end
                headers[name] = _call_parameters(fn.args)
                if not _local_signature(fn):
                    helper_outline.update(code[definition_start:start])
            outside.update(repr(("local formula", formula)).encode())
            cursor = end
            continue
        for stmt in fn.body:
            for node in ast.walk(stmt):
                if (decorator.attr == "func" and isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Return))
                        and node.value is not None):
                    # Wrap every value, including a lone operand. A tuple in
                    # the source remains one operand, distinct from this list.
                    node.value = ast.Tuple(elts=list(_value_operands(node.value)), ctx=ast.Load())
                elif not method and isinstance(node, ast.Constant) and type(node.value) in (int, float):
                    node.value = type(node.value)(0)
            if decorator.attr == "kernel":
                for item in _kernel_source_inputs(stmt):
                    outside.update(item)
            else:
                outside.update(ast.dump(stmt).encode())
        cursor = end
    if helper_scope is not None and helper_cursor:
        helper_outline.update(code[helper_cursor:])
        helper_scope.extend((helper_outline.hexdigest(), headers))
    outside.update(code[cursor:])
    return [outside.hexdigest(), bodies] if bodies else None
