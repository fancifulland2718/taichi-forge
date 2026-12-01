"""Identify kernel implementation edits and arithmetic edits to shared functions."""
import ast
import hashlib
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


def module_bodies(path, expected_digest, *, host_arguments=None):
    raw = path.read_bytes()
    if (b".kernel" not in raw and b".func" not in raw) or hashlib.sha256(raw).hexdigest() != expected_digest:
        return None
    return source_bodies(raw, host_arguments=host_arguments)


def source_bodies(raw, *, host_arguments=None):
    try:
        text = raw.decode("utf-8-sig")
        functions = ast.parse(text).body
    except (SyntaxError, ValueError, UnicodeError):
        return None
    code = text.encode("utf8")
    if host_arguments is not None and code == raw:
        from ._host_arguments import source_arguments

        host_arguments.extend(source_arguments(code, functions))
    offsets = [0]
    for line in code.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    outside = hashlib.sha256()
    bodies = {}
    cursor = 0
    # A redefined method cannot be identified by its qualified name alone.
    # Leave both definitions in the enclosing source fingerprint; their
    # unambiguous neighbours can still be updated independently.
    counts = Counter(name for name, _ in _definitions(functions))
    for name, fn in _definitions(functions):
        if counts[name] != 1 or len(fn.decorator_list) != 1:
            continue
        decorator, = fn.decorator_list
        if not isinstance(decorator, ast.Attribute) or decorator.attr not in ("kernel", "func"):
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
        bodies[name] = [decorator.attr, hashlib.sha256(code[definition_start:end]).hexdigest()]
        # This identifies a candidate. The producer still compiles the exact
        # edited body and compares its bindings, requirements and imports.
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
    outside.update(code[cursor:])
    return [outside.hexdigest(), bodies] if bodies else None
