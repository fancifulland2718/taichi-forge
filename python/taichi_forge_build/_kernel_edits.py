"""Recognize edits confined to the body of one top-level device entry."""
import ast
import hashlib


def module_bodies(path, expected_digest):
    raw = path.read_bytes()
    if b".kernel" not in raw or hashlib.sha256(raw).hexdigest() != expected_digest:
        return None
    try:
        text = raw.decode("utf-8-sig")
        functions = ast.parse(text).body
    except (SyntaxError, ValueError, UnicodeError):
        return None
    code = text.encode("utf8")
    offsets = [0]
    for line in code.split(b"\n"):
        offsets.append(offsets[-1] + len(line) + 1)
    outside = hashlib.sha256()
    bodies = {}
    cursor = 0
    for fn in functions:
        if not isinstance(fn, ast.FunctionDef) or len(fn.decorator_list) != 1:
            continue
        decorator, = fn.decorator_list
        if not isinstance(decorator, ast.Attribute) or decorator.attr != "kernel":
            continue
        if fn.name in bodies:
            return None
        start = offsets[fn.body[0].lineno - 1] + fn.body[0].col_offset
        end = offsets[fn.end_lineno - 1] + fn.end_col_offset
        outside.update(code[cursor:start])
        outside.update(b"\0")
        bodies[fn.name] = hashlib.sha256(code[start:end]).hexdigest()
        # An edit that adds an import, a Python call or a static branch can
        # change module discovery and declaration coverage. Admit arithmetic
        # literal edits first and let the ordinary producer resolve the rest.
        for stmt in fn.body:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                    node.value = type(node.value)(0)
            outside.update(ast.dump(stmt).encode())
        cursor = end
    outside.update(code[cursor:])
    return [outside.hexdigest(), bodies] if bodies else None
