"""Identify kernel implementation edits and arithmetic edits to shared functions."""
import ast
import copy
import hashlib
import io
import tokenize
from collections import Counter

from ._scalar_ops import bound_literals, scalar_suffix


_SCALAR_DTYPES = frozenset("i8 i16 i32 i64 u8 u16 u32 u64 f16 f32 f64".split())


def _method_scalar_types(header, dsl):
    """A positional primitive change requires a fresh receiver family and ABI."""
    args = header.args
    positional = args.posonlyargs + args.args
    if (len(positional) < 2 or positional[0].annotation is not None or args.vararg
            or args.kwarg or args.kwonlyargs or args.defaults):
        return None
    annotations = [p.annotation for p in positional[1:]]
    if not all(isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
               and t.value.id == dsl and t.attr in _SCALAR_DTYPES for t in annotations):
        return None
    # Only the enclosing outline forgets the element types. The definition
    # digest, family comparison and actual compilation retain each annotation.
    header.args = copy.deepcopy(args)
    for param in (header.args.posonlyargs + header.args.args)[1:]:
        param.annotation = ast.Constant(value=b"primitive argument")
    return [t.attr for t in annotations]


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


def formula_return(fn):
    """Find a return in the function's own straight-line suite."""
    return next((stmt for stmt in fn.body if isinstance(stmt, ast.Return)), None)


def value_formula_interface(fn, *, known_tensor_constructor=False):
    """Describe the result of straight-line local arithmetic, before types are known."""
    names = {arg.arg for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)}

    def local(expr):
        if isinstance(expr, ast.Name):
            return expr.id in names
        if isinstance(expr, ast.Constant):
            return type(expr.value) in (bool, int, float)
        if isinstance(expr, (ast.List, ast.Tuple)):
            return all(map(local, expr.elts))
        if isinstance(expr, ast.Subscript):
            return local(expr.value) and local(expr.slice)
        if isinstance(expr, ast.UnaryOp):
            return local(expr.operand)
        if isinstance(expr, ast.BinOp):
            # The outlined ABI admits only scalar and tensor values. Changing
            # the operation on those operands cannot introduce a resource.
            # The compiler still lowers the exact expression and checks its result type.
            return local(expr.left) and local(expr.right)
        if isinstance(expr, ast.Compare):
            return (all(isinstance(op, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in expr.ops)
                    and local(expr.left) and all(map(local, expr.comparators)))
        if isinstance(expr, ast.BoolOp):
            return all(map(local, expr.values))
        if isinstance(expr, ast.IfExp):
            return all(map(local, (expr.test, expr.body, expr.orelse)))
        return False

    returned = formula_return(fn)
    if returned is None or returned.value is None:
        return None
    after_return = False
    for stmt in fn.body:
        if stmt is returned:
            after_return = True
            continue
        if isinstance(stmt, ast.Pass) or (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
                                         and isinstance(stmt.value.value, str)):
            continue
        if after_return or not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or not local(stmt.value):
            return None
        target, = stmt.targets
        targets = target.elts if isinstance(target, (ast.List, ast.Tuple)) else (target,)
        if not all(isinstance(item, ast.Name) for item in targets):
            return None
        names.update(item.id for item in targets)

    result = returned.value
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


def independent_value_body(source, tree, *, tensor_constructor=False):
    """Can this body run with just the recorded scalar/tensor call ABI?"""
    node = tree.body[0]
    interface = value_formula_interface(node, known_tensor_constructor=tensor_constructor)
    if interface == "value" or tensor_constructor and interface is not None:
        return True

    # Use the frontend's existing identity-based proof for pure DSL operations.
    # It also checks aliases and local shadowing without executing user code.
    from taichi_forge.lang.ast._inline_ir import IndependentValueSyntax

    returned = formula_return(node) if tensor_constructor else None
    proof = IndependentValueSyntax(tree, returned.value if returned is not None else None)
    if not proof.safe:
        return False
    dependencies = proof.dependency_key(source._definition.scope())
    # A global numerical value needs its own invalidation record. Intrinsics
    # and primitive types are already covered by the toolchain identity.
    return dependencies is not None and all(key[0] in ("call", "dtype") for _, _, key in dependencies)


def _definitions(nodes):
    for node in nodes:
        if isinstance(node, ast.FunctionDef):
            yield node.name, node
        elif isinstance(node, ast.ClassDef):
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef):
                    yield f"{node.name}.{fn.name}", fn


def _owner_flag(expr, owner):
    if isinstance(expr, ast.BoolOp):
        return all(_owner_flag(value, owner) for value in expr.values)
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        return _owner_flag(expr.operand, owner)
    return (isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name)
            and expr.value.id == owner)


def _field_accesses(statements, owner):
    """Direct receiver element accesses, used only to schedule recapture."""
    return sorted({(type(part.ctx).__name__ + "." + part.value.attr)
                   for statement in statements for part in ast.walk(statement)
                   if isinstance(part, ast.Subscript) and isinstance(part.value, ast.Attribute)
                   and isinstance(part.value.value, ast.Name) and part.value.value.id == owner})


def dsl_modules(functions):
    """Share the same unambiguous import names with declaration replay."""
    dsl_names = {alias.asname or alias.name for stmt in functions if isinstance(stmt, ast.Import)
                 for alias in stmt.names if alias.name in ("taichi", "taichi_forge")}
    stable = _stable_modules(functions, dsl_names)
    return dsl_names, stable


def _stable_modules(statements, imports, definitions=()):
    """Decline the literal projection on ambiguous DSL module names."""
    stable = set(imports)
    if not stable:
        return stable
    for node in ast.walk(ast.Module(body=statements, type_ignores=[])):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            stable.discard(node.id)
        elif isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load):
            root = node.value
            while isinstance(root, ast.Attribute):
                root = root.value
            if isinstance(root, ast.Name):
                stable.discard(root.id)
        elif isinstance(node, ast.arg):
            stable.discard(node.arg)
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef, ast.ExceptHandler)):
            if node not in definitions:
                stable.discard(node.name)
        elif definitions and type(node).__name__ == "Match":
            return set()
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name == "*":
                    return set()
                if isinstance(node, ast.ImportFrom) or alias.name not in ("taichi", "taichi_forge"):
                    stable.discard(alias.asname or alias.name.split(".")[0])
    return stable


def _scalar_type(node, module):
    return (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
            and node.value.id == module and node.attr in _SCALAR_DTYPES)


def scalar_function(fn):
    if len(fn.decorator_list) != 1:
        return False
    decorator, = fn.decorator_list
    return (isinstance(decorator, ast.Attribute) and decorator.attr == "real_func"
            and isinstance(decorator.value, ast.Name) and _scalar_type(fn.returns, decorator.value.id)
            and all(_scalar_type(a.annotation, decorator.value.id) for a in fn.args.args))


def local_formulas(functions, stable):
    """Candidate direct calls only. Declaration replay verifies the live formula."""
    definitions = {}
    for fn in functions:
        if not isinstance(fn, ast.FunctionDef) or len(fn.decorator_list) != 1:
            continue
        decorator, = fn.decorator_list
        args = fn.args
        if (not isinstance(decorator, ast.Attribute) or not isinstance(decorator.value, ast.Name)
                or decorator.value.id not in stable or fn.name.startswith("__") or not args.args
                or args.posonlyargs or args.defaults or args.kwonlyargs or args.vararg or args.kwarg):
            continue
        if decorator.attr == "func" and not fn.returns and all(a.annotation is None for a in args.args):
            definitions[fn.name] = fn
        elif scalar_function(fn):
            definitions[fn.name] = fn
    names = _stable_modules(functions, definitions, set(definitions.values()))
    return {key: len(definitions[key].args.args) for key in names}


def scalar_result_changed(statements, name, signatures):
    """Schedule caller compilation only. Never use this hint to admit a result."""
    from ._scalar_ops import BOUND_OPS, parameter_expression

    _, stable = dsl_modules(statements)
    arity = local_formulas(statements, stable).get(name)
    if not arity:
        return False
    fn = next(node for node in statements if isinstance(node, ast.FunctionDef) and node.name == name)
    if fn.returns or not isinstance(fn.body[-1], ast.Return) or any(not isinstance(s, ast.Assign) for s in fn.body[:-1]):
        return False
    module = fn.decorator_list[0].value.id
    value = fn.body[-1].value

    def intrinsic(node, names):
        return (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                and node.value.id == module and node.attr in names)

    # A final scalar conversion fixes the result type. In the opposite
    # direction, straight-line arithmetic on floating arguments cannot
    # preserve an integral result without a conversion.
    cast = (isinstance(value, ast.Call) and intrinsic(value.func, ("cast",))
            and len(value.args) == 2 and not value.keywords and intrinsic(value.args[1], _SCALAR_DTYPES))
    if not cast and not parameter_expression(
            value, {a.arg for a in fn.args.args}, fn.body[:-1], lambda f: intrinsic(f, BOUND_OPS)):
        return False
    for option, inputs, output in signatures:
        if (option is not None or len(inputs) != arity or not isinstance(output, str)
                or output not in _SCALAR_DTYPES):
            continue
        if cast:
            if output != value.args[1].attr:
                return True
        elif not output.startswith("f") and all(t in ("f16", "f32", "f64") for t in inputs):
            return True
    return False


def element_assignment(fn, module):
    """A scalar read and write at the loop index, with an optional unary call."""
    if fn.returns or len(fn.body) != 1 or not isinstance(fn.body[0], ast.For):
        return None
    loop, = fn.body
    if (not isinstance(loop.target, ast.Name) or loop.orelse or len(loop.body) != 1
            or not isinstance(loop.body[0], ast.Assign) or len(loop.body[0].targets) != 1):
        return None
    bound = loop.iter
    if (not isinstance(bound, ast.Call) or not isinstance(bound.func, ast.Name) or bound.func.id != "range"
            or len(bound.args) != 1 or bound.keywords or not isinstance(bound.args[0], ast.Name)):
        return None
    arrays = set()
    params = (*fn.args.posonlyargs, *fn.args.args)
    if not any(p.arg == bound.args[0].id and _scalar_type(p.annotation, module) for p in params):
        return None
    for param in params:
        t = param.annotation
        if _scalar_type(t, module):
            continue
        if (not isinstance(t, ast.Call) or t.args or len(t.keywords) != 2
                or not isinstance(t.func, ast.Attribute) or t.func.attr != "ndarray"
                or not isinstance(t.func.value, ast.Attribute) or t.func.value.attr != "types"
                or not isinstance(t.func.value.value, ast.Name) or t.func.value.value.id != module):
            return None
        options = {k.arg: k.value for k in t.keywords}
        rank = options.get("ndim")
        if (not _scalar_type(options.get("dtype"), module) or not isinstance(rank, ast.Constant)
                or type(rank.value) is not int or rank.value != 1):
            return None
        arrays.add(param.arg)
    assignment, = loop.body
    value = assignment.value
    if isinstance(value, ast.Call) and len(value.args) == 1 and not value.keywords:
        value, = value.args
    for item in (value, assignment.targets[0]):
        if (not isinstance(item, ast.Subscript) or not isinstance(item.value, ast.Name)
                or item.value.id not in arrays or loop.target.id in arrays
                or not isinstance(item.slice, ast.Name) or item.slice.id != loop.target.id):
            return None
    return assignment


def formula_kernel_module(fn, stable):
    """Only standalone kernels with a closed value interface can use this projection."""
    if not stable or len(fn.decorator_list) != 1:
        return None
    decorator, = fn.decorator_list
    if not (isinstance(decorator, ast.Attribute) and decorator.attr == "kernel"
            and isinstance(decorator.value, ast.Name) and decorator.value.id in stable):
        return None
    module = decorator.value.id
    args = fn.args
    if args.defaults or args.kwonlyargs or args.vararg or args.kwarg:
        return None
    if not fn.returns:
        return module if element_assignment(fn, module) else None
    types = [p.annotation for p in (*args.posonlyargs, *args.args)] + [fn.returns]
    if all(_scalar_type(t, module) for t in types):
        return module
    return None


def formula_calls(fn, formulas, module):
    """Identify direct value arguments. The producer still verifies the callee and inventory."""
    if not formulas:
        return {}
    element = element_assignment(fn, module)
    if element:
        call = element.value
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and formulas.get(call.func.id) == 1:
            return {call: call.func.id}
        return {}
    calls = {}
    parameters = {p.arg for p in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)
                  if _scalar_type(p.annotation, module)}

    def number(arg, values):
        return ((isinstance(arg, ast.Constant) and type(arg.value) in (float, int))
                or (isinstance(arg, ast.Name) and arg.id in values))

    def suite(statements, values):
        for stmt in statements:
            if isinstance(stmt, ast.If):
                left = suite(stmt.body, values.copy())
                right = suite(stmt.orelse, values.copy())
                values = left & right
            elif isinstance(stmt, (ast.For, ast.While)):
                # A back edge can carry a different binding into the next visit.
                suite(stmt.body, set())
                values.clear()
            elif isinstance(stmt, (ast.Assign, ast.AugAssign, ast.Return)) and stmt.value is not None:
                for expr in _value_operands(stmt.value):
                    if (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)
                            and not expr.keywords and formulas.get(expr.func.id) == len(expr.args)
                            and all(number(arg, values) for arg in expr.args)):
                        calls[expr] = expr.func.id
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    target = stmt.targets[0].id
                    value = stmt.value
                    if (number(value, values) or isinstance(value, ast.Call)
                            and next(bound_literals(value, module), None) is not None):
                        values.add(target)
                    else:
                        values.discard(target)
                elif not isinstance(stmt, ast.Return):
                    values.difference_update(n.id for n in ast.walk(stmt)
                                             if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
            else:
                values.clear()
        return values

    try:
        suite(fn.body, parameters)
    except RecursionError:
        return {}
    return calls


def _packed_values(call, module):
    """Keep the constructor and every lane separate in the enclosing outline."""
    if not isinstance(call, ast.Call) or call.keywords or any(isinstance(arg, ast.Starred) for arg in call.args):
        return None
    fn = call.func
    if not (isinstance(fn, ast.Attribute) and fn.attr in ("vec2", "vec3", "vec4")
            and len(call.args) == int(fn.attr[-1])
            and isinstance(fn.value, ast.Attribute) and fn.value.attr == "math"
            and isinstance(fn.value.value, ast.Name) and fn.value.value.id == module):
        return None
    projected = copy.copy(call)
    projected.args = []
    for arg in call.args:
        while scalar_suffix(arg):
            arg = arg.left
        projected.args.append(arg)
    return projected


def _kernel_source_inputs(node, static_owner, guards, bound_module):
    # Keep definitions, imports and calls visible to package discovery
    # (including calls that name assets). Recompile local control flow and
    # addressing in the edited root, then compare its actual binding at link.
    if (bound_module and isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Subscript)):
        # Only a direct value assignment can elide a coefficient. Nested
        # calls, indices, masks and scheduling arguments stay exact.
        packed = _packed_values(node.value, bound_module)
        if packed is not None:
            yield from _kernel_source_inputs(node.targets[0], static_owner, guards, bound_module)
            yield packed
            return
    if isinstance(node, ast.If) and static_owner:
        dsl, owner = static_owner
        test = node.test
        if (isinstance(test, ast.Call) and isinstance(test.func, ast.Attribute) and test.func.attr == "static"
                and isinstance(test.func.value, ast.Name) and test.func.value.id == dsl
                and len(test.args) == 1 and not test.keywords and _owner_flag(test.args[0], owner)):
            # A prepared guard can leave one implementation without a
            # dispatch table. Changing a field in either arm can then change
            # its binding. Ask for the existing receiver-family check before
            # trying one-to-one replacement. Arithmetic and indices stay local.
            guards.append([ast.unparse(test.args[0]), _field_accesses(node.body, owner),
                           _field_accesses(node.orelse, owner)])
            yield test.func
            for stmt in (*node.body, *node.orelse):
                yield from _kernel_source_inputs(stmt, static_owner, guards, bound_module)
            return
    if isinstance(node, (ast.Call, ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        # Preserve opaque calls as a whole, including any nested bounds in
        # type, scheduling or asset expressions. The method digest retains
        # every literal even when it leaves the enclosing source unchanged.
        if bound_module and isinstance(node, ast.Call):
            for literal in bound_literals(node, bound_module):
                literal.value = type(literal.value)(0)
        yield node
    else:
        for child in ast.iter_child_nodes(node):
            yield from _kernel_source_inputs(child, static_owner, guards, bound_module)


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


def _scope_digest(nodes, replacements):
    def project(node):
        if node in replacements:
            return replacements[node]
        if isinstance(node, ast.ClassDef):
            node = copy.copy(node)
            node.body = [project(child) for child in node.body]
        return node

    tree = ast.Module(body=[project(node) for node in nodes], type_ignores=[])
    return hashlib.sha256(ast.dump(tree).encode()).hexdigest()


def _helper_declarations(nodes, replacements, eligible):
    """Keep every non-device declaration, including the order of imports and class members."""
    imports = []
    names = {}
    body = []
    for stmt in nodes:
        if isinstance(stmt, ast.ImportFrom) and not stmt.level and all(
                a.name != "*" and not a.asname for a in stmt.names):
            imports.append([stmt.module, [a.name for a in stmt.names]])
            stmt = copy.copy(stmt)
            stmt.names = []
        elif isinstance(stmt, ast.ClassDef):
            cls = copy.copy(stmt)
            cls.body = [n for n in stmt.body if n not in eligible]
            stmt = cls
        if stmt not in eligible:
            body.append(stmt)
    for node, name in eligible.items():
        header = copy.copy(node)
        header.body = []
        names[name] = hashlib.sha256(ast.dump(header).encode()).hexdigest()
    # Calls to retained device helpers are recompiled, including keyword
    # binding. Preserve the annotations, parameter kinds and default values.
    projection = replacements.copy()
    for fn, header in replacements.items():
        if (isinstance(fn, ast.FunctionDef) and header.args is not None and not header.body
                and isinstance(fn.decorator_list[0], ast.Attribute) and fn.decorator_list[0].attr == "func"):
            signature = copy.copy(header)
            signature.args = copy.deepcopy(header.args)
            for arg in (*signature.args.posonlyargs, *signature.args.args):
                arg.arg = "_"
            projection[fn] = signature
    return [_scope_digest(body, projection), imports, names]


def helper_changes(source, paths, snapshot, last):
    """Recognize edits confined to device helpers, including local extracts and renames."""
    from pathlib import Path

    edits, added, removed = set(), set(), set()
    imports = []
    for path in paths:
        prior = last.get("helper_scopes", {}).get(path, ())
        if len(prior) < 3 or path not in last["projected_syntax"]:
            return None
        before = last["kernel_modules"][path][1][1]
        scope, syntax = [], []
        current = module_bodies(source / path, snapshot[path], helper_scope=scope, syntax=syntax)
        if not current or not syntax or len(scope) < 3:
            return None
        old_digest, old_imports, old_names = prior[2]
        digest, new_imports, new_names = scope[2]
        if old_digest != digest or any(old_names[k] != new_names[k] for k in old_names.keys() & new_names):
            return None
        after = current[1]
        module = ".".join(Path(path).with_suffix("").parts)
        changed = {k for k in before if before[k] != after.get(k)}
        if (not changed or not any(v[0] == "func" for v in after.values())
                or any(before[k][0] != "func" for k in changed)
                or not (before.keys() - after.keys()) <= old_names.keys()
                or not (after.keys() - before.keys()) <= new_names.keys()):
            return None
        edits.update(module + "." + k for k in changed)
        added.update(module + "." + k for k in after.keys() - before.keys())
        removed.update(module + "." + k for k in before.keys() - after.keys())
        imports.append((old_imports, new_imports))
    if not (added or removed):
        return None

    def retained(rows, skip):
        return [(module, [n for n in names if module + "." + n not in skip]) for module, names in rows]

    if any(retained(left, removed) != retained(right, added) for left, right in imports):
        return None
    return dict(helpers=sorted(edits), added=sorted(added), removed=sorted(removed))


def private_helpers(source, manifest, changes):
    """A new name must not shadow a binding in any unvisited caller or Host expression."""
    names = {n.rsplit(".", 1)[1] for n in changes["added"] + changes["removed"]}
    local = set(changes["helpers"] + changes["added"])
    report = manifest["dependencies"]
    if report["wildcard_import_sites"]:
        return False
    if not manifest["sources"].keys() <= report["missing_modules"].keys():
        return False
    needles = [n.encode() for n in names]
    ascii_names = all(n.isascii() for n in needles)
    for module in report["visited"]:
        raw = (source / report["missing_modules"][module]["path"]).read_bytes()
        if ascii_names and raw.isascii() and not any(n in raw for n in needles):
            continue
        tree = ast.parse(raw)
        for key, fn in _definitions(tree.body):
            if module + "." + key in local:
                fn.name = ""
                fn.body = []
        for stmt in tree.body:
            if isinstance(stmt, ast.ImportFrom) and not stmt.level:
                stmt.names = [a for a in stmt.names if stmt.module + "." + a.name not in changes["added"]]
        if mentions_binding(tree, names):
            return False
    return True


def mentions_binding(tree, names):
    for node in ast.walk(tree):
        for _, value in ast.iter_fields(node):
            if isinstance(value, str) and value in names:
                return True
            if isinstance(value, list) and any(isinstance(v, str) and v in names for v in value):
                return True
    return False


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
        from ._host_arguments import kernel_imports

        imports = kernel_imports(functions)
        if imports:
            syntax.append(imports)
    code = text.encode("utf8")
    if host_arguments is not None and code == raw:
        from ._host_arguments import source_arguments

        host_arguments.extend(source_arguments(code, functions))
    offsets = [0]
    for line in code.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    outside = {}
    bodies = {}
    eligible = {}
    helper_outline = {}
    headers = {}
    # A redefined method cannot be identified by its qualified name alone.
    # Leave both definitions in the enclosing source fingerprint; their
    # unambiguous neighbours can still be updated independently.
    counts = Counter(name for name, _ in _definitions(functions))
    dsl_names, stable = dsl_modules(functions)
    formulas = local_formulas(functions, stable) if helper_scope is not None and projected_utf8 else {}
    projected_calls = {}
    reduced = {}
    for name, fn in _definitions(functions):
        if counts[name] != 1 or len(fn.decorator_list) != 1:
            continue
        decorator, = fn.decorator_list
        if not isinstance(decorator, ast.Attribute) or decorator.attr not in ("kernel", "func", "real_func"):
            continue
        formula = value_formula_interface(fn) if decorator.attr != "kernel" else None
        method = "." in name
        end = offsets[fn.end_lineno - 1] + fn.end_col_offset
        header = copy.copy(fn)
        if decorator.attr == "kernel" and not method and next(_array_dtypes(fn), None) is not None:
            # Copy annotations before normalizing. The definition digest below
            # must still distinguish the actual element types.
            header.args = copy.deepcopy(fn.args)
            for element in _array_dtypes(header):
                element.attr = "__element_dtype__"
        definition_start = offsets[fn.lineno - 1] + fn.col_offset
        kind = "kernel" if decorator.attr == "kernel" else "func"
        definition = ast.dump(fn).encode() if projected_utf8 else code[definition_start:end]
        bodies[name] = [kind, hashlib.sha256(definition).hexdigest()]
        # This identifies a candidate. The producer still compiles the exact
        # edited body and compares its bindings, requirements and imports.
        if kind == "func" and helper_scope is not None:
            if (decorator.attr == "func" and isinstance(decorator.value, ast.Name)
                    and decorator.value.id in dsl_names and not fn.name.startswith("__")
                    and not fn.args.vararg and not fn.args.kwarg and _local_signature(fn)):
                eligible[fn] = name
            headers[name] = _call_parameters(fn.args)
            interface = copy.copy(header)
            if _local_signature(fn):
                interface.args = None
                interface.returns = None
            interface.body = []
            helper_outline[fn] = interface
        if formula is not None:
            header.body = [ast.Constant(value=repr(("local formula", formula)))]
            outside[fn] = header
            continue
        positional = [*fn.args.posonlyargs, *fn.args.args]
        static_owner = ((decorator.value.id, positional[0].arg)
                        if method and positional and isinstance(decorator.value, ast.Name)
                        and decorator.value.id in dsl_names else None)
        scalar_types = _method_scalar_types(header, static_owner[0]) if static_owner and kind == "kernel" else None
        bound_module = static_owner[0] if static_owner and static_owner[0] in stable else None
        guards = []
        contract = []
        call_module = bound_module if method else formula_kernel_module(fn, stable)
        candidates = formula_calls(fn, formulas, call_module) if call_module and kind == "kernel" else {}
        omitted = set()
        for stmt in fn.body:
            for node in ast.walk(stmt):
                if (kind == "func" and isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Return))
                        and node.value is not None):
                    # Wrap every value, including a lone operand. A tuple in
                    # the source remains one operand, distinct from this list.
                    node.value = ast.Tuple(elts=list(_value_operands(node.value)), ctx=ast.Load())
                elif not method and isinstance(node, ast.Constant) and type(node.value) in (int, float):
                    node.value = type(node.value)(0)
            if decorator.attr == "kernel":
                for item in _kernel_source_inputs(stmt, static_owner, guards, bound_module):
                    if item in candidates:
                        omitted.add(len(contract))
                        projected_calls.setdefault(name, []).append(candidates[item])
                    contract.append(ast.Constant(value=ast.dump(item).encode()))
            else:
                contract.append(stmt)
        if guards or scalar_types:
            bodies[name].append(guards)
        if scalar_types:
            bodies[name].append(scalar_types)
        if omitted:
            reduced[fn] = copy.copy(header)
            reduced[fn].body = [item for i, item in enumerate(contract) if i not in omitted]
        header.body = contract
        outside[fn] = header
    if helper_outline:
        projection = {**outside, **helper_outline}
        helper_scope.extend((_scope_digest(functions, projection), headers,
                             _helper_declarations(functions, projection, eligible)))
        if reduced:
            # Keep the strict outline for all other edits, including helper extraction.
            helper_scope.append([_scope_digest(functions, {**outside, **reduced}), projected_calls])
    return [_scope_digest(functions, outside), bodies] if bodies else None
