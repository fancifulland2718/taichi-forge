"""Shared typed function boundaries for package builds and JIT compilation."""

import ast
import builtins
import copy
import inspect
from types import ModuleType


def _global_callable(source, target):
    base = target.value if isinstance(target, ast.Attribute) else target
    if not isinstance(base, ast.Name) or base.id in source.func.__code__.co_varnames + source.func.__code__.co_cellvars:
        return None
    obj = source._definition.scope().get(base.id, vars(builtins).get(base.id))
    if isinstance(target, ast.Attribute):
        # Inspect imported modules without evaluating descriptors on user objects.
        obj = vars(obj).get(target.attr) if isinstance(obj, ModuleType) else None
    return obj


def resolves_tensor_constructor(source, value):
    from taichi_forge.lang.matrix import Matrix, Vector

    constructor = _global_callable(source, value.func) if isinstance(value, ast.Call) else None
    return constructor is Matrix or constructor is Vector


def _parameter_bound(source, value, parameters, statements=()):
    """Trace arithmetic and resolved bounds back to all incoming value parameters."""
    from taichi_forge.lang.ast._inline_ir import BOUND_FUNCTIONS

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
                target = _global_callable(source, node.func)
                if not any(target is op for op in BOUND_FUNCTIONS):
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


def _numeric_return_expression(source, tree, value):
    """A numerical operation on value parameters can keep its own result ABI."""
    from taichi_forge.lang import ops
    from taichi_forge.types import primitive_types

    if isinstance(value, ast.Call):
        callee = _global_callable(source, value.func)
        # An explicit DSL cast produces a typed value even if its operand was
        # computed earlier in the function. Compile that expression to learn its dtype.
        return callee is ops.cast or id(callee) in primitive_types.type_ids
    elif not isinstance(value, (ast.BinOp, ast.UnaryOp)):
        return False
    # A single arithmetic expression on value parameters is also a device
    # value. Keep wholly Python results and sequence arithmetic available for static use.
    body = tree.body[0].body
    if len(body) > 1 and not (len(body) == 2 and ast.get_docstring(tree.body[0]) is not None):
        return False
    parameters = {arg.name for arg in source.arguments}
    terms = tuple(ast.walk(value))
    return (any(isinstance(n, ast.Name) and n.id in parameters for n in terms)
            and all(isinstance(n, (ast.BinOp, ast.UnaryOp, ast.operator, ast.unaryop,
                                   ast.Constant, ast.Name, ast.Load)) for n in terms))


def _fresh_tensor_return(source, tree, value):
    body = tree.body[0].body
    # A straight-line value helper returning a tensor literal owns its result.
    # Keep arbitrary calls (including recursion) on their normal inline path.
    if not isinstance(value, ast.Call) or len(value.args) != 1:
        return False
    literal = value.args[0]
    if not isinstance(literal, (ast.List, ast.Tuple)) or not literal.elts:
        return False
    if any(isinstance(row, (ast.Tuple, ast.List)) and not row.elts for row in literal.elts):
        return False
    for stmt in body[:-1]:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
        if not isinstance(stmt, ast.Assign) or any(
                isinstance(node, (ast.Attribute, ast.Subscript))
                for target in stmt.targets for node in ast.walk(target)):
            return False
    if not resolves_tensor_constructor(source, value):
        return False
    if any(isinstance(node, ast.Call) and node is not value for stmt in body for node in ast.walk(stmt)):
        from taichi_forge_build._kernel_edits import independent_value_body

        return independent_value_body(source, tree, tensor_constructor=True)
    return True


def outlined_function(source, arguments, returns, *, infer_value=False, copy_values=True):
    """Create a private typed callable for library capture or independent AOT compilation."""
    from taichi_forge.lang.kernel_impl import Func, TaichiCallableTemplateMapper

    function = copy.copy(source)
    function.func_id = Func.function_counter
    Func.function_counter += 1
    function.arguments = arguments
    function.return_type = returns
    function._infer_value_return = infer_value
    function.is_real_function = True
    function._copy_value_arguments = copy_values
    function.compiled = None
    function.taichi_functions = {}
    function._compiled_program = None
    function._real_function_cache_variants = {}
    function._next_real_function_variant_id = 0
    function.mapper = TaichiCallableTemplateMapper(function.arguments, function.template_slot_locations)
    return function


class FunctionBodies:
    """Share the unlowered helper tree between dependency and ABI analysis."""

    def __init__(self):
        self._facts = {}

    def get(self, source):
        if source not in self._facts:
            from taichi_forge.lang.ast._inline_ir import FunctionBody

            tree, _ = source._definition.acquire(cache=True)
            self._facts[source] = FunctionBody(tree)
        return self._facts[source]

    def clear(self):
        self._facts.clear()


class FunctionLibrary:
    # A consumer that lowers typed array references can retain the descriptor
    # across a helper call. Native LLVM calls use their ordinary expanded ABI.
    array_descriptor_arguments = False
    infer_value_returns = False

    def __init__(self):
        self.functions = {}
        self._function_variants = {}
        self._function_templates = {}
        self._bodies = FunctionBodies()
        self.function_library = False
        self.thread_local_call = False
        self.allow_spirv = False

    def _function_template(self, source):
        if source not in self._function_templates:
            facts = self._bodies.get(source)
            tree = facts.tree
            returns = facts.returns
            projection = ()
            numeric_expression = False
            parameter_expression = False
            tensor_constructor = False
            supported = not facts.requires_task
            if source.return_type is None and any(node.value is not None for node in returns):
                body = tree.body[0].body
                value = returns[0].value
                values = value.elts if isinstance(value, ast.Tuple) else [value]
                parameters = {arg.name: i for i, arg in enumerate(source.arguments)}
                if supported and self.infer_value_returns and len(returns) == 1 and returns[0] is body[-1]:
                    tensor_constructor = _fresh_tensor_return(source, tree, value)
                    if not tensor_constructor:
                        if isinstance(value, (ast.Name, ast.Call, ast.BinOp, ast.UnaryOp)):
                            parameter_expression = _parameter_bound(source, value, parameters.keys(), body[:-1])
                        numeric_expression = parameter_expression or _numeric_return_expression(source, tree, value)
                origins = parameters.copy()
                # A leading "result = operand" declares a DSL local of the
                # operand's type, including its tensor shape and precision.
                # Stop at other statements: a later assignment can update an
                # already declared local of a different type.
                if not all(isinstance(node, ast.Name) and node.id in origins for node in values):
                    for statement in body:
                        if (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
                                and isinstance(statement.value.value, str)):
                            continue
                        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
                            break
                        target, operand = statement.targets[0], statement.value
                        if not (isinstance(target, ast.Name) and target.id not in origins
                                and isinstance(operand, ast.Name) and operand.id in parameters):
                            break
                        origins[target.id] = parameters[operand.id]
                supported = (
                    supported
                    and len(returns) == 1
                    and returns[0] is body[-1]
                    and (not isinstance(value, ast.Tuple) or len(values) > 1)
                    and all(isinstance(node, ast.Name) and node.id in origins for node in values)
                )
                if supported:
                    from taichi_forge.lang import ops
                    from taichi_forge.lang.ast._inline_ir import BOUND_FUNCTIONS
                    from taichi_forge.lang.ast.symbol_resolver import ASTResolver

                    projection = tuple(origins[node.id] for node in values)
                    # Static assignment/iteration can replace a parameter's
                    # local value with a Python object. Do not change that ABI.
                    names = {node.id for node in values}
                    scope = source._definition.scope()
                    local_names = parameters.keys() | facts.stores.keys()
                    scope = {name: value for name, value in scope.items() if name not in local_names}
                    for node in ast.walk(tree):
                        targets = (
                            node.targets
                            if isinstance(node, ast.Assign)
                            else ([node.target] if isinstance(node, (ast.AnnAssign, ast.For)) else [])
                        )
                        if any(
                            isinstance(item, ast.Name) and item.id in names
                            for target in targets
                            for item in ast.walk(target)
                        ):
                            expression = node.iter if isinstance(node, ast.For) else node.value
                            if isinstance(node, (ast.For, ast.AnnAssign)) or (
                                isinstance(expression, ast.Call)
                                and not any(
                                    ASTResolver.resolve_to(expression.func, allowed, scope)
                                    for allowed in (*BOUND_FUNCTIONS, ops.cast)
                                )
                            ):
                                supported = False
            serial_value = False
            if self.infer_value_returns and (supported or tensor_constructor or numeric_expression):
                from taichi_forge_build._kernel_edits import independent_value_body

                serial_value = independent_value_body(source, tree, tensor_constructor=tensor_constructor)
            # A direct parameter projection already has an exact return ABI.
            infer_value = tensor_constructor or (numeric_expression and serial_value and not projection)
            self._function_templates[source] = (
                supported or infer_value, projection, infer_value, serial_value, parameter_expression
            )
        return self._function_templates[source]

    def library_function(self, source, args, *, dependencies=None, analysis=None):
        """Retain typed device boundaries without mutating JIT definitions.

        Infer value parameters from DSL operands, never from a model sample.
        A terminal projection retains its parameter types. A portable package
        may also infer a value return from the lowered DSL expression.
        """
        if not self.function_library or not (self.thread_local_call or self.infer_value_returns):
            return None
        supported, projection, infer_value, serial_value, parameter_expression = self._function_template(source)
        if not supported or not self.thread_local_call and not serial_value:
            return None

        from taichi_forge.lang._local_tensor import ModelTensor, is_model_value
        from taichi_forge.lang.any_array import AnyArray
        from taichi_forge.lang.expr import Expr
        from taichi_forge.lang.kernel_arguments import KernelArgument
        from taichi_forge.lang.matrix import Matrix, MatrixType, VectorType
        from taichi_forge.lang.simt.block import SharedArray
        from taichi_forge.lang.struct import Struct
        from taichi_forge.types import primitive_types
        from taichi_forge.types.annotations import template

        def caller_owned_template(value):
            pending, visited = [value], set()
            while pending:
                item = pending.pop()
                if isinstance(item, (AnyArray, SharedArray, Expr, Matrix, Struct, ModelTensor)):
                    return True
                if isinstance(item, (tuple, list, dict)) and id(item) not in visited:
                    visited.add(id(item))
                    pending.extend(item)
                    if isinstance(item, dict):
                        pending.extend(item.values())
            return False

        arguments = list(source.arguments)
        signature = []
        for index, (argument, value) in enumerate(zip(arguments, args)):
            if isinstance(argument.annotation, template) and caller_owned_template(value):
                # Templates have no callee ABI slot. These operands refer to
                # caller IR, local allocations or array argument indices,
                # unlike resources recaptured through an owner. In particular,
                # copying a local template would lose its reference semantics.
                # Containers do not change that ownership: e.g. a resource
                # and caller loop indices packed in a visibility tuple.
                # Keep ordinary inline lowering until it can be rebound.
                return None
            if argument.annotation is not inspect.Parameter.empty:
                continue
            # Model extents carry provenance used by type/resource construction;
            # retain the existing inline path instead of discarding it here.
            if is_model_value(value) or not (isinstance(value, Expr) or type(value) in (int, float, bool)):
                return None
            value = Expr(value)
            if value.is_struct():
                return None
            dtype = value.element_type()
            if dtype not in primitive_types.all_types:
                return None
            dtype = next(item for item in primitive_types.all_types if item == dtype)
            shape = tuple(value.get_shape()) if value.is_tensor() else ()
            if len(shape) > 2:
                return None
            annotation = (
                VectorType(shape[0], dtype)
                if len(shape) == 1
                else MatrixType(shape[0], shape[1], 2, dtype) if shape else dtype
            )
            arguments[index] = KernelArgument(annotation, argument.name, argument.default)
            signature.append((index, str(dtype), shape))
        if not source._can_auto_promote(arguments, allow_spirv=self.allow_spirv):
            return None
        if (infer_value or not self.thread_local_call) and any(
                id(arg.annotation) not in primitive_types.type_ids and not isinstance(arg.annotation, MatrixType)
                for arg in arguments):
            return None
        # A pure value helper has no loop or task-local resources. A serial
        # device call may use the same outlined ABI as a parallel caller.
        if infer_value and all(type(arg) in (int, float, bool) for arg in args):
            # Inline lowering copies every unannotated float into a DSL
            # local at default_fp. Arithmetic on those locals therefore has
            # the same typed operands even if all arguments are literals.
            # Preserve static results, annotated conversions and integer extents.
            if not args or len(signature) != len(args) or not all(type(arg) is float for arg in args):
                return None
            if not parameter_expression:
                return None
        elif not self.thread_local_call and not any(isinstance(arg, Expr) for arg in args):
            return None
        returns = source.return_type
        if projection:
            returns = tuple(arguments[index].annotation for index in projection)
            if any(
                id(dtype) not in primitive_types.type_ids and not isinstance(dtype, MatrixType) for dtype in returns
            ):
                return None
        if self.allow_spirv:
            from taichi_forge.lang import impl
            from taichi_forge._lib import core

            if impl.default_cfg().arch == core.Arch.vulkan:
                from taichi_forge.types.ndarray_type import NdarrayType

                parameter_types = (MatrixType, template)
                if self.array_descriptor_arguments:
                    parameter_types += (NdarrayType,)
                if (
                    (not returns and not self.array_descriptor_arguments)
                    or any(
                        id(dtype) not in primitive_types.type_ids and not isinstance(dtype, MatrixType)
                        for dtype in returns or ()
                    )
                    or any(
                        id(arg.annotation) not in primitive_types.type_ids
                        and not isinstance(arg.annotation, parameter_types)
                        for arg in arguments
                    )
                ):
                    return None
        identity = (source, tuple(signature)) if signature or projection else source
        # Prove transitive captures only after establishing a callable ABI.
        # A template pointing into caller IR must expand at that call site.
        if analysis is not None:
            dependencies = analysis.dependencies(source, args)
            if dependencies is None:
                return None
        if dependencies is not None:
            identity = (identity, dependencies)
        if identity not in self._function_variants:
            function = outlined_function(source, arguments, returns, infer_value=infer_value)
            self._function_variants[identity] = function
            # The lifetime inventory keeps callable keys, including when a
            # source has several inferred value ABIs in the same transaction.
            self.functions[function if signature or projection or dependencies is not None else source] = function
        return self._function_variants[identity]
