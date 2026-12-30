import ast
import collections.abc
import copy
import functools
import itertools
import operator
import os
import re
import warnings
from collections import ChainMap
import inspect
import math
from contextlib import nullcontext
from types import ModuleType

import numpy as np
from taichi_forge._lib import core as _ti_core
from taichi_forge.lang import _ndarray, any_array, expr, impl, kernel_arguments, matrix
from taichi_forge.geometry._mesh import native as mesh
from taichi_forge.lang import ops as ti_ops
from taichi_forge.lang._ndrange import _Ndrange, ndrange
from taichi_forge.lang._local_tensor import LocalTensor, field_iteration_scope, is_model_value, iteration_scope
from taichi_forge.lang.argpack import ArgPackType
from taichi_forge.lang.ast.ast_transformer_utils import Builder, LoopStatus, ReturnStatus
from taichi_forge.lang.ast.symbol_resolver import ASTResolver
from taichi_forge_build._scalar_ops import SCALAR_OPS
from taichi_forge.lang.ast._uniform_schedule import (
    _bound, scalar_statement, snapshot_schedule_arguments, terminal_value_branch, uniform_range_schedule,
)
from taichi_forge.lang.exception import (
    _UnsupportedValueReturn,
    TaichiIndexError,
    TaichiSyntaxError,
    TaichiTypeError,
    TaichiCompilationError,
    handle_exception_from_cpp,
)
from taichi_forge.lang.expr import Expr, make_expr_group
from taichi_forge.lang.exception import TaichiRuntimeTypeError
from taichi_forge.lang.field import Field
from taichi_forge.lang.matrix import Matrix, MatrixType, Vector
from taichi_forge.lang.snode import append, deactivate, length
from taichi_forge.lang.struct import Struct, StructType
from taichi_forge.lang.util import is_taichi_class, to_taichi_type
from taichi_forge.types import annotations, ndarray_type, primitive_types, ray_type, texture_type
from taichi_forge.types.utils import is_integral

# Taichi requires Python >= 3.10, so ast.unparse is always available.
from ast import unparse


def reshape_list(flat_list, target_shape):
    if len(target_shape) < 2:
        return flat_list

    curr_list = []
    dim = target_shape[-1]
    for i, elem in enumerate(flat_list):
        if i % dim == 0:
            curr_list.append([])
        curr_list[-1].append(elem)

    return reshape_list(curr_list, target_shape[:-1])


def boundary_type_cast_warning(expression):
    expr_dtype = expression.ptr.get_rvalue_type()
    if not is_integral(expr_dtype) or expr_dtype in [
        primitive_types.i64,
        primitive_types.u64,
        primitive_types.u32,
    ]:
        warnings.warn(
            f"Casting range_for boundary values from {expr_dtype} to i32, which may cause numerical issues",
            Warning,
        )


class ASTTransformer(Builder):
    @staticmethod
    def build_Name(ctx, node):
        lexical, value = False, None
        if ctx.deployment is not None and not ctx.is_var_declared(node.id):
            lexical, value = ctx.deployment.lexical_name(ctx, node)
            if not lexical:
                ctx.deployment.check_name(ctx, node)
        node.ptr = value if lexical else ctx.get_var_by_name(node.id)
        if ctx.deployment is not None:
            node.ptr = ctx.deployment.resolve_template(ctx, node.ptr)
        if isinstance(node, (ast.stmt, ast.expr)) and isinstance(node.ptr, Expr):
            node.ptr.dbg_info = _ti_core.DebugInfo(ctx.get_pos_info(node))
            node.ptr.ptr.set_dbg_info(node.ptr.dbg_info)
        return node.ptr

    @staticmethod
    def build_AnnAssign(ctx, node):
        build_stmt(ctx, node.value)
        build_stmt(ctx, node.annotation)

        is_static_assign = isinstance(node.value, ast.Call) and node.value.func.ptr is impl.static

        node.ptr = ASTTransformer.build_assign_annotated(
            ctx, node.target, node.value.ptr, is_static_assign, node.annotation.ptr
        )
        return node.ptr

    @staticmethod
    def build_assign_annotated(ctx, target, value, is_static_assign, annotation):
        """Build an annotated assignment like this: target: annotation = value.

        Args:
           ctx (ast_builder_utils.BuilderContext): The builder context.
           target (ast.Name): A variable name. `target.id` holds the name as
           a string.
           annotation: A type we hope to assign to the target
           value: A node representing the value.
           is_static_assign: A boolean value indicating whether this is a static assignment
        """
        is_local = isinstance(target, ast.Name)
        if is_local and target.id in ctx.kernel_args:
            raise TaichiSyntaxError(
                f'Kernel argument "{target.id}" is immutable in the kernel. '
                f"If you want to change its value, please create a new variable."
            )
        anno = impl.expr_init(annotation)
        if is_static_assign:
            raise TaichiSyntaxError("Static assign cannot be used on annotated assignment")
        if is_local and not ctx.is_var_declared(target.id):
            var = ti_ops.cast(value, anno)
            var = impl.expr_init(var)
            ctx.create_variable(target.id, var)
        else:
            var = build_stmt(ctx, target)
            if var.ptr.get_rvalue_type() != anno:
                raise TaichiSyntaxError("Static assign cannot have type overloading")
            var._assign(value)
        return var

    @staticmethod
    def build_Assign(ctx, node):
        build_stmt(ctx, node.value)
        is_static_assign = isinstance(node.value, ast.Call) and node.value.func.ptr is impl.static

        # Keep all generated assign statements and compose single one at last.
        # The variable is introduced to support chained assignments.
        # Ref https://github.com/taichi-dev/taichi/issues/2659.
        values = node.value.ptr if is_static_assign or isinstance(node.value.ptr, LocalTensor) else impl.expr_init(node.value.ptr)

        for node_target in node.targets:
            ASTTransformer.build_assign_unpack(ctx, node_target, values, is_static_assign)
        return None

    @staticmethod
    def build_assign_unpack(ctx, node_target, values, is_static_assign):
        """Build the unpack assignments like this: (target1, target2) = (value1, value2).
        The function should be called only if the node target is a tuple.

        Args:
            ctx (ast_builder_utils.BuilderContext): The builder context.
            node_target (ast.Tuple): A list or tuple object. `node_target.elts` holds a
            list of nodes representing the elements.
            values: A node/list representing the values.
            is_static_assign: A boolean value indicating whether this is a static assignment
        """
        if not isinstance(node_target, ast.Tuple):
            return ASTTransformer.build_assign_basic(ctx, node_target, values, is_static_assign)
        targets = node_target.elts

        if isinstance(values, matrix.Matrix):
            if not values.m == 1:
                raise ValueError("Matrices with more than one columns cannot be unpacked")
            values = values.entries

        # Unpack: a, b, c = ti.Vector([1., 2., 3.])
        if isinstance(values, impl.Expr) and values.ptr.is_tensor():
            if len(values.get_shape()) > 1:
                raise ValueError("Matrices with more than one columns cannot be unpacked")

            values = ctx.ast_builder.expand_exprs([values.ptr])
            if len(values) == 1:
                values = values[0]

        if isinstance(values, impl.Expr) and values.ptr.is_struct():
            values = ctx.ast_builder.expand_exprs([values.ptr])
            if len(values) == 1:
                values = values[0]

        if not isinstance(values, collections.abc.Sequence):
            raise TaichiSyntaxError(f"Cannot unpack type: {type(values)}")

        if len(values) != len(targets):
            raise TaichiSyntaxError("The number of targets is not equal to value length")

        for i, target in enumerate(targets):
            ASTTransformer.build_assign_basic(ctx, target, values[i], is_static_assign)

        return None

    @staticmethod
    def build_assign_basic(ctx, target, value, is_static_assign):
        """Build basic assignment like this: target = value.

        Args:
           ctx (ast_builder_utils.BuilderContext): The builder context.
           target (ast.Name): A variable name. `target.id` holds the name as
           a string.
           value: A node representing the value.
           is_static_assign: A boolean value indicating whether this is a static assignment
        """
        is_local = isinstance(target, ast.Name)
        if is_local and target.id in ctx.kernel_args:
            raise TaichiSyntaxError(
                f'Kernel argument "{target.id}" is immutable in the kernel. '
                f"If you want to change its value, please create a new variable."
            )
        if is_static_assign:
            if not is_local:
                raise TaichiSyntaxError("Static assign cannot be used on elements in arrays")
            ctx.create_variable(target.id, value)
            var = value
        elif is_local and not ctx.is_var_declared(target.id):
            var = impl.expr_init(value)
            ctx.create_variable(target.id, var)
        else:
            var = build_stmt(ctx, target)
            if (var is None and is_local and target.id in getattr(ctx, "absent_arguments", ())
                    and not ctx.is_in_non_static_control_flow()):
                # Bind the original argument scope, not the temporary scope
                # of "if ti.static(arg is None)". Later writes use _assign.
                var = impl.expr_init(value)
                ctx.absent_arguments[target.id] = var
                return var
            try:
                var._assign(value)
            except AttributeError:
                raise TaichiSyntaxError(
                    f"Variable '{unparse(target).strip()}' cannot be assigned. Maybe it is not a Taichi object?"
                )
        return var

    @staticmethod
    def build_NamedExpr(ctx, node):
        build_stmt(ctx, node.value)
        is_static_assign = isinstance(node.value, ast.Call) and node.value.func.ptr is impl.static
        node.ptr = ASTTransformer.build_assign_basic(ctx, node.target, node.value.ptr, is_static_assign)
        return node.ptr

    @staticmethod
    def is_tuple(node):
        if isinstance(node, ast.Tuple):
            return True
        if isinstance(node, ast.Index) and isinstance(node.value.ptr, tuple):
            return True
        if isinstance(node.ptr, tuple):
            return True
        return False

    @staticmethod
    def build_Subscript(ctx, node):
        build_stmt(ctx, node.value)
        build_stmt(ctx, node.slice)
        if not ASTTransformer.is_tuple(node.slice):
            node.slice.ptr = [node.slice.ptr]
        value = node.value.ptr
        if ctx.deployment is not None:
            selected, member = ctx.deployment.owner_sequence_subscript(ctx, value, node.slice.ptr)
            if selected:
                node.ptr = member
                return node.ptr
            value = ctx.deployment.field_operand(ctx, value)
        node.ptr = impl.subscript(ctx.ast_builder, value, *node.slice.ptr)
        if ctx.deployment is not None:
            node.ptr = ctx.deployment.resolve_template(ctx, node.ptr)
        return node.ptr

    @staticmethod
    def build_Slice(ctx, node):
        if node.lower is not None:
            build_stmt(ctx, node.lower)
        if node.upper is not None:
            build_stmt(ctx, node.upper)
        if node.step is not None:
            build_stmt(ctx, node.step)

        node.ptr = slice(
            node.lower.ptr if node.lower else None,
            node.upper.ptr if node.upper else None,
            node.step.ptr if node.step else None,
        )
        return node.ptr

    @staticmethod
    def build_ExtSlice(ctx, node):
        build_stmts(ctx, node.dims)
        node.ptr = tuple(dim.ptr for dim in node.dims)
        return node.ptr

    @staticmethod
    def build_Tuple(ctx, node):
        build_stmts(ctx, node.elts)
        node.ptr = tuple(elt.ptr for elt in node.elts)
        return node.ptr

    @staticmethod
    def build_List(ctx, node):
        build_stmts(ctx, node.elts)
        node.ptr = [elt.ptr for elt in node.elts]
        return node.ptr

    @staticmethod
    def build_Dict(ctx, node):
        dic = {}
        for key, value in zip(node.keys, node.values):
            if key is None:
                dic.update(build_stmt(ctx, value))
            else:
                dic[build_stmt(ctx, key)] = build_stmt(ctx, value)
        node.ptr = dic
        return node.ptr

    @staticmethod
    def process_listcomp(ctx, node, result):
        result.append(build_stmt(ctx, node.elt))

    @staticmethod
    def process_dictcomp(ctx, node, result):
        key = build_stmt(ctx, node.key)
        value = build_stmt(ctx, node.value)
        result[key] = value

    @staticmethod
    def process_generators(ctx, node, now_comp, func, result):
        if now_comp >= len(node.generators):
            return func(ctx, node, result)
        with ctx.static_scope_guard():
            _iter = build_stmt(ctx, node.generators[now_comp].iter)

        if isinstance(_iter, impl.Expr) and _iter.ptr.is_tensor():
            shape = _iter.ptr.get_shape()
            flattened = [Expr(x) for x in ctx.ast_builder.expand_exprs([_iter.ptr])]
            _iter = reshape_list(flattened, shape)

        for value in _iter:
            with ctx.variable_scope_guard():
                ASTTransformer.build_assign_unpack(ctx, node.generators[now_comp].target, value, True)
                with ctx.static_scope_guard():
                    build_stmts(ctx, node.generators[now_comp].ifs)
                ASTTransformer.process_ifs(ctx, node, now_comp, 0, func, result)
        return None

    @staticmethod
    def process_ifs(ctx, node, now_comp, now_if, func, result):
        if now_if >= len(node.generators[now_comp].ifs):
            return ASTTransformer.process_generators(ctx, node, now_comp + 1, func, result)
        cond = node.generators[now_comp].ifs[now_if].ptr
        if cond:
            ASTTransformer.process_ifs(ctx, node, now_comp, now_if + 1, func, result)

        return None

    @staticmethod
    def build_ListComp(ctx, node):
        result = []
        ASTTransformer.process_generators(ctx, node, 0, ASTTransformer.process_listcomp, result)
        node.ptr = result
        return node.ptr

    @staticmethod
    def build_DictComp(ctx, node):
        result = {}
        ASTTransformer.process_generators(ctx, node, 0, ASTTransformer.process_dictcomp, result)
        node.ptr = result
        return node.ptr

    @staticmethod
    def build_Index(ctx, node):
        node.ptr = build_stmt(ctx, node.value)
        return node.ptr

    @staticmethod
    def build_Constant(ctx, node):
        node.ptr = node.value
        return node.ptr

    @staticmethod
    def build_Num(ctx, node):
        node.ptr = node.n
        return node.ptr

    @staticmethod
    def build_Str(ctx, node):
        node.ptr = node.s
        return node.ptr

    @staticmethod
    def build_Bytes(ctx, node):
        node.ptr = node.s
        return node.ptr

    @staticmethod
    def build_NameConstant(ctx, node):
        node.ptr = node.value
        return node.ptr

    @staticmethod
    def build_keyword(ctx, node):
        build_stmt(ctx, node.value)
        if node.arg is None:
            node.ptr = node.value.ptr
        else:
            node.ptr = {node.arg: node.value.ptr}
        return node.ptr

    @staticmethod
    def build_Starred(ctx, node):
        node.ptr = build_stmt(ctx, node.value)
        return node.ptr

    @staticmethod
    def build_FormattedValue(ctx, node):
        node.ptr = build_stmt(ctx, node.value)
        if node.format_spec is None or len(node.format_spec.values) == 0:
            return node.ptr
        values = node.format_spec.values
        assert len(values) == 1
        format_str = values[0].value
        assert format_str is not None
        # distinguished from normal list
        return ["__ti_fmt_value__", node.ptr, format_str]

    @staticmethod
    def build_JoinedStr(ctx, node):
        str_spec = ""
        args = []
        for sub_node in node.values:
            if isinstance(sub_node, ast.FormattedValue):
                str_spec += "{}"
                args.append(build_stmt(ctx, sub_node))
            elif isinstance(sub_node, ast.Constant):
                str_spec += sub_node.value
            else:
                raise TaichiSyntaxError("Invalid value for fstring.")

        args.insert(0, str_spec)
        node.ptr = impl.ti_format(*args)
        return node.ptr

    @staticmethod
    def build_call_if_is_builtin(ctx, node, args, keywords):
        from taichi_forge.lang import matrix_ops  # pylint: disable=C0415

        func = node.func.ptr
        replace_func = {
            id(print): impl.ti_print,
            id(min): ti_ops.min,
            id(max): ti_ops.max,
            id(int): impl.ti_int,
            id(bool): impl.ti_bool,
            id(float): impl.ti_float,
            id(any): matrix_ops.any,
            id(all): matrix_ops.all,
            id(abs): abs,
            id(pow): pow,
            id(operator.matmul): matrix_ops.matmul,
        }

        # Builtin 'len' function on Matrix Expr
        if id(func) == id(len) and len(args) == 1:
            if isinstance(args[0], Expr) and args[0].ptr.is_tensor():
                node.ptr = args[0].get_shape()[0]
                return True

        if id(func) in replace_func:
            node.ptr = replace_func[id(func)](*args, **keywords)
            return True
        return False

    @staticmethod
    def build_call_if_is_type(ctx, node, args, keywords):
        func = node.func.ptr
        if id(func) in primitive_types.type_ids:
            if len(args) != 1 or keywords:
                raise TaichiSyntaxError("A primitive type can only decorate a single expression.")
            if is_taichi_class(args[0]):
                raise TaichiSyntaxError("A primitive type cannot decorate an expression with a compound type.")

            if isinstance(args[0], expr.Expr):
                if args[0].ptr.is_tensor():
                    raise TaichiSyntaxError("A primitive type cannot decorate an expression with a compound type.")
                node.ptr = ti_ops.cast(args[0], func)
            else:
                node.ptr = expr.Expr(args[0], dtype=func)
            return True
        return False

    @staticmethod
    def is_external_func(ctx, func) -> bool:
        if ctx.is_in_static_scope():  # allow external function in static scope
            return False
        if hasattr(func, "_is_taichi_function") or hasattr(func, "_is_wrapped_kernel"):  # taichi func/kernel
            return False
        if hasattr(func, "__module__") and func.__module__ and func.__module__.startswith("taichi_forge."):
            return False
        return True

    @staticmethod
    def warn_if_is_external_func(ctx, node):
        func = node.func.ptr
        if not ASTTransformer.is_external_func(ctx, func):
            return
        name = unparse(node.func).strip()
        warnings.warn_explicit(
            f"\x1b[38;5;226m"  # Yellow
            f'Calling non-taichi function "{name}". '
            f"Scope inside the function is not processed by the Taichi AST transformer. "
            f"The function may not work as expected. Proceed with caution! "
            f"Maybe you can consider turning it into a @ti.func?"
            f"\x1b[0m",  # Reset
            SyntaxWarning,
            ctx.file,
            node.lineno + ctx.lineno_offset,
            module="taichi_forge",
        )

    @staticmethod
    # Parses a formatted string and extracts format specifiers from it, along with positional and keyword arguments.
    # This function produces a canonicalized formatted string that includes solely empty replacement fields, e.g. 'qwerty {} {} {} {} {}'.
    # Note that the arguments can be used multiple times in the string.
    # e.g.:
    # origin input: 'qwerty {1} {} {1:.3f} {k:.4f} {k:}'.format(1.0, 2.0, k=k)
    # raw_string: 'qwerty {1} {} {1:.3f} {k:.4f} {k:}'
    # raw_args: [1.0, 2.0]
    # raw_keywords: {'k': <ti.Expr>}
    # return value: ['qwerty {} {} {} {} {}', 2.0, 1.0, ['__ti_fmt_value__', 2.0, '.3f'], ['__ti_fmt_value__', <ti.Expr>, '.4f'], <ti.Expr>]
    def canonicalize_formatted_string(raw_string, *raw_args, **raw_keywords):
        raw_brackets = re.findall(r"{(.*?)}", raw_string)
        brackets = []
        unnamed = 0
        for bracket in raw_brackets:
            item, spec = bracket.split(":") if ":" in bracket else (bracket, None)
            if item.isdigit():
                item = int(item)
            # handle unnamed positional args
            if item == "":
                item = unnamed
                unnamed += 1
            # handle empty spec
            if spec == "":
                spec = None
            brackets.append((item, spec))

        # check for errors in the arguments
        max_args_index = max([t[0] for t in brackets if isinstance(t[0], int)], default=-1)
        if max_args_index + 1 != len(raw_args):
            raise TaichiSyntaxError(
                f"Expected {max_args_index + 1} positional argument(s), but received {len(raw_args)} instead."
            )
        brackets_keywords = [t[0] for t in brackets if isinstance(t[0], str)]
        for item in brackets_keywords:
            if item not in raw_keywords:
                raise TaichiSyntaxError(f"Keyword '{item}' not found.")
        for item in raw_keywords:
            if item not in brackets_keywords:
                raise TaichiSyntaxError(f"Keyword '{item}' not used.")

        # reorganize the arguments based on their positions, keywords, and format specifiers
        args = []
        for item, spec in brackets:
            new_arg = raw_args[item] if isinstance(item, int) else raw_keywords[item]
            if spec is not None:
                args.append(["__ti_fmt_value__", new_arg, spec])
            else:
                args.append(new_arg)
        # put the formatted string as the first argument to make ti.format() happy
        args.insert(0, re.sub(r"{.*?}", "{}", raw_string))
        return args

    @staticmethod
    def build_Call(ctx, node):
        if ASTTransformer.get_decorator(ctx, node) in ["static", "static_assert"]:
            with ctx.static_scope_guard():
                build_stmt(ctx, node.func)
                build_stmts(ctx, node.args)
                build_stmts(ctx, node.keywords)
        else:
            build_stmt(ctx, node.func)
            build_stmts(ctx, node.args)
            build_stmts(ctx, node.keywords)

        args = []
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                arg_list = arg.ptr
                if isinstance(arg_list, Expr) and arg_list.is_tensor():
                    # Expand Expr with Matrix-type return into list of Exprs
                    arg_list = [Expr(x) for x in ctx.ast_builder.expand_exprs([arg_list.ptr])]

                for i in arg_list:
                    args.append(i)
            else:
                args.append(arg.ptr)
        keywords = dict(ChainMap(*[keyword.ptr for keyword in node.keywords]))
        func = node.func.ptr
        if ctx.deployment is not None:
            if func is impl.static:
                from taichi_forge.aot._component import _FieldReference, _OptionalArrayReference

                args = [ctx.deployment.static_operand(ctx, arg) for arg in args]
                if (
                    len(args) == 1
                    and not keywords
                    and (is_model_value(args[0]) or isinstance(args[0], (_FieldReference, _OptionalArrayReference)))
                ):
                    node.ptr = args[0]
                    return node.ptr
            if func is range and ctx.is_in_static_scope() and any(is_model_value(arg) for arg in args):
                if keywords or len(args) not in (1, 2) or not all(
                    isinstance(arg, (int, np.integer)) or is_model_value(arg) for arg in args
                ):
                    raise TaichiCompilationError("Model-sized static range requires immutable integer begin/end")
                node.ptr = _Ndrange((0, args[0]) if len(args) == 1 else tuple(args))
                return node.ptr
            if (func is functools.reduce and ctx.is_in_static_scope()
                    and len(args) == 3 and not keywords and args[0] is getattr):
                node.ptr = ctx.deployment.resource_path(ctx, args[2], args[1])
                return node.ptr
            if func is getattr or func is hasattr:
                node.ptr = ctx.deployment.named_attribute(ctx, args, keywords, presence=func is hasattr)
                return node.ptr
            if func is isinstance:
                node.ptr = ctx.deployment.field_type_check(args, keywords)
                return node.ptr
            if func is impl.static_assert and ctx.deployment.prepare_assertion(*args, **keywords):
                node.ptr = None
                return None
            ctx.deployment.check_call(func, ctx=ctx, args=args, keywords=keywords)

        if id(func) in [id(print), id(impl.ti_print)]:
            ctx.func.has_print = True

        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value.ptr, str) and node.func.attr == "format":
            raw_string = node.func.value.ptr
            args = ASTTransformer.canonicalize_formatted_string(raw_string, *args, **keywords)
            node.ptr = impl.ti_format(*args)
            return node.ptr

        if id(func) == id(Matrix) or id(func) == id(Vector):
            node.ptr = matrix.make_matrix(*args, **keywords)
            return node.ptr

        if ASTTransformer.build_call_if_is_builtin(ctx, node, args, keywords):
            return node.ptr

        if ASTTransformer.build_call_if_is_type(ctx, node, args, keywords):
            return node.ptr

        compilation = getattr(ctx.deployment.kernel, "_package_compilation", None) if ctx.deployment else None
        if compilation is None:
            compilation = getattr(impl.get_runtime().current_kernel, '_jit_function_library', None)
        library = compilation is not None and compilation.function_library
        previous = compilation.thread_local_call if library else False
        if library:
            # Keep this state on the existing AST call frame. Deep inline
            # helpers must not acquire another Python call/contextmanager frame
            # merely to decide whether a device-function boundary is legal.
            compilation.thread_local_call = previous or ctx.is_real_function or any(
                not scope.is_static for scope in ctx.loop_scopes
            )
        try:
            if hasattr(node.func, "caller"):
                node.ptr = func(node.func.caller, *args, **keywords)
                return node.ptr
            ASTTransformer.warn_if_is_external_func(ctx, node)
            try:
                node.ptr = func(*args, **keywords)
            except TypeError as e:
                module = inspect.getmodule(func)
                error_msg = re.sub(r"\bExpr\b", "Taichi Expression", str(e))
                msg = f"TypeError when calling `{func.__name__}`: {error_msg}."
                if ASTTransformer.is_external_func(ctx, node.func.ptr):
                    args_has_expr = any([isinstance(arg, Expr) for arg in args])
                    if args_has_expr and (module == math or module == np):
                        exec_str = f"from taichi_forge import {func.__name__}"
                        try:
                            exec(exec_str, {})
                        except:
                            pass
                        else:
                            msg += f"\nDid you mean to use `ti.{func.__name__}` instead of `{module.__name__}.{func.__name__}`?"
                raise TaichiTypeError(msg)

            if getattr(func, "_is_taichi_function", False):
                ctx.func.has_print |= func.func.has_print

            return node.ptr
        finally:
            if library:
                compilation.thread_local_call = previous

    @staticmethod
    def build_FunctionDef(ctx, node):
        if ctx.visited_funcdef:
            raise TaichiSyntaxError(
                f"Function definition is not allowed in 'ti.{'kernel' if ctx.is_kernel else 'func'}'."
            )
        ctx.visited_funcdef = True

        args = node.args
        assert args.vararg is None
        assert args.kwonlyargs == []
        assert args.kw_defaults == []
        assert args.kwarg is None

        def decl_and_create_variable(
            annotation, name, arg_features, pending_argpack_members, prefix_name, arg_depth, argument_path=None
        ):
            full_name = prefix_name + "_" + name
            def origin(kind):
                return (argument_path, name, kind) if argument_path is not None else None

            if not isinstance(annotation, primitive_types.RefType):
                ctx.kernel_args.append(name)
            if isinstance(annotation, ArgPackType):
                kernel_arguments.push_argpack_arg(name, _origin=origin("argpack"))
                d = {}
                pending_members = []
                for j, (_name, anno) in enumerate(annotation.members.items()):
                    result, obj = decl_and_create_variable(
                        anno, _name, arg_features[j], pending_argpack_members, full_name, arg_depth + 1,
                        argument_path + [j] if argument_path is not None else None,
                    )
                    if not result:
                        d[_name] = None
                        pending_members.append((_name, obj))
                    else:
                        d[_name] = obj
                argpack = kernel_arguments.decl_argpack_arg(annotation, d)
                for member, declaration in pending_members:
                    pending_argpack_members.append((argpack, member, *declaration))
                return True, argpack
            if isinstance(annotation, annotations.template):
                return True, ctx.global_vars[name]
            if isinstance(annotation, annotations.sparse_matrix_builder):
                return False, (
                    kernel_arguments.decl_sparse_matrix,
                    (
                        to_taichi_type(arg_features),
                        full_name,
                    ),
                    origin("sparse_matrix_builder"),
                )
            if isinstance(annotation, ndarray_type.NdarrayType):
                byte_offset = 0
                byte_stride = 0
                logical_element_type = None
                runtime_affine = True
                if len(arg_features) >= 7 and arg_features[4] == "struct_member":
                    byte_offset = arg_features[5]
                    byte_stride = arg_features[6]
                elif len(arg_features) >= 8 and arg_features[4] == "struct_tensor_member":
                    logical_element_type = (
                        "struct_tensor_member",
                        arg_features[5],
                        arg_features[6],
                        arg_features[7],
                    )
                elif len(arg_features) >= 6 and arg_features[4] == "struct_ndarray":
                    logical_element_type = arg_features[5]
                elif len(arg_features) >= 5:
                    runtime_affine = arg_features[4] != "canonical_ndarray"
                ndarray_args = (
                    to_taichi_type(arg_features[0]),
                    arg_features[1],
                    full_name,
                    arg_features[2],
                    arg_features[3],
                    byte_offset,
                    byte_stride,
                    logical_element_type,
                    runtime_affine,
                )
                return False, (
                    kernel_arguments.decl_ndarray_arg,
                    ndarray_args,
                    origin("ndarray"),
                )
            if isinstance(annotation, texture_type.TextureType):
                return False, (kernel_arguments.decl_texture_arg, (arg_features[0], full_name), origin("texture"))
            if isinstance(annotation, texture_type.TextureCollectionType):
                return False, (
                    kernel_arguments.decl_texture_collection_arg,
                    (arg_features[0], arg_features[1], full_name),
                    origin("texture_collection"),
                )
            if isinstance(annotation, texture_type.RWTextureType):
                return False, (
                    kernel_arguments.decl_rw_texture_arg,
                    (arg_features[0], arg_features[1], arg_features[2], full_name),
                    origin("rw_texture"),
                )
            if isinstance(annotation, ray_type.AccelerationStructureType):
                return False, (
                    kernel_arguments.decl_acceleration_structure_arg,
                    (full_name,),
                    origin("acceleration_structure"),
                )
            if isinstance(annotation, MatrixType):
                return True, kernel_arguments.decl_matrix_arg(annotation, name, arg_depth, _origin=origin("value"))
            if isinstance(annotation, StructType):
                return True, kernel_arguments.decl_struct_arg(annotation, name, arg_depth, _origin=origin("value"))
            return True, kernel_arguments.decl_scalar_arg(annotation, name, arg_depth, _origin=origin("value"))

        def transform_as_kernel():
            # Treat return type
            if ctx.func.return_type is not None:
                for return_type in ctx.func.return_type:
                    kernel_arguments.decl_ret(return_type)
            impl.get_runtime().compiling_callable.finalize_rets()

            # Keep every declaration in order. Generated names need not be
            # unique across packs (or across nested underscore-separated paths).
            pending_argpack_members = []
            create_variable_later = dict()
            record_origins = any(isinstance(arg.annotation, ArgPackType) for arg in ctx.func.arguments)
            public_index = 0
            for i, arg in enumerate(args.args):
                annotation = ctx.func.arguments[i].annotation
                argument_path = None
                if not isinstance(annotation, annotations.template):
                    if record_origins:
                        argument_path = [public_index]
                    public_index += 1
                if isinstance(ctx.func.arguments[i].annotation, ArgPackType):
                    kernel_arguments.push_argpack_arg(
                        ctx.func.arguments[i].name,
                        _origin=(argument_path, ctx.func.arguments[i].name, "argpack"),
                    )
                    d = {}
                    pending_members = []
                    for j, (name, anno) in enumerate(ctx.func.arguments[i].annotation.members.items()):
                        result, obj = decl_and_create_variable(
                            anno, name, ctx.arg_features[i][j], pending_argpack_members, "__argpack_" + name, 1,
                            argument_path + [j],
                        )
                        if not result:
                            d[name] = None
                            pending_members.append((name, obj))
                        else:
                            d[name] = obj
                    argpack = kernel_arguments.decl_argpack_arg(ctx.func.arguments[i].annotation, d)
                    for member, declaration in pending_members:
                        pending_argpack_members.append((argpack, member, *declaration))
                    create_variable_later[arg.arg] = argpack
                else:
                    result, obj = decl_and_create_variable(
                        ctx.func.arguments[i].annotation,
                        ctx.func.arguments[i].name,
                        ctx.arg_features[i] if ctx.arg_features is not None else None,
                        pending_argpack_members,
                        "",
                        0,
                        argument_path,
                    )
                    value = obj if result else obj[0](*obj[1], _origin=obj[2])
                    if getattr(ctx.func, '_copy_value_arguments', False) and (
                        id(annotation) in primitive_types.type_ids or isinstance(annotation, MatrixType)
                    ):
                        # A private library boundary retains ti.func's local value
                        # parameters, unlike explicit real_func/kernel inputs.
                        value = impl.expr_init_func(value)
                        if arg.arg in ctx.kernel_args:
                            ctx.kernel_args.remove(arg.arg)
                    ctx.create_variable(arg.arg, value)
            for argpack, name, func, params, argument_origin in pending_argpack_members:
                argpack[name] = func(*params, _origin=argument_origin)
            for k, v in create_variable_later.items():
                ctx.create_variable(k, v)

            if ctx.deployment is None:
                impl.get_runtime().compiling_callable.finalize_params()
            impl.get_runtime().compiling_callable.finish_argument_initialization()
            # remove original args
            node.args.args = []

        if ctx.is_kernel:  # ti.kernel
            transform_as_kernel()

        else:  # ti.func
            if ctx.is_real_function:
                transform_as_kernel()
            else:
                assert len(args.args) == len(ctx.argument_data)
                for i, (arg, data) in enumerate(zip(args.args, ctx.argument_data)):
                    # Template arguments are passed by reference.
                    if isinstance(ctx.func.arguments[i].annotation, annotations.template):
                        ctx.create_variable(ctx.func.arguments[i].name, data)
                        continue

                    # An omitted default is not an uninitialized local.
                    # Keep None across inline calls until a static fallback
                    # supplies a value; no operand or untyped alloca exists.
                    formal = ctx.func.arguments[i]
                    if data is None and (formal.annotation is inspect.Parameter.empty or formal.default is None):
                        ctx.create_variable(arg.arg, None)
                        ctx.absent_arguments = ctx.current_scope()
                        continue

                    # Ndarray arguments are passed by reference.
                    if isinstance(ctx.func.arguments[i].annotation, (ndarray_type.NdarrayType)):
                        if not isinstance(
                            data,
                            (
                                _ndarray.ScalarNdarray,
                                matrix.VectorNdarray,
                                matrix.MatrixNdarray,
                                any_array.AnyArray,
                            ),
                        ):
                            raise TaichiSyntaxError(
                                f"Argument {arg.arg} of type {ctx.func.arguments[i].annotation} is not recognized."
                            )
                        ctx.func.arguments[i].annotation.check_matched(data.get_type(), ctx.func.arguments[i].name)
                        ctx.create_variable(ctx.func.arguments[i].name, data)
                        continue

                    # Matrix arguments are passed by value.
                    if isinstance(ctx.func.arguments[i].annotation, (MatrixType)):
                        # "data" is expected to be an Expr here,
                        # so we simply call "impl.expr_init_func(data)" to perform:
                        #
                        # TensorType* t = alloca()
                        # assign(t, data)
                        #
                        # We created local variable "t" - a copy of the passed-in argument "data"
                        if not isinstance(data, expr.Expr) or not data.ptr.is_tensor():
                            raise TaichiSyntaxError(
                                f"Argument {arg.arg} of type {ctx.func.arguments[i].annotation} is expected to be a Matrix, but got {type(data)}."
                            )

                        element_shape = data.ptr.get_rvalue_type().shape()
                        if len(element_shape) != ctx.func.arguments[i].annotation.ndim:
                            raise TaichiSyntaxError(
                                f"Argument {arg.arg} of type {ctx.func.arguments[i].annotation} is expected to be a Matrix with ndim {ctx.func.arguments[i].annotation.ndim}, but got {len(element_shape)}."
                            )

                        assert ctx.func.arguments[i].annotation.ndim > 0
                        if element_shape[0] != ctx.func.arguments[i].annotation.n:
                            raise TaichiSyntaxError(
                                f"Argument {arg.arg} of type {ctx.func.arguments[i].annotation} is expected to be a Matrix with n {ctx.func.arguments[i].annotation.n}, but got {element_shape[0]}."
                            )

                        if (
                            ctx.func.arguments[i].annotation.ndim == 2
                            and element_shape[1] != ctx.func.arguments[i].annotation.m
                        ):
                            raise TaichiSyntaxError(
                                f"Argument {arg.arg} of type {ctx.func.arguments[i].annotation} is expected to be a Matrix with m {ctx.func.arguments[i].annotation.m}, but got {element_shape[0]}."
                            )

                        ctx.create_variable(arg.arg, impl.expr_init_func(data))
                        continue

                    if id(ctx.func.arguments[i].annotation) in primitive_types.type_ids:
                        ctx.create_variable(
                            arg.arg, impl.expr_init_func(ti_ops.cast(data, ctx.func.arguments[i].annotation))
                        )
                        continue
                    # Create a copy for non-template arguments,
                    # so that they are passed by value.
                    ctx.create_variable(arg.arg, impl.expr_init_func(data))

        with ctx.variable_scope_guard():
            compilation = getattr(ctx.deployment.kernel, '_package_compilation', None) if ctx.deployment else None
            if ctx.deployment is not None:
                ctx.deployment_body = node.body
            if (compilation is not None and compilation.schedule_guard is not None
                    and not compilation.thread_local_call and not ctx.is_real_function
                    and compilation.static_preparation is not None
                    and node.name in compilation.static_preparation.schedule_functions):
                ASTTransformer.build_guarded_schedule(ctx, node.body, compilation.schedule_guard)
            else:
                build_stmts(ctx, node.body)

        if ctx.is_kernel and ctx.deployment is not None:
            # Captures are discovered by this same traversal. Only parameters
            # actually used by this entry have been appended to the callable.
            impl.get_runtime().compiling_callable.finalize_params()

        return None

    @staticmethod
    def build_Return(ctx, node):
        if not ctx.is_real_function:
            if ctx.is_in_non_static_control_flow():
                raise TaichiSyntaxError("Return inside non-static if/for is not supported")
        if node.value is not None:
            build_stmt(ctx, node.value)
        if node.value is None or node.value.ptr is None:
            if not ctx.is_real_function:
                ctx.returned = ReturnStatus.ReturnedVoid
            else:
                # A bare return may be the only exit from a recursive helper.
                # Unified capture must keep it before choosing a consumer.
                if ctx.func.return_type is not None:
                    raise TaichiSyntaxError("A function with a return type must return a value")
                ctx.ast_builder.create_kernel_exprgroup_return(
                    expr.make_expr_group(), _ti_core.DebugInfo(ctx.get_pos_info(node))
                )
            return None
        if ctx.is_kernel or ctx.is_real_function:
            if ctx.is_real_function and getattr(ctx.func, "_infer_value_return", False):
                value = node.value.ptr
                if type(value) in (bool, int, float):
                    value = Expr(value)
                if not isinstance(value, Expr):
                    raise _UnsupportedValueReturn("Expected a scalar or tensor value from an outlined helper")
                if value.is_tensor():
                    shape, dtype = value.get_shape(), value.element_type()
                    if len(shape) not in (1, 2):
                        raise _UnsupportedValueReturn(f"Unsupported outlined tensor return shape: {shape}")
                    result = matrix.VectorType(shape[0], dtype) if len(shape) == 1 else MatrixType(*shape, 2, dtype)
                else:
                    # The scalar rvalue type already includes any cast performed by the helper.
                    dtype = value.ptr.get_rvalue_type()
                    result = next((t for t in primitive_types.all_types if t == dtype), None)
                    if result is None:
                        raise _UnsupportedValueReturn(f"Unsupported outlined value return type: {dtype}")
                kernel_arguments.decl_ret(result)
                ctx.inferred_value_return = (result,)
                ctx.ast_builder.create_kernel_exprgroup_return(
                    expr.make_expr_group([value]), _ti_core.DebugInfo(ctx.get_pos_info(node))
                )
                return None
            # TODO: check if it's at the end of a kernel, throw TaichiSyntaxError if not
            if ctx.func.return_type is None:
                raise TaichiSyntaxError(
                    f'A {"kernel" if ctx.is_kernel else "function"} '
                    "with a return value must be annotated "
                    "with a return type, e.g. def func() -> ti.f32"
                )
            return_exprs = []
            if len(ctx.func.return_type) == 1:
                node.value.ptr = [node.value.ptr]
            assert len(ctx.func.return_type) == len(node.value.ptr)
            for return_type, ptr in zip(ctx.func.return_type, node.value.ptr):
                if id(return_type) in primitive_types.type_ids:
                    if isinstance(ptr, Expr):
                        if ptr.is_tensor() or ptr.is_struct() or ptr.element_type() not in primitive_types.all_types:
                            raise TaichiRuntimeTypeError.get_ret(str(return_type), ptr)
                    elif not isinstance(ptr, (float, int, np.floating, np.integer)):
                        raise TaichiRuntimeTypeError.get_ret(str(return_type), ptr)
                    return_exprs += [ti_ops.cast(expr.Expr(ptr), return_type).ptr]
                elif isinstance(return_type, MatrixType):
                    values = ptr
                    if isinstance(values, Matrix):
                        if values.ndim != ctx.func.return_type.ndim:
                            raise TaichiRuntimeTypeError(
                                f"Return matrix ndim mismatch, expecting={return_type.ndim}, got={values.ndim}."
                            )
                        elif return_type.get_shape() != values.get_shape():
                            raise TaichiRuntimeTypeError(
                                f"Return matrix shape mismatch, expecting={return_type.get_shape()}, got={values.get_shape()}."
                            )
                        values = (
                            itertools.chain.from_iterable(values.to_list())
                            if values.ndim == 1
                            else iter(values.to_list())
                        )
                    elif isinstance(values, Expr):
                        if not values.is_tensor():
                            raise TaichiRuntimeTypeError.get_ret(return_type.to_string(), ptr)
                        elif (
                            return_type.dtype in primitive_types.real_types
                            and not values.element_type() in primitive_types.all_types
                        ):
                            raise TaichiRuntimeTypeError.get_ret(return_type.dtype.to_string(), values.element_type())
                        elif (
                            return_type.dtype in primitive_types.integer_types
                            and not values.element_type() in primitive_types.integer_types
                        ):
                            raise TaichiRuntimeTypeError.get_ret(return_type.dtype.to_string(), values.element_type())
                        elif len(values.get_shape()) != return_type.ndim:
                            raise TaichiRuntimeTypeError(
                                f"Return matrix ndim mismatch, expecting={return_type.ndim}, got={len(values.get_shape())}."
                            )
                        elif return_type.get_shape() != values.get_shape():
                            raise TaichiRuntimeTypeError(
                                f"Return matrix shape mismatch, expecting={return_type.get_shape()}, got={values.get_shape()}."
                            )
                        values = [values]
                    else:
                        np_array = np.array(values)
                        dt, shape, ndim = np_array.dtype, np_array.shape, np_array.ndim
                        if return_type.dtype in primitive_types.real_types and dt not in (
                            float,
                            int,
                            np.floating,
                            np.integer,
                        ):
                            raise TaichiRuntimeTypeError.get_ret(return_type.dtype.to_string(), dt)
                        elif return_type.dtype in primitive_types.integer_types and dt not in (int, np.integer):
                            raise TaichiRuntimeTypeError.get_ret(return_type.dtype.to_string(), dt)
                        elif ndim != return_type.ndim:
                            raise TaichiRuntimeTypeError(
                                f"Return matrix ndim mismatch, expecting={return_type.ndim}, got={ndim}."
                            )
                        elif return_type.get_shape() != shape:
                            raise TaichiRuntimeTypeError(
                                f"Return matrix shape mismatch, expecting={return_type.get_shape()}, got={shape}."
                            )
                        values = [values]
                    return_exprs += [ti_ops.cast(exp, return_type.dtype) for exp in values]
                elif isinstance(return_type, StructType):
                    if not isinstance(ptr, Struct) or not isinstance(ptr, return_type):
                        raise TaichiRuntimeTypeError.get_ret(str(return_type), ptr)
                    values = ptr
                    assert isinstance(values, Struct)
                    return_exprs += expr._get_flattened_ptrs(values)
                else:
                    raise TaichiSyntaxError("The return type is not supported now!")
            ctx.ast_builder.create_kernel_exprgroup_return(
                expr.make_expr_group(return_exprs), _ti_core.DebugInfo(ctx.get_pos_info(node))
            )
        else:
            ctx.return_data = node.value.ptr
            if ctx.func.return_type is not None:
                # Multiple return expressions produce an immutable tuple.
                # Cast a private list, preserving the original container for
                # inline callers (including static tuple/list operations).
                values = [ctx.return_data] if len(ctx.func.return_type) == 1 else list(ctx.return_data)
                for i, return_type in enumerate(ctx.func.return_type):
                    if id(return_type) in primitive_types.type_ids:
                        values[i] = ti_ops.cast(values[i], return_type)
                if len(ctx.func.return_type) == 1:
                    ctx.return_data = values[0]
                else:
                    ctx.return_data = tuple(values) if isinstance(ctx.return_data, tuple) else values
        if not ctx.is_real_function:
            ctx.returned = ReturnStatus.ReturnedValue
        return None

    @staticmethod
    def build_Module(ctx, node):
        with ctx.variable_scope_guard():
            # Do NOT use |build_stmts| which inserts 'del' statements to the
            # end and deletes parameters passed into the module
            for stmt in node.body:
                build_stmt(ctx, stmt)
        return None

    @staticmethod
    def build_attribute_if_is_dynamic_snode_method(ctx, node):
        is_subscript = isinstance(node.value, ast.Subscript)
        names = ("append", "deactivate", "length")
        if node.attr not in names:
            return False
        if is_subscript:
            x = node.value.value.ptr
            indices = node.value.slice.ptr
        else:
            x = node.value.ptr
            indices = []
        if not isinstance(x, Field):
            return False
        if not x.parent().ptr.type == _ti_core.SNodeType.dynamic:
            return False
        field_dim = x.snode.ptr.num_active_indices()
        indices_expr_group = make_expr_group(*indices)
        index_dim = indices_expr_group.size()
        if field_dim != index_dim + 1:
            return False
        if node.attr == "append":
            node.ptr = lambda val: append(x.parent(), indices, val)
        elif node.attr == "deactivate":
            node.ptr = lambda: deactivate(x.parent(), indices)
        else:
            node.ptr = lambda: length(x.parent(), indices)
        return True

    @staticmethod
    def build_Attribute(ctx, node):
        if ctx.deployment is not None and ctx.deployment.resolve_module_function(ctx, node):
            return node.ptr
        # There are two valid cases for the methods of Dynamic SNode:
        #
        # 1. x[i, j].append (where the dimension of the field (3 in this case) is equal to one plus the number of the
        # indices (2 in this case) )
        #
        # 2. x.append (where the dimension of the field is one, equal to x[()].append)
        #
        # For the first case, the AST (simplified) is like node = Attribute(value=Subscript(value=x, slice=[i, j]),
        # attr="append"), when we build_stmt(node.value)(build the expression of the Subscript i.e. x[i, j]),
        # it should build the expression of node.value.value (i.e. x) and node.value.slice (i.e. [i, j]), and raise a
        # TaichiIndexError because the dimension of the field is not equal to the number of the indices. Therefore,
        # when we meet the error, we can detect whether it is a method of Dynamic SNode and build the expression if
        # it is by calling build_attribute_if_is_dynamic_snode_method. If we find that it is not a method of Dynamic
        # SNode, we raise the error again.
        #
        # For the second case, the AST (simplified) is like node = Attribute(value=x, attr="append"), and it does not
        # raise error when we build_stmt(node.value). Therefore, when we do not meet the error, we can also detect
        # whether it is a method of Dynamic SNode and build the expression if it is by calling
        # build_attribute_if_is_dynamic_snode_method. If we find that it is not a method of Dynamic SNode,
        # we continue to process it as a normal attribute node.
        try:
            build_stmt(ctx, node.value)
        except Exception as e:
            e = handle_exception_from_cpp(e)
            if isinstance(e, TaichiIndexError):
                node.value.ptr = None
                if ASTTransformer.build_attribute_if_is_dynamic_snode_method(ctx, node):
                    return node.ptr
            raise e

        if ASTTransformer.build_attribute_if_is_dynamic_snode_method(ctx, node):
            return node.ptr

        if ctx.deployment is not None and node.value.ptr is ctx.deployment.owner:
            node.ptr = ctx.deployment.attribute(ctx, node.attr)
            return node.ptr

        if ctx.deployment is not None:
            from taichi_forge.aot._component import _FieldReference, _OptionalArrayReference, _RecordReference

            if node.attr == "shape" and isinstance(node.value.ptr, Field):
                node.ptr = ctx.deployment.snode_field_shape(ctx, node.value.ptr)
                return node.ptr

            if node.attr == "shape" and ctx.is_in_static_scope():
                field = node.value.ptr
                if isinstance(field, (_FieldReference, _OptionalArrayReference)):
                    field = ctx.deployment.field_operand(ctx, field)
                if isinstance(field, any_array.AnyArray):
                    node.ptr = field._static_index_shape()
                    return node.ptr

            if isinstance(node.value.ptr, (_FieldReference, _OptionalArrayReference, _RecordReference)):
                node.ptr = ctx.deployment.named_attribute(ctx, [node.value.ptr, node.attr], {})
                return node.ptr

        if isinstance(node.value.ptr, Expr) and not hasattr(node.value.ptr, node.attr):
            if node.attr in Matrix._swizzle_to_keygroup:
                keygroup = Matrix._swizzle_to_keygroup[node.attr]
                Matrix._keygroup_to_checker[keygroup](node.value.ptr, node.attr)
                attr_len = len(node.attr)
                if attr_len == 1:
                    node.ptr = Expr(
                        impl.get_runtime()
                        .compiling_callable.ast_builder()
                        .expr_subscript(
                            node.value.ptr.ptr,
                            impl._tensor_index_group(keygroup.index(node.attr)),
                            _ti_core.DebugInfo(impl.get_runtime().get_current_src_info()),
                        )
                    )
                else:
                    node.ptr = Expr(
                        _ti_core.subscript_with_multiple_indices(
                            node.value.ptr.ptr,
                            [impl._tensor_index_group(keygroup.index(ch)) for ch in node.attr],
                            (attr_len,),
                            _ti_core.DebugInfo(impl.get_runtime().get_current_src_info()),
                        )
                    )
            else:
                from taichi_forge.lang import (  # pylint: disable=C0415
                    matrix_ops as tensor_ops,
                )

                node.ptr = getattr(tensor_ops, node.attr)
                setattr(node, "caller", node.value.ptr)
        else:
            node.ptr = getattr(node.value.ptr, node.attr)
            if ctx.deployment is not None and isinstance(node.value.ptr, ModuleType):
                ctx.deployment.record_module_function(ctx, node)
        return node.ptr

    @staticmethod
    def build_BinOp(ctx, node):
        build_stmt(ctx, node.left)
        build_stmt(ctx, node.right)
        # pylint: disable-msg=C0415
        from taichi_forge.lang.matrix_ops import matmul

        op = {
            ast.Add: lambda l, r: l + r,
            ast.Sub: lambda l, r: l - r,
            ast.Mult: lambda l, r: l * r,
            ast.Div: lambda l, r: l / r,
            ast.FloorDiv: lambda l, r: l // r,
            ast.Mod: lambda l, r: l % r,
            ast.Pow: lambda l, r: l**r,
            ast.LShift: lambda l, r: l << r,
            ast.RShift: lambda l, r: l >> r,
            ast.BitOr: lambda l, r: l | r,
            ast.BitXor: lambda l, r: l ^ r,
            ast.BitAnd: lambda l, r: l & r,
            ast.MatMult: matmul,
        }.get(type(node.op))
        try:
            node.ptr = op(node.left.ptr, node.right.ptr)
        except TypeError as e:
            raise TaichiTypeError(str(e)) from None
        return node.ptr

    @staticmethod
    def build_AugAssign(ctx, node):
        build_stmt(ctx, node.target)
        build_stmt(ctx, node.value)
        if isinstance(node.target, ast.Name) and node.target.id in ctx.kernel_args:
            raise TaichiSyntaxError(
                f'Kernel argument "{node.target.id}" is immutable in the kernel. '
                f"If you want to change its value, please create a new variable."
            )
        node.ptr = node.target.ptr._augassign(node.value.ptr, type(node.op).__name__)
        return node.ptr

    @staticmethod
    def build_UnaryOp(ctx, node):
        build_stmt(ctx, node.operand)
        op = {
            ast.UAdd: lambda l: l,
            ast.USub: lambda l: -l,
            ast.Not: ti_ops.logical_not,
            ast.Invert: lambda l: ~l,
        }.get(type(node.op))
        node.ptr = op(node.operand.ptr)
        if isinstance(node.op, ast.Not) and is_model_value(node.operand.ptr):
            truth = getattr(node.operand.ptr, "_uniform_truth", None)
            if truth is not None:
                node.ptr._uniform_truth = not truth
        return node.ptr

    @staticmethod
    def build_bool_op(op):
        def inner(operands):
            if len(operands) == 1:
                return operands[0].ptr
            return op(operands[0].ptr, inner(operands[1:]))

        return inner

    @staticmethod
    def build_BoolOp(ctx, node):
        if ctx.is_in_static_scope():
            # Python static expressions select operands before lowering them.
            # An unreachable attribute/call must not execute or become a
            # deployment capture (including a dynamic value in a dead arm).
            is_and = isinstance(node.op, ast.And)
            accumulated = None
            for index, value in enumerate(node.values):
                # A dynamic presence operand selects whether the next operand
                # is read. Keep that same short-circuit path in AOT admission;
                # constructing the scalar select below does not read both owners.
                guard = (ctx.deployment.input_condition(accumulated, is_and)
                         if ctx.deployment is not None and accumulated is not None else nullcontext())
                with guard:
                    build_stmt(ctx, value)
                if accumulated is not None:
                    # Python and/or select an operand, not a boolean result.
                    # Only a u1 short-circuit operand has a unique value on
                    # the skipped path. Spell that literal directly so a
                    # prepare-time target test has no second use in its own
                    # select. An integer (e.g. policy or 7) must keep its value.
                    short = (not is_and) if accumulated.ptr.get_rvalue_type() == primitive_types.u1 else accumulated
                    node.ptr = (ti_ops.ifte(accumulated, value.ptr, short) if is_and
                                else ti_ops.ifte(accumulated, short, value.ptr))
                    truth = (getattr(value.ptr, "_uniform_truth", None) if is_model_value(value.ptr)
                             else bool(value.ptr))
                    if truth is not None and truth != is_and:
                        # Both selected operands have the same truth, but not
                        # necessarily the same value (e.g. model or 7). Retain
                        # operand selection while folding unreachable branches.
                        node.ptr._uniform_truth = truth
                else:
                    node.ptr = value.ptr
                if index == len(node.values) - 1:
                    break
                if is_model_value(node.ptr):
                    truth = getattr(node.ptr, "_uniform_truth", None)
                    if truth is not None and truth != is_and:
                        break
                    accumulated = node.ptr if truth is None else None
                    continue
                if bool(node.ptr) != is_and:
                    break
            return node.ptr
        build_stmts(ctx, node.values)
        if impl.get_runtime().short_circuit_operators:
            ops = {
                ast.And: ASTTransformer.build_bool_op(ti_ops.logical_and),
                ast.Or: ASTTransformer.build_bool_op(ti_ops.logical_or),
            }
        else:
            ops = {
                ast.And: ASTTransformer.build_bool_op(ti_ops.bit_and),
                ast.Or: ASTTransformer.build_bool_op(ti_ops.bit_or),
            }
        op = ops.get(type(node.op))
        node.ptr = op(node.values)
        return node.ptr

    @staticmethod
    def build_Compare(ctx, node):
        if (ctx.deployment is not None and any(isinstance(side, ast.Attribute) and side.attr == "arch"
                                               for side in (node.left, *node.comparators))
                and getattr(getattr(ctx.deployment.kernel, "_package_compilation", None), "portable", False)):
            predicate = ASTTransformer.portable_device_predicate(ctx, node)
            if predicate is not None:
                node.ptr = predicate
                return predicate
        build_stmt(ctx, node.left)
        build_stmts(ctx, node.comparators)
        ops = {
            ast.Eq: lambda l, r: l == r,
            ast.NotEq: lambda l, r: l != r,
            ast.Lt: lambda l, r: l < r,
            ast.LtE: lambda l, r: l <= r,
            ast.Gt: lambda l, r: l > r,
            ast.GtE: lambda l, r: l >= r,
        }
        ops_static = {
            ast.In: lambda l, r: l in r,
            ast.NotIn: lambda l, r: l not in r,
            # P-Compile-5: allow `is` / `is not` only in `ti.static(...)`
            # context so users can write e.g.
            #     if ti.static(self._sdf is not None):
            # The result is a Python bool, folded by `build_If`'s static-if
            # path (no dead branch enters AST trace). In non-static Taichi
            # scope, these ops still raise (handled below).
            ast.Is: lambda l, r: l is r,
            ast.IsNot: lambda l, r: l is not r,
        }
        if ctx.is_in_static_scope():
            ops = {**ops, **ops_static}
        operands = [node.left.ptr] + [comparator.ptr for comparator in node.comparators]
        val = True
        for i, node_op in enumerate(node.ops):
            if isinstance(node_op, (ast.Is, ast.IsNot)) and not ctx.is_in_static_scope():
                name = "is" if isinstance(node_op, ast.Is) else "is not"
                raise TaichiSyntaxError(f'Operator "{name}" in Taichi scope is not supported.')
            l = operands[i]
            r = operands[i + 1]
            if ctx.is_in_static_scope() and is_model_value(l) and isinstance(node_op, (ast.In, ast.NotIn)):
                # Python membership coerces each overloaded equality to bool,
                # losing the immutable model expression (and possibly folding
                # the wrong branch). Reuse scalar comparisons and their prepare
                # proof for the existing finite integer-enum idiom.
                if not isinstance(r, (tuple, list)) or not all(isinstance(item, (int, np.integer)) for item in r):
                    raise TaichiSyntaxError("Model-dependent membership requires a static integer tuple or list")
                member = False
                for item in r:
                    member = ti_ops.logical_or(member, l == int(item))
                if isinstance(node_op, ast.NotIn):
                    member = ti_ops.logical_not(member)
                val = ti_ops.logical_and(val, member)
                continue
            if ctx.deployment is not None:
                optional = ctx.deployment.optional_comparison(ctx, l, r, type(node_op).__name__)
                if optional is not None:
                    val = ti_ops.logical_and(val, optional)
                    continue
                ctx.deployment.check_record_comparison(l, r, type(node_op).__name__)
            op = ops.get(type(node_op))

            if op is None:
                if type(node_op) in ops_static:
                    raise TaichiSyntaxError(f'"{type(node_op).__name__}" is only supported inside `ti.static`.')
                else:
                    raise TaichiSyntaxError(f'"{type(node_op).__name__}" is not supported in Taichi kernels.')
            val = ti_ops.logical_and(val, op(l, r))
        if not isinstance(val, (bool, np.bool_)):
            val = ti_ops.cast(val, primitive_types.u1)
        node.ptr = val
        return node.ptr

    @staticmethod
    def resolves(ctx, node, target):
        return ASTResolver.resolve_to(node, target, ctx.global_vars, static_modules=ctx.deployment is not None)

    @staticmethod
    def get_decorator(ctx, node):
        if not isinstance(node, ast.Call):
            return ""
        for wanted, name in [
            (impl.static, "static"),
            (impl.static_assert, "static_assert"),
            (impl.grouped, "grouped"),
            (ndrange, "ndrange"),
        ]:
            if ASTTransformer.resolves(ctx, node.func, wanted):
                return name
        return ""

    @staticmethod
    def get_for_loop_targets(node):
        """
        Returns the list of indices of the for loop |node|.
        See also: https://docs.python.org/3/library/ast.html#ast.For
        """
        if isinstance(node.target, ast.Name):
            return [node.target.id]
        assert isinstance(node.target, ast.Tuple)
        return [name.id for name in node.target.elts]

    @staticmethod
    def _check_unroll_hard_limit(ctx, node, iter_time):
        # P3.a �?enforce hard caps on static-for unroll size. Called once per
        # iteration, immediately after iter_time increments. Aborts the
        # compile with a clear error message before the body is built again,
        # so the user does not pay for tens of seconds of AST expansion on a
        # runaway static loop / nested ti.static pyramid.
        runtime = impl.get_runtime()
        per_loop = getattr(runtime, "unrolling_hard_limit", 0)
        kernel_total = getattr(runtime, "unrolling_kernel_hard_limit", 0)
        if per_loop and iter_time > per_loop:
            raise TaichiCompilationError(
                f"ti.static(for ...) tried to unroll more than "
                f"unrolling_hard_limit={per_loop} iterations at "
                f"line {node.lineno + ctx.lineno_offset}. "
                f"Either raise ti.init(unrolling_hard_limit=...) or replace "
                f"the static loop with a runtime for-loop."
            )
        ctx.unrolled_iterations += 1
        if kernel_total and ctx.unrolled_iterations > kernel_total:
            raise TaichiCompilationError(
                f"Kernel/function compile exceeded "
                f"unrolling_kernel_hard_limit={kernel_total} total "
                f"ti.static iterations. Nested ti.static loops tend to "
                f"multiply (e.g. 27\u00b3 = 19683). Either raise the limit "
                f"via ti.init(unrolling_kernel_hard_limit=...) or switch the "
                f"outermost loop to a runtime for."
            )

    @staticmethod
    def build_static_for(ctx, node, is_grouped):
        if ctx.unroll_warning is None:
            return ASTTransformer._build_static_for(ctx, node, is_grouped)
        with ctx.unroll_warning.static_scope(ctx, node):
            return ASTTransformer._build_static_for(ctx, node, is_grouped)

    @staticmethod
    def _build_static_for(ctx, node, is_grouped):
        runtime = impl.get_runtime()
        check_limits = bool(runtime.unrolling_hard_limit or runtime.unrolling_kernel_hard_limit)
        count_iterations = check_limits or ctx.unroll_warning is not None
        if is_grouped:
            assert len(node.iter.args[0].args) == 1
            ndrange_arg = build_stmt(ctx, node.iter.args[0].args[0])
            if not isinstance(ndrange_arg, _Ndrange):
                raise TaichiSyntaxError("Only 'ti.ndrange' is allowed in 'ti.static(ti.grouped(...))'.")
            if ASTTransformer.build_model_static_for(ctx, node, ndrange_arg, grouped=True):
                return None
            targets = ASTTransformer.get_for_loop_targets(node)
            if len(targets) != 1:
                raise TaichiSyntaxError(f"Group for should have 1 loop target, found {len(targets)}")
            target = targets[0]
            iter_time = 0

            for value in impl.grouped(ndrange_arg):
                if count_iterations:
                    iter_time += 1
                if check_limits:
                    ASTTransformer._check_unroll_hard_limit(ctx, node, iter_time)
                if ctx.unroll_warning is not None:
                    ctx.unroll_warning.record_iteration(ctx, node, iter_time)

                with ctx.variable_scope_guard():
                    ctx.create_variable(target, value)
                    build_stmts(ctx, node.body)
                    status = ctx.loop_status()
                    if status == LoopStatus.Break:
                        break
                    elif status == LoopStatus.Continue:
                        ctx.set_loop_status(LoopStatus.Normal)
        else:
            build_stmt(ctx, node.iter)
            if ASTTransformer.build_model_static_for(ctx, node, node.iter.ptr):
                return None
            targets = ASTTransformer.get_for_loop_targets(node)

            iter_time = 0
            for target_values in node.iter.ptr:
                if not isinstance(target_values, collections.abc.Sequence) or len(targets) == 1:
                    target_values = [target_values]

                if count_iterations:
                    iter_time += 1
                if check_limits:
                    ASTTransformer._check_unroll_hard_limit(ctx, node, iter_time)
                if ctx.unroll_warning is not None:
                    ctx.unroll_warning.record_iteration(ctx, node, iter_time)

                with ctx.variable_scope_guard():
                    for target, target_value in zip(targets, target_values):
                        ctx.create_variable(target, target_value)
                    build_stmts(ctx, node.body)
                    status = ctx.loop_status()
                    if status == LoopStatus.Break:
                        break
                    elif status == LoopStatus.Continue:
                        ctx.set_loop_status(LoopStatus.Normal)
        return None

    @staticmethod
    def build_model_static_for(ctx, node, value, *, grouped=False):
        if ctx.deployment is None or not isinstance(value, _Ndrange):
            return False
        if not any(is_model_value(bound) for bounds in value.bounds for bound in bounds):
            return False
        if not all(isinstance(bound, (int, np.integer)) or is_model_value(bound)
                   for bounds in value.bounds for bound in bounds):
            raise TaichiCompilationError("Model-sized static iteration requires immutable model bounds")
        # Static unrolling executes iterations in order. Preserve that order
        # even at kernel top level, where an ordinary range would be parallel.
        from taichi_forge.lang.misc import loop_config

        ctx.deployment.model_static_range(ctx, value)
        loop_config(serialize=True)
        with ctx.loop_scope_guard():
            if grouped:
                ASTTransformer.build_grouped_ndrange_for(ctx, node, value)
            else:
                ASTTransformer.build_ndrange_for(ctx, node, value)
        return True

    @staticmethod
    def build_range_bounds(ctx, node):
        guard = getattr(node, '_uniform_loop_guard', None)
        # Descriptor dimensions can be read unconditionally. Keep actual
        # device loads, including indexed counters, under their original guard.
        deferred = guard is not None and not all(
            _bound(arg, lambda sub: ctx.deployment.descriptor_shape_bound(ctx, sub))
            for arg in node.iter.args)
        dbg_info = _ti_core.DebugInfo(ctx.get_pos_info(node))
        if deferred:
            impl.begin_frontend_if(ctx.ast_builder, guard, dbg_info)
            ctx.ast_builder.begin_frontend_if_true()
        try:
            if len(node.iter.args) not in [1, 2]:
                raise TaichiSyntaxError(f"Range should have 1 or 2 arguments, found {len(node.iter.args)}")
            if len(node.iter.args) == 2:
                begin_expr = expr.Expr(build_stmt(ctx, node.iter.args[0]))
                end_expr = expr.Expr(build_stmt(ctx, node.iter.args[1]))

                # Warning for implicit dtype conversion
                boundary_type_cast_warning(begin_expr)
                boundary_type_cast_warning(end_expr)

                begin = ti_ops.cast(begin_expr, primitive_types.i32)
                end = ti_ops.cast(end_expr, primitive_types.i32)

            else:
                end_expr = expr.Expr(build_stmt(ctx, node.iter.args[0]))

                # Warning for implicit dtype conversion
                boundary_type_cast_warning(end_expr)

                begin = ti_ops.cast(expr.Expr(0), primitive_types.i32)
                end = ti_ops.cast(end_expr, primitive_types.i32)

        finally:
            if deferred:
                ctx.ast_builder.pop_scope()
        if deferred:
            # Device counts remain live and ordered after preceding writes.
            # Inactive bounds are not read; do not eagerly select a device load
            # or move the parallel loop into a serial conditional region.
            ctx.ast_builder.begin_frontend_if_false()
            empty = ti_ops.cast(expr.Expr(0), primitive_types.i32)
            ctx.ast_builder.pop_scope()
            begin = ASTTransformer.merge_branch_value(ctx, 'range_begin', begin, empty, dbg_info)
            end = ASTTransformer.merge_branch_value(ctx, 'range_end', end, empty, dbg_info)
        elif guard is not None:
            end = ti_ops.select(guard, end, begin)
        return begin, end

    @staticmethod
    def build_range_for(ctx, node):
        with ctx.variable_scope_guard():
            loop_name = node.target.id
            ctx.check_loop_var(loop_name)
            loop_var = expr.Expr(ctx.ast_builder.make_id_expr(""))
            ctx.create_variable(loop_name, loop_var)
            begin, end = ASTTransformer.build_range_bounds(ctx, node)
            for_di = _ti_core.DebugInfo(ctx.get_pos_info(node))
            ctx.ast_builder.begin_frontend_range_for(loop_var.ptr, begin.ptr, end.ptr, for_di)
            with iteration_scope(ctx, loop_var, begin, end):
                build_stmts(ctx, node.body)
            ctx.ast_builder.end_frontend_range_for()
        return None

    @staticmethod
    def build_ndrange_for(ctx, node, ndrange_var=None):
        with ctx.variable_scope_guard():
            if ndrange_var is None:
                ndrange_var = impl.expr_init(build_stmt(ctx, node.iter))
            ndrange_begin = ti_ops.cast(expr.Expr(0), primitive_types.i32)
            ndrange_end = ti_ops.cast(
                expr.Expr(impl.subscript(ctx.ast_builder, ndrange_var.acc_dimensions, 0)),
                primitive_types.i32,
            )
            guard = getattr(node, "_uniform_loop_guard", None)
            if guard is not None:
                ndrange_end = ti_ops.select(guard, ndrange_end, 0)
            ndrange_loop_var = expr.Expr(ctx.ast_builder.make_id_expr(""))
            for_di = _ti_core.DebugInfo(ctx.get_pos_info(node))
            ctx.ast_builder.begin_frontend_range_for(ndrange_loop_var.ptr, ndrange_begin.ptr, ndrange_end.ptr, for_di)
            I = impl.expr_init(ndrange_loop_var)
            targets = ASTTransformer.get_for_loop_targets(node)
            if len(targets) != len(ndrange_var.dimensions):
                raise TaichiSyntaxError(
                    "Ndrange for loop with number of the loop variables not equal to "
                    "the dimension of the ndrange is not supported. "
                    "Please check if the number of arguments of ti.ndrange() is equal to "
                    "the number of the loop variables."
                )
            for i, target in enumerate(targets):
                if i + 1 < len(targets):
                    target_tmp = impl.expr_init(I // ndrange_var.acc_dimensions[i + 1])
                else:
                    target_tmp = impl.expr_init(I)
                ctx.create_variable(
                    target,
                    impl.expr_init(
                        target_tmp
                        + impl.subscript(
                            ctx.ast_builder,
                            impl.subscript(ctx.ast_builder, ndrange_var.bounds, i),
                            0,
                        )
                    ),
                )
                if i + 1 < len(targets):
                    # Keep coordinate decoding in SSA form even without CFG
                    # optimization; Graph analysis must see the loop index.
                    I = I - target_tmp * ndrange_var.acc_dimensions[i + 1]
            with iteration_scope(ctx, ndrange_loop_var, ndrange_begin, ndrange_end):
                build_stmts(ctx, node.body)
            ctx.ast_builder.end_frontend_range_for()
        return None

    @staticmethod
    def build_grouped_ndrange_for(ctx, node, ndrange_var=None):
        with ctx.variable_scope_guard():
            if ndrange_var is None:
                ndrange_var = impl.expr_init(build_stmt(ctx, node.iter.args[0]))
            ndrange_begin = ti_ops.cast(expr.Expr(0), primitive_types.i32)
            ndrange_end = ti_ops.cast(
                expr.Expr(impl.subscript(ctx.ast_builder, ndrange_var.acc_dimensions, 0)),
                primitive_types.i32,
            )
            guard = getattr(node, "_uniform_loop_guard", None)
            if guard is not None:
                ndrange_end = ti_ops.select(guard, ndrange_end, 0)
            ndrange_loop_var = expr.Expr(ctx.ast_builder.make_id_expr(""))
            for_di = _ti_core.DebugInfo(ctx.get_pos_info(node))
            ctx.ast_builder.begin_frontend_range_for(ndrange_loop_var.ptr, ndrange_begin.ptr, ndrange_end.ptr, for_di)

            targets = ASTTransformer.get_for_loop_targets(node)
            if len(targets) != 1:
                raise TaichiSyntaxError(f"Group for should have 1 loop target, found {len(targets)}")
            target = targets[0]
            mat = matrix.make_matrix([0] * len(ndrange_var.dimensions), dt=primitive_types.i32)
            target_var = impl.expr_init(mat)

            ctx.create_variable(target, target_var)
            I = impl.expr_init(ndrange_loop_var)
            for i in range(len(ndrange_var.dimensions)):
                if i + 1 < len(ndrange_var.dimensions):
                    target_tmp = I // ndrange_var.acc_dimensions[i + 1]
                else:
                    target_tmp = I
                impl.subscript(ctx.ast_builder, target_var, i)._assign(target_tmp + ndrange_var.bounds[i][0])
                if i + 1 < len(ndrange_var.dimensions):
                    # Each dimension consumes the previous remainder once.
                    I = I - target_tmp * ndrange_var.acc_dimensions[i + 1]
            with iteration_scope(ctx, ndrange_loop_var, ndrange_begin, ndrange_end):
                build_stmts(ctx, node.body)
            ctx.ast_builder.end_frontend_range_for()
        return None

    @staticmethod
    def build_struct_for(ctx, node, is_grouped):
        # for i, j in x
        # for I in ti.grouped(x)
        targets = ASTTransformer.get_for_loop_targets(node)

        for target in targets:
            ctx.check_loop_var(target)

        with ctx.variable_scope_guard():
            if is_grouped:
                if len(targets) != 1:
                    raise TaichiSyntaxError(f"Group for should have 1 loop target, found {len(targets)}")
                target = targets[0]
                loop_var = build_stmt(ctx, node.iter)
                if ctx.deployment is not None:
                    loop_var = ctx.deployment.field_operand(ctx, loop_var, for_loop=True)
                if isinstance(loop_var, any_array.ModelTensorArray):
                    return ASTTransformer.build_grouped_ndrange_for(ctx, node, _Ndrange(*loop_var.shape))
                if getattr(node, "_uniform_loop_guard", None) is not None and isinstance(loop_var, any_array.AnyArray):
                    return ASTTransformer.build_grouped_ndrange_for(ctx, node, _Ndrange(*loop_var.shape))
                loop_indices = expr.make_var_list(size=len(loop_var.shape), ast_builder=ctx.ast_builder)
                expr_group = expr.make_expr_group(loop_indices)
                impl.begin_frontend_struct_for(ctx.ast_builder, expr_group, loop_var)
                ctx.create_variable(target, matrix.make_matrix(loop_indices, dt=primitive_types.i32))
                with field_iteration_scope(ctx, loop_indices, loop_var):
                    build_stmts(ctx, node.body)
                ctx.ast_builder.end_frontend_struct_for()
            else:
                loop_var = node.iter.ptr
                if ctx.deployment is not None:
                    loop_var = ctx.deployment.field_operand(ctx, loop_var, for_loop=True)
                if isinstance(loop_var, any_array.ModelTensorArray):
                    # Only logical Field axes participate in the iteration.
                    # Component axes remain inside the original loop body.
                    return ASTTransformer.build_ndrange_for(ctx, node, _Ndrange(*loop_var.shape))
                if getattr(node, "_uniform_loop_guard", None) is not None and isinstance(loop_var, any_array.AnyArray):
                    return ASTTransformer.build_ndrange_for(ctx, node, _Ndrange(*loop_var.shape))
                _vars = []
                for name in targets:
                    var = expr.Expr(ctx.ast_builder.make_id_expr(""))
                    _vars.append(var)
                    ctx.create_variable(name, var)
                expr_group = expr.make_expr_group(*_vars)
                impl.begin_frontend_struct_for(ctx.ast_builder, expr_group, loop_var)
                with field_iteration_scope(ctx, _vars, loop_var):
                    build_stmts(ctx, node.body)
                ctx.ast_builder.end_frontend_struct_for()
        return None

    @staticmethod
    def build_mesh_for(ctx, node):
        targets = ASTTransformer.get_for_loop_targets(node)
        if len(targets) != 1:
            raise TaichiSyntaxError("Mesh for should have 1 loop target, found {len(targets)}")
        target = targets[0]

        with ctx.variable_scope_guard():
            var = expr.Expr(ctx.ast_builder.make_id_expr(""))
            ctx.mesh = node.iter.ptr.mesh
            assert isinstance(ctx.mesh, mesh.MeshInstance)
            mesh_idx = mesh.MeshElementFieldProxy(ctx.mesh, node.iter.ptr._type, var.ptr)
            ctx.create_variable(target, mesh_idx)
            ctx.ast_builder.begin_frontend_mesh_for(
                mesh_idx.ptr,
                ctx.mesh.mesh_ptr,
                node.iter.ptr._type,
                _ti_core.DebugInfo(impl.get_runtime().get_current_src_info()),
            )
            with iteration_scope(ctx):
                build_stmts(ctx, node.body)
            ctx.mesh = None
            ctx.ast_builder.end_frontend_mesh_for()
        return None

    @staticmethod
    def build_nested_mesh_for(ctx, node):
        targets = ASTTransformer.get_for_loop_targets(node)
        if len(targets) != 1:
            raise TaichiSyntaxError("Nested-mesh for should have 1 loop target, found {len(targets)}")
        target = targets[0]

        with ctx.variable_scope_guard():
            ctx.mesh = node.iter.ptr.mesh
            assert isinstance(ctx.mesh, mesh.MeshInstance)
            loop_name = node.target.id + "_index__"
            loop_var = expr.Expr(ctx.ast_builder.make_id_expr(""))
            ctx.create_variable(loop_name, loop_var)
            begin = expr.Expr(0)
            end = ti_ops.cast(node.iter.ptr.size, primitive_types.i32)
            for_di = _ti_core.DebugInfo(ctx.get_pos_info(node))
            ctx.ast_builder.begin_frontend_range_for(loop_var.ptr, begin.ptr, end.ptr, for_di)
            # Use the same typed relation access and debug information as neighbors[i].
            mesh_idx = node.iter.ptr.subscript(loop_var)
            ctx.create_variable(target, mesh_idx)
            build_stmts(ctx, node.body)
            ctx.ast_builder.end_frontend_range_for()

        return None

    @staticmethod
    def build_For(ctx, node):
        if node.orelse:
            raise TaichiSyntaxError("'else' clause for 'for' not supported in Taichi kernels")
        compilation = getattr(ctx.deployment.kernel, "_package_compilation", None) if ctx.deployment else None
        if (compilation is not None and compilation.schedule_guard is not None and not ctx.is_real_function
                and not compilation.thread_local_call and not any(not scope.is_static for scope in ctx.loop_scopes)):
            node._uniform_loop_guard = compilation.schedule_guard
        decorator = ASTTransformer.get_decorator(ctx, node.iter)
        double_decorator = ""
        if decorator != "" and len(node.iter.args) == 1:
            double_decorator = ASTTransformer.get_decorator(ctx, node.iter.args[0])

        if decorator == "static":
            if double_decorator == "static":
                raise TaichiSyntaxError("'ti.static' cannot be nested")
            with ctx.loop_scope_guard(is_static=True):
                return ASTTransformer.build_static_for(ctx, node, double_decorator == "grouped")
        with ctx.loop_scope_guard(for_loop=True):
            if decorator == "ndrange":
                if double_decorator != "":
                    raise TaichiSyntaxError("No decorator is allowed inside 'ti.ndrange")
                return ASTTransformer.build_ndrange_for(ctx, node)
            if decorator == "grouped":
                if double_decorator == "static":
                    raise TaichiSyntaxError("'ti.static' is not allowed inside 'ti.grouped'")
                elif double_decorator == "ndrange":
                    return ASTTransformer.build_grouped_ndrange_for(ctx, node)
                elif double_decorator == "grouped":
                    raise TaichiSyntaxError("'ti.grouped' cannot be nested")
                else:
                    return ASTTransformer.build_struct_for(ctx, node, is_grouped=True)
            elif (
                isinstance(node.iter, ast.Call)
                and isinstance(node.iter.func, ast.Name)
                and node.iter.func.id == "range"
            ):
                return ASTTransformer.build_range_for(ctx, node)
            else:
                build_stmt(ctx, node.iter)
                if isinstance(node.iter.ptr, mesh.MeshElementField):
                    if not _ti_core.is_extension_supported(impl.default_cfg().arch, _ti_core.Extension.mesh):
                        raise Exception(
                            "Backend " + str(impl.default_cfg().arch) + " doesn't support MeshTaichi extension"
                        )
                    return ASTTransformer.build_mesh_for(ctx, node)
                if isinstance(node.iter.ptr, mesh.MeshRelationAccessProxy):
                    return ASTTransformer.build_nested_mesh_for(ctx, node)
                # Struct for
                return ASTTransformer.build_struct_for(ctx, node, is_grouped=False)

    @staticmethod
    def build_While(ctx, node):
        if node.orelse:
            raise TaichiSyntaxError("'else' clause for 'while' not supported in Taichi kernels")

        with ctx.loop_scope_guard():
            stmt_dbg_info = _ti_core.DebugInfo(ctx.get_pos_info(node))
            ctx.ast_builder.begin_frontend_while(expr.Expr(1, dtype=primitive_types.i32).ptr, stmt_dbg_info)
            while_cond = build_stmt(ctx, node.test)
            impl.begin_frontend_if(ctx.ast_builder, while_cond, stmt_dbg_info)
            ctx.ast_builder.begin_frontend_if_true()
            ctx.ast_builder.pop_scope()
            ctx.ast_builder.begin_frontend_if_false()
            ctx.ast_builder.insert_break_stmt(stmt_dbg_info)
            ctx.ast_builder.pop_scope()
            build_stmts(ctx, node.body)
            ctx.ast_builder.pop_scope()
        return None

    @staticmethod
    def is_branch_runtime_value(value):
        if isinstance(value, (Expr, Struct)):
            return True
        if isinstance(value, (tuple, list)):
            return any(ASTTransformer.is_branch_runtime_value(item) for item in value)
        return False

    @staticmethod
    def merge_branch_value(ctx, name, true_value, false_value, dbg_info):
        if isinstance(true_value, Expr) and isinstance(false_value, Expr):
            return Expr(ctx.ast_builder.merge_frontend_if_variable(
                true_value.ptr, false_value.ptr, name, dbg_info))
        if isinstance(true_value, Struct) and isinstance(false_value, Struct):
            if true_value.keys != false_value.keys or true_value.methods != false_value.methods:
                raise TaichiTypeError(f"Variable '{name}' has different struct types in if/else branches")
            # A shallow copy preserves the struct dtype/methods without emitting
            # any loads of branch-local values outside their defining paths.
            result = copy.copy(true_value)
            result._Struct__entries = {
                key: ASTTransformer.merge_branch_value(
                    ctx, f"{name}.{key}", true_value[key], false_value[key], dbg_info)
                for key in true_value.keys
            }
            result._register_methods()
            return result
        if type(true_value) is type(false_value) and isinstance(true_value, (tuple, list)):
            if len(true_value) != len(false_value):
                raise TaichiTypeError(f"Variable '{name}' has different lengths in if/else branches")
            return type(true_value)(ASTTransformer.merge_branch_value(
                ctx, f"{name}[{index}]", lhs, rhs, dbg_info)
                for index, (lhs, rhs) in enumerate(zip(true_value, false_value)))
        raise TaichiTypeError(
            f"Variable '{name}' cannot be merged from if/else branches: "
            "both values must have matching Taichi types; static Python objects remain block-local")

    @staticmethod
    def schedule_kind(ctx, expression):
        from taichi_forge.lang.misc import loop_config

        if ASTTransformer.resolves(ctx, expression, loop_config):
            return "loop_config"
        for name in SCALAR_OPS:
            if ASTTransformer.resolves(ctx, expression, getattr(ti_ops, name)):
                return name
        return ASTTransformer.get_decorator(ctx, ast.Call(func=expression))

    @staticmethod
    def build_guarded_schedule(ctx, statements, guard):
        """Keep scalar effects ordered while outlining parallel range tasks."""
        compilation = getattr(ctx.deployment.kernel, '_package_compilation', None)
        scalar_helpers = compilation.static_preparation.scalar_functions if (
            compilation is not None and compilation.static_preparation is not None) else ()
        if compilation is not None and compilation.static_preparation is not None:
            statements = list(snapshot_schedule_arguments(
                statements, compilation.static_preparation.schedule_functions, scalar_helpers))
        kind = lambda expression: ASTTransformer.schedule_kind(ctx, expression)

        def guarded_region(statement):
            # A device if is already a serial control region. Its predicate,
            # nested loops and scalar effects all depend on the outer guard.
            # Only a static model branch can pass a guard to separate tasks.
            if isinstance(statement, ast.If) and ASTTransformer.get_decorator(ctx, statement.test) != "static":
                return True
            return scalar_statement(statement, kind, scalar_helpers)

        def empty_value(value):
            if isinstance(value, Expr):
                if value.is_tensor():
                    return impl.expr_init(Matrix.zero(value.element_type(), *value.get_shape()))
                return ti_ops.cast(0, value.ptr.get_rvalue_type())
            if isinstance(value, Struct):
                result = copy.copy(value)
                result._Struct__entries = {key: empty_value(value[key]) for key in value.keys}
                result._register_methods()
                return result
            if isinstance(value, (tuple, list)):
                return type(value)(empty_value(item) for item in value)
            raise TaichiTypeError('A guarded schedule local must be a numerical value')

        with ctx.variable_scope_guard():
            index = 0
            while index < len(statements):
                first = index
                while index < len(statements) and guarded_region(statements[index]):
                    index += 1
                if index == first:
                    statement = statements[index]
                    if isinstance(statement, ast.For):
                        statement._uniform_loop_guard = guard
                    elif isinstance(statement, ast.If):
                        # The selected static arm can contain both parallel
                        # loops and scalar effects. Forward its enclosing guard
                        # on this visit only, including for plain Components.
                        statement = copy.copy(statement)
                        statement._uniform_parent_guard = guard
                    build_stmt(ctx, statement)
                    index += 1
                    continue
                # A reset and its count snapshot share one original serial
                # region. Its new locals cross the guard via typed phis; they
                # must not be reread after a later reset or at each iteration.
                dbg_info = _ti_core.DebugInfo(ctx.get_pos_info(statements[first]))
                impl.begin_frontend_if(ctx.ast_builder, guard, dbg_info)
                ctx.ast_builder.begin_frontend_if_true()
                previous = compilation.schedule_guard if compilation is not None else None
                if compilation is not None:
                    compilation.schedule_guard = None
                try:
                    locals_ = build_stmts(ctx, statements[first:index], capture_scope=True)
                finally:
                    if compilation is not None:
                        compilation.schedule_guard = previous
                    ctx.ast_builder.pop_scope()
                ctx.ast_builder.begin_frontend_if_false()
                defaults = {name: empty_value(value) for name, value in locals_.items()}
                ctx.ast_builder.pop_scope()
                for name, value in locals_.items():
                    ctx.create_variable(name, ASTTransformer.merge_branch_value(
                        ctx, name, value, defaults[name], dbg_info))

    @staticmethod
    def build_uniform_loop_branch(ctx, node):
        """Preserve separate scalar and parallel regions of a model branch."""
        compilation = getattr(ctx.deployment.kernel, "_package_compilation", None)
        # Only a kernel-level schedule can pass its predicate to an offloaded
        # helper loop. Inside a task the caller must guard the call itself.
        if (ctx.is_real_function or any(not scope.is_static for scope in ctx.loop_scopes)
                or compilation is not None and compilation.thread_local_call):
            return False
        kind = lambda expression: ASTTransformer.schedule_kind(ctx, expression)
        helpers = compilation.static_preparation.schedule_functions if (
            compilation is not None and compilation.static_preparation is not None
        ) else ()
        scalar_helpers = compilation.static_preparation.scalar_functions if (
            compilation is not None and compilation.static_preparation is not None) else ()
        from taichi_forge.aot._package_export.sources.targets import backend_constant, backend_query, target_condition

        target_config = impl.current_cfg()
        targets = (('lang.impl.current_cfg', impl.current_cfg), ('cfg', target_config),
                   *((name, getattr(_ti_core, name)) for name in ('x64', 'arm64', 'cuda', 'vulkan')))

        def target_kind(expression):
            expression = expression.func if isinstance(expression, ast.Call) else expression
            root = expression
            while isinstance(root, ast.Attribute):
                root = root.value
            if not isinstance(root, ast.Name) or ctx.is_var_declared(root.id):
                return None
            for role, target in targets:
                if ASTTransformer.resolves(ctx, expression, target):
                    return role
            return None

        def target_value(expression):
            if backend_query(expression, target_kind):
                return target_config.arch.name
            return backend_constant(expression, target_kind)

        # Package classification already selected these exact backend guards.
        # Prove the original numerical syntax against the same target facts;
        # actual lowering still visits the static arm in its lexical scope.
        if uniform_range_schedule(node, kind, helpers, scalar_helpers,
                                  select_static=lambda test: None if getattr(compilation, "portable", False)
                                  else target_condition(test, target_value)):
            for branch, truth in ((node.body, True), (node.orelse, False)):
                if not branch:
                    continue
                guard = node.test.ptr if truth else ti_ops.logical_not(node.test.ptr)
                previous = compilation.schedule_guard if compilation is not None else None
                parent_guard = getattr(node, "_uniform_parent_guard", previous)
                if parent_guard is not None:
                    if (getattr(node.test.ptr, "_uniform_extent", None) or (None,))[0] == "dim":
                        # A direct model argument is safe to read in either arm.
                        # Keep nested guards in SSA so offload can describe the
                        # range to prepare, including an inactive fallback.
                        guard = ti_ops.bit_and(ti_ops.cmp_ne(parent_guard, 0), ti_ops.cmp_ne(guard, 0))
                    else:
                        guard = ti_ops.logical_and(parent_guard, guard)
                if compilation is not None:
                    compilation.schedule_guard = guard
                try:
                    with ctx.deployment.input_condition(node.test.ptr, truth), ctx.variable_scope_guard():
                        ASTTransformer.build_guarded_schedule(ctx, branch, guard)
                finally:
                    if compilation is not None:
                        compilation.schedule_guard = previous
            return True
        if node.orelse or len(node.body) != 1 or not isinstance(node.body[0], ast.For):
            return False
        loop = node.body[0]

        def safe_bound(value):
            if isinstance(value, (ast.Name, ast.Constant)):
                return True
            if isinstance(value, ast.Attribute):
                return safe_bound(value.value)
            if isinstance(value, ast.Tuple):
                return all(safe_bound(item) for item in value.elts)
            if isinstance(value, ast.UnaryOp) and isinstance(value.op, (ast.UAdd, ast.USub)):
                return safe_bound(value.operand)
            if isinstance(value, ast.BinOp) and isinstance(value.op, (ast.Add, ast.Sub, ast.Mult)):
                return safe_bound(value.left) and safe_bound(value.right)
            return False

        decorator = ASTTransformer.get_decorator(ctx, loop.iter)
        iterator = loop.iter
        if decorator == "grouped":
            if len(iterator.args) != 1:
                return False
            iterator = iterator.args[0]
            decorator = ASTTransformer.get_decorator(ctx, iterator)
        if decorator == "ndrange" or (
            isinstance(iterator, ast.Call) and isinstance(iterator.func, ast.Name) and iterator.func.id == "range"
        ):
            if iterator.keywords or not all(safe_bound(arg) for arg in iterator.args):
                return False
        elif isinstance(iterator, (ast.Name, ast.Attribute)):
            # Inspect the iterator under its original branch too. Resolving a
            # conditional Field records a presence requirement, even before
            # the actual loop is lowered below.
            with ctx.deployment.input_condition(node.test.ptr, True):
                operand = build_stmt(ctx, iterator)
                operand = ctx.deployment.field_operand(ctx, operand, for_loop=True)
            if not isinstance(operand, (any_array.AnyArray, any_array.ModelTensorArray)):
                return False
        else:
            return False
        loop._uniform_loop_guard = node.test.ptr
        # The conditional's lexical scope must not leak loop-local aliases.
        with ctx.deployment.input_condition(node.test.ptr, True), ctx.variable_scope_guard():
            build_stmt(ctx, loop)
        return True

    @staticmethod
    def portable_device_predicate(ctx, predicate):
        """Return a prepare-time predicate for a source-level device comparison."""
        from taichi_forge.aot._package_export.sources.targets import prepare_condition
        from taichi_forge.lang import misc
        from taichi_forge.lang.enums import DeviceCapability

        roles = (("lang.impl.current_cfg", impl.current_cfg), ("cfg", impl.current_cfg()),
                 ("get_runtime", impl.get_runtime), ("DeviceCapability", DeviceCapability),
                 ("is_extension_supported", misc.is_extension_supported), ("extension", misc.extension),
                 *((name, getattr(misc, name)) for name in ("cpu", "x64", "arm64", "cuda", "vulkan")))

        def kind(node):
            root = node
            while isinstance(root, ast.Attribute):
                root = root.value
            if isinstance(root, ast.Name) and not ctx.is_var_declared(root.id):
                return next((role for role, target in roles
                             if ASTTransformer.resolves(ctx, node, target)), None)
            return None

        condition = prepare_condition(predicate, kind)
        if condition is None:
            return None

        def lower(term):
            op, *args = term
            if op == "target_mask":
                intrinsic, arg = _ti_core.InternalOp.unified_target_matches, args[0]
            elif op == "capability":
                intrinsic = _ti_core.InternalOp.unified_has_device_capability
                arg = _ti_core._device_capability_id(args[0])
            elif op == "extension":
                intrinsic = _ti_core.InternalOp.unified_has_extension
                arg = int(getattr(misc.extension, args[0]))
            elif op == "not":
                return ti_ops.logical_not(lower(args[0]))
            else:
                result = lower(args[0])
                combine = ti_ops.bit_and if op == "and" else ti_ops.bit_or
                for part in args[1:]:
                    result = combine(result, lower(part))
                return result
            return Expr(_ti_core.insert_internal_func_call(intrinsic, make_expr_group([arg])))

        if condition in (("target_mask", 0), ("target_mask", 7)):
            return bool(condition[1])
        value = lower(condition)
        if condition[0] == "target_mask":
            value._portable_device_mask = condition[1]
            value._uniform_extent = condition
        value._portable_prepare_condition = True
        value._model_uniform = True
        return value

    @staticmethod
    def build_branch_test(ctx, test):
        is_static = ASTTransformer.get_decorator(ctx, test) == "static"
        if (is_static and ctx.deployment is not None and len(test.args) == 1
                and isinstance(test.args[0], (ast.BoolOp, ast.UnaryOp, ast.Call))
                and getattr(getattr(ctx.deployment.kernel, "_package_compilation", None), "portable", False)):
            predicate = ASTTransformer.portable_device_predicate(ctx, test.args[0])
            if predicate is not None:
                test.ptr = predicate
                return True
        build_stmt(ctx, test)
        return is_static

    @staticmethod
    def build_device_return(ctx, node):
        """Join two terminal return values before the ordinary return lowering."""
        if not all(arm and isinstance(arm[-1], ast.Return) and arm[-1].value is not None
                   for arm in (node.body, node.orelse)):
            return False
        # This key cannot shadow a Python variable in the source.
        name = "$device_return"
        dbg = _ti_core.DebugInfo(ctx.get_pos_info(node))
        with ctx.non_static_if_guard(node):
            impl.begin_frontend_if(ctx.ast_builder, node.test.ptr, dbg)
            values = []
            for taken, arm in ((True, node.body), (False, node.orelse)):
                if taken:
                    ctx.ast_builder.begin_frontend_if_true()
                else:
                    ctx.ast_builder.begin_frontend_if_false()
                with ctx.deployment.input_condition(node.test.ptr, taken):
                    target = ast.copy_location(ast.Name(id=name, ctx=ast.Store()), arm[-1])
                    bind = ast.copy_location(ast.Assign(targets=[target], value=arm[-1].value), arm[-1])
                    value = build_stmts(ctx, [*arm[:-1], bind], capture_scope=True)[name]
                    # Match build_Return's scalar conversion on each path
                    # before joining (e.g. one arm returns an int literal).
                    types = ctx.func.return_type
                    if types and len(types) == 1 and id(types[0]) in primitive_types.type_ids:
                        value = impl.expr_init(ti_ops.cast(value, types[0]))
                    values.append(value)
                ctx.ast_builder.pop_scope()
            result = ASTTransformer.merge_branch_value(ctx, name, *values, dbg)
        with ctx.variable_scope_guard():
            ctx.create_variable(name, result)
            read = ast.copy_location(ast.Name(id=name, ctx=ast.Load()), node)
            build_stmt(ctx, ast.copy_location(ast.Return(value=read), node))
        return True

    @staticmethod
    def build_If(ctx, node):
        is_static_if = ASTTransformer.build_branch_test(ctx, node.test)

        # An inline helper can run several times in one capture. Collect
        # every outcome for each source location before device lowering.
        if (is_static_if and ctx.deployment is not None and hasattr(ctx.deployment, "_inline_arms")
                and ctx.func.func in ctx.deployment.inline_functions and hasattr(node, "lineno")):
            # An integer mask can select a branch just as a comparison can.
            # Never invoke a user conversion or freeze a model/device guard.
            value = node.test.ptr
            # Logical negation of a static integer can produce numpy.bool_.
            known = type(value) is bool or type(value) is int or type(value) is np.bool_
            outcome = bool(value) if known else None
            ctx.deployment._inline_arms.add((ctx.func, node.lineno, node.col_offset, outcome))

        device_mask = getattr(node.test.ptr, "_portable_device_mask", None)
        if getattr(node.test.ptr, "_portable_prepare_condition", False):
            branch = terminal_value_branch(node, ctx.deployment_body) or node
            if ASTTransformer.build_device_return(ctx, branch):
                return node
        if device_mask is not None:
            from taichi_forge.aot._package_export.sources.errors import is_error_interface
            from taichi_forge.lang.misc import loop_config

            if all(isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
                   and ASTTransformer.resolves(ctx, s.value.func, loop_config)
                   for s in (*node.body, *node.orelse)):
                for mask, statements in ((device_mask, node.body), (7 ^ device_mask, node.orelse)):
                    if not statements:
                        continue
                    previous = ctx.ast_builder.set_device_loop_mask(mask)
                    try:
                        build_stmts(ctx, statements)
                    finally:
                        ctx.ast_builder.set_device_loop_mask(previous)
                return node

            for unavailable, body, required in ((node.orelse, node.body, device_mask),
                                                (node.body, node.orelse, 7 ^ device_mask)):
                if is_error_interface(ast.Module(body=unavailable, type_ignores=[]), ctx.global_vars):
                    impl.call_internal("unified_require_device", required, with_runtime_context=False)
                    build_stmts(ctx, body)
                    return node

        if is_static_if:
            model_test = is_model_value(node.test.ptr)
            truth = getattr(node.test.ptr, "_uniform_truth", None) if model_test else bool(node.test.ptr)
            if (ctx.deployment is not None and ctx.func is getattr(ctx.deployment, "kernel", None)
                    and hasattr(ctx.deployment, "_static_arms") and hasattr(node, "lineno")):
                arms = ctx.deployment._static_arms.setdefault((node.lineno, node.col_offset), set())
                arms.add(truth if not model_test else None)
            if truth is not None:
                statements = node.body if truth else node.orelse
                guard = getattr(node, "_uniform_parent_guard", None)
                if guard is not None:
                    ASTTransformer.build_guarded_schedule(ctx, statements, guard)
                else:
                    build_stmts(ctx, statements)
                return node

            if ctx.deployment is not None and model_test:
                branch = terminal_value_branch(node, ctx.deployment_body)
                if branch is not None and ASTTransformer.build_device_return(ctx, branch):
                    return node

        # Prepare folds a device branch before resolving its helpers and
        # offloading loops. An empty range would still expose its body to a
        # target lacking the device operation (e.g. a CPU workgroup barrier).
        if (is_static_if and is_model_value(node.test.ptr) and ctx.deployment is not None
                and not getattr(node.test.ptr, "_portable_prepare_condition", False)):
            if ASTTransformer.build_uniform_loop_branch(ctx, node):
                return node

        with ctx.non_static_if_guard(node):
            stmt_dbg_info = _ti_core.DebugInfo(ctx.get_pos_info(node))
            impl.begin_frontend_if(ctx.ast_builder, node.test.ptr, stmt_dbg_info)
            ctx.ast_builder.begin_frontend_if_true()
            with ctx.deployment.input_condition(node.test.ptr, True) if ctx.deployment is not None else nullcontext():
                true_scope = build_stmts(ctx, node.body, capture_scope=True)
            ctx.ast_builder.pop_scope()
            ctx.ast_builder.begin_frontend_if_false()
            with ctx.deployment.input_condition(node.test.ptr, False) if ctx.deployment is not None else nullcontext():
                false_scope = build_stmts(ctx, node.orelse, capture_scope=True)
            ctx.ast_builder.pop_scope()
            for name in true_scope:
                if name in false_scope:
                    # Compile each branch with an independent symbol scope.
                    # New names become visible only after both paths define them.
                    if not ASTTransformer.is_branch_runtime_value(true_scope[name]) and not (
                            ASTTransformer.is_branch_runtime_value(false_scope[name])):
                        continue
                    ctx.create_variable(name, ASTTransformer.merge_branch_value(
                        ctx, name, true_scope[name], false_scope[name], stmt_dbg_info))
        return None

    @staticmethod
    def build_Expr(ctx, node):
        build_stmt(ctx, node.value)
        return None

    @staticmethod
    def build_IfExp(ctx, node):
        is_static_if = ASTTransformer.build_branch_test(ctx, node.test)
        # In static(x if target else y), select the arm before capturing
        # resources or model dimensions from a different target.
        if ctx.is_in_static_scope() and isinstance(node.test.ptr, (bool, np.bool_, int, np.integer)):
            node.ptr = build_stmt(ctx, node.body if node.test.ptr else node.orelse)
            return node.ptr

        if is_static_if and is_model_value(node.test.ptr):
            truth = getattr(node.test.ptr, "_uniform_truth", None)
            if truth is not None:
                node.ptr = build_stmt(ctx, node.body if truth else node.orelse)
                return node.ptr

        if is_static_if and not is_model_value(node.test.ptr):
            if node.test.ptr:
                node.ptr = build_stmt(ctx, node.body)
            else:
                node.ptr = build_stmt(ctx, node.orelse)
            return node.ptr

        build_stmt(ctx, node.body)
        build_stmt(ctx, node.orelse)

        has_tensor_type = False
        if isinstance(node.test.ptr, expr.Expr) and node.test.ptr.is_tensor():
            has_tensor_type = True
        if isinstance(node.body.ptr, expr.Expr) and node.body.ptr.is_tensor():
            has_tensor_type = True
        if isinstance(node.orelse.ptr, expr.Expr) and node.orelse.ptr.is_tensor():
            has_tensor_type = True

        if has_tensor_type:
            if isinstance(node.test.ptr, expr.Expr) and node.test.ptr.is_tensor():
                raise TaichiSyntaxError(
                    "Using conditional expression for element-wise select operation on "
                    "Taichi vectors/matrices is deprecated and removed starting from Taichi v1.5.0 "
                    'Please use "ti.select" instead.'
                )
            node.ptr = ti_ops.select(node.test.ptr, node.body.ptr, node.orelse.ptr)
            return node.ptr

        node.ptr = ti_ops.ifte(node.test.ptr, node.body.ptr, node.orelse.ptr)
        return node.ptr

    @staticmethod
    def _is_string_mod_args(msg):
        # 1. str % (a, b, c, ...)
        # 2. str % single_item
        # Note that |msg.right| may not be a tuple.
        return (
            isinstance(msg, ast.BinOp)
            and isinstance(msg.op, ast.Mod)
            and isinstance(msg.left, ast.Constant)
            and isinstance(msg.left.value, str)
        )

    @staticmethod
    def _handle_string_mod_args(ctx, node):
        msg = build_stmt(ctx, node.left)
        args = build_stmt(ctx, node.right)
        if not isinstance(args, collections.abc.Sequence):
            args = (args,)
        args = [expr.Expr(x).ptr for x in args]
        return msg, args

    @staticmethod
    def ti_format_list_to_assert_msg(raw):
        # TODO: ignore formats here for now
        entries, _ = impl.ti_format_list_to_content_entries([raw])
        msg = ""
        args = []
        for entry in entries:
            if isinstance(entry, str):
                msg += entry.replace("%", "%%")
            elif isinstance(entry, _ti_core.Expr):
                ty = entry.get_rvalue_type()
                if ty in primitive_types.real_types:
                    msg += "%f"
                elif ty in primitive_types.integer_types:
                    msg += "%d"
                else:
                    raise TaichiSyntaxError(f"Unsupported data type: {type(ty)}")
                args.append(entry)
            else:
                raise TaichiSyntaxError(f"Unsupported type: {type(entry)}")
        return msg, args

    @staticmethod
    def build_Assert(ctx, node):
        extra_args = []
        if node.msg is not None:
            if ASTTransformer._is_string_mod_args(node.msg):
                msg, extra_args = ASTTransformer._handle_string_mod_args(ctx, node.msg)
            else:
                msg = build_stmt(ctx, node.msg)
                if isinstance(node.msg, ast.Constant):
                    msg = str(msg).replace("%", "%%")
                elif isinstance(msg, collections.abc.Sequence) and len(msg) > 0 and msg[0] == "__ti_format__":
                    msg, extra_args = ASTTransformer.ti_format_list_to_assert_msg(msg)
                else:
                    raise TaichiSyntaxError(f"assert info must be constant or formatted string, not {type(msg)}")
        else:
            msg = unparse(node.test).replace("%", "%%")
        test = build_stmt(ctx, node.test)
        msg = msg.strip()
        if impl.current_cfg().debug:
            filename = os.path.basename(ctx.file).replace("%", "%%")
            msg += f"\n  at {filename}:{node.lineno + ctx.lineno_offset} in {ctx.func.func.__name__}"
        impl.ti_assert(test, msg, extra_args, _ti_core.DebugInfo(ctx.get_pos_info(node)))
        return None

    @staticmethod
    def build_Break(ctx, node):
        if ctx.is_in_static_for():
            nearest_non_static_if: ast.If = ctx.current_loop_scope().nearest_non_static_if
            if nearest_non_static_if:
                msg = ctx.get_pos_info(nearest_non_static_if.test)
                msg += (
                    "You are trying to `break` a static `for` loop, "
                    "but the `break` statement is inside a non-static `if`. "
                )
                raise TaichiSyntaxError(msg)
            ctx.set_loop_status(LoopStatus.Break)
        else:
            ctx.ast_builder.insert_break_stmt(_ti_core.DebugInfo(ctx.get_pos_info(node)))
        return None

    @staticmethod
    def build_Continue(ctx, node):
        if ctx.is_in_static_for():
            nearest_non_static_if: ast.If = ctx.current_loop_scope().nearest_non_static_if
            if nearest_non_static_if:
                msg = ctx.get_pos_info(nearest_non_static_if.test)
                msg += (
                    "You are trying to `continue` a static `for` loop, "
                    "but the `continue` statement is inside a non-static `if`. "
                )
                raise TaichiSyntaxError(msg)
            ctx.set_loop_status(LoopStatus.Continue)
        else:
            ctx.ast_builder.insert_continue_stmt(_ti_core.DebugInfo(ctx.get_pos_info(node)))
        return None

    @staticmethod
    def build_Pass(ctx, node):
        return None


build_stmt = ASTTransformer()


def build_stmts(ctx, stmts, *, capture_scope=False):
    with ctx.variable_scope_guard():
        for stmt in stmts:
            if ctx.returned != ReturnStatus.NoReturn or ctx.loop_status() != LoopStatus.Normal:
                break
            else:
                build_stmt(ctx, stmt)
        if capture_scope:
            return dict(ctx.current_scope())
    return stmts
