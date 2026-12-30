import ast
from dataclasses import replace
import functools
import inspect
import operator
import os
import sys
import threading
import time
import typing
import types
import warnings
import weakref

import numpy as np
import taichi_forge.lang
from taichi_forge._lib import core as _ti_core
from taichi_forge.lang import _torch_saved, impl, ops, runtime_ops
from taichi_forge.lang.any_array import AnyArray
from taichi_forge.lang._definition import CallableDefinition, guarded_template_reads
from taichi_forge.lang._compile_profile import python_compile_profile_event
from taichi_forge.lang.argpack import ArgPackType, ArgPack
from taichi_forge.lang.ast import (
    ASTTransformerContext,
    KernelSimplicityASTChecker,
    transform_tree,
)
from taichi_forge.lang.ast._inline_ir import InlineSyntax, UnsupportedInlineResult, scalar_key
from taichi_forge.lang.ast.ast_transformer_utils import ReturnStatus
from taichi_forge.lang.enums import AutodiffMode, Layout
from taichi_forge.lang.exception import (
    TaichiCompilationError,
    TaichiRuntimeError,
    TaichiRuntimeTypeError,
    TaichiSyntaxError,
    TaichiTypeError,
    handle_exception_from_cpp,
)
from taichi_forge.lang.expr import Expr
from taichi_forge.lang.kernel_arguments import KernelArgument, decl_scalar_arg
from taichi_forge.lang.matrix import MatrixType
from taichi_forge.lang.shell import _shell_pop_print
from taichi_forge.lang.struct import StructType
from taichi_forge.lang.util import cook_dtype, has_paddle, has_pytorch, to_taichi_type
from taichi_forge.types import (
    ndarray_type,
    primitive_types,
    ray_type,
    sparse_matrix_builder,
    template,
    texture_type,
)
from taichi_forge.types.compound_types import CompoundType
from taichi_forge.types._argument_descriptor import describe_annotation
from taichi_forge.types.utils import is_signed

from taichi_forge import _logging

_SOURCE_TEMPLATE_CACHE = os.environ.get("TI_SOURCE_TEMPLATE_CACHE", "1") != "0"


def _uses_cpu_fortran_layout(array):
    if (
        not isinstance(array, np.ndarray)
        or array.flags.c_contiguous
        or not array.flags.f_contiguous
    ):
        return False
    config = impl.current_cfg()
    # Unscalarized tensor loads require packed components. Keep their existing
    # staging path when users explicitly disable both scalarization passes.
    return config.arch in (_ti_core.Arch.x64, _ti_core.Arch.arm64) and (
        config.real_matrix_scalarize or config.force_scalarize_matrix
    )


def func(fn, is_real_function=False):
    """Marks a function as callable in Taichi-scope.

    This decorator transforms a Python function into a Taichi one. Taichi
    will JIT compile it into native instructions.

    Args:
        fn (Callable): The Python function to be decorated
        is_real_function (bool): Whether the function is a real function

    Returns:
        Callable: The decorated function

    Example::

        >>> @ti.func
        >>> def foo(x):
        >>>     return x + 2
        >>>
        >>> @ti.kernel
        >>> def run():
        >>>     print(foo(40))  # 42
    """
    compiled_template = getattr(fn, "_taichi_compiled_template", None)
    is_classfunc = (
        compiled_template.is_class
        if compiled_template is not None
        else _inside_class(2 + is_real_function)
    )

    fun = Func(fn, _classfunc=is_classfunc, is_real_function=is_real_function)

    @functools.wraps(fn)
    def decorated(*args, **kwargs):
        return fun.__call__(*args, **kwargs)

    decorated._is_taichi_function = True
    decorated._is_real_function = is_real_function
    decorated.func = fun
    return decorated


def real_func(fn):
    return func(fn, is_real_function=True)


def pyfunc(fn):
    """Marks a function as callable in both Taichi and Python scopes.

    When called inside the Taichi scope, Taichi will JIT compile it into
    native instructions. Otherwise it will be invoked directly as a
    Python function.

    See also :func:`~taichi_forge.lang.kernel_impl.func`.

    Args:
        fn (Callable): The Python function to be decorated

    Returns:
        Callable: The decorated function
    """
    compiled_template = getattr(fn, "_taichi_compiled_template", None)
    is_classfunc = (
        compiled_template.is_class
        if compiled_template is not None
        else _inside_class(2)
    )
    fun = Func(fn, _classfunc=is_classfunc, _pyfunc=True)

    @functools.wraps(fn)
    def decorated(*args, **kwargs):
        return fun.__call__(*args, **kwargs)

    decorated._is_taichi_function = True
    decorated._is_real_function = False
    decorated.func = fun
    return decorated


def _get_tree_and_ctx(
    self,
    excluded_parameters=(),
    is_kernel=True,
    arg_features=None,
    args=None,
    ast_builder=None,
    is_real_function=False,
):
    profile_prefix = f"python.frontend.{self.func.__name__}"
    tree, definition = self._definition.acquire(cache=_SOURCE_TEMPLATE_CACHE)
    with python_compile_profile_event(f"{profile_prefix}.global_vars"):
        global_vars = self._definition.scope()

    if is_kernel or is_real_function:
        # inject template parameters into globals
        for i in self.template_slot_locations:
            template_var_name = self.arguments[i].name
            global_vars[template_var_name] = args[i]

    with python_compile_profile_event(f"{profile_prefix}.context"):
        ctx = ASTTransformerContext(
            excluded_parameters=excluded_parameters,
            is_kernel=is_kernel,
            func=self,
            arg_features=arg_features,
            global_vars=global_vars,
            # Kernels and real functions declare runtime arguments from their
            # features. Only inlined functions bind the actual call expressions.
            argument_data=args if not (is_kernel or is_real_function) else None,
            src=definition.lines,
            start_lineno=definition.start_lineno,
            file=definition.filename,
            ast_builder=ast_builder,
            is_real_function=is_real_function,
            source_info_cache=definition.source_info_cache,
        )
    return tree, ctx


def _has_explicit_loop_block_dim(tree):
    """Whether the kernel source owns a ti.loop_config(block_dim=...) choice."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = None
        if isinstance(node.func, ast.Attribute):
            name = node.func.attr
        elif isinstance(node.func, ast.Name):
            name = node.func.id
        if name == "loop_config" and any(
            keyword.arg == "block_dim" for keyword in node.keywords
        ):
            return True
    return False


def _process_args(self, args, kwargs):
    # The overwhelmingly common launch form already has an exact positional
    # binding.  In that case arity itself proves that no default is missing,
    # no argument is duplicated, and no keyword is unexpected.  Avoid
    # rebuilding and rescanning the complete signature on every launch.
    if not kwargs and len(args) == len(self.arguments):
        return args

    ret = [argument.default for argument in self.arguments]
    len_args = len(args)

    if len_args > len(ret):
        arg_str = ", ".join([str(arg) for arg in args])
        expected_str = ", ".join(
            [f"{arg.name} : {arg.annotation}" for arg in self.arguments]
        )
        msg = f"Too many arguments. Expected ({expected_str}), got ({arg_str})."
        raise TaichiSyntaxError(msg)

    for i, arg in enumerate(args):
        ret[i] = arg

    for key, value in kwargs.items():
        found = False
        for i, arg in enumerate(self.arguments):
            if key == arg.name:
                if i < len_args:
                    raise TaichiSyntaxError(f"Multiple values for argument '{key}'.")
                ret[i] = value
                found = True
                break
        if not found:
            raise TaichiSyntaxError(f"Unexpected argument '{key}'.")

    for i, arg in enumerate(ret):
        if arg is inspect.Parameter.empty:
            if self.arguments[i].annotation is inspect._empty:
                raise TaichiSyntaxError(
                    f"Parameter `{self.arguments[i].name}` missing."
                )
            else:
                raise TaichiSyntaxError(
                    f"Parameter `{self.arguments[i].name} : {self.arguments[i].annotation}` missing."
                )

    return ret


class Func:
    function_counter = 0

    def __init__(self, _func, _classfunc=False, _pyfunc=False, is_real_function=False):
        self.func = _func
        self._definition = CallableDefinition(_func, is_class=_classfunc)
        self.func_id = Func.function_counter
        Func.function_counter += 1
        self.compiled = None
        self.classfunc = self._definition.is_class
        self.pyfunc = _pyfunc
        self.is_real_function = is_real_function
        self.arguments = []
        self.return_type = None
        self.extract_arguments()
        self.template_slot_locations = []
        for i, arg in enumerate(self.arguments):
            if isinstance(arg.annotation, template):
                self.template_slot_locations.append(i)
        self.mapper = TaichiCallableTemplateMapper(
            self.arguments, self.template_slot_locations
        )
        self.taichi_functions = {}  # The |Function| class in C++
        self.has_print = False
        self._compiled_program = None
        self._real_function_cache_variants = {}
        self._next_real_function_variant_id = 0
        # P9.A-2 (F2) — set to True once auto_real_function promotes this
        # Func from inline AST expansion to is_real_function=True. Stays True
        # for the rest of the runtime; we never demote back.
        self._auto_promoted = False

    def _ensure_real_function_cache_current_program(self):
        prog = impl.get_runtime().prog
        if self._compiled_program is prog:
            return
        self.compiled = {}
        self.taichi_functions = {}
        self._real_function_cache_variants = {}
        self._next_real_function_variant_id = 0
        self._compiled_program = prog

    def _real_function_compile_variant(self):
        current_kernel = impl.get_runtime().current_kernel
        tier = None
        if current_kernel is not None:
            tier = current_kernel.opt_level
        if tier is None:
            tier = impl.default_cfg().compile_tier
        return (tier,)

    def _real_function_variant_id(self, instance_id):
        variant = (instance_id, self._real_function_compile_variant())
        variant_id = self._real_function_cache_variants.get(variant)
        if variant_id is None:
            variant_id = self._next_real_function_variant_id
            self._next_real_function_variant_id += 1
            self._real_function_cache_variants[variant] = variant_id
        return variant_id

    def _can_auto_promote(self, arguments=None, *, allow_spirv=False):
        """P9.A-2 (F2) — structural eligibility for auto-promotion.

        Conditions (all must hold):
        - Not already real_function and not pyfunc (pyfunc has dual-scope
          semantics; do not change its IR shape).
        - LLVM backend, or the explicitly admitted SPIR-V value-function ABI.
        - Caller kernel is not in autodiff (real_function has separate
          autodiff handling that we do not auto-engage).
        - All non-template parameters carry an explicit type annotation
          (extract_arguments enforces this for is_real_function=True at
          construction; we re-validate here because the original ctor was
          called with is_real_function=False).
        """
        if self.is_real_function or self.pyfunc:
            return False
        runtime = impl.get_runtime()
        if runtime.current_kernel is None:
            return False
        if runtime.current_kernel.autodiff_mode != AutodiffMode.NONE:
            return False
        if not (_ti_core.arch_uses_llvm(impl.default_cfg().arch)
                or (allow_spirv and impl.default_cfg().arch == _ti_core.Arch.vulkan)):
            return False
        for kernel_arg in self.arguments if arguments is None else arguments:
            anno = kernel_arg.annotation
            if isinstance(anno, template):
                continue
            if anno is inspect.Parameter.empty:
                return False
        return True

    def _should_auto_promote(self):
        """P9.A-2 (F2) — telemetry-driven trigger.

        Promote once observed inline expansion cost crosses
        cfg.auto_real_function_threshold_us AND we have at least 2 prior
        inline expansions. The 2-call lower bound prevents one-off heavy
        traces from triggering needless C++ codegen for cold paths.
        """
        cfg = impl.default_cfg()
        if not cfg.auto_real_function:
            return False
        runtime = impl.get_runtime()
        stats = runtime._ti_func_expansion_stats.get(self.func_id)
        if stats is None:
            return False
        if stats["call_count"] < 2:
            return False
        threshold_ns = int(cfg.auto_real_function_threshold_us) * 1000
        if stats["cumulative_ns"] < threshold_ns:
            return False
        return True

    def __call__(self, *args, **kwargs):
        args = _process_args(self, args, kwargs)

        if not impl.inside_kernel():
            if not self.pyfunc:
                raise TaichiSyntaxError(
                    "Taichi functions cannot be called from Python-scope."
                )
            return self.func(*args)

        # P9.A-2 (F2) — auto_real_function: one-shot promotion check before
        # entering the inline path. Once promoted, stays promoted.
        kernel = impl.get_runtime().current_kernel
        deployment = getattr(kernel, "_deployment_context", None)
        if self._auto_promoted and kernel.autodiff_mode != AutodiffMode.NONE:
            # Promotion is a primal optimization. Keep its cached function and
            # expand the original DSL body into the differentiated caller.
            return self._call_inline(args, deployment)
        if deployment is not None:
            if self.is_real_function:
                return deployment.call_real_function(self, args)
            compilation = getattr(impl.get_runtime().current_kernel, "_package_compilation", None)
            function = compilation.library_function(self, args) if compilation is not None else None
            if function is not None:
                return deployment.call_real_function(function, args)
        elif not self.is_real_function:
            library = getattr(impl.get_runtime().current_kernel, '_jit_function_library', None)
            function = library.library_function(self, args) if library is not None else None
            if function is not None:
                return function(*args)
        if deployment is None and not self.is_real_function and not self._auto_promoted:
            if self._can_auto_promote() and self._should_auto_promote():
                self._auto_promoted = True
                self.is_real_function = True
                stats = impl.get_runtime()._ti_func_expansion_stats.get(self.func_id)
                if stats is not None:
                    stats["promoted"] = True

        if self.is_real_function:
            if impl.get_runtime().current_kernel.autodiff_mode != AutodiffMode.NONE:
                raise TaichiSyntaxError(
                    "Real function in gradient kernels unsupported."
                )
            self._ensure_real_function_cache_current_program()
            instance_id, arg_features = self.mapper.lookup(args)
            variant_id = self._real_function_variant_id(instance_id)
            key = _ti_core.FunctionKey(self.func.__name__, self.func_id, variant_id)
            if self.compiled is None:
                self.compiled = {}
            if key.instance_id not in self.compiled:
                self.do_compile(key=key, args=args, arg_features=arg_features)
            return self.func_call_rvalue(key=key, args=args)
        return self._call_inline(args, deployment)

    def _call_inline(self, args, deployment):
        runtime = impl.get_runtime()
        kernel = runtime.current_kernel
        if deployment is not None:
            compilation = getattr(kernel, "_package_compilation", None)
            if compilation is not None and compilation.portable and compilation.capture_cache is not None:
                deployment.inline_functions.add(self.func)
        if (
            runtime.inline_ir_cache
            and deployment is None
            and _SOURCE_TEMPLATE_CACHE
            and not self.pyfunc
            and not impl.default_cfg().auto_real_function
            and kernel is not None
            and runtime.compiling_callable is kernel.kernel_cpp
            and not runtime.unrolling_hard_limit
            and not runtime.unrolling_kernel_hard_limit
            and (not runtime.func_inline_depth_limit or runtime.func_inline_depth < runtime.func_inline_depth_limit)
        ):
            return self._call_with_inline_ir(kernel, args)
        return self._expand_inline(args)

    def _expand_inline(self, args, tree=None, ctx=None):
        runtime = impl.get_runtime()
        # An ineligible syntax proof still has an untouched tree and scope.
        # Lower that same tree once, with the caller's control-flow owner.
        builder = runtime.compiling_callable.ast_builder()
        if tree is None:
            tree, ctx = _get_tree_and_ctx(self, is_kernel=False, args=args, ast_builder=builder)
        else:
            ctx.ast_builder = builder
        # Only ordinary expansion consumes the Python recursion budget.
        depth_limit = getattr(runtime, "func_inline_depth_limit", 0)
        runtime.func_inline_depth += 1
        try:
            if depth_limit and runtime.func_inline_depth > depth_limit:
                raise TaichiCompilationError(
                    f"@ti.func inline depth exceeded "
                    f"func_inline_depth_limit={depth_limit}. Either raise the "
                    f"limit via ti.init(func_inline_depth_limit=...) or mark "
                    f"the innermost function with is_real_function=True so "
                    f"the inliner stops at a C++ call site."
                )
            # P9.A-1 (F1) — measure AST inline expansion wall time.
            # Active when profile flag is set or auto_real_function is on
            # (the latter needs the data to drive the F2 heuristic).
            measure = (
                runtime._ti_func_expansion_profile
                or impl.default_cfg().auto_real_function
            )
            with python_compile_profile_event(
                f"python.func.inline_transform:{self.func.__name__}"
            ):
                if measure:
                    t0 = time.perf_counter_ns()
                    ret = transform_tree(tree, ctx)
                    dt_ns = time.perf_counter_ns() - t0
                    self._record_inline_expansion(dt_ns)
                else:
                    ret = transform_tree(tree, ctx)
        finally:
            runtime.func_inline_depth -= 1
        if self.return_type and ctx.returned != ReturnStatus.ReturnedValue:
            raise TaichiSyntaxError(
                "Function has a return type but does not have a return statement"
            )
        return ret

    def _record_inline_expansion(self, elapsed_ns):
        stats = impl.get_runtime()._ti_func_expansion_stats.setdefault(
            self.func_id,
            {"name": self.func.__name__, "call_count": 0, "cumulative_ns": 0, "max_ns": 0, "promoted": False},
        )
        stats["call_count"] += 1
        stats["cumulative_ns"] += elapsed_ns
        stats["max_ns"] = max(stats["max_ns"], elapsed_ns)

    def _call_with_inline_ir(self, kernel, args):
        runtime = impl.get_runtime()
        started = time.perf_counter_ns() if runtime._ti_func_expansion_profile else None
        # Scalar value arguments only; references/resources keep normal lowering.
        syntax = getattr(self, "_inline_ir_syntax", None)
        if syntax is not None and not syntax.safe:
            return self._expand_inline(args)
        if self.return_type is not None and (
            len(self.return_type) != 1 or id(self.return_type[0]) not in primitive_types.type_ids
        ):
            return self._expand_inline(args)
        signature, dtypes, values = [], [], []
        for argument, value in zip(self.arguments, args):
            annotation = argument.annotation
            if isinstance(annotation, template):
                key = scalar_key(value)
                if key is None:
                    return self._expand_inline(args)
                signature.append(("static", key))
                dtypes.append(None)
                continue
            if annotation is not inspect.Parameter.empty and id(annotation) not in primitive_types.type_ids:
                return self._expand_inline(args)
            if type(value) is not Expr and type(value) not in (int, float, bool):
                return self._expand_inline(args)
            value = Expr(value)
            if value.is_tensor() or value.is_struct():
                return self._expand_inline(args)
            dtype = value.ptr.get_rvalue_type()
            if dtype not in primitive_types.all_types:
                return self._expand_inline(args)
            signature.append(("value", dtype))
            dtypes.append(dtype)
            values.append(value)

        tree = ctx = None
        if syntax is None:
            tree, ctx = _get_tree_and_ctx(self, is_kernel=False, args=args)
            syntax = InlineSyntax(tree)
            self._inline_ir_syntax = syntax
        dependencies = syntax.dependency_key(self._definition.scope())
        if dependencies is None:
            return self._expand_inline(args, tree, ctx)
        if kernel._inline_ir_cache is None:
            kernel._inline_ir_cache = {}
        key = (self, tuple(signature), dependencies)
        cached = kernel._inline_ir_cache.get(key)
        if cached is False:
            return self._expand_inline(args)
        if cached is None:
            if tree is None:
                tree, ctx = _get_tree_and_ctx(self, is_kernel=False, args=args)
            fn = kernel.kernel_cpp.create_inline_function(self.func.__name__)

            def body():
                runtime = impl.get_runtime()
                caller = runtime.compiling_callable
                runtime.compiling_callable = fn
                try:
                    ctx.ast_builder = fn.ast_builder()
                    ctx.argument_data = [
                        value if dtype is None else decl_scalar_arg(dtype, argument.name, 0)
                        for argument, value, dtype in zip(self.arguments, args, dtypes)
                    ]
                    fn.finalize_params()
                    with python_compile_profile_event(f"python.func.inline_transform:{self.func.__name__}"):
                        result = transform_tree(tree, ctx)
                    # A Python constant return remains usable in ti.static;
                    # replacing it with an IR expression would change semantics.
                    if type(result) is not Expr:
                        raise UnsupportedInlineResult()
                    result = Expr(result)
                    if result.ptr.get_rvalue_type() not in primitive_types.all_types:
                        raise UnsupportedInlineResult()
                    fn.insert_ret(result.ptr.get_rvalue_type())
                    ctx.ast_builder.create_kernel_exprgroup_return(
                        impl.make_expr_group([result]), _ti_core.DebugInfo(runtime.get_current_src_info())
                    )
                    return result.ptr.is_lvalue()
                finally:
                    runtime.compiling_callable = caller

            try:
                with python_compile_profile_event(f"python.func.inline_ir_build:{self.func.__name__}"):
                    fn.set_inline_body(body)
            except UnsupportedInlineResult:
                kernel._inline_ir_cache[key] = False
                return self._expand_inline(args)
            kernel._inline_ir_cache[key] = fn
        else:
            fn = cached
        with python_compile_profile_event(f"python.func.inline_ir_call:{self.func.__name__}"):
            result = impl.get_runtime().compiling_callable.ast_builder().insert_func_call(
                fn,
                impl.make_expr_group(values),
                _ti_core.DebugInfo(impl.get_runtime().get_current_src_info()),
            )
        if started is not None:
            self._record_inline_expansion(time.perf_counter_ns() - started)
        return Expr(result)

    def func_call_rvalue(self, key, args, *, capture_arguments=(), capture_values=(), inferred_return=None):
        # Skip the template args, e.g., |self|
        assert self.is_real_function
        non_template_args = []
        dbg_info = _ti_core.DebugInfo(impl.get_runtime().get_current_src_info())
        args = (*args, *capture_values)
        for i, kernel_arg in enumerate((*self.arguments, *capture_arguments)):
            anno = kernel_arg.annotation
            if not isinstance(anno, template):
                if id(anno) in primitive_types.type_ids:
                    non_template_args.append(ops.cast(args[i], anno))
                elif isinstance(anno, primitive_types.RefType):
                    value = args[i]
                    if not isinstance(value, Expr) or not value.ptr.is_lvalue():
                        raise TaichiTypeError(f"Reference argument '{kernel_arg.name}' requires addressable storage")
                    expected = cook_dtype(anno.tp)
                    actual = value.ptr.get_rvalue_type()
                    if actual != expected:
                        raise TaichiTypeError(f"Reference argument '{kernel_arg.name}' expects {expected}, got {actual}")
                    non_template_args.append(_ti_core.make_reference(value.ptr, dbg_info))
                elif isinstance(anno, (texture_type.TextureType, texture_type.RWTextureType, ray_type.AccelerationStructureType)):
                    from taichi_forge.lang._ray_query import AccelerationStructureAccessor
                    from taichi_forge.lang._texture import RWTextureAccessor, TextureSampler

                    if impl.current_cfg().arch != _ti_core.vulkan:
                        raise TaichiTypeError("real_func graphics arguments require Vulkan")
                    value = args[i]
                    if isinstance(anno, ray_type.AccelerationStructureType):
                        valid = isinstance(value, AccelerationStructureAccessor)
                    elif isinstance(anno, texture_type.RWTextureType):
                        valid = isinstance(value, RWTextureAccessor)
                    else:
                        valid = isinstance(value, TextureSampler)
                    if not valid:
                        raise TaichiTypeError(f"Expected a matching bound graphics resource for {kernel_arg.name}")
                    non_template_args.append(value.ptr_expr)
                elif isinstance(anno, ndarray_type.NdarrayType):
                    if not isinstance(args[i], AnyArray):
                        raise TaichiTypeError(
                            f"Expected ndarray in the kernel argument for argument {kernel_arg.name}, got {args[i]}"
                        )
                    if getattr(self, "_array_descriptor_arguments", False) or impl.current_cfg().arch == _ti_core.vulkan:
                        # Keep the caller's typed resource at this boundary.
                        # The consuming backend supplies the access mechanism.
                        non_template_args.append(args[i].ptr)
                        continue
                    # The ndarray ABI reserves one shape slot even for rank
                    # zero. The external-tensor helper emits actual dimensions,
                    # strides, affine mode and pointers, so retain that padding
                    # before flattening a scalar Field's descriptor.
                    if not args[i].shape:
                        non_template_args.append(Expr(0, dtype=primitive_types.i32))
                    non_template_args += _ti_core.get_external_tensor_real_func_args(
                        args[i].ptr, dbg_info
                    )
                else:
                    non_template_args.append(args[i])
        non_template_args = impl.make_expr_group(non_template_args)
        func_call = (
            impl.get_runtime()
            .compiling_callable.ast_builder()
            .insert_func_call(
                self.taichi_functions[key.instance_id], non_template_args, dbg_info
            )
        )
        return_types = inferred_return or self.return_type
        if return_types is None:
            return None
        func_call = Expr(func_call)
        ret = []

        for i, return_type in enumerate(return_types):
            if id(return_type) in primitive_types.type_ids:
                ret.append(
                    Expr(
                        _ti_core.make_get_element_expr(
                            func_call.ptr,
                            (i,),
                            _ti_core.DebugInfo(
                                impl.get_runtime().get_current_src_info()
                            ),
                        )
                    )
                )
            elif isinstance(return_type, (StructType, MatrixType)):
                ret.append(return_type.from_taichi_object(func_call, (i,)))
            else:
                raise TaichiTypeError(
                    f"Unsupported return type for return value {i}: {return_type}"
                )
        # Read return values at the call site: later argument/expression lowering
        # can emit a top-level loop and split the kernel into separate tasks.
        ret = [impl.expr_init(value) for value in ret]
        if len(ret) == 1:
            return ret[0]
        return tuple(ret)

    def do_compile(self, key, args, arg_features):
        tree, ctx = _get_tree_and_ctx(
            self,
            is_kernel=False,
            args=args,
            arg_features=arg_features,
            is_real_function=self.is_real_function,
        )
        fn = impl.get_runtime().prog.create_function(key)
        if getattr(self, '_backend_inline_function', False):
            fn._set_backend_inline(True)

        def func_body():
            old_callable = impl.get_runtime().compiling_callable
            impl.get_runtime().compiling_callable = fn
            ctx.ast_builder = fn.ast_builder()
            try:
                with python_compile_profile_event(
                    f"python.func.real_transform:{self.func.__name__}"
                ):
                    transform_tree(tree, ctx)
            finally:
                impl.get_runtime().compiling_callable = old_callable

        self.taichi_functions[key.instance_id] = fn
        self.compiled[key.instance_id] = func_body
        self.taichi_functions[key.instance_id].set_function_body(func_body)
        return getattr(ctx, "inferred_value_return", None)

    def extract_arguments(self):
        sig = self._definition.signature
        if sig.return_annotation not in (inspect.Signature.empty, None):
            self.return_type = sig.return_annotation
            if sys.version_info >= (3, 9):
                if (
                    isinstance(
                        self.return_type, (types.GenericAlias, typing._GenericAlias)
                    )
                    and self.return_type.__origin__ is tuple
                ):
                    self.return_type = self.return_type.__args__
            else:
                if (
                    isinstance(self.return_type, typing._GenericAlias)
                    and self.return_type.__origin__ is tuple
                ):
                    self.return_type = self.return_type.__args__
            if not isinstance(self.return_type, (list, tuple)):
                self.return_type = (self.return_type,)
            for i, return_type in enumerate(self.return_type):
                if return_type is Ellipsis:
                    raise TaichiSyntaxError(
                        "Ellipsis is not supported in return type annotations"
                    )
        params = sig.parameters
        arg_names = params.keys()
        for i, arg_name in enumerate(arg_names):
            param = params[arg_name]
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                raise TaichiSyntaxError(
                    "Taichi functions do not support variable keyword parameters (i.e., **kwargs)"
                )
            if param.kind == inspect.Parameter.VAR_POSITIONAL:
                raise TaichiSyntaxError(
                    "Taichi functions do not support variable positional parameters (i.e., *args)"
                )
            if param.kind == inspect.Parameter.KEYWORD_ONLY:
                raise TaichiSyntaxError(
                    "Taichi functions do not support keyword parameters"
                )
            if param.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD:
                raise TaichiSyntaxError(
                    'Taichi functions only support "positional or keyword" parameters'
                )
            annotation = param.annotation
            if annotation is inspect.Parameter.empty:
                if i == 0 and self.classfunc:
                    annotation = template()
                # TODO: pyfunc also need type annotation check when real function is enabled,
                #       but that has to happen at runtime when we know which scope it's called from.
                elif not self.pyfunc and self.is_real_function:
                    raise TaichiSyntaxError(
                        f"Taichi function `{self.func.__name__}` parameter `{arg_name}` must be type annotated"
                    )
            else:
                if isinstance(annotation, ndarray_type.NdarrayType):
                    pass
                elif self.is_real_function and isinstance(
                    annotation, (texture_type.TextureType, texture_type.RWTextureType, ray_type.AccelerationStructureType)
                ):
                    pass
                elif isinstance(annotation, MatrixType):
                    pass
                elif isinstance(annotation, StructType):
                    pass
                elif id(annotation) in primitive_types.type_ids:
                    pass
                elif isinstance(annotation, template):
                    pass
                elif isinstance(annotation, primitive_types.RefType):
                    pass
                else:
                    raise TaichiSyntaxError(
                        f"Invalid type annotation (argument {i}) of Taichi function: {annotation}"
                    )
            self.arguments.append(KernelArgument(annotation, param.name, param.default))


_SKIPPED_SCALAR = object()


class TaichiCallableTemplateMapper:
    def __init__(self, arguments, template_slot_locations):
        self.arguments = arguments
        self.num_args = len(arguments)
        self.template_slot_locations = template_slot_locations
        self._guarded_definition = None
        self._guarded_reads = ()
        self.mapping = {}
        self._next_mapping_id = 0
        self._static_arg_features = tuple("#" for _ in arguments)
        self._dynamic_arg_extractors = tuple(
            (i, arg.annotation, arg.name)
            for i, arg in enumerate(arguments)
            if self._annotation_needs_arg_feature(arg.annotation)
        )
        # Ndarray/texture specialization keys cannot contain weak references.
        # Avoid scanning the entire specialization map for dead template keys
        # on every ordinary ndarray launch. Arg packs remain conservative
        # because their recursively extracted members may be templates.
        self._mapping_keys_may_contain_weakrefs = any(
            isinstance(annotation, (template, ArgPackType))
            for _, annotation, _ in self._dynamic_arg_extractors
        )
        self._arg_feature_caches = {
            i: weakref.WeakKeyDictionary()
            for i, annotation, _ in self._dynamic_arg_extractors
            if self._annotation_uses_weak_feature_cache(annotation)
        }
        if not self._dynamic_arg_extractors:
            self.mapping[self._static_arg_features] = 0
            self._next_mapping_id = 1

    @staticmethod
    def _annotation_needs_arg_feature(anno):
        return isinstance(
            anno,
            (
                template,
                ArgPackType,
                texture_type.TextureType,
                texture_type.TextureCollectionType,
                texture_type.RWTextureType,
                ndarray_type.NdarrayType,
                sparse_matrix_builder,
            ),
        )

    @staticmethod
    def _annotation_uses_weak_feature_cache(anno):
        return isinstance(anno, ndarray_type.NdarrayType)

    @staticmethod
    def _arg_uses_weak_feature_cache(arg):
        if isinstance(
            arg,
            (
                taichi_forge.lang._ndarray.Ndarray,
                taichi_forge.lang._ndarray.StructNdarrayScalarMemberView,
                taichi_forge.lang._ndarray.StructNdarrayTensorMemberView,
            ),
        ):
            return True
        return getattr(arg, "_is_dense_ndarray_view", False)

    @staticmethod
    def _arg_feature_cache_token(arg, anno):
        grad = getattr(arg, "grad", None) if anno.needs_grad is None else None
        # These exemplar flags change the generated ndarray ABI from the
        # canonical pointer/shape contract to the runtime-affine descriptor
        # contract. They may be attached after an object has already passed
        # through the weak feature cache, so they are part of its generation
        # token rather than a one-time object property.
        affine = getattr(arg, "_runtime_affine_exemplar_token", None)
        if affine is None:
            affine = int(
                bool(getattr(arg, "_runtime_affine_exemplar", False))
                or bool(getattr(arg, "_graph_runtime_affine_exemplar", False))
            )
        grad_token = 0 if grad is None else id(grad)
        return (grad_token, 1) if affine else grad_token

    @staticmethod
    def extract_arg(arg, anno, arg_name):
        if isinstance(anno, template):
            if type(arg) in (bool, int, float):
                return arg
            # Import lazily: field.py and kernel_impl.py participate in the
            # frontend import cycle.
            from taichi_forge.lang.field import Field  # pylint: disable=C0415

            if isinstance(arg, taichi_forge.lang.snode.SNode):
                return arg.ptr
            if isinstance(arg, taichi_forge.lang.expr.Expr):
                return arg.ptr.get_underlying_ptr_address()
            if isinstance(arg, _ti_core.Expr):
                return arg.get_underlying_ptr_address()
            if isinstance(arg, tuple):
                return tuple(
                    TaichiCallableTemplateMapper.extract_arg(item, anno, arg_name)
                    for item in arg
                )
            if isinstance(arg, taichi_forge.lang._ndarray.Ndarray):
                raise TaichiRuntimeTypeError(
                    "Ndarray shouldn't be passed in via `ti.template()`, please annotate your kernel using `ti.types.ndarray(...)` instead"
                )

            if (
                isinstance(arg, Field)
                or isinstance(arg, (list, tuple, dict, set))
                or hasattr(arg, "_data_oriented")
            ):
                # [Composite arguments] Return weak reference to the object
                # Taichi kernel will cache the extracted arguments, thus we can't simply return the original argument.
                # Instead, a weak reference to the original value is returned to avoid memory leak.

                # TODO(zhanlue): replacing "tuple(args)" with "hash of argument values"
                # This can resolve the following issues:
                # 1. Invalid weak-ref will leave a dead(dangling) entry in both caches: "self.mapping" and "self.compiled_functions"
                # 2. Different argument instances with same type and same value, will get templatized into seperate kernels.
                return weakref.ref(arg)

            # [Primitive arguments] Return the value
            return arg
        if isinstance(anno, ArgPackType):
            if not isinstance(arg, ArgPack):
                raise TaichiRuntimeTypeError(
                    f"Argument {arg_name} must be a argument pack, got {type(arg)}"
                )
            return tuple(
                TaichiCallableTemplateMapper.extract_arg(arg[name], dtype, arg_name)
                for index, (name, dtype) in enumerate(anno.members.items())
            )
        if isinstance(anno, texture_type.TextureType):
            descriptor = describe_annotation(anno)
            if isinstance(arg, taichi_forge.lang._texture.TextureSampler):
                if arg.num_dims != descriptor.ndim:
                    raise TaichiRuntimeTypeError(f"TextureType dimension mismatch for argument {arg_name}")
                return (arg.num_dims,)
            if not isinstance(arg, taichi_forge.lang._texture.Texture):
                raise TaichiRuntimeTypeError(
                    f"Argument {arg_name} must be a texture, got {type(arg)}"
                )
            if arg.num_dims != descriptor.ndim:
                raise TaichiRuntimeTypeError(
                    f"TextureType dimension mismatch for argument {arg_name}: expected {descriptor.ndim}, got {arg.num_dims}"
                )
            if texture_type.rw_texture_sampled_type(arg.fmt) != primitive_types.f32:
                raise TaichiRuntimeTypeError(
                    f"Sampled texture format mismatch for argument {arg_name}: "
                    f"expected a floating-point or normalized format, got {arg.fmt}"
                )
            return (arg.num_dims,)
        if isinstance(anno, texture_type.TextureCollectionType):
            if not isinstance(arg, taichi_forge.lang._texture.TextureCollection):
                raise TaichiRuntimeTypeError(
                    f"Argument {arg_name} must be a TextureCollection, got {type(arg)}"
                )
            if arg.collection is None:
                raise TaichiRuntimeTypeError(
                    f"TextureCollection argument {arg_name} belongs to a reset runtime"
                )
            if arg.num_dims != anno.num_dimensions:
                raise TaichiRuntimeTypeError(
                    f"TextureCollection dimension mismatch for argument {arg_name}: "
                    f"expected {anno.num_dimensions}, got {arg.num_dims}"
                )
            if arg.capacity != anno.capacity:
                raise TaichiRuntimeTypeError(
                    f"TextureCollection capacity mismatch for argument {arg_name}: "
                    f"expected {anno.capacity}, got {arg.capacity}"
                )
            return (arg.num_dims, arg.capacity)
        if isinstance(anno, texture_type.RWTextureType):
            descriptor = describe_annotation(anno)
            if isinstance(arg, taichi_forge.lang._texture.RWTextureAccessor):
                if (arg.num_dims, arg.fmt, arg.lod) != (descriptor.ndim, descriptor.fmt, anno.lod):
                    raise TaichiRuntimeTypeError(f"RWTextureType view mismatch for argument {arg_name}")
                return arg.num_dims, arg.fmt, arg.lod
            if not isinstance(arg, taichi_forge.lang._texture.Texture):
                raise TaichiRuntimeTypeError(
                    f"Argument {arg_name} must be a texture, got {type(arg)}"
                )
            if arg.num_dims != descriptor.ndim:
                raise TaichiRuntimeTypeError(
                    f"RWTextureType dimension mismatch for argument {arg_name}: expected {descriptor.ndim}, got {arg.num_dims}"
                )
            if arg.fmt != descriptor.fmt:
                raise TaichiRuntimeTypeError(
                    f"RWTextureType format mismatch for argument {arg_name}: expected {descriptor.fmt}, got {arg.fmt}"
                )
            if anno.lod and impl.current_cfg().arch != _ti_core.Arch.vulkan:
                raise TaichiRuntimeTypeError("Nonzero rw_texture lod requires the Vulkan backend")
            # The annotation defines the immutable storage view. Its extent is
            # validated against the actual allocation when publishing a binding;
            # Graph compilation uses a small dummy Texture, not a full mip chain.
            return arg.num_dims, arg.fmt, anno.lod
        if isinstance(anno, ndarray_type.NdarrayType):
            from taichi_forge.lang._storage_view import (
                DenseNdarrayView,
            )  # pylint: disable=C0415

            if isinstance(arg, DenseNdarrayView):
                arg_type = arg.get_type()
                anno.check_matched(arg_type, arg_name)
                needs_grad = False if anno.needs_grad is None else anno.needs_grad
                if needs_grad:
                    raise TaichiRuntimeTypeError(
                        f"Dense storage view argument {arg_name} does not support gradients"
                    )
                layout = (
                    "canonical_ndarray"
                    if arg.description.properties.get("ndarray_abi_compatible", False)
                    else "runtime_affine_ndarray"
                )
                return (
                    arg_type.element_type,
                    len(arg.shape),
                    False,
                    anno.boundary,
                    layout,
                )
            if isinstance(
                arg, taichi_forge.lang._ndarray.StructNdarrayTensorMemberView
            ):
                anno.check_matched(arg.get_type(), arg_name)
                needs_grad = False if anno.needs_grad is None else anno.needs_grad
                if needs_grad:
                    raise TaichiRuntimeTypeError(
                        f"StructNdarray tensor member view argument {arg_name} does not support gradients"
                    )
                return (
                    arg.scalar_dtype,
                    len(arg.shape),
                    needs_grad,
                    anno.boundary,
                    "struct_tensor_member",
                    arg.offset,
                    arg.stride,
                    arg.dtype,
                )
            if isinstance(
                arg, taichi_forge.lang._ndarray.StructNdarrayScalarMemberView
            ):
                anno.check_matched(arg.get_type(), arg_name)
                needs_grad = False if anno.needs_grad is None else anno.needs_grad
                if needs_grad:
                    raise TaichiRuntimeTypeError(
                        f"StructNdarray member view argument {arg_name} does not support gradients"
                    )
                return (
                    arg.element_type,
                    len(arg.shape),
                    needs_grad,
                    anno.boundary,
                    "struct_member",
                    arg.offset,
                    arg.stride,
                )
            if isinstance(arg, taichi_forge.lang._ndarray.StructNdarray):
                anno.check_matched(arg.get_type(), arg_name)
                needs_grad = False if anno.needs_grad is None else anno.needs_grad
                if needs_grad:
                    raise TaichiRuntimeTypeError(
                        f"StructNdarray argument {arg_name} does not support gradients"
                    )
                return (
                    arg.element_type,
                    len(arg.shape),
                    needs_grad,
                    anno.boundary,
                    "struct_ndarray",
                    arg.struct_type,
                )
            if isinstance(arg, taichi_forge.lang._ndarray.Ndarray):
                anno.check_matched(arg.get_type(), arg_name)
                needs_grad = (
                    (arg.grad is not None)
                    if anno.needs_grad is None
                    else anno.needs_grad
                )
                layout = (
                    "runtime_affine_ndarray"
                    if (
                        getattr(arg, "_runtime_affine_exemplar", False)
                        or getattr(arg, "_graph_runtime_affine_exemplar", False)
                    )
                    else "canonical_ndarray"
                )
                return (
                    arg.element_type,
                    len(arg.shape),
                    needs_grad,
                    anno.boundary,
                    layout,
                )
            if isinstance(arg, AnyArray):
                ty = arg.get_type()
                anno.check_matched(arg.get_type(), arg_name)
                return ty.element_type, len(arg.shape), ty.needs_grad, anno.boundary
            # external arrays
            shape = getattr(arg, "shape", None)
            if shape is None:
                raise TaichiRuntimeTypeError(
                    f"Invalid type for argument {arg_name}, got {arg}"
                )
            shape = tuple(shape)
            element_shape = ()
            dtype = to_taichi_type(arg.dtype)
            if isinstance(anno.dtype, MatrixType):
                if anno.ndim is not None:
                    if len(shape) != anno.dtype.ndim + anno.ndim:
                        raise ValueError(
                            f"Invalid value for argument {arg_name} - required array has ndim={anno.ndim} element_dim={anno.dtype.ndim}, "
                            f"array with {len(shape)} dimensions is provided"
                        )
                else:
                    if len(shape) < anno.dtype.ndim:
                        raise ValueError(
                            f"Invalid value for argument {arg_name} - required element_dim={anno.dtype.ndim}, "
                            f"array with {len(shape)} dimensions is provided"
                        )
                element_shape = shape[-anno.dtype.ndim :]
                anno_element_shape = anno.dtype.get_shape()
                if any(
                    expected is not None and expected != actual
                    for expected, actual in zip(anno_element_shape, element_shape)
                ):
                    raise ValueError(
                        f"Invalid value for argument {arg_name} - required element_shape={anno_element_shape}, "
                        f"array with element shape of {element_shape} is provided"
                    )
            # Scalar constraints also apply to vector/matrix elements. Python
            # int/float aliases must be resolved against the active runtime.
            scalar_dtype = anno.dtype.dtype if isinstance(anno.dtype, MatrixType) else anno.dtype
            if scalar_dtype is not None:
                scalar_dtype = cook_dtype(scalar_dtype)
                if scalar_dtype != dtype:
                    raise ValueError(
                        f"Invalid value for argument {arg_name} - required array has dtype={scalar_dtype.to_string()}, "
                        f"array with dtype={dtype.to_string()} is provided"
                    )

            if not isinstance(anno.dtype, MatrixType):
                if anno.ndim is not None and len(shape) != anno.ndim:
                    raise ValueError(
                        f"Invalid value for argument {arg_name} - required array has ndim={anno.ndim}, "
                        f"array with {len(shape)} dimensions is provided"
                    )
            needs_grad = (
                getattr(arg, "requires_grad", False)
                if anno.needs_grad is None
                else anno.needs_grad
            )
            element_type = (
                _ti_core.get_type_factory_instance().get_tensor_type(
                    element_shape, dtype
                )
                if len(element_shape) != 0
                else arg.dtype
            )
            return (
                element_type,
                len(shape) - len(element_shape),
                needs_grad,
                anno.boundary,
                "runtime_affine_ndarray"
                if _uses_cpu_fortran_layout(arg)
                else "canonical_ndarray",
            )
        if isinstance(anno, sparse_matrix_builder):
            return arg.dtype
        # Use '#' as a placeholder because other kinds of arguments are not involved in template instantiation
        return "#"

    def extract(self, args):
        return self._extract_features_and_key(args)[0]

    def _extract_features_and_key(self, args):
        if not self._dynamic_arg_extractors:
            return self._static_arg_features, self._static_arg_features
        extracted = list(self._static_arg_features)
        key_features = list(self._static_arg_features)
        for i, annotation, name in self._dynamic_arg_extractors:
            arg = args[i]
            cache = self._arg_feature_caches.get(i)
            if cache is not None and self._arg_uses_weak_feature_cache(arg):
                token = self._arg_feature_cache_token(arg, annotation)
                cached = cache.get(arg)
                if cached is not None and cached[0] == token:
                    extracted[i] = cached[1]
                    key_features[i] = cached[2]
                    continue
                feature = self.extract_arg(arg, annotation, name)
                key_feature = self._make_cache_key(feature)
                cache[arg] = (token, feature, key_feature)
                extracted[i] = feature
                key_features[i] = key_feature
            else:
                feature = self.extract_arg(arg, annotation, name)
                extracted[i] = feature
                key_features[i] = self._make_cache_key(feature)
        if self._guarded_definition is not None:
            self._project_guarded_scalars(args, key_features)
        return tuple(extracted), tuple(key_features)

    def _project_guarded_scalars(self, args, key):
        definition = self._guarded_definition
        if self._guarded_reads is None:
            slots = {self.arguments[i].name: i for i in self.template_slot_locations}
            self._guarded_reads = guarded_template_reads(definition, slots)
            if not self._guarded_reads:
                self._guarded_definition = None
                return
        # Never change the lowering arguments. Validate the actual binding
        # before sharing a key, and never ask an object for its truth value.
        scope = definition.function.__globals__
        for module, flag, taken, index in self._guarded_reads:
            if (args[flag] is (not taken) and type(args[index]) in (bool, int, float)
                    and scope.get(module) is taichi_forge and taichi_forge.static is impl.static):
                key[index] = _SKIPPED_SCALAR

    @staticmethod
    def _make_cache_key(value):
        # Python equates True, 1 and 1.0, and both signs of zero. Preserve
        # the same compile-time identity as inline IR without altering the
        # raw argument features consumed by lowering.
        if type(value) in (bool, int, float):
            return scalar_key(value)
        if isinstance(value, np.generic) and value.dtype.kind in "biuf":
            return (type(value), value.tobytes())
        if isinstance(value, (tuple, list)):
            return tuple(
                TaichiCallableTemplateMapper._make_cache_key(item) for item in value
            )
        if isinstance(value, _ti_core.DataType):
            try:
                hash(value)
                return value
            except RuntimeError:
                return ("DataType", value.to_string())
        return value

    def retire_instance_ids(self, instance_ids):
        """Drop mapper identities whose native specialization retired.

        SNodeTree destruction calls this cold path even when the Python Field
        wrapper remains alive in a cycle. Warm lookup therefore keeps its
        original object-identity key and pays no layout fingerprint work.
        """

        if not instance_ids:
            return 0
        retired = [
            key
            for key, instance_id in self.mapping.items()
            if instance_id in instance_ids
        ]
        for key in retired:
            del self.mapping[key]
        if _executable_lifecycle_telemetry_enabled and retired:
            _executable_lifecycle_telemetry["mapper_retired_keys_pruned"] += len(
                retired
            )
        return len(retired)

    def lookup(self, args):
        if len(args) != self.num_args:
            raise TypeError(
                f"{self.num_args} argument(s) needed but {len(args)} provided."
            )

        if not self._dynamic_arg_extractors:
            return 0, self._static_arg_features

        arg_features, key = self._extract_features_and_key(args)
        instance_id = self.mapping.get(key)
        if instance_id is not None:
            if _executable_lifecycle_telemetry_enabled:
                _executable_lifecycle_telemetry["mapper_hits"] += 1
            return instance_id, arg_features

        # Template object identities remain weak. Explicit SNode retirement
        # prunes the corresponding instance id; this fallback handles ordinary
        # Python wrapper death outside a tree-destroy transaction. Cleanup is
        # needed only under specialization pressure from a cache miss, never
        # on the steady-state hit path.
        if self._mapping_keys_may_contain_weakrefs:
            dead_keys = [item for item in self.mapping if self._cache_key_is_dead(item)]
            for item in dead_keys:
                del self.mapping[item]
            if _executable_lifecycle_telemetry_enabled and dead_keys:
                _executable_lifecycle_telemetry["mapper_dead_keys_pruned"] += len(
                    dead_keys
                )

        if key not in self.mapping:
            if _executable_lifecycle_telemetry_enabled:
                _executable_lifecycle_telemetry["mapper_misses"] += 1
            limit = impl.get_runtime().kernel_specialization_limit
            if len(self.mapping) >= limit:
                raise TaichiRuntimeError(
                    "Callable specialization mapping reached "
                    f"kernel_specialization_limit={limit}. Reuse a finite "
                    "set of template arguments, call ti.reset(), or raise "
                    "the positive limit in ti.init()."
                )
            self.mapping[key] = self._next_mapping_id
            self._next_mapping_id += 1
        return self.mapping[key], arg_features

    @staticmethod
    def _cache_key_is_dead(value):
        if isinstance(value, weakref.ReferenceType):
            return value() is None
        if isinstance(value, tuple):
            return any(
                TaichiCallableTemplateMapper._cache_key_is_dead(item) for item in value
            )
        return False


_ORDINARY_LAUNCH_PLAN_CACHE_CAPACITY = 4
_ORDINARY_LAUNCH_CONTEXT_POOL_CAPACITY = 4
_TASK_LAUNCH_AUTO_DECISION_CACHE_CAPACITY = 16


_executable_lifecycle_telemetry_enabled = False
_executable_lifecycle_telemetry = {
    "mapper_hits": 0,
    "mapper_misses": 0,
    "mapper_dead_keys_pruned": 0,
    "mapper_retired_keys_pruned": 0,
    "frontend_relocatable_candidate_hits": 0,
    "frontend_relocatable_candidate_misses": 0,
}


def _set_executable_lifecycle_telemetry_enabled(enabled):
    global _executable_lifecycle_telemetry_enabled
    _executable_lifecycle_telemetry_enabled = bool(enabled)


def _executable_lifecycle_telemetry_snapshot(reset=False):
    result = dict(_executable_lifecycle_telemetry)
    if reset:
        for name in _executable_lifecycle_telemetry:
            _executable_lifecycle_telemetry[name] = 0
    return result


class _OrdinaryLaunchPlan:
    """One generation-safe entry in the bounded direct-launch cache.

    GPU plans may keep a reusable launch context with generation-qualified,
    non-owning native resource handles. Weak Python guards keep it from
    outliving or silently rebinding those resources. CPU and unsupported
    backends retain fresh per-call contexts. A different Ndarray object,
    gradient attachment, or Runtime instance falls back to the regular path.
    """

    __slots__ = (
        "runtime",
        "key",
        "kernel_cpp",
        "native_plan",
        "bindings",
        "scalar_bindings",
        "scalar_patch_plan",
        "resource_guards",
        "launch_ctx",
        "_launch_ctx_pool",
        "_launch_ctx_pool_lock",
        "guard_context_lifecycle",
    )

    def __init__(
        self,
        runtime,
        key,
        kernel_cpp,
        native_plan,
        bindings,
        scalar_bindings,
        scalar_patch_plan,
        resource_guards,
        launch_ctx,
        guard_context_lifecycle,
    ):
        self.runtime = runtime
        self.key = key
        self.kernel_cpp = kernel_cpp
        self.native_plan = native_plan
        self.bindings = bindings
        self.scalar_bindings = scalar_bindings
        self.scalar_patch_plan = scalar_patch_plan
        self.resource_guards = resource_guards
        self.launch_ctx = launch_ctx
        self._launch_ctx_pool = [] if launch_ctx is None else [launch_ctx]
        self._launch_ctx_pool_lock = threading.Lock()
        self.guard_context_lifecycle = guard_context_lifecycle

    def acquire_launch_context(self):
        """Return one exclusively-owned reusable context, if available."""

        if self.launch_ctx is None:
            return None
        with self._launch_ctx_pool_lock:
            if self._launch_ctx_pool:
                return self._launch_ctx_pool.pop()
        return None

    def release_launch_context(self, launch_ctx):
        """Retain a bounded number of contexts after submission copied them."""

        if self.launch_ctx is None or launch_ctx is None:
            return
        with self._launch_ctx_pool_lock:
            if any(item is launch_ctx for item in self._launch_ctx_pool):
                return
            primary_is_pooled = any(
                item is self.launch_ctx for item in self._launch_ctx_pool
            )
            retained_capacity = _ORDINARY_LAUNCH_CONTEXT_POOL_CAPACITY
            if launch_ctx is not self.launch_ctx and not primary_is_pooled:
                # ``self.launch_ctx`` is still retained as the plan's primary
                # diagnostic context even if a failed launch kept it out of
                # the reusable pool. Reserve one slot for that reference so a
                # failure cannot leave capacity+1 persistent builders.
                retained_capacity -= 1
            if len(self._launch_ctx_pool) < retained_capacity:
                self._launch_ctx_pool.append(launch_ctx)
                return
            # Keep the original diagnostic/primary context inside the bound
            # even if shorter calls filled the pool while it was in flight.
            if launch_ctx is self.launch_ctx and not primary_is_pooled:
                self._launch_ctx_pool[-1] = launch_ctx

    def is_live(self, runtime):
        if self.runtime is not runtime:
            return False
        for _, resource_ref, grad_ref in self.resource_guards:
            resource = resource_ref()
            if resource is None or resource.arr is None:
                return False
            grad = resource.grad
            if grad_ref is None:
                if grad is not None:
                    return False
            else:
                guarded_grad = grad_ref()
                if guarded_grad is None or guarded_grad is not grad or grad.arr is None:
                    return False
        return True

    def matches(self, runtime, args):
        if self.runtime is not runtime:
            return False
        for index, resource_ref, grad_ref in self.resource_guards:
            resource = resource_ref()
            if resource is None or resource is not args[index] or resource.arr is None:
                return False
            grad = resource.grad
            if grad_ref is None:
                if grad is not None:
                    return False
            else:
                guarded_grad = grad_ref()
                if guarded_grad is None or guarded_grad is not grad or grad.arr is None:
                    return False
        return True


class _FieldTemplateLaunchPlan(_OrdinaryLaunchPlan):
    """All arguments select a compiled field specialization, with no ABI slots."""

    __slots__ = ("field_refs",)

    def is_live(self, runtime):
        return self.runtime is runtime and all(ref() is not None for ref in self.field_refs)

    def matches(self, runtime, args):
        if self.runtime is not runtime or len(args) != len(self.field_refs):
            return False
        return all(arg is not None and ref() is arg for ref, arg in zip(self.field_refs, args))


def _kernel_failure_context(func, error):
    """Describe where an error surfaced without inferring device causality."""
    code = getattr(func, "__code__", None)
    if code is None:
        return ""
    stage = "compile" if isinstance(error, TaichiCompilationError) else "call"
    return (
        f"\nObserved during kernel {stage} for {func.__qualname__} "
        f"(definition at {os.path.basename(code.co_filename)}:{code.co_firstlineno})"
    )


class Kernel:
    counter = 0

    # P-Compile-6: valid per-kernel compile_tier override values.
    _VALID_OPT_LEVELS = ("fast", "balanced", "full")

    def __init__(self, _func, autodiff_mode, _classkernel=False, opt_level=None):
        self.func = _func
        self._definition = CallableDefinition(_func, is_class=_classkernel)
        self.kernel_counter = Kernel.counter
        Kernel.counter += 1
        assert autodiff_mode in (
            AutodiffMode.NONE,
            AutodiffMode.VALIDATION,
            AutodiffMode.FORWARD,
            AutodiffMode.REVERSE,
        )
        self.autodiff_mode = autodiff_mode
        self.grad = None
        self.arguments = []
        self.return_type = None
        self.classkernel = self._definition.is_class
        # P-Compile-6: per-kernel compile_tier override. None = use program
        # default (CompileConfig::compile_tier from ti.init). String value is
        # validated here so users see errors at decoration time, not first
        # invocation.
        if opt_level is not None and opt_level not in Kernel._VALID_OPT_LEVELS:
            raise ValueError(
                f"@ti.kernel(opt_level=...) must be one of {Kernel._VALID_OPT_LEVELS} "
                f"or None, got {opt_level!r}."
            )
        self.opt_level = opt_level
        self.extract_arguments()
        self.template_slot_locations = []
        for i, arg in enumerate(self.arguments):
            if isinstance(arg.annotation, template):
                self.template_slot_locations.append(i)
        self.mapper = TaichiCallableTemplateMapper(
            self.arguments, self.template_slot_locations
        )
        if (_SOURCE_TEMPLATE_CACHE and autodiff_mode == AutodiffMode.NONE
                and self._definition.compiled is None and len(self.template_slot_locations) >= 2
                and "static" in _func.__code__.co_names):
            self.mapper._guarded_definition = self._definition
            self.mapper._guarded_reads = None
        impl.get_runtime().kernels.add(self)
        self.reset()
        self.kernel_cpp = None
        self.compiled_kernels = {}
        self.has_print = False

    def ast_builder(self):
        assert self.kernel_cpp is not None
        return self.kernel_cpp.ast_builder()

    def reset(self):
        self.runtime = impl.get_runtime()
        self.compiled_kernels = {}
        # Do not retain a pybind wrapper into the previous Program. Its native
        # address can later be reused by an unrelated source definition.
        self.kernel_cpp = None
        self._deployment_context = None
        self._component_candidates = []
        # Four weak-guarded entries cover common ping-pong and triple-buffer
        # bindings without turning a Kernel into an unbounded resource owner.
        # Keep the singular attribute as the MRU alias for compatibility with
        # existing diagnostics and the one-comparison steady-state fast path.
        self._ordinary_launch_plan = None
        self._ordinary_launch_plans = []
        self._torch_batch_layout = None
        self._ordinary_launch_plan_negative_keys = set()
        self._task_launch_policy_manifests = {}
        self._task_launch_auto_failed_records = set()
        self._external_grad_accesses = {}
        self._materializing_external_grad_accesses = set()
        # First-level index for executable templates already validated by the
        # native compiler. Keys contain no Field object identity or tree
        # generation, and values are retired, address-stable native shells.
        # The map is bounded by the runtime specialization limit.
        self._relocatable_candidates = {}
        self._relocatable_alias_keys = set()

    def _relocatable_field_template_descriptor(
        self, args, task_launch_policy, range_one_to_one
    ):
        """Describe the conservative first product slice for template reuse.

        Only direct ``Field`` template arguments qualify. Captured fields,
        data-oriented ``self`` objects, gradients and duals intentionally miss;
        native admission additionally requires the compiled dependency set to
        equal the tree ids returned here.
        """

        if args is None or not self.template_slot_locations:
            return None
        from taichi_forge.lang.field import Field

        prog = self.runtime.prog
        if prog is None or not prog._snode_executable_reuse_enabled():
            return None
        field_descriptors = []
        tree_ids = set()
        fingerprints = {}
        for slot in self.template_slot_locations:
            value = args[slot]
            if not isinstance(value, Field):
                return None
            if value.grad is not None or value.dual is not None:
                return None
            members = []
            for member in value._get_field_members():
                snode = member.ptr.snode()
                if snode.type != _ti_core.SNodeType.place:
                    return None
                tree_id = int(snode.get_snode_tree_id())
                tree_ids.add(tree_id)
                if tree_id not in fingerprints:
                    fingerprints[tree_id] = int(
                        prog._snode_tree_layout_fingerprint(tree_id)
                    )
                members.append(
                    (
                        tree_id,
                        fingerprints[tree_id],
                        int(snode.runtime_local_id),
                        member.ptr.get_dt().to_string(),
                    )
                )
            field_descriptors.append(
                (
                    slot,
                    type(value).__module__,
                    type(value).__qualname__,
                    tuple(value.shape),
                    tuple(members),
                )
            )
        policy_key = (
            None
            if task_launch_policy is None
            else task_launch_policy._specialization_key
        )
        descriptor = (
            self.autodiff_mode,
            self.opt_level,
            policy_key,
            bool(range_one_to_one),
            tuple(field_descriptors),
        )
        return descriptor, tuple(sorted(tree_ids))

    def _try_relocatable_template(
        self, key, args, task_launch_policy, range_one_to_one
    ):
        described = self._relocatable_field_template_descriptor(
            args, task_launch_policy, range_one_to_one
        )
        if described is None:
            return False
        descriptor, tree_ids = described
        candidate = self._relocatable_candidates.get(descriptor)
        if candidate is None or not candidate.definition_retired():
            if _executable_lifecycle_telemetry_enabled:
                _executable_lifecycle_telemetry[
                    "frontend_relocatable_candidate_misses"
                ] += 1
            return False
        if not self.runtime.prog._prepare_relocatable_kernel_template(
            candidate, tree_ids
        ):
            self._relocatable_candidates.pop(descriptor, None)
            if _executable_lifecycle_telemetry_enabled:
                _executable_lifecycle_telemetry[
                    "frontend_relocatable_candidate_misses"
                ] += 1
            return False
        self.compiled_kernels[key] = candidate
        self._relocatable_alias_keys.add(key)
        if _executable_lifecycle_telemetry_enabled:
            _executable_lifecycle_telemetry["frontend_relocatable_candidate_hits"] += 1
        return True

    def _publish_relocatable_candidate(
        self, key, args, task_launch_policy, range_one_to_one
    ):
        described = self._relocatable_field_template_descriptor(
            args, task_launch_policy, range_one_to_one
        )
        if described is None:
            return
        descriptor, tree_ids = described
        candidate = self.compiled_kernels[key]
        if not self.runtime.prog._register_relocatable_kernel_template_candidate(
            candidate, tree_ids
        ):
            return
        self._relocatable_candidates[descriptor] = candidate
        limit = self.runtime.kernel_specialization_limit
        while len(self._relocatable_candidates) > limit:
            del self._relocatable_candidates[next(iter(self._relocatable_candidates))]

    def _mark_external_grad_access(self, arg_indices):
        # Called by AnyArray.grad while the Python AST is being materialized.
        # Compilation is serialized by Runtime._kernel_compilation_lock, so a
        # per-Kernel set is sufficient and adds no steady-launch locking.
        self._materializing_external_grad_accesses.add(arg_indices)

    def extract_arguments(self):
        sig = self._definition.signature
        if sig.return_annotation not in (inspect._empty, None):
            self.return_type = sig.return_annotation
            if sys.version_info >= (3, 9):
                if (
                    isinstance(
                        self.return_type, (types.GenericAlias, typing._GenericAlias)
                    )
                    and self.return_type.__origin__ is tuple
                ):
                    self.return_type = self.return_type.__args__
            else:
                if (
                    isinstance(self.return_type, typing._GenericAlias)
                    and self.return_type.__origin__ is tuple
                ):
                    self.return_type = self.return_type.__args__
            if not isinstance(self.return_type, (list, tuple)):
                self.return_type = (self.return_type,)
            for return_type in self.return_type:
                if return_type is Ellipsis:
                    raise TaichiSyntaxError(
                        "Ellipsis is not supported in return type annotations"
                    )
        params = sig.parameters
        arg_names = params.keys()
        for i, arg_name in enumerate(arg_names):
            param = params[arg_name]
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                raise TaichiSyntaxError(
                    "Taichi kernels do not support variable keyword parameters (i.e., **kwargs)"
                )
            if param.kind == inspect.Parameter.VAR_POSITIONAL:
                raise TaichiSyntaxError(
                    "Taichi kernels do not support variable positional parameters (i.e., *args)"
                )
            if param.default is not inspect.Parameter.empty:
                raise TaichiSyntaxError(
                    "Taichi kernels do not support default values for arguments"
                )
            if param.kind == inspect.Parameter.KEYWORD_ONLY:
                raise TaichiSyntaxError(
                    "Taichi kernels do not support keyword parameters"
                )
            if param.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD:
                raise TaichiSyntaxError(
                    'Taichi kernels only support "positional or keyword" parameters'
                )
            annotation = param.annotation
            if param.annotation is inspect.Parameter.empty:
                if i == 0 and self.classkernel:  # The |self| parameter
                    annotation = template()
                else:
                    raise TaichiSyntaxError(
                        "Taichi kernels parameters must be type annotated"
                    )
            else:
                if isinstance(
                    annotation,
                    (
                        template,
                        ndarray_type.NdarrayType,
                        texture_type.TextureType,
                        texture_type.TextureCollectionType,
                        texture_type.RWTextureType,
                        ray_type.AccelerationStructureType,
                    ),
                ):
                    pass
                elif id(annotation) in primitive_types.type_ids:
                    pass
                elif isinstance(annotation, sparse_matrix_builder):
                    pass
                elif isinstance(annotation, MatrixType):
                    pass
                elif isinstance(annotation, StructType):
                    pass
                elif isinstance(annotation, ArgPackType):
                    pass
                else:
                    raise TaichiSyntaxError(
                        f"Invalid type annotation (argument {i}) of Taichi kernel: {annotation}"
                    )
            self.arguments.append(KernelArgument(annotation, param.name, param.default))

    def materialize(
        self,
        key=None,
        args=None,
        arg_features=None,
        task_launch_policy=None,
        kernel_optimization_spec=None,
        range_one_to_one=False,
        offload_execution_plan=None,
        for_aot=False,
        deployment=None,
    ):
        if key is None:
            key = (self.func, 0, self.autodiff_mode)
        self.runtime.materialize(for_aot=for_aot)

        if key in self.compiled_kernels:
            return

        # Bound the cold cache-miss path by resident specialization ownership.
        # Retired Graph handles remain charged by the native pinned-owner
        # count; tree-dependent entries with no remaining owner are reclaimed
        # by the SNodeTree destroy transaction.
        with self.runtime._kernel_compilation_lock:
            if key in self.compiled_kernels:
                return
            self.runtime.collect_unused_kernel_definitions(
                force=not for_aot and self.runtime._resident_specialization_count
                >= self.runtime.kernel_specialization_limit
            )
            if deployment is None and offload_execution_plan is None and self._try_relocatable_template(
                key, args, task_launch_policy, range_one_to_one
            ):
                return
            limit = self.runtime.kernel_specialization_limit
            native_archives = 0
            native_retired_pins = 0
            # An explicit AOT build owns a finite set of definitions until
            # export. Its size is not a JIT cache-miss budget; keep lifecycle
            # accounting below, without evicting or rejecting build inputs.
            if not for_aot and self.runtime.prog is not None:
                native_stats = (
                    self.runtime.prog._debug_kernel_executable_lifecycle_stats()
                )
                native_archives = int(native_stats["relocatable_templates"])
                native_retired_pins = int(
                    native_stats["retired_generation_bound_handles"]
                )
            resident = (
                self.runtime._resident_specialization_count
                + native_archives
                + native_retired_pins
            )
            if not for_aot and resident >= limit:
                allowed_archives = max(
                    0,
                    limit
                    - self.runtime._resident_specialization_count
                    - native_retired_pins
                    - 1,
                )
                reclaimed = int(
                    self.runtime.prog._reclaim_relocatable_kernel_templates(
                        allowed_archives
                    )
                )
                self.runtime._specialization_reclaims += reclaimed
                native_stats = (
                    self.runtime.prog._debug_kernel_executable_lifecycle_stats()
                )
                resident = (
                    self.runtime._resident_specialization_count
                    + int(native_stats["relocatable_templates"])
                    + int(native_stats["retired_generation_bound_handles"])
                )
            if not for_aot and resident >= limit:
                self.runtime._specialization_budget_rejections += 1
                raise TaichiRuntimeError(
                    "Runtime resident specialization budget reached "
                    f"kernel_specialization_limit={limit}. Existing "
                    "specializations remain usable; reuse stable template "
                    "arguments, call ti.reset(), or raise the positive limit "
                    "in ti.init()."
                )
            if not for_aot:
                # A new JIT specialization spends host time in lowering. Let
                # the device start earlier work while that definition is built.
                self.runtime.try_submit_pending()
            self._materialize_uncached(
                key,
                args,
                arg_features,
                task_launch_policy,
                kernel_optimization_spec,
                range_one_to_one,
                offload_execution_plan,
                deployment,
            )
            self.runtime._compiled_specialization_count += 1
            self.compiled_kernels[key]._charge_specialization()
            self.runtime._resident_specialization_count += 1
            if deployment is None and offload_execution_plan is None:
                self._publish_relocatable_candidate(
                    key, args, task_launch_policy, range_one_to_one
                )

    def _materialize_uncached(
        self,
        key,
        args,
        arg_features,
        task_launch_policy=None,
        kernel_optimization_spec=None,
        range_one_to_one=False,
        offload_execution_plan=None,
        deployment=None,
    ):
        kernel_name = f"{self.func.__name__}_c{self.kernel_counter}_{key[1]}"
        _logging.trace(f"Compiling kernel {kernel_name} in {self.autodiff_mode}...")

        tree, ctx = _get_tree_and_ctx(
            self,
            args=args,
            excluded_parameters=self.template_slot_locations,
            arg_features=arg_features,
        )
        ctx.deployment = deployment

        if self.autodiff_mode != AutodiffMode.NONE:
            KernelSimplicityASTChecker(self.func.__name__, ctx.file, ctx.lineno_offset + 1).visit(tree)

        task_launch_policy_injected = False

        # Do not change the name of 'taichi_ast_generator'
        # The warning system needs this identifier to remove unnecessary messages
        def taichi_ast_generator(kernel_cxx):
            nonlocal task_launch_policy_injected
            if self.runtime.inside_kernel:
                raise TaichiSyntaxError(
                    "Kernels cannot call other kernels. I.e., nested kernels are not allowed. "
                    "Please check if you have direct/indirect invocation of kernels within kernels. "
                    "Note that some methods provided by the Taichi standard library may invoke kernels, "
                    "and please move their invocations to Python-scope."
                )
            self.kernel_cpp = kernel_cxx
            self.runtime.inside_kernel = True
            self.runtime.current_kernel = self
            self._pending_block_dim = self._outer_block_dim = None
            self._deployment_context = deployment
            assert self.runtime.compiling_callable is None
            self.runtime.compiling_callable = kernel_cxx
            self._inline_ir_cache = None
            self._jit_function_library = None
            if (deployment is None and self.runtime.jit_function_library
                    and self.autodiff_mode == AutodiffMode.NONE
                    and impl.default_cfg().arch in (_ti_core.Arch.x64, _ti_core.Arch.cuda, _ti_core.Arch.vulkan)):
                from taichi_forge.lang._jit_function_library import JitFunctionLibrary
                self._jit_function_library = JitFunctionLibrary()
            try:
                ctx.ast_builder = kernel_cxx.ast_builder()
                if range_one_to_one:
                    ctx.ast_builder.one_to_one()
                if task_launch_policy is not None and task_launch_policy.mode != "auto":
                    # Preserve the pre-tuning frontend IR. The C++ pre-offload
                    # pass applies the requested block only when the source did
                    # not own an explicit loop_config block contract.
                    task_launch_policy_injected = not _has_explicit_loop_block_dim(tree)
                with python_compile_profile_event(
                    f"python.kernel.ast_transform:{self.func.__name__}"
                ):
                    transform_tree(tree, ctx)
                if deployment is not None:
                    deployment.finish()
                if not ctx.is_real_function:
                    if self.return_type and ctx.returned != ReturnStatus.ReturnedValue:
                        raise TaichiSyntaxError(
                            "Kernel has a return type but does not have a return statement"
                        )
            finally:
                self._inline_ir_cache = None
                self._jit_function_library = None
                self._deployment_context = None
                self.runtime.inside_kernel = False
                self.runtime.current_kernel = None
                self.runtime.compiling_callable = None

        self._materializing_external_grad_accesses.clear()
        try:
            taichi_kernel = impl.get_runtime().prog.create_kernel(
                taichi_ast_generator, kernel_name, self.autodiff_mode
            )
        except Exception:
            self._materializing_external_grad_accesses.clear()
            raise
        if self._materializing_external_grad_accesses:
            self._external_grad_accesses[key] = frozenset(
                self._materializing_external_grad_accesses
            )
        self._materializing_external_grad_accesses.clear()
        # P-Compile-6: apply per-kernel compile_tier override (if set on the
        # decorator). Stored on the C++ Kernel; consumed in
        # Program::compile_kernel by copying CompileConfig and overriding the
        # tier. Cache key already includes compile_tier so cache entries are
        # auto-segregated.
        effective_opt_level = self.opt_level
        if (
            kernel_optimization_spec is not None
            and kernel_optimization_spec.ir.compile_tier != "inherit"
        ):
            effective_opt_level = kernel_optimization_spec.ir.compile_tier
        if effective_opt_level is not None:
            taichi_kernel.set_compile_tier_override(effective_opt_level)
        if offload_execution_plan is not None:
            if task_launch_policy is not None or kernel_optimization_spec is not None:
                raise TaichiRuntimeError(
                    "offload execution plans cannot be combined with legacy "
                    "kernel optimization or launch-policy metadata"
                )
            taichi_kernel.set_offload_execution_plan(
                *offload_execution_plan.native_arguments
            )
        if (
            kernel_optimization_spec is not None
            and kernel_optimization_spec.identity
            and (task_launch_policy is None or task_launch_policy.mode == "auto")
        ):
            taichi_kernel.set_kernel_optimization_spec(
                kernel_optimization_spec.compilation_identity,
                kernel_optimization_spec.ir.thread_local,
                kernel_optimization_spec.backend.cuda_min_blocks_per_sm,
                (
                    -1
                    if kernel_optimization_spec.artifact.cuda_max_registers is None
                    else kernel_optimization_spec.artifact.cuda_max_registers
                ),
            )
        if task_launch_policy is not None and task_launch_policy.mode != "auto":
            assert kernel_optimization_spec is not None
            assert kernel_optimization_spec.identity
            taichi_kernel.set_task_launch_policy(
                task_launch_policy.mode,
                task_launch_policy.block_dim,
                task_launch_policy_injected,
                kernel_optimization_spec.compilation_identity,
                kernel_optimization_spec.ir.thread_local,
                kernel_optimization_spec.backend.cuda_min_blocks_per_sm,
                (
                    -1
                    if kernel_optimization_spec.artifact.cuda_max_registers is None
                    else kernel_optimization_spec.artifact.cuda_max_registers
                ),
            )
        assert key not in self.compiled_kernels
        self.compiled_kernels[key] = taichi_kernel

    def launch_kernel(
        self,
        t_kernel,
        *args,
        _allocate_all_external_grad=False,
        _explicit_external_grad_args=frozenset(),
        _grid_residency_waves=None,
        _range_work_per_thread_target=None,
        _arguments=None,
    ):
        arguments = self.arguments if _arguments is None else _arguments
        assert len(args) == len(arguments), f"{len(arguments)} arguments needed but {len(args)} provided"

        tmps = []
        temporary_cuda_imports = 0
        callbacks = []
        numpy_copies = {}
        numpy_bindings = []
        numpy_effects = None

        def readonly_numpy_argument(indices):
            nonlocal numpy_effects
            if numpy_effects is None:
                numpy_effects = self.runtime.prog._kernel_resource_effects(t_kernel)
            if not numpy_effects.get("available", False):
                return False
            for effect in numpy_effects.get("effects", ()):
                if (
                    effect["resource_kind"] != "argument"
                    or tuple(effect["arg_id"]) != indices
                    or effect["is_grad"]
                ):
                    continue
                if effect["access"] in ("write", "read_write", "atomic"):
                    raise TaichiRuntimeTypeError(
                        f"NumPy array argument {indices} is read-only, but this kernel writes to it."
                    )
                if effect["access"] != "read":
                    return False
            # A fusion blocker (e.g. a reduction) need not make effects opaque.
            # Conversely, missing effects on an opaque kernel prove nothing.
            return not numpy_effects.get("opaque", True)

        def copy_back_numpy(staged):
            temporary, destination = staged
            if destination is not None:
                np.copyto(destination, temporary)

        launch_ctx = t_kernel.make_launch_context()
        if _grid_residency_waves is not None:
            launch_ctx._set_cuda_grid_residency_waves(_grid_residency_waves)
        if _range_work_per_thread_target is not None:
            launch_ctx._set_cuda_range_work_per_thread_target(
                _range_work_per_thread_target
            )

        def bind_numpy_array(indices, v, array_shape, read_only_binding, direct_fortran=False):
            if v.flags.c_contiguous:
                launch_ctx.set_arg_external_array_with_shape(
                    indices, int(v.ctypes.data), v.nbytes, array_shape, 0
                )
            elif direct_fortran and _uses_cpu_fortran_layout(v):
                launch_ctx.set_arg_external_array_fortran(
                    indices, int(v.ctypes.data), v.nbytes, array_shape
                )
            elif v.flags.f_contiguous:
                # Repeated bindings of the same Fortran layout must share
                # storage in the kernel and be copied back only once.
                # Include the full shape, before stripping element axes.
                copy_key = (v.ctypes.data, v.shape, v.dtype)
                staged = numpy_copies.get(copy_key)
                if staged is None:
                    staged = [np.ascontiguousarray(v), None]
                    numpy_copies[copy_key] = staged
                    # Retain the staging buffer through kernel completion.
                    tmps.append(staged[0])
                    callbacks.append(functools.partial(copy_back_numpy, staged))
                # A read-only view may share storage with a writable
                # argument. Keep the shared temporary, but copy back via
                # the writable view regardless of argument order.
                if v.flags.writeable or (not read_only_binding and staged[1] is None):
                    staged[1] = v
                tmp = staged[0]
                launch_ctx.set_arg_external_array_with_shape(
                    indices, int(tmp.ctypes.data), tmp.nbytes, array_shape, 0
                )
            else:
                raise ValueError(
                    "Non contiguous numpy arrays are not supported, please call np.ascontiguousarray(arr) "
                    "before passing it into taichi kernel."
                )

        def bind_numpy_arrays():
            # Keep the existing shared staging behavior for the entire call
            # when a read-only Fortran argument has opaque effects. Switching
            # only its writable aliases to direct binding would split storage.
            direct_fortran = all(
                v.flags.writeable
                or read_only_binding
                or not _uses_cpu_fortran_layout(v)
                for _, v, _, read_only_binding in numpy_bindings
            )
            for indices, v, array_shape, read_only_binding in numpy_bindings:
                bind_numpy_array(indices, v, array_shape, read_only_binding, direct_fortran)
            if len(numpy_bindings) < 2:
                return
            cpu = self.runtime.prog.config().arch in (_ti_core.Arch.x64, _ti_core.Arch.arm64)
            if cpu and not numpy_copies:
                return
            # Check original views before launching. GPU transfers coalesce
            # equal contiguous spans. F-order packing also depends on shape.
            layouts = []
            for indices, view, _, _ in numpy_bindings:
                if view.flags.c_contiguous:
                    key = None if cpu else (view.ctypes.data, view.nbytes)
                else:
                    key = (view.ctypes.data, view.shape, view.dtype)
                for other_indices, other, other_key in layouts:
                    if key == other_key or not (view.flags.writeable or other.flags.writeable):
                        continue
                    if np.shares_memory(view, other):
                        if cpu:
                            raise TaichiRuntimeError(
                                "Overlapping NumPy arguments require incompatible CPU staging layouts. "
                                "Use the same layout for aliased arguments or enable matrix scalarization "
                                "for direct Fortran bindings."
                            )
                        raise TaichiRuntimeError(
                            f"Overlapping NumPy arguments {other_indices} and {indices} require "
                            "incompatible GPU staging spans or layouts. Pass identical views or disjoint arrays."
                        )
                layouts.append((indices, view, key))

        def set_arg_ndarray(indices, v, needed):
            _torch_saved.check_array(v, t_kernel, indices)
            v_primal = v.arr
            v_grad = v.grad.arr if v.grad else None
            if v_primal is None:
                raise TaichiRuntimeError(
                    "Cannot submit an Ndarray after its Taichi runtime has been reset"
                )
            if v.grad is not None and v_grad is None:
                raise TaichiRuntimeError(
                    "Cannot submit an Ndarray gradient after its Taichi runtime has been reset"
                )
            if v_grad is None:
                launch_ctx.set_arg_ndarray(indices, v_primal)
            else:
                if self.autodiff_mode == AutodiffMode.VALIDATION and needed.needs_grad is not False:
                    # Scalar, vector and matrix ndarrays all default to zero
                    # initialization. Keep the same element and index layout.
                    v_grad = self.runtime.target_tape._validation_markers(
                        v, lambda: type(v)(*v.element_shape, v.dtype, v.shape)
                    ).arr
                launch_ctx.set_arg_ndarray_with_grad(indices, v_primal, v_grad)

        def set_arg_texture(indices, v):
            if v.tex is None:
                raise TaichiRuntimeError(
                    "Cannot submit a Texture after its Taichi runtime has been reset"
                )
            launch_ctx.set_arg_texture(indices, v.tex)

        def set_arg_texture_collection(indices, v):
            if v.collection is None:
                raise TaichiRuntimeError(
                    "Cannot submit a TextureCollection after its Taichi runtime has been reset"
                )
            if v._runtime_prog is not impl.get_runtime().prog:
                raise TaichiRuntimeError(
                    "TextureCollection belongs to a different Taichi runtime"
                )
            launch_ctx.set_arg_texture_collection(indices, v.collection)

        def set_arg_rw_texture(indices, v):
            if v.tex is None:
                raise TaichiRuntimeError(
                    "Cannot submit a Texture after its Taichi runtime has been reset"
                )
            launch_ctx.set_arg_rw_texture(indices, v.tex)

        def set_arg_acceleration_structure(indices, v):
            descriptor = v._kernel_resource_descriptor()
            if v._runtime_prog is not impl.get_runtime().prog:
                raise TaichiRuntimeError(
                    "Acceleration structure belongs to a different Taichi runtime"
                )
            launch_ctx.set_arg_acceleration_structure(
                indices, v._runtime_prog, descriptor.handle
            )

        def set_arg_ext_array(indices, v, needed):
            if _torch_saved._live:
                import torch

                if isinstance(v, torch.Tensor) and v.is_cuda:
                    _torch_saved.check(_torch_saved.span(v), self.runtime.prog, t_kernel, indices)
            nonlocal temporary_cuda_imports
            # Element shapes are already specialized in Taichi codegen.
            # The shape information for element dims are no longer needed.
            # Therefore we strip the element shapes from the shape vector,
            # so that it only holds "real" array shapes.
            is_soa = needed.layout == Layout.SOA
            array_shape = v.shape
            if functools.reduce(operator.mul, array_shape, 1) > np.iinfo(np.int32).max:
                warnings.warn(
                    "Ndarray index might be out of int32 boundary but int64 indexing is not supported yet."
                )
            if needed.dtype is None or id(needed.dtype) in primitive_types.type_ids:
                element_dim = 0
            else:
                element_dim = needed.dtype.ndim
                array_shape = (
                    v.shape[element_dim:] if is_soa else v.shape[:-element_dim]
                )
            needs_grad_pointer = (
                _allocate_all_external_grad and getattr(v, "requires_grad", False)
            ) or indices in _explicit_external_grad_args
            if self.runtime.prog.config().arch == _ti_core.Arch.vulkan:
                from taichi_forge.interop._torch_vulkan import _from_torch_vulkan

                element_shape = tuple(needed.dtype.get_shape()) if isinstance(needed.dtype, MatrixType) else ()
                shared_view = _from_torch_vulkan(v, element_shape=element_shape, required=False)
                if shared_view is not None:
                    if is_soa or needs_grad_pointer:
                        raise TaichiRuntimeTypeError(
                            "Shared Torch Vulkan arguments require AOS and explicit gradient arrays"
                        )
                    tmps.append(shared_view)
                    launch_ctx.set_arg_runtime_storage(indices, shared_view.runtime_argument)
                    return
            if not needs_grad_pointer and getattr(v, "grad", None) is None:
                from taichi_forge.interop._dlpack import (  # pylint: disable=C0415
                    _adapt_external_array,
                )

                element_shape = ()
                if isinstance(needed.dtype, MatrixType):
                    element_shape = tuple(needed.dtype.get_shape())
                external_view = _adapt_external_array(
                    v,
                    element_shape=element_shape,
                    layout="soa" if is_soa else "aos",
                )
                if external_view is not None:
                    tmps.append(external_view)
                    launch_ctx.set_arg_runtime_storage(
                        indices, external_view.runtime_argument
                    )
                    temporary_cuda_imports += 1
                    return
            if isinstance(v, np.ndarray):
                read_only_binding = not v.flags.writeable and readonly_numpy_argument(indices)
                numpy_bindings.append((indices, v, array_shape, read_only_binding))
                return
            elif has_pytorch():
                import torch  # pylint: disable=C0415

                if isinstance(v, torch.Tensor):
                    if not v.is_contiguous():
                        raise ValueError(
                            "Non contiguous tensors are not supported, please call tensor.contiguous() before "
                            "passing it into taichi kernel."
                        )
                    taichi_arch = self.runtime.prog.config().arch

                    def get_call_back(u, v):
                        def call_back():
                            with torch.no_grad():
                                u.copy_(v)

                        return call_back

                    needs_grad_pointer = (
                        _allocate_all_external_grad and v.requires_grad
                    ) or indices in _explicit_external_grad_args
                    if needs_grad_pointer and v.grad is None:
                        if not v.requires_grad:
                            raise ValueError(
                                "Kernel explicitly accesses a Torch tensor gradient, "
                                "but the tensor has requires_grad=False and no .grad tensor."
                            )
                        v.grad = torch.zeros_like(v)

                    if v.grad is not None:
                        if not isinstance(v.grad, torch.Tensor):
                            raise ValueError(
                                f"Expecting torch.Tensor for gradient tensor, but getting {v.grad.__class__.__name__} instead"
                            )
                        if not v.grad.is_contiguous():
                            raise ValueError(
                                "Non contiguous gradient tensors are not supported, please call tensor.grad.contiguous() before passing it into taichi kernel."
                            )
                        if v.grad.shape != v.shape:
                            raise ValueError(
                                "Gradient tensor shape must match its primal tensor: "
                                f"got grad shape {tuple(v.grad.shape)} and primal shape {tuple(v.shape)}"
                            )
                        if v.grad.dtype != v.dtype:
                            raise ValueError(
                                "Gradient tensor dtype must match its primal tensor: "
                                f"got grad dtype {v.grad.dtype} and primal dtype {v.dtype}"
                            )
                        if v.grad.device != v.device:
                            raise ValueError(
                                "Gradient tensor device must match its primal tensor: "
                                f"got grad device {v.grad.device} and primal device {v.device}"
                            )

                    tmp = v
                    tmp_grad = v.grad
                    validating = (
                        self.autodiff_mode == AutodiffMode.VALIDATION
                        and needs_grad_pointer
                        and needed.needs_grad is not False
                    )
                    if (str(v.device) != "cpu") and not (
                        str(v.device).startswith("cuda")
                        and taichi_arch == _ti_core.Arch.cuda
                    ):
                        # Getting a torch CUDA tensor on Taichi non-cuda arch:
                        # We just replace it with a CPU tensor and by the end of kernel execution we'll use the
                        # callback to copy the values back to the original CUDA tensor.
                        host_v = v.to(device="cpu", copy=True)
                        tmp = host_v
                        callbacks.append(get_call_back(v, host_v))
                        if v.grad is not None and not validating:
                            host_grad = v.grad.to(device="cpu", copy=True)
                            tmp_grad = host_grad
                            callbacks.append(get_call_back(v.grad, host_grad))

                    if validating:
                        tmp_grad = self.runtime.target_tape._validation_markers(v, lambda: torch.zeros_like(tmp))
                    launch_ctx.set_arg_external_array_with_shape(
                        indices,
                        int(tmp.data_ptr()),
                        tmp.element_size() * tmp.nelement(),
                        array_shape,
                        int(tmp_grad.data_ptr()) if tmp_grad is not None else 0,
                    )
                else:
                    raise TaichiRuntimeTypeError(
                        f"Argument {needed.to_string()} cannot be converted into required type {v}"
                    )
            elif has_paddle():
                import paddle  # pylint: disable=C0415

                if isinstance(v, paddle.Tensor):
                    # For now, paddle.fluid.core.Tensor._ptr() is only available on develop branch
                    def get_call_back(u, v):
                        def call_back():
                            u.copy_(v, False)

                        return call_back

                    tmp = v.value().get_tensor()
                    taichi_arch = self.runtime.prog.config().arch
                    if v.place.is_gpu_place():
                        if taichi_arch != _ti_core.Arch.cuda:
                            # Paddle cuda tensor on Taichi non-cuda arch
                            host_v = v.cpu()
                            tmp = host_v.value().get_tensor()
                            callbacks.append(get_call_back(v, host_v))
                    elif v.place.is_cpu_place():
                        if taichi_arch == _ti_core.Arch.cuda:
                            # Paddle cpu tensor on Taichi cuda arch
                            gpu_v = v.cuda()
                            tmp = gpu_v.value().get_tensor()
                            callbacks.append(get_call_back(v, gpu_v))
                    else:
                        # Paddle do support many other backends like XPU, NPU, MLU, IPU
                        raise TaichiRuntimeTypeError(
                            f"Taichi do not support backend {v.place} that Paddle support"
                        )
                    launch_ctx.set_arg_external_array_with_shape(
                        indices,
                        int(tmp._ptr()),
                        v.element_size() * v.size,
                        array_shape,
                        0,
                    )
                else:
                    raise TaichiRuntimeTypeError(
                        f"Argument {needed.to_string()} cannot be converted into required type {v}"
                    )
            else:
                raise TaichiRuntimeTypeError(
                    f"Argument {needed.to_string()} cannot be converted into required type {v}"
                )

        def set_arg_matrix(indices, v, needed):
            if needed.dtype in primitive_types.real_types:

                def cast_func(x):
                    if not isinstance(x, (int, float, np.integer, np.floating)):
                        raise TaichiRuntimeTypeError(
                            f"Argument {needed.dtype.to_string()} cannot be converted into required type {type(x)}"
                        )
                    return float(x)

            elif needed.dtype in primitive_types.integer_types:

                def cast_func(x):
                    if not isinstance(x, (int, np.integer)):
                        raise TaichiRuntimeTypeError(
                            f"Argument {needed.dtype.to_string()} cannot be converted into required type {type(x)}"
                        )
                    return int(x)

            else:
                raise ValueError(
                    f"Matrix dtype {needed.dtype} is not integer type or real type."
                )

            if needed.ndim == 2:
                v = [
                    cast_func(v[i, j]) for i in range(needed.n) for j in range(needed.m)
                ]
            else:
                v = [cast_func(v[i]) for i in range(needed.n)]
            v = needed(*v)
            needed.set_kernel_struct_args(v, launch_ctx, indices)

        def set_arg_sparse_matrix_builder(indices, v):
            if self.runtime.prog.config().arch == _ti_core.Arch.vulkan:
                launch_ctx.set_arg_ndarray(indices, v._get_ndarray())
            else:
                # LLVM backends consume the builder through a raw pointer.
                launch_ctx.set_arg_uint(indices, v._get_ndarray_addr())

        def set_arg_struct_member_ndarray(indices, v):
            launch_ctx.set_arg_ndarray(indices, v.base.arr)

        def set_arg_dense_storage(indices, v):
            if _torch_saved._live:
                _torch_saved.check_view(v, self.runtime.prog, t_kernel, indices)
            launch_ctx.set_arg_runtime_storage(indices, v.runtime_argument)

        set_later_list = []

        def recursive_set_args(needed, provided, v, indices):
            in_argpack = len(indices) > 1
            nonlocal set_later_list
            if isinstance(needed, ArgPackType):
                if not isinstance(v, ArgPack):
                    raise TaichiRuntimeTypeError.get(
                        indices, str(needed), str(provided)
                    )
                tmps.append(v)
                idx_new = 0
                for j, (name, anno) in enumerate(needed.members.items()):
                    idx_new += recursive_set_args(
                        anno, type(v[name]), v[name], indices + (idx_new,)
                    )
                native_argpack = v._ArgPack__argpack
                if native_argpack is None:
                    raise TaichiRuntimeError(
                        "Cannot submit an ArgPack after its Taichi runtime has been reset"
                    )
                launch_ctx.set_arg_argpack(indices, native_argpack)
                return 1
            # Note: do not use sth like "needed == f32". That would be slow.
            if id(needed) in primitive_types.real_type_ids:
                if not isinstance(v, (float, int, np.floating, np.integer)):
                    raise TaichiRuntimeTypeError.get(
                        indices, cook_dtype(needed).to_string(), provided
                    )
                if in_argpack:
                    return 1
                launch_ctx.set_arg_float(indices, float(v))
                return 1
            if id(needed) in primitive_types.integer_type_ids:
                if not isinstance(v, (int, np.integer)):
                    raise TaichiRuntimeTypeError.get(
                        indices, cook_dtype(needed).to_string(), provided
                    )
                if in_argpack:
                    return 1
                if is_signed(cook_dtype(needed)):
                    launch_ctx.set_arg_int(indices, int(v))
                else:
                    launch_ctx.set_arg_uint(indices, int(v))
                return 1
            if isinstance(needed, sparse_matrix_builder):
                if in_argpack:
                    set_later_list.append((set_arg_sparse_matrix_builder, (v,)))
                    return 0
                set_arg_sparse_matrix_builder(indices, v)
                return 1
            if isinstance(needed, ndarray_type.NdarrayType) and isinstance(
                v, taichi_forge.lang._ndarray.StructNdarrayTensorMemberView
            ):
                if in_argpack:
                    set_later_list.append((set_arg_struct_member_ndarray, (v,)))
                    return 0
                set_arg_struct_member_ndarray(indices, v)
                return 1
            if isinstance(needed, ndarray_type.NdarrayType) and isinstance(
                v, taichi_forge.lang._ndarray.StructNdarrayScalarMemberView
            ):
                if in_argpack:
                    set_later_list.append((set_arg_struct_member_ndarray, (v,)))
                    return 0
                set_arg_struct_member_ndarray(indices, v)
                return 1
            if isinstance(needed, ndarray_type.NdarrayType):
                from taichi_forge.lang._storage_view import (
                    DenseNdarrayView,
                )  # pylint: disable=C0415

                if isinstance(v, DenseNdarrayView):
                    if in_argpack:
                        raise TaichiRuntimeTypeError(
                            "Dense storage views are not supported inside ArgPack"
                        )
                    set_arg_dense_storage(indices, v)
                    return 1
            if isinstance(needed, ndarray_type.NdarrayType) and isinstance(
                v, taichi_forge.lang._ndarray.Ndarray
            ):
                if in_argpack:
                    set_later_list.append((set_arg_ndarray, (v, needed)))
                    return 0
                set_arg_ndarray(indices, v, needed)
                return 1
            if isinstance(needed, texture_type.TextureType) and isinstance(
                v, taichi_forge.lang._texture.Texture
            ):
                if in_argpack:
                    set_later_list.append((set_arg_texture, (v,)))
                    return 0
                set_arg_texture(indices, v)
                return 1
            if isinstance(needed, texture_type.TextureCollectionType) and isinstance(
                v, taichi_forge.lang._texture.TextureCollection
            ):
                if in_argpack:
                    raise TaichiRuntimeTypeError(
                        "TextureCollection is not supported inside ArgPack"
                    )
                set_arg_texture_collection(indices, v)
                return 1
            if isinstance(needed, texture_type.RWTextureType) and isinstance(
                v, taichi_forge.lang._texture.Texture
            ):
                if in_argpack:
                    set_later_list.append((set_arg_rw_texture, (v,)))
                    return 0
                set_arg_rw_texture(indices, v)
                return 1
            if isinstance(needed, ray_type.AccelerationStructureType):
                from taichi_forge.hardware._ray import (
                    InstanceTLAS,
                )  # pylint: disable=C0415

                if not isinstance(v, InstanceTLAS):
                    raise TaichiRuntimeTypeError(
                        f"Argument {provided} must be a Vulkan InstanceTLAS"
                    )
                if in_argpack:
                    set_later_list.append((set_arg_acceleration_structure, (v,)))
                    return 0
                set_arg_acceleration_structure(indices, v)
                return 1
            if isinstance(needed, ndarray_type.NdarrayType):
                if in_argpack:
                    set_later_list.append((set_arg_ext_array, (v, needed)))
                    return 0
                set_arg_ext_array(indices, v, needed)
                return 1
            if isinstance(needed, MatrixType):
                if in_argpack:
                    return 1
                set_arg_matrix(indices, v, needed)
                return 1
            if isinstance(needed, StructType):
                if in_argpack:
                    return 1
                if not isinstance(v, needed):
                    raise TaichiRuntimeTypeError(
                        f"Argument {provided} cannot be converted into required type {needed}"
                    )
                needed.set_kernel_struct_args(v, launch_ctx, indices)
                return 1
            raise ValueError(
                f"Argument type mismatch. Expecting {needed}, got {type(v)}."
            )

        template_num = 0
        try:
            for i, val in enumerate(args):
                needed_ = arguments[i].annotation
                if isinstance(needed_, template):
                    template_num += 1
                    continue
                recursive_set_args(needed_, type(val), val, (i - template_num,))
        finally:
            # The recursive closure captures the argument temporaries. Break
            # the cycle so their lifetimes do not depend on Python cyclic GC.
            del recursive_set_args

        for i, (set_arg_func, params) in enumerate(set_later_list):
            set_arg_func((len(args) - template_num + i,), *params)

        bind_numpy_arrays()

        try:
            prog = impl.get_runtime().prog
            # Compile/cache lookup and launch form one native SNodeTree
            # lifecycle transaction. This also removes a cross-language call
            # from the steady path while preventing explicit tree destruction
            # from retiring the compiled handle between the two operations.
            prog.compile_and_launch_kernel(
                prog.config(), prog.get_device_caps(), t_kernel, launch_ctx
            )
            if temporary_cuda_imports and self.return_type is None and not self.has_print:
                # Implicit CUDA views get a new native owner on each bind.
                # One stream marker covers a batch; recording the next marker
                # also polls earlier batches and releases their completed leases.
                self.runtime._temporary_cuda_imports_since_completion += temporary_cuda_imports
                if self.runtime._temporary_cuda_imports_since_completion >= 16:
                    self.runtime._temporary_cuda_imports_since_completion = 0
                    prog._record_runtime_completion()
        except Exception as e:
            e = handle_exception_from_cpp(e)
            if impl.get_runtime().print_full_traceback:
                raise e
            raise e from None

        return self._finish_launch(launch_ctx, callbacks)

    def _finish_launch(self, launch_ctx, callbacks=()):
        ret = None
        ret_dt = self.return_type
        has_ret = ret_dt is not None

        if has_ret or self.has_print:
            runtime_ops.sync()

        if has_ret:
            ret = []
            for i, ret_type in enumerate(ret_dt):
                ret.append(self.construct_kernel_ret(launch_ctx, ret_type, (i,)))
            if len(ret_dt) == 1:
                ret = ret[0]
        if callbacks:
            for c in callbacks:
                c()

        return ret

    @staticmethod
    def _bind_ordinary_launch_context(launch_ctx, bindings, args):
        for index, kind, annotation in bindings:
            value = args[index]
            indices = (index,)
            if kind == "real":
                if not isinstance(value, (float, int, np.floating, np.integer)):
                    raise TaichiRuntimeTypeError.get(
                        indices, cook_dtype(annotation).to_string(), type(value)
                    )
                launch_ctx.set_arg_float(indices, float(value))
            elif kind in ("signed", "unsigned"):
                if not isinstance(value, (int, np.integer)):
                    raise TaichiRuntimeTypeError.get(
                        indices, cook_dtype(annotation).to_string(), type(value)
                    )
                if kind == "signed":
                    launch_ctx.set_arg_int(indices, int(value))
                else:
                    launch_ctx.set_arg_uint(indices, int(value))
            else:
                primal = value.arr
                grad = value.grad.arr if value.grad is not None else None
                if primal is None:
                    raise TaichiRuntimeError(
                        "Cannot submit an Ndarray after its Taichi runtime has been reset"
                    )
                if value.grad is not None and grad is None:
                    raise TaichiRuntimeError(
                        "Cannot submit an Ndarray gradient after its Taichi runtime has been reset"
                    )
                if grad is None:
                    launch_ctx.set_arg_ndarray(indices, primal)
                else:
                    launch_ctx.set_arg_ndarray_with_grad(indices, primal, grad)

    def _build_ordinary_launch_plan(
        self,
        key,
        args,
        *,
        allow_snode_tree_dependencies=False,
        reuse_gpu_context=True,
    ):
        """Return ``(plan, stable_failure)`` for one compiled specialization."""

        if self.autodiff_mode != AutodiffMode.NONE:
            return None, True
        if len(args) > 64:
            return None, True
        field_refs = ()
        if self.template_slot_locations:
            # Field templates specialize by object identity and supply no ABI
            # arguments. Keep policy-bound and mixed signatures on their
            # existing path. Native registration captures all referenced trees,
            # including fields captured by the body.
            from taichi_forge.lang.field import ScalarField

            if (
                allow_snode_tree_dependencies
                or len(self.template_slot_locations) != len(args)
                or self.runtime.prog.config().arch not in (_ti_core.Arch.cuda, _ti_core.Arch.vulkan)
                or any(type(arg) is not ScalarField for arg in args)
            ):
                return None, True
            field_refs = tuple(weakref.ref(arg) for arg in args)
        bindings = []
        resource_guards = []
        runtime_args = () if field_refs else args
        for index, (argument, value) in enumerate(zip(self.arguments, runtime_args)):
            annotation = argument.annotation
            if id(annotation) in primitive_types.real_type_ids:
                bindings.append((index, "real", annotation))
                continue
            if id(annotation) in primitive_types.integer_type_ids:
                bindings.append(
                    (
                        index,
                        "signed" if is_signed(cook_dtype(annotation)) else "unsigned",
                        annotation,
                    )
                )
                continue
            if isinstance(annotation, ndarray_type.NdarrayType) and isinstance(
                value, taichi_forge.lang._ndarray.Ndarray
            ):
                try:
                    resource_ref = weakref.ref(value)
                    grad_ref = None if value.grad is None else weakref.ref(value.grad)
                except TypeError:
                    # Resource weak-reference support is an object property,
                    # not a compiled-kernel admission result. Do not poison a
                    # compatible later binding for the same specialization.
                    return None, False
                bindings.append((index, "ndarray", annotation))
                resource_guards.append((index, resource_ref, grad_ref))
                continue
            return None, True
        prog = self.runtime.prog
        native_plan = prog._register_kernel_execution_plan(
            prog.config(),
            prog.get_device_caps(),
            self.compiled_kernels[key],
            allow_snode_tree_dependencies or bool(field_refs),
        )
        if native_plan is None:
            # Registration depends on the compiled executable (for example,
            # captured SNode access), so retrying it for every launch cannot
            # become eligible until this specialization or runtime changes.
            # Explicit SNode variants are the exception: report()/manifest
            # qualification deliberately does not create a backend handle.
            # Their first real submission performs registration, after which
            # retained-plan admission must be retried rather than poisoned.
            return None, not allow_snode_tree_dependencies
        launch_ctx = None
        # CUDA/Vulkan copy the argument payload during submission, so a
        # resource-signature plan can safely reuse its validated host layout.
        # CPU has a different scheduler/return protocol and remains on fresh
        # contexts; it is not part of this GPU eager-ABI optimization.
        if reuse_gpu_context and prog.config().arch in (
            _ti_core.Arch.cuda,
            _ti_core.Arch.vulkan,
        ):
            launch_ctx = self.compiled_kernels[key].make_launch_context()
            self._bind_ordinary_launch_context(launch_ctx, bindings, args)
        scalar_bindings = tuple(
            binding for binding in bindings if binding[1] != "ndarray"
        )
        scalar_patch_plan = None
        if launch_ctx is not None and scalar_bindings:
            scalar_patch_plan = _ti_core._ScalarArgumentPatchPlan(
                [binding[0] for binding in scalar_bindings],
                "".join(
                    {
                        "real": "f",
                        "signed": "i",
                        "unsigned": "u",
                    }[binding[1]]
                    for binding in scalar_bindings
                ),
            )
        plan_type = _FieldTemplateLaunchPlan if field_refs else _OrdinaryLaunchPlan
        plan = plan_type(
            self.runtime,
            key,
            self.compiled_kernels[key],
            native_plan,
            tuple(bindings),
            scalar_bindings,
            scalar_patch_plan,
            tuple(resource_guards),
            launch_ctx,
            native_plan.has_snode_tree_dependencies,
        )
        if field_refs:
            plan.field_refs = field_refs
        return plan, False

    def _find_ordinary_launch_plan_after_mru_miss(self, args):
        """Search secondary slots after ``__call__`` rejects the MRU alias."""

        plans = self._ordinary_launch_plans
        if not plans:
            self._ordinary_launch_plan = None
            return None

        # __call__ already checked the MRU entry inline so the steady
        # monomorphic path pays no helper-call or list-search overhead.
        plan = plans[0]
        stale = not plan.is_live(self.runtime)
        for index in range(1, len(plans)):
            candidate = plans[index]
            if candidate.matches(self.runtime, args):
                plans.pop(index)
                plans.insert(0, candidate)
                if stale:
                    plans[:] = [candidate] + [
                        item for item in plans[1:] if item.is_live(self.runtime)
                    ]
                self._ordinary_launch_plan = candidate
                return candidate
            stale = stale or not candidate.is_live(self.runtime)

        if stale:
            plans[:] = [
                candidate for candidate in plans if candidate.is_live(self.runtime)
            ]
        self._ordinary_launch_plan = plans[0] if plans else None
        return None

    def _cache_ordinary_launch_plan(self, plan):
        plans = self._ordinary_launch_plans
        plans[:] = [
            candidate
            for candidate in plans
            if candidate is not plan and candidate.is_live(self.runtime)
        ]
        plans.insert(0, plan)
        del plans[_ORDINARY_LAUNCH_PLAN_CACHE_CAPACITY:]
        self._ordinary_launch_plan = plan

    def _launch_with_ordinary_plan(
        self,
        plan,
        args,
        *,
        _grid_residency_waves=None,
        _range_work_per_thread_target=None,
    ):
        prog = self.runtime.prog
        launch_scope = None
        if _torch_saved._live:
            for index, value in enumerate(args):
                _torch_saved.check_array(value, plan.kernel_cpp, (index,))
        if plan.guard_context_lifecycle:
            try:
                launch_scope = plan.native_plan._begin_launch(prog)
            except Exception as exc:
                exc = handle_exception_from_cpp(exc)
                if self.runtime.print_full_traceback:
                    raise exc
                raise exc from None
        # A LaunchContextBuilder is mutable. Reuse its pre-bound resource
        # layout only with per-call exclusive ownership; concurrent callers
        # take another pooled context or create an ephemeral one instead of
        # serializing native submission behind a global lock.
        launch_ctx = plan.acquire_launch_context()
        if launch_ctx is None:
            launch_ctx = plan.kernel_cpp.make_launch_context()
            bindings = plan.bindings
        else:
            # Resource identity and generation are fixed by plan.matches().
            # Refresh only scalar bytes in the reusable GPU context.
            bindings = ()
            if plan.scalar_patch_plan is not None:
                try:
                    invalid_index = plan.scalar_patch_plan.apply(launch_ctx, args)
                except Exception as exc:
                    exc = handle_exception_from_cpp(exc)
                    if self.runtime.print_full_traceback:
                        raise exc
                    raise exc from None
                if invalid_index >= 0:
                    binding = next(
                        item
                        for item in plan.scalar_bindings
                        if item[0] == invalid_index
                    )
                    raise TaichiRuntimeTypeError.get(
                        (invalid_index,),
                        binding[2].to_string(),
                        type(args[invalid_index]),
                    )
        if _grid_residency_waves is not None:
            launch_ctx._set_cuda_grid_residency_waves(_grid_residency_waves)
        if _range_work_per_thread_target is not None:
            launch_ctx._set_cuda_range_work_per_thread_target(
                _range_work_per_thread_target
            )
        self._bind_ordinary_launch_context(launch_ctx, bindings, args)
        try:
            if launch_scope is None:
                plan.native_plan.launch(prog, launch_ctx)
            else:
                launch_scope.launch(launch_ctx)
            result = self._finish_launch(launch_ctx)
        except Exception as exc:
            exc = handle_exception_from_cpp(exc)
            if self.runtime.print_full_traceback:
                raise exc
            raise exc from None
        plan.release_launch_context(launch_ctx)
        return result

    def construct_kernel_ret(self, launch_ctx, ret_type, index=()):
        if isinstance(ret_type, CompoundType):
            return ret_type.from_kernel_struct_ret(launch_ctx, index)
        if ret_type in primitive_types.integer_types:
            if is_signed(cook_dtype(ret_type)):
                return launch_ctx.get_struct_ret_int(index)
            return launch_ctx.get_struct_ret_uint(index)
        if ret_type in primitive_types.real_types:
            return launch_ctx.get_struct_ret_float(index)
        raise TaichiRuntimeTypeError(f"Invalid return type on index={index}")

    def ensure_compiled(self, *args, _for_aot=False):
        with python_compile_profile_event(
            f"python.kernel.ensure_compiled:{self.func.__name__}"
        ):
            instance_id, arg_features = self.mapper.lookup(args)
            key = (self.func, instance_id, self.autodiff_mode)
            self.materialize(key=key, args=args, arg_features=arg_features, for_aot=_for_aot)
            return key

    def _ensure_compiled_with_task_launch_policy(
        self,
        policy,
        *args,
        range_one_to_one=False,
        optimization_spec=None,
    ):
        from taichi_forge.lang._kernel_optimization import _KernelOptimizationSpec

        with python_compile_profile_event(
            f"python.kernel.ensure_compiled_with_task_launch_policy:{self.func.__name__}"
        ):
            if optimization_spec is None:
                optimization_spec = _KernelOptimizationSpec.from_task_launch_policy(
                    policy
                )
            elif not isinstance(optimization_spec, _KernelOptimizationSpec):
                raise TypeError("optimization_spec must be a _KernelOptimizationSpec")
            policy_spec = _KernelOptimizationSpec.from_task_launch_policy(policy)
            if (
                optimization_spec.backend.workgroup_size
                != policy_spec.backend.workgroup_size
                or optimization_spec.launch.block_mode != policy_spec.launch.block_mode
            ):
                raise ValueError(
                    "optimization_spec block contract does not match policy"
                )
            instance_id, arg_features = self.mapper.lookup(args)
            key = (
                self.func,
                instance_id,
                self.autodiff_mode,
                optimization_spec.compilation_specialization_key,
                bool(range_one_to_one),
            )
            if (
                key not in self._task_launch_policy_manifests
                and threading.current_thread() is not threading.main_thread()
            ):
                raise TaichiRuntimeError(
                    "A cold TaskLaunchPolicy specialization must be prepared "
                    "on the Python main thread; call bound.report(*args) once "
                    "before concurrent launches"
                )
            self.materialize(
                key=key,
                args=args,
                arg_features=arg_features,
                task_launch_policy=policy,
                kernel_optimization_spec=optimization_spec,
                range_one_to_one=range_one_to_one,
            )
            return key

    def _ensure_compiled_with_kernel_optimization_spec(self, spec, *args):
        from taichi_forge.lang._kernel_optimization import _KernelOptimizationSpec

        if not isinstance(spec, _KernelOptimizationSpec):
            raise TypeError("spec must be a _KernelOptimizationSpec")
        if spec.backend.workgroup_size is not None or spec.launch.block_mode != "auto":
            raise ValueError(
                "kernel-wide optimization specs cannot override workgroup geometry"
            )
        if (
            spec.launch.grid_residency_waves is not None
            or spec.launch.range_work_per_thread_target != 1
        ):
            raise ValueError(
                "kernel-wide optimization specs cannot override per-range launch geometry"
            )
        with python_compile_profile_event(
            f"python.kernel.ensure_compiled_with_kernel_optimization_spec:{self.func.__name__}"
        ):
            instance_id, arg_features = self.mapper.lookup(args)
            key = (
                self.func,
                instance_id,
                self.autodiff_mode,
                spec.compilation_specialization_key,
                False,
            )
            if (
                key not in self._task_launch_policy_manifests
                and threading.current_thread() is not threading.main_thread()
            ):
                raise TaichiRuntimeError(
                    "A cold kernel optimization specialization must be prepared "
                    "on the Python main thread; call bound.report(*args) once "
                    "before concurrent launches"
                )
            self.materialize(
                key=key,
                args=args,
                arg_features=arg_features,
                kernel_optimization_spec=spec,
            )
            return key

    def _ensure_compiled_with_offload_execution_plan(self, plan, *args):
        from taichi_forge.lang._offload_execution_plan import (
            _OffloadExecutionPlan,
        )

        if not isinstance(plan, _OffloadExecutionPlan):
            raise TypeError("plan must be an _OffloadExecutionPlan")
        with python_compile_profile_event(
            f"python.kernel.ensure_compiled_with_offload_execution_plan:{self.func.__name__}"
        ):
            instance_id, arg_features = self.mapper.lookup(args)
            key = (
                self.func,
                instance_id,
                self.autodiff_mode,
                ("offload_execution_plan", plan.identity),
                False,
            )
            if (
                key not in self._task_launch_policy_manifests
                and threading.current_thread() is not threading.main_thread()
            ):
                raise TaichiRuntimeError(
                    "A cold offload execution-plan specialization must be "
                    "prepared on the Python main thread; call "
                    "bound.report(*args) once before concurrent launches"
                )
            self.materialize(
                key=key,
                args=args,
                arg_features=arg_features,
                offload_execution_plan=plan,
            )
            return key

    def _validate_offload_execution_plan_specialization(self, key, plan):
        """Validate exact task topology and all requested task controls."""
        from taichi_forge.lang.task_manifest import OffloadedTaskManifest

        cached = self._task_launch_policy_manifests.get(key)
        if cached is None:
            if threading.current_thread() is not threading.main_thread():
                raise TaichiRuntimeError(
                    "A cold offload execution-plan specialization must be "
                    "prepared on the Python main thread"
                )
            kernel_cpp = self.compiled_kernels[key]
            raw = self.runtime.prog._kernel_task_manifest(kernel_cpp)
            cached = tuple(OffloadedTaskManifest._from_core(item) for item in raw)
            self._task_launch_policy_manifests[key] = cached
        plan.validate_materialization(cached)
        return cached

    def _validate_kernel_optimization_specialization(self, key):
        """Return the exact artifact manifest without assuming one range task."""
        from taichi_forge.lang.task_manifest import OffloadedTaskManifest

        cached = self._task_launch_policy_manifests.get(key)
        if cached is not None:
            return cached
        if threading.current_thread() is not threading.main_thread():
            raise TaichiRuntimeError(
                "A cold kernel optimization specialization must be prepared "
                "on the Python main thread; call bound.report(*args) once "
                "before concurrent launches"
            )
        kernel_cpp = self.compiled_kernels[key]
        raw = self.runtime.prog._kernel_task_manifest(kernel_cpp)
        tasks = tuple(OffloadedTaskManifest._from_core(item) for item in raw)
        if not tasks:
            raise TaichiRuntimeError(
                "kernel optimization specialization produced no executable tasks"
            )
        self._task_launch_policy_manifests[key] = tasks
        return tasks

    def _validate_task_launch_policy_specialization(self, key, policy):
        """Compile and validate a cold policy specialization without enqueueing it."""
        from taichi_forge.lang.task_manifest import OffloadedTaskManifest

        cached = self._task_launch_policy_manifests.get(key)
        if cached is not None:
            return cached
        if threading.current_thread() is not threading.main_thread():
            raise TaichiRuntimeError(
                "A cold TaskLaunchPolicy specialization must be prepared "
                "on the Python main thread; call bound.report(*args) once "
                "before concurrent launches"
            )

        kernel_cpp = self.compiled_kernels[key]
        raw = self.runtime.prog._kernel_task_manifest(kernel_cpp)
        tasks = tuple(OffloadedTaskManifest._from_core(item) for item in raw)
        range_tasks = tuple(task for task in tasks if task.task_type == "range_for")
        if not range_tasks:
            raise TaichiRuntimeError(
                "TaskLaunchPolicy specialization did not produce a "
                "parallel range task"
            )
        for task in range_tasks:
            selected = task.selected_block_size
            if selected is None:
                _, backend_kind = self._task_launch_backend_kind()
                if backend_kind != "cpu" or policy.mode != "auto":
                    raise TaichiRuntimeError(
                        "TaskLaunchPolicy backend did not expose a selected block size"
                    )
            if policy.mode == "require" and selected != policy.block_dim:
                raise TaichiRuntimeError(
                    f"TaskLaunchPolicy require(block_dim={policy.block_dim}) was not "
                    f"satisfied for task {task.task_id}; backend selected {selected}"
                )
        self._task_launch_policy_manifests[key] = tasks
        return tasks

    def _task_launch_auto_decision(self, args, *, observe, workload_profile):
        """Resolve an exact qualified launch record without submitting work."""

        from taichi_forge.lang._task_launch_tuning import _coordinator
        from taichi_forge.lang.task_manifest import OffloadedTaskManifest

        instance_id, arg_features = self.mapper.lookup(args)
        key = (self.func, instance_id, self.autodiff_mode)
        self.materialize(key=key, args=args, arg_features=arg_features)
        kernel_cpp = self.compiled_kernels[key]
        kernel_key = self.runtime.prog._kernel_cache_key_no_compile(kernel_cpp)
        raw = self.runtime.prog._kernel_task_manifest(kernel_cpp)
        tasks = tuple(OffloadedTaskManifest._from_core(item) for item in raw)
        from taichi_forge.lang._gpu_semantics_snapshot import (
            _build_resident_gpu_semantics,
        )

        semantics = _build_resident_gpu_semantics(
            self.runtime.prog._kernel_gpu_semantics_snapshot(kernel_cpp)
        )
        artifact_identity = None
        if impl.current_cfg().arch == _ti_core.vulkan:
            import hashlib

            artifacts = self.runtime.prog._kernel_vulkan_artifacts(kernel_cpp)
            artifact_identity = tuple(hashlib.sha256(code).hexdigest() for code in artifacts["shaders"])
        decision = _coordinator.resolve(
            kernel_key=kernel_key,
            tasks=tasks,
            config=impl.current_cfg(),
            observe=observe,
            workload_profile=workload_profile,
            semantics=semantics,
            artifact_identity=artifact_identity,
        )
        return key, tasks, decision

    @staticmethod
    def _task_launch_backend_kind():
        backend = _ti_core.arch_name(impl.current_cfg().arch)
        if backend in ("cuda", "vulkan"):
            return backend, "native"
        if backend in ("x64", "arm64"):
            return backend, "cpu"
        return backend, "unsupported"

    def with_launch_policy(self, policy):
        """Bind an immutable TaskLaunchPolicy without changing normal calls."""

        from taichi_forge.lang.task_launch import TaskLaunchPolicy

        if not isinstance(policy, TaskLaunchPolicy):
            raise TypeError("with_launch_policy expects a TaskLaunchPolicy")
        return _TaskLaunchBinding(self, policy)

    def _call_with_task_launch_policy(
        self, policy, *args, _kernel_optimization_spec=None, **kwargs
    ):
        backend, kind = self._task_launch_backend_kind()
        if (
            _kernel_optimization_spec is not None
            and (
                _kernel_optimization_spec.launch.grid_residency_waves is not None
                or _kernel_optimization_spec.launch.range_work_per_thread_target != 1
                or _kernel_optimization_spec.ir.thread_local != "auto"
            )
            and backend != "cuda"
        ):
            raise TaichiRuntimeError(
                "grid-residency and thread-local optimization specs require "
                "the CUDA backend"
            )
        if policy.mode == "auto" or (kind == "cpu" and policy.mode == "hint"):
            return self(*args, **kwargs)
        if kind == "cpu":
            raise TaichiRuntimeError(
                "TaskLaunchPolicy require is unavailable on CPU: the CPU runtime "
                "uses a worker scheduler rather than a GPU block"
            )
        if kind != "native":
            raise TaichiRuntimeError(
                f"TaskLaunchPolicy is unavailable on backend {backend}"
            )
        if self.autodiff_mode != AutodiffMode.NONE:
            raise TaichiRuntimeError(
                "TaskLaunchPolicy supports primal direct JIT kernels only"
            )
        if (
            self.runtime.target_tape is not None
            or self.runtime.fwd_mode_manager is not None
            or self.runtime.grad_replaced
        ):
            raise TaichiRuntimeError(
                "TaskLaunchPolicy cannot be used inside an automatic "
                "differentiation context"
            )

        args = _process_args(self, args, kwargs)
        key = self._ensure_compiled_with_task_launch_policy(
            policy, *args, optimization_spec=_kernel_optimization_spec
        )
        self._validate_task_launch_policy_specialization(key, policy)
        kernel_cpp = self.compiled_kernels[key]
        waves = (
            None
            if _kernel_optimization_spec is None
            else _kernel_optimization_spec.launch.grid_residency_waves
        )
        work_per_thread = (
            None
            if _kernel_optimization_spec is None
            else _kernel_optimization_spec.launch.range_work_per_thread_target
        )
        return self.launch_kernel(
            kernel_cpp,
            *args,
            _grid_residency_waves=waves,
            _range_work_per_thread_target=work_per_thread,
        )

    def _task_launch_report(
        self, policy, *args, _kernel_optimization_spec=None, **kwargs
    ):
        from taichi_forge.lang.task_launch import (
            TaskLaunchReport,
            _task_launch_resource_reports,
        )

        backend, kind = self._task_launch_backend_kind()
        if (
            _kernel_optimization_spec is not None
            and (
                _kernel_optimization_spec.launch.grid_residency_waves is not None
                or _kernel_optimization_spec.launch.range_work_per_thread_target != 1
                or _kernel_optimization_spec.ir.thread_local != "auto"
            )
            and backend != "cuda"
        ):
            raise TaichiRuntimeError(
                "grid-residency and thread-local optimization specs require "
                "the CUDA backend"
            )
        if policy.mode == "auto":
            tasks = self.task_manifest(*args, **kwargs)
            return TaskLaunchReport(
                policy=policy,
                backend=backend,
                status="auto",
                reason="compiler/backend default geometry",
                tasks=tasks,
                resources=_task_launch_resource_reports(
                    tasks, policy, "auto", impl.current_cfg()
                ),
            )
        if kind == "cpu":
            if policy.mode == "require":
                raise TaichiRuntimeError(
                    "TaskLaunchPolicy require is unavailable on CPU: the CPU "
                    "runtime uses a worker scheduler rather than a GPU block"
                )
            tasks = self.task_manifest(*args, **kwargs)
            return TaskLaunchReport(
                policy=policy,
                backend=backend,
                status="fallback_auto",
                reason="CPU has no GPU block geometry; hint preserved auto scheduling",
                tasks=tasks,
                resources=_task_launch_resource_reports(
                    tasks, policy, "fallback_auto", impl.current_cfg()
                ),
            )
        if kind != "native":
            raise TaichiRuntimeError(
                f"TaskLaunchPolicy is unavailable on backend {backend}"
            )

        processed = _process_args(self, args, kwargs)
        key = self._ensure_compiled_with_task_launch_policy(
            policy,
            *processed,
            optimization_spec=_kernel_optimization_spec,
        )
        tasks = self._validate_task_launch_policy_specialization(key, policy)
        range_tasks = tuple(task for task in tasks if task.task_type == "range_for")
        applied = all(task.selected_block_size == policy.block_dim for task in range_tasks)
        status = "applied" if applied else "hint_not_applied"
        return TaskLaunchReport(
            policy=policy,
            backend=backend,
            status=status,
            reason=(
                "backend selected the requested block size"
                if applied
                else "an explicit source-level loop_config or backend constraint won"
            ),
            tasks=tasks,
            resources=_task_launch_resource_reports(
                tasks, policy, status, impl.current_cfg()
            ),
        )

    def task_manifest(self, *args, **kwargs):
        """Return immutable metadata for this argument specialization.

        The query may compile a cold specialization, but never launches it or
        allocates device-side observation storage.
        """
        from taichi_forge.lang.task_manifest import OffloadedTaskManifest

        args = _process_args(self, args, kwargs)
        key = self.ensure_compiled(*args)
        kernel_cpp = self.compiled_kernels[key]
        raw = self.runtime.prog._kernel_task_manifest(kernel_cpp)
        return tuple(OffloadedTaskManifest._from_core(item) for item in raw)

    def _gpu_semantics_resolve_primal_program_id(self, args, requested):
        if self.autodiff_mode not in (
            AutodiffMode.FORWARD,
            AutodiffMode.REVERSE,
        ):
            if requested:
                raise TaichiRuntimeError(
                    "primal_program_id is valid only for a derivative kernel"
                )
            return ""

        if self.autodiff_mode == AutodiffMode.FORWARD:
            primal = self
        else:
            primal_ref = getattr(self, "_gpu_semantics_primal_ref", None)
            primal = None if primal_ref is None else primal_ref()
        if primal is None:
            raise TaichiRuntimeError(
                "Derivative GPU semantics have no live primal kernel relation"
            )

        instance_id, _ = primal.mapper.lookup(args)
        primal_key = (primal.func, instance_id, AutodiffMode.NONE)
        primal_cpp = primal.compiled_kernels.get(primal_key)
        if primal_cpp is None:
            if primal.autodiff_mode != AutodiffMode.NONE:
                raise TaichiRuntimeError(
                    "Forward GPU semantics require the matching primal "
                    "specialization to be compiled before entering FwdMode"
                )
            primal_key = primal.ensure_compiled(*args)
            primal_cpp = primal.compiled_kernels[primal_key]

        from taichi_forge.lang._gpu_semantics_snapshot import (
            _build_resident_gpu_semantics,
        )

        primal_snapshot = _build_resident_gpu_semantics(
            primal.runtime.prog._kernel_gpu_semantics_snapshot(primal_cpp)
        )
        resolved = primal_snapshot.program.specialization_id
        if requested and requested != resolved:
            raise TaichiRuntimeError(
                "Derivative GPU semantics primal_program_id does not match "
                "the exact primal specialization"
            )
        return resolved

    def _gpu_semantics_snapshot(self, *args, _primal_program_id="", **kwargs):
        """Build an explicit, no-submit CUDA/Vulkan resident snapshot."""

        from taichi_forge.lang._gpu_semantics_snapshot import (
            _build_resident_gpu_semantics,
        )

        backend, kind = self._task_launch_backend_kind()
        if kind != "native":
            raise TaichiRuntimeError(
                "GPU semantics are supported only on CUDA and Vulkan, " f"not {backend}"
            )
        args = _process_args(self, args, kwargs)
        _primal_program_id = self._gpu_semantics_resolve_primal_program_id(
            args, _primal_program_id
        )
        key = self.ensure_compiled(*args)
        kernel_cpp = self.compiled_kernels[key]
        raw = self.runtime.prog._kernel_gpu_semantics_snapshot(kernel_cpp)
        return _build_resident_gpu_semantics(raw, primal_program_id=_primal_program_id)

    def _gpu_semantics_qualification(self, *args, _primal_program_id="", **kwargs):
        """Explicitly materialize/query backend artifact facts without launch."""

        from taichi_forge.lang._gpu_semantics_qualification import (
            _build_gpu_artifact_qualification,
        )
        from taichi_forge.lang._gpu_semantics_snapshot import (
            _build_resident_gpu_semantics,
        )

        backend, kind = self._task_launch_backend_kind()
        if kind != "native":
            raise TaichiRuntimeError(
                "GPU artifact qualification is supported only on CUDA and "
                f"Vulkan, not {backend}"
            )
        args = _process_args(self, args, kwargs)
        _primal_program_id = self._gpu_semantics_resolve_primal_program_id(
            args, _primal_program_id
        )
        key = self.ensure_compiled(*args)
        kernel_cpp = self.compiled_kernels[key]
        snapshot = _build_resident_gpu_semantics(
            self.runtime.prog._kernel_gpu_semantics_snapshot(kernel_cpp),
            primal_program_id=_primal_program_id,
        )
        started = time.perf_counter_ns()
        raw = self.runtime.prog._kernel_gpu_artifact_qualification(kernel_cpp)
        fixed_cost_seconds = (time.perf_counter_ns() - started) * 1.0e-9
        return _build_gpu_artifact_qualification(snapshot, raw, fixed_cost_seconds)

    # For small kernels (< 3us), the performance can be pretty sensitive to overhead in __call__
    # Thus this part needs to be fast. (i.e. < 3us on a 4 GHz x64 CPU)
    @_shell_pop_print
    def __call__(self, *args, **kwargs):
        args = _process_args(self, args, kwargs)

        # A reverse kernel is already the result of one AD transform.  Running
        # it while an automatic AD context is active would request an
        # unverified higher-order transform (FwdMode) or mutate gradients that
        # the enclosing Tape owns.  Reject both cases before compilation or
        # device submission instead of relying on an assertion in FwdMode or
        # silently producing an incomplete derivative in Tape.
        if self.autodiff_mode == AutodiffMode.REVERSE:
            if self.runtime.fwd_mode_manager is not None:
                raise TaichiRuntimeError(
                    "Forward-on-reverse automatic differentiation is not "
                    "supported; call kernel.grad() outside ti.ad.FwdMode()."
                )
            if self.runtime.target_tape is not None:
                raise TaichiRuntimeError(
                    "Manual reverse kernel execution inside ti.ad.Tape() is "
                    "not supported; let the Tape run recorded adjoints when "
                    "the context exits."
                )

        # Transform the primal kernel to forward mode grad kernel
        # then recover to primal when exiting the forward mode manager
        if self.runtime.fwd_mode_manager and not self.runtime.grad_replaced:
            self.runtime.fwd_mode_manager.insert(self)

        # Both the class kernels and the plain-function kernels are unified now.
        # In both cases, |self.grad| is another Kernel instance that computes the
        # gradient. For class kernels, args[0] is always the kernel owner.

        # No need to capture grad kernels because they are already bound with their primal kernels
        if (
            self.autodiff_mode in (AutodiffMode.NONE, AutodiffMode.VALIDATION)
            and self.runtime.target_tape
            and not self.runtime.grad_replaced
        ):
            self.runtime.target_tape.insert(self, args)

        if self.autodiff_mode != AutodiffMode.NONE:
            if self.runtime.grad_replaced and self.autodiff_mode in (
                AutodiffMode.FORWARD,
                AutodiffMode.VALIDATION,
            ):
                # A previous call in this context may have selected a transformed
                # specialization. Custom/no_grad scopes must run the primal.
                # Keep this check off the ordinary primal path; args are already
                # normalized, so re-enter without the original keyword mapping.
                previous_mode = self.autodiff_mode
                self.autodiff_mode = AutodiffMode.NONE
                try:
                    return self(*args)
                finally:
                    self.autodiff_mode = previous_mode
            if impl.current_cfg().opt_level == 0:
                _logging.warn(
                    """opt_level = 1 is enforced to enable gradient computation."""
                )
                impl.current_cfg().opt_level = 1
        ordinary_fast_eligible = (
            self.autodiff_mode == AutodiffMode.NONE
            and self.runtime.target_tape is None
            and self.runtime.fwd_mode_manager is None
            and not self.runtime.grad_replaced
        )
        if ordinary_fast_eligible:
            ordinary_plan = self._ordinary_launch_plan
            if ordinary_plan is not None and ordinary_plan.matches(self.runtime, args):
                return self._launch_with_ordinary_plan(ordinary_plan, args)
            ordinary_plan = self._find_ordinary_launch_plan_after_mru_miss(args)
            if ordinary_plan is not None:
                return self._launch_with_ordinary_plan(ordinary_plan, args)
        key = self.ensure_compiled(*args)
        kernel_cpp = self.compiled_kernels[key]
        allocate_all_external_grad = (
            self.autodiff_mode != AutodiffMode.NONE
            or self.runtime.target_tape is not None
            or self.runtime.fwd_mode_manager is not None
        )
        result = self.launch_kernel(
            kernel_cpp,
            *args,
            _allocate_all_external_grad=allocate_all_external_grad,
            _explicit_external_grad_args=self._external_grad_accesses.get(
                key, frozenset()
            ),
        )
        if (
            ordinary_fast_eligible
            and key not in self._ordinary_launch_plan_negative_keys
        ):
            plan, stable_failure = self._build_ordinary_launch_plan(key, args)
            if plan is not None:
                self._cache_ordinary_launch_plan(plan)
            elif stable_failure:
                self._ordinary_launch_plan_negative_keys.add(key)
        return result


class _TaskLaunchBinding:
    """A reusable policy-bound view of a direct JIT kernel."""

    def __init__(
        self,
        kernel,
        policy,
        bound_args=(),
        workload_profile=None,
        optimization_spec=None,
    ):
        from taichi_forge.lang._kernel_optimization import _KernelOptimizationSpec

        self._kernel = kernel
        self.policy = policy
        self._bound_args = tuple(bound_args)
        self._workload_profile = workload_profile
        self._optimization_spec = (
            _KernelOptimizationSpec.from_task_launch_policy(policy)
            if optimization_spec is None
            else optimization_spec
        )
        self._fast_runtime = None
        self._fast_key = None
        self._fast_kernel_cpp = None
        # Correctness readers consume this single-reference snapshot. The
        # legacy scalar fields remain for diagnostics, but concurrent variant
        # publication must never combine a key from one specialization with a
        # native handle from another.
        self._fast_specialization = (None, None, None, -1)
        # Qualified variant replay owns an executable plan but deliberately
        # not a reusable LaunchContextBuilder. A fresh context keeps warm
        # multi-threaded calls from racing while still removing the dominant
        # compile/cache and backend-registration lookup.
        self._retained_plan = None
        self._retained_plan_runtime = None
        self._retained_plan_key = None
        self._retained_plan_negative_runtime = None
        self._retained_plan_negative_key = None
        self._retained_plan_lock = threading.Lock()
        self._fallback_auto = False
        self._last_auto_decision = None
        self._auto_cache_runtime = None
        self._auto_cache_generation = -1
        self._auto_cache_decisions = {}
        self._auto_default_runtime = None
        self._auto_default_generation = -1
        self._fast_auto_generation = -1
        if policy.mode == "auto":
            from taichi_forge.lang._task_launch_tuning import _coordinator

            self._auto_coordinator = _coordinator
        else:
            self._auto_coordinator = None
        self.__name__ = kernel.func.__name__

    def _publish_fast_specialization(
        self, runtime, key, kernel_cpp, *, auto_generation=-1
    ):
        self._fast_runtime = runtime
        self._fast_key = key
        self._fast_kernel_cpp = kernel_cpp
        self._fast_auto_generation = auto_generation
        self._fast_specialization = (
            runtime,
            key,
            kernel_cpp,
            auto_generation,
        )

    def _with_workload_profile(self, profile):
        if self.policy.mode != "auto":
            raise ValueError("workload profiles may only bind TaskLaunchPolicy.auto()")
        return _TaskLaunchBinding(
            self._kernel,
            self.policy,
            self._bound_args,
            workload_profile=profile,
            optimization_spec=self._optimization_spec,
        )

    def _with_optimization_spec(self, spec):
        from taichi_forge.lang._kernel_optimization import _KernelOptimizationSpec

        if not isinstance(spec, _KernelOptimizationSpec):
            raise TypeError("spec must be a _KernelOptimizationSpec")
        policy_spec = _KernelOptimizationSpec.from_task_launch_policy(self.policy)
        if (
            spec.backend.workgroup_size != policy_spec.backend.workgroup_size
            or spec.launch.block_mode != policy_spec.launch.block_mode
        ):
            raise ValueError("optimization spec block contract does not match binding")
        binding_type = (
            _KernelOptimizationBinding
            if spec.backend.workgroup_size is None
            else _TaskLaunchBinding
        )
        return binding_type(
            self._kernel,
            self.policy,
            self._bound_args,
            workload_profile=self._workload_profile,
            optimization_spec=spec,
        )

    def _gpu_semantics_snapshot(self, *args, **kwargs):
        """Return this exact policy/spec specialization without submitting it."""

        from taichi_forge.lang._gpu_semantics_snapshot import (
            _build_resident_gpu_semantics,
        )

        combined_args = (*self._bound_args, *args)
        processed = _process_args(self._kernel, combined_args, kwargs)
        key = self._kernel._ensure_compiled_with_task_launch_policy(
            self.policy,
            *processed,
            optimization_spec=self._optimization_spec,
        )
        self._kernel._validate_task_launch_policy_specialization(key, self.policy)
        raw = self._kernel.runtime.prog._kernel_gpu_semantics_snapshot(
            self._kernel.compiled_kernels[key]
        )
        return _build_resident_gpu_semantics(raw)

    def _gpu_semantics_qualification(self, *args, **kwargs):
        """Qualify the exact policy/spec specialization without submitting it."""

        from taichi_forge.lang._gpu_semantics_qualification import (
            _build_gpu_artifact_qualification,
        )
        from taichi_forge.lang._gpu_semantics_snapshot import (
            _build_resident_gpu_semantics,
        )

        combined_args = (*self._bound_args, *args)
        processed = _process_args(self._kernel, combined_args, kwargs)
        key = self._kernel._ensure_compiled_with_task_launch_policy(
            self.policy,
            *processed,
            optimization_spec=self._optimization_spec,
        )
        self._kernel._validate_task_launch_policy_specialization(key, self.policy)
        kernel_cpp = self._kernel.compiled_kernels[key]
        snapshot = _build_resident_gpu_semantics(
            self._kernel.runtime.prog._kernel_gpu_semantics_snapshot(kernel_cpp)
        )
        started = time.perf_counter_ns()
        raw = self._kernel.runtime.prog._kernel_gpu_artifact_qualification(kernel_cpp)
        fixed_cost_seconds = (time.perf_counter_ns() - started) * 1.0e-9
        return _build_gpu_artifact_qualification(snapshot, raw, fixed_cost_seconds)

    def _clear_retained_plan(self):
        with self._retained_plan_lock:
            self._retained_plan = None
            self._retained_plan_runtime = None
            self._retained_plan_key = None
            self._retained_plan_negative_runtime = None
            self._retained_plan_negative_key = None

    def _prepare_retained_plan(self, processed_args, fast_specialization=None):
        runtime = self._kernel.runtime
        if fast_specialization is None:
            fast_specialization = self._fast_specialization
        fast_runtime, key, kernel_cpp, _ = fast_specialization
        if (
            (
                self.policy.mode == "auto"
                and not getattr(self, "_exact_kernel_optimization", False)
            )
            or self._fallback_auto
            or key is None
            or kernel_cpp is None
            or fast_runtime is not runtime
            or self._kernel.compiled_kernels.get(key) is not kernel_cpp
            or self._kernel.autodiff_mode != AutodiffMode.NONE
            or runtime.target_tape is not None
            or runtime.fwd_mode_manager is not None
            or runtime.grad_replaced
        ):
            return None
        plan = self._retained_plan
        if (
            self._retained_plan_runtime is runtime
            and self._retained_plan_key == key
            and plan is not None
            and plan.key == key
            and plan.kernel_cpp is kernel_cpp
            and plan.matches(runtime, processed_args)
        ):
            return plan
        if (
            self._retained_plan_negative_runtime is runtime
            and self._retained_plan_negative_key == key
        ):
            return None
        with self._retained_plan_lock:
            plan = self._retained_plan
            if (
                self._retained_plan_runtime is runtime
                and self._retained_plan_key == key
                and plan is not None
                and plan.key == key
                and plan.kernel_cpp is kernel_cpp
                and plan.matches(runtime, processed_args)
            ):
                return plan
            if (
                self._retained_plan_negative_runtime is runtime
                and self._retained_plan_negative_key == key
            ):
                return None
            plan, stable_failure = self._kernel._build_ordinary_launch_plan(
                key,
                processed_args,
                allow_snode_tree_dependencies=True,
                reuse_gpu_context=False,
            )
            if (
                self._kernel.runtime is not runtime
                or self._kernel.compiled_kernels.get(key) is not kernel_cpp
                or self._fast_specialization != fast_specialization
            ):
                return None
            if plan is not None:
                self._retained_plan = plan
                self._retained_plan_runtime = runtime
                self._retained_plan_key = key
                self._retained_plan_negative_runtime = None
                self._retained_plan_negative_key = None
                return plan
            if stable_failure:
                self._retained_plan_negative_runtime = runtime
                self._retained_plan_negative_key = key
            return None

    def _specialization_key(self, processed_args):
        if processed_args is None and self._kernel.mapper._dynamic_arg_extractors:
            return None
        instance_id = (
            0
            if processed_args is None
            else self._kernel.mapper.lookup(processed_args)[0]
        )
        return (
            self._kernel.func,
            instance_id,
            self._kernel.autodiff_mode,
            self._optimization_spec.compilation_specialization_key,
            False,
        )

    def _refresh_fast_path(self, report=None, processed_args=None):
        if report is not None and report.status == "fallback_auto":
            self._fallback_auto = True
            self._clear_retained_plan()
            self._publish_fast_specialization(self._kernel.runtime, None, None)
            return
        if self.policy.mode == "auto" and not getattr(
            self, "_exact_kernel_optimization", False
        ):
            return
        runtime = self._kernel.runtime
        key = self._specialization_key(processed_args)
        if key is None:
            self._clear_retained_plan()
            self._publish_fast_specialization(runtime, None, None)
            return
        if key in self._kernel._task_launch_policy_manifests:
            previous = self._fast_specialization
            if previous[1] != key or self._retained_plan_runtime is not runtime:
                self._clear_retained_plan()
            kernel_cpp = self._kernel.compiled_kernels[key]
            self._publish_fast_specialization(runtime, key, kernel_cpp)
            if processed_args is not None:
                self._prepare_retained_plan(
                    processed_args, (runtime, key, kernel_cpp, -1)
                )

    def _auto_resolution(self, args, kwargs, *, observe):
        from taichi_forge.lang._task_launch_tuning import (
            _HOT_CALL_THRESHOLD,
            _coordinator,
        )

        runtime = self._kernel.runtime
        if self._workload_profile is None:
            self._last_auto_decision = None
            return None, None, -1
        if (
            self._kernel._task_launch_backend_kind()[0] not in ("cuda", "vulkan")
            or self._kernel.autodiff_mode != AutodiffMode.NONE
            or runtime.target_tape is not None
            or runtime.fwd_mode_manager is not None
            or runtime.grad_replaced
        ):
            return None, None, -1
        dynamic_specialization = bool(self._kernel.mapper._dynamic_arg_extractors)
        processed = None
        instance_id = 0
        if dynamic_specialization:
            processed = _process_args(self._kernel, args, kwargs)
            instance_id = self._kernel.mapper.lookup(processed)[0]

        generation = _coordinator.generation
        if (
            self._auto_cache_runtime is not runtime
            or self._auto_cache_generation != generation
        ):
            self._auto_cache_runtime = runtime
            self._auto_cache_generation = generation
            self._auto_cache_decisions.clear()
        decision = self._auto_cache_decisions.get(instance_id)
        if decision is not None:
            if observe and decision.observed_calls < _HOT_CALL_THRESHOLD:
                decision = _coordinator.observe_cached(decision)
                if _coordinator.generation != generation:
                    self._auto_cache_generation = _coordinator.generation
                    self._auto_cache_decisions.clear()
                    decision = None
                else:
                    self._auto_cache_decisions[instance_id] = decision
        if decision is not None:
            self._last_auto_decision = decision
            if (
                not dynamic_specialization
                and decision.status == "qualification_required"
            ):
                self._auto_default_runtime = runtime
                self._auto_default_generation = generation
            if (
                decision.status != "qualified"
                or decision.record_id in self._kernel._task_launch_auto_failed_records
            ):
                return None, None, -1
            from taichi_forge.lang.task_launch import TaskLaunchPolicy

            if processed is None:
                processed = _process_args(self._kernel, args, kwargs)
            if _coordinator.generation != generation:
                self._last_auto_decision = None
                self._auto_cache_generation = _coordinator.generation
                self._auto_cache_decisions.clear()
                return processed, None, -1
            return (
                processed,
                TaskLaunchPolicy.block(decision.block_dim, mode="require"),
                generation,
            )
        if processed is None:
            processed = _process_args(self._kernel, args, kwargs)
        key, _, decision = self._kernel._task_launch_auto_decision(
            processed,
            observe=observe,
            workload_profile=self._workload_profile,
        )
        self._last_auto_decision = decision
        resolved_generation = _coordinator.generation
        if resolved_generation != generation:
            # A qualification record was invalidated while the cold decision
            # was being assembled. Never return that stale decision and then
            # certify it with the newer generation in the fast path.
            self._last_auto_decision = None
            self._auto_cache_runtime = runtime
            self._auto_cache_generation = resolved_generation
            self._auto_cache_decisions.clear()
            return processed, None, -1
        self._auto_cache_runtime = runtime
        self._auto_cache_generation = generation
        self._auto_cache_decisions[key[1]] = decision
        while (
            len(self._auto_cache_decisions) > _TASK_LAUNCH_AUTO_DECISION_CACHE_CAPACITY
        ):
            del self._auto_cache_decisions[next(iter(self._auto_cache_decisions))]
        if (
            decision is None
            or decision.status != "qualified"
            or decision.record_id in self._kernel._task_launch_auto_failed_records
        ):
            return processed, None, -1
        from taichi_forge.lang.task_launch import TaskLaunchPolicy

        return (
            processed,
            TaskLaunchPolicy.block(decision.block_dim, mode="require"),
            generation,
        )

    def _reject_auto_record(self, error):
        decision = self._last_auto_decision
        self._kernel._task_launch_auto_failed_records.add(decision.record_id)
        rejected = replace(
            decision,
            status="rejected",
            reason=f"qualified specialization rejected before enqueue: {error}",
            block_dim=None,
        )
        self._last_auto_decision = rejected
        for key, cached in tuple(self._auto_cache_decisions.items()):
            if cached.record_id == decision.record_id:
                self._auto_cache_decisions[key] = rejected

    def _call_auto(self, args, kwargs):
        runtime = self._kernel.runtime
        fast_runtime, fast_key, fast_kernel_cpp, fast_generation = (
            self._fast_specialization
        )
        if (
            fast_runtime is runtime
            and fast_generation == self._auto_coordinator.generation
            and runtime.target_tape is None
            and runtime.fwd_mode_manager is None
            and not runtime.grad_replaced
        ):
            processed = _process_args(self._kernel, args, kwargs)
            instance_id = self._kernel.mapper.lookup(processed)[0]
            if (
                fast_kernel_cpp is not None
                and fast_key is not None
                and fast_key[1] == instance_id
                and self._kernel.compiled_kernels.get(fast_key) is fast_kernel_cpp
            ):
                return self._kernel.launch_kernel(fast_kernel_cpp, *processed)

        processed, resolved, resolution_generation = self._auto_resolution(
            args, kwargs, observe=True
        )
        if (
            resolved is None
            or resolution_generation != self._auto_coordinator.generation
        ):
            return self._kernel(*args, **kwargs)
        try:
            key = self._kernel._ensure_compiled_with_task_launch_policy(
                resolved, *processed
            )
            self._kernel._validate_task_launch_policy_specialization(key, resolved)
        except (TaichiCompilationError, TaichiRuntimeError) as error:
            self._reject_auto_record(error)
            return self._kernel(*args, **kwargs)
        if resolution_generation != self._auto_coordinator.generation:
            return self._kernel(*args, **kwargs)
        kernel_cpp = self._kernel.compiled_kernels[key]
        self._publish_fast_specialization(
            runtime,
            key,
            kernel_cpp,
            auto_generation=resolution_generation,
        )
        return self._kernel.launch_kernel(kernel_cpp, *processed)

    def __call__(self, *args, **kwargs):
        try:
            runtime = self._kernel.runtime
            combined_args = (*self._bound_args, *args)
            if self.policy.mode == "auto":
                if self._auto_default_runtime is runtime:
                    if (
                        self._auto_default_generation
                        == self._auto_coordinator.generation
                    ):
                        return self._kernel(*combined_args, **kwargs)
                    self._auto_default_runtime = None
                return self._call_auto(combined_args, kwargs)
            fast_specialization = self._fast_specialization
            fast_runtime, fast_key, fast_kernel_cpp, _ = fast_specialization
            if self._fallback_auto and fast_runtime is runtime:
                return self._kernel(*self._bound_args, *args, **kwargs)
            if (
                fast_runtime is runtime
                and runtime.target_tape is None
                and runtime.fwd_mode_manager is None
                and not runtime.grad_replaced
            ):
                processed = _process_args(
                    self._kernel, (*self._bound_args, *args), kwargs
                )
                expected_key = self._specialization_key(processed)
                if (
                    fast_key == expected_key
                    and fast_kernel_cpp is not None
                    and self._kernel.compiled_kernels.get(fast_key) is fast_kernel_cpp
                ):
                    retained_plan = self._prepare_retained_plan(
                        processed, fast_specialization
                    )
                    if retained_plan is not None:
                        return self._kernel._launch_with_ordinary_plan(
                            retained_plan,
                            processed,
                            _grid_residency_waves=(
                                self._optimization_spec.launch.grid_residency_waves
                            ),
                            _range_work_per_thread_target=(
                                self._optimization_spec.launch.range_work_per_thread_target
                            ),
                        )
                    result = self._kernel.launch_kernel(
                        fast_kernel_cpp,
                        *processed,
                        _grid_residency_waves=(
                            self._optimization_spec.launch.grid_residency_waves
                        ),
                        _range_work_per_thread_target=(
                            self._optimization_spec.launch.range_work_per_thread_target
                        ),
                    )
                    # The first physical launch may have registered the backend
                    # handle that report()-only preparation intentionally
                    # lacked. Publish the immutable plan for subsequent calls.
                    self._prepare_retained_plan(processed, fast_specialization)
                    return result
                key = self._kernel._ensure_compiled_with_task_launch_policy(
                    self.policy,
                    *processed,
                    optimization_spec=self._optimization_spec,
                )
                self._kernel._validate_task_launch_policy_specialization(
                    key, self.policy
                )
                result = self._kernel.launch_kernel(
                    self._kernel.compiled_kernels[key],
                    *processed,
                    _grid_residency_waves=(
                        self._optimization_spec.launch.grid_residency_waves
                    ),
                    _range_work_per_thread_target=(
                        self._optimization_spec.launch.range_work_per_thread_target
                    ),
                )
                self._refresh_fast_path(processed_args=processed)
                return result
            result = self._kernel._call_with_task_launch_policy(
                self.policy,
                *self._bound_args,
                *args,
                _kernel_optimization_spec=self._optimization_spec,
                **kwargs,
            )
            if (
                self.policy.mode == "hint"
                and self._kernel._task_launch_backend_kind()[1] == "cpu"
            ):
                self._fallback_auto = True
                self._clear_retained_plan()
                self._publish_fast_specialization(runtime, None, None)
            else:
                processed = _process_args(self._kernel, combined_args, kwargs)
                self._refresh_fast_path(processed_args=processed)
            return result
        except (TaichiCompilationError, TaichiRuntimeError) as exc:
            if impl.get_runtime().print_full_traceback:
                raise
            raise type(exc)("\n" + str(exc)) from None

    def report(self, *args, **kwargs):
        """Compile if needed and report resolution without submitting work."""
        combined_args = (*self._bound_args, *args)
        if self.policy.mode == "auto":
            _, resolved, resolution_generation = self._auto_resolution(
                combined_args, kwargs, observe=False
            )
            if (
                resolved is not None
                and resolution_generation == self._auto_coordinator.generation
            ):
                try:
                    report = self._kernel._task_launch_report(
                        resolved, *combined_args, **kwargs
                    )
                except (TaichiCompilationError, TaichiRuntimeError) as error:
                    self._reject_auto_record(error)
                else:
                    processed = _process_args(self._kernel, combined_args, kwargs)
                    key = self._kernel._ensure_compiled_with_task_launch_policy(
                        resolved, *processed
                    )
                    if resolution_generation == self._auto_coordinator.generation:
                        report = replace(
                            report,
                            policy=self.policy,
                            status="auto_qualified",
                            reason=self._last_auto_decision.reason,
                        )
                        self._publish_fast_specialization(
                            self._kernel.runtime,
                            key,
                            self._kernel.compiled_kernels[key],
                            auto_generation=resolution_generation,
                        )
                        return report
            report = self._kernel._task_launch_report(
                self.policy, *combined_args, **kwargs
            )
            if self._last_auto_decision is not None:
                report = replace(report, reason=self._last_auto_decision.reason)
        else:
            report = self._kernel._task_launch_report(
                self.policy,
                *combined_args,
                _kernel_optimization_spec=self._optimization_spec,
                **kwargs,
            )
        processed_args = None
        if self.policy.mode != "auto" and report.status != "fallback_auto":
            processed_args = _process_args(self._kernel, combined_args, kwargs)
        self._refresh_fast_path(report, processed_args)
        return report

    def task_manifest(self, *args, **kwargs):
        """Return the policy specialization's physical task manifest."""

        return self.report(*args, **kwargs).tasks


class _KernelOptimizationBinding(_TaskLaunchBinding):
    """Exact kernel-wide artifact specialization with automatic launch geometry."""

    def __init__(
        self,
        kernel,
        policy,
        bound_args=(),
        workload_profile=None,
        optimization_spec=None,
    ):
        super().__init__(
            kernel,
            policy,
            bound_args,
            workload_profile=workload_profile,
            optimization_spec=optimization_spec,
        )
        self._exact_kernel_optimization = True
        self._auto_coordinator = None

    def _validate_backend(self):
        backend, kind = self._kernel._task_launch_backend_kind()
        if kind != "native":
            raise TaichiRuntimeError(
                f"kernel optimization specs are unavailable on backend {backend}"
            )
        spec = self._optimization_spec
        if backend != "cuda" and (
            spec.ir.thread_local != "auto"
            or spec.backend.cuda_min_blocks_per_sm != 2
            or spec.artifact.cuda_max_registers is not None
        ):
            raise TaichiRuntimeError(
                "CUDA TLS, launch-bounds, and max-register artifact options "
                "are unavailable on the Vulkan backend"
            )
        if self._kernel.autodiff_mode != AutodiffMode.NONE:
            raise TaichiRuntimeError(
                "kernel optimization specs support primal direct JIT kernels only"
            )
        return backend

    def _prepare_exact(self, args, kwargs):
        self._validate_backend()
        combined = (*self._bound_args, *args)
        processed = _process_args(self._kernel, combined, kwargs)
        key = self._kernel._ensure_compiled_with_kernel_optimization_spec(
            self._optimization_spec, *processed
        )
        tasks = self._kernel._validate_kernel_optimization_specialization(key)
        return processed, key, tasks

    def _gpu_semantics_snapshot(self, *args, **kwargs):
        from taichi_forge.lang._gpu_semantics_snapshot import (
            _build_resident_gpu_semantics,
        )

        _, key, _ = self._prepare_exact(args, kwargs)
        raw = self._kernel.runtime.prog._kernel_gpu_semantics_snapshot(
            self._kernel.compiled_kernels[key]
        )
        return _build_resident_gpu_semantics(raw)

    def _gpu_semantics_qualification(self, *args, **kwargs):
        from taichi_forge.lang._gpu_semantics_qualification import (
            _build_gpu_artifact_qualification,
        )
        from taichi_forge.lang._gpu_semantics_snapshot import (
            _build_resident_gpu_semantics,
        )

        _, key, _ = self._prepare_exact(args, kwargs)
        kernel_cpp = self._kernel.compiled_kernels[key]
        snapshot = _build_resident_gpu_semantics(
            self._kernel.runtime.prog._kernel_gpu_semantics_snapshot(kernel_cpp)
        )
        started = time.perf_counter_ns()
        raw = self._kernel.runtime.prog._kernel_gpu_artifact_qualification(kernel_cpp)
        fixed_cost_seconds = (time.perf_counter_ns() - started) * 1.0e-9
        return _build_gpu_artifact_qualification(snapshot, raw, fixed_cost_seconds)

    def __call__(self, *args, **kwargs):
        try:
            runtime = self._kernel.runtime
            if (
                runtime.target_tape is not None
                or runtime.fwd_mode_manager is not None
                or runtime.grad_replaced
            ):
                raise TaichiRuntimeError(
                    "kernel optimization specs cannot launch inside an "
                    "automatic differentiation context"
                )
            combined = (*self._bound_args, *args)
            processed = _process_args(self._kernel, combined, kwargs)
            expected_key = self._specialization_key(processed)
            fast_specialization = self._fast_specialization
            fast_runtime, fast_key, fast_kernel_cpp, _ = fast_specialization
            if (
                fast_runtime is runtime
                and fast_key == expected_key
                and fast_kernel_cpp is not None
                and self._kernel.compiled_kernels.get(fast_key) is fast_kernel_cpp
            ):
                retained_plan = self._prepare_retained_plan(
                    processed, fast_specialization
                )
                if retained_plan is not None:
                    return self._kernel._launch_with_ordinary_plan(
                        retained_plan, processed
                    )
                result = self._kernel.launch_kernel(fast_kernel_cpp, *processed)
                self._prepare_retained_plan(processed, fast_specialization)
                return result
            _, key, _ = self._prepare_exact(args, kwargs)
            result = self._kernel.launch_kernel(
                self._kernel.compiled_kernels[key], *processed
            )
            self._refresh_fast_path(processed_args=processed)
            return result
        except (TaichiCompilationError, TaichiRuntimeError) as exc:
            if impl.get_runtime().print_full_traceback:
                raise
            raise type(exc)("\n" + str(exc)) from None

    def report(self, *args, **kwargs):
        from taichi_forge.lang.task_launch import (
            TaskLaunchReport,
            _task_launch_resource_reports,
        )

        backend = self._validate_backend()
        processed, _, tasks = self._prepare_exact(args, kwargs)
        report = TaskLaunchReport(
            policy=self.policy,
            backend=backend,
            status="applied",
            reason=(
                "kernel-wide optimization spec materialized without "
                "overriding per-task launch geometry"
            ),
            tasks=tasks,
            resources=_task_launch_resource_reports(
                tasks, self.policy, "auto", impl.current_cfg()
            ),
        )
        self._refresh_fast_path(report, processed)
        return report


class _OffloadExecutionPlanBinding:
    """Private exact view of one complete task-indexed kernel plan."""

    def __init__(self, kernel, plan, bound_args=()):
        from taichi_forge.lang._offload_execution_plan import (
            _OffloadExecutionPlan,
        )

        if not isinstance(plan, _OffloadExecutionPlan):
            raise TypeError("plan must be an _OffloadExecutionPlan")
        self._kernel = kernel
        self.plan = plan
        self._bound_args = tuple(bound_args)
        self._fast_runtime = None
        self._fast_key = None
        self._fast_kernel_cpp = None
        self._fast_specialization = (None, None, None)
        self._validated_runtime = None
        self._validated_key = None
        self._validated_kernel_cpp = None
        self._validated_tasks = None
        self._validated_specialization_state = (None, None, None, None)
        self._validation_lock = threading.Lock()
        # Match the exact kernel-optimization path: retain the native
        # executable plan, but not a mutable LaunchContextBuilder, so warm
        # calls remain safe across Python threads.
        self._retained_plan = None
        self._retained_plan_runtime = None
        self._retained_plan_key = None
        self._retained_plan_negative_runtime = None
        self._retained_plan_negative_key = None
        self._retained_plan_lock = threading.Lock()
        self.__name__ = kernel.func.__name__

    def _validate_backend(self):
        backend, kind = self._kernel._task_launch_backend_kind()
        if kind != "native" or backend not in ("cuda", "vulkan"):
            raise TaichiRuntimeError("offload execution plans require native CUDA or Vulkan")
        if backend == "vulkan" and not self.plan.workgroup_and_range_dispatch_only:
            raise TaichiRuntimeError("Vulkan task plans only support workgroup and range dispatch selection")
        if self._kernel.autodiff_mode != AutodiffMode.NONE:
            raise TaichiRuntimeError(
                "offload execution plans support primal direct JIT kernels only"
            )
        return backend

    def _specialization_key(self, processed_args):
        instance_id = self._kernel.mapper.lookup(processed_args)[0]
        return (
            self._kernel.func,
            instance_id,
            self._kernel.autodiff_mode,
            ("offload_execution_plan", self.plan.identity),
            False,
        )

    def _validated_specialization(self, runtime, key, kernel_cpp):
        validated_runtime, validated_key, validated_kernel_cpp, tasks = (
            self._validated_specialization_state
        )
        if (
            validated_runtime is runtime
            and validated_key == key
            and validated_kernel_cpp is kernel_cpp
            and tasks is not None
        ):
            return tasks
        with self._validation_lock:
            validated_runtime, validated_key, validated_kernel_cpp, tasks = (
                self._validated_specialization_state
            )
            if (
                validated_runtime is runtime
                and validated_key == key
                and validated_kernel_cpp is kernel_cpp
                and tasks is not None
            ):
                return tasks
            tasks = self._kernel._validate_offload_execution_plan_specialization(
                key, self.plan
            )
            # A concurrent reset or executable retirement must not publish a
            # certificate for a different runtime/handle. The caller will
            # naturally miss the fast path and prepare the new specialization.
            if (
                self._kernel.runtime is runtime
                and self._kernel.compiled_kernels.get(key) is kernel_cpp
            ):
                self._validated_runtime = runtime
                self._validated_key = key
                self._validated_kernel_cpp = kernel_cpp
                self._validated_tasks = tasks
                self._validated_specialization_state = (
                    runtime,
                    key,
                    kernel_cpp,
                    tasks,
                )
            return tasks

    def _clear_retained_plan(self):
        with self._retained_plan_lock:
            self._retained_plan = None
            self._retained_plan_runtime = None
            self._retained_plan_key = None
            self._retained_plan_negative_runtime = None
            self._retained_plan_negative_key = None

    def _install_fast_specialization(self, runtime, key, kernel_cpp):
        fast_specialization = (runtime, key, kernel_cpp)
        if self._fast_specialization != fast_specialization:
            self._clear_retained_plan()
        self._fast_runtime = runtime
        self._fast_key = key
        self._fast_kernel_cpp = kernel_cpp
        self._fast_specialization = fast_specialization

    def _prepare_retained_plan(self, processed_args, fast_specialization=None):
        if self.plan.device_range_tasks:
            return None
        runtime = self._kernel.runtime
        if fast_specialization is None:
            fast_specialization = self._fast_specialization
        fast_runtime, key, kernel_cpp = fast_specialization
        if (
            key is None
            or kernel_cpp is None
            or fast_runtime is not runtime
            or self._kernel.compiled_kernels.get(key) is not kernel_cpp
            or self._kernel.autodiff_mode != AutodiffMode.NONE
            or runtime.target_tape is not None
            or runtime.fwd_mode_manager is not None
            or runtime.grad_replaced
        ):
            return None
        retained = self._retained_plan
        if (
            self._retained_plan_runtime is runtime
            and self._retained_plan_key == key
            and retained is not None
            and retained.key == key
            and retained.kernel_cpp is kernel_cpp
            and retained.matches(runtime, processed_args)
        ):
            return retained
        if (
            self._retained_plan_negative_runtime is runtime
            and self._retained_plan_negative_key == key
        ):
            return None
        with self._retained_plan_lock:
            retained = self._retained_plan
            if (
                self._retained_plan_runtime is runtime
                and self._retained_plan_key == key
                and retained is not None
                and retained.key == key
                and retained.kernel_cpp is kernel_cpp
                and retained.matches(runtime, processed_args)
            ):
                return retained
            if (
                self._retained_plan_negative_runtime is runtime
                and self._retained_plan_negative_key == key
            ):
                return None
            retained, stable_failure = self._kernel._build_ordinary_launch_plan(
                key,
                processed_args,
                allow_snode_tree_dependencies=True,
                reuse_gpu_context=False,
            )
            if (
                self._kernel.runtime is not runtime
                or self._kernel.compiled_kernels.get(key) is not kernel_cpp
                or self._fast_specialization != fast_specialization
            ):
                return None
            if retained is not None:
                self._retained_plan = retained
                self._retained_plan_runtime = runtime
                self._retained_plan_key = key
                self._retained_plan_negative_runtime = None
                self._retained_plan_negative_key = None
                return retained
            if stable_failure:
                self._retained_plan_negative_runtime = runtime
                self._retained_plan_negative_key = key
            return None

    def _prepare_processed_exact(self, processed):
        self._validate_backend()
        runtime = self._kernel.runtime
        key = self._kernel._ensure_compiled_with_offload_execution_plan(
            self.plan, *processed
        )
        kernel_cpp = self._kernel.compiled_kernels[key]
        tasks = self._validated_specialization(runtime, key, kernel_cpp)
        if (
            self._kernel.runtime is runtime
            and self._kernel.compiled_kernels.get(key) is kernel_cpp
        ):
            self._install_fast_specialization(runtime, key, kernel_cpp)
        return processed, key, tasks

    def _prepare_exact(self, args, kwargs):
        combined = (*self._bound_args, *args)
        processed = _process_args(self._kernel, combined, kwargs)
        return self._prepare_processed_exact(processed)

    def __call__(self, *args, **kwargs):
        if self.plan.device_range_tasks:
            raise TaichiRuntimeError("Device range dispatch requires Graph recording")
        try:
            if self.plan.requires_graph_memory:
                raise TaichiRuntimeError(
                    "shared-staged offload plans are Graph-owned and cannot "
                    "be launched as direct kernel calls"
                )
            runtime = self._kernel.runtime
            if (
                runtime.target_tape is not None
                or runtime.fwd_mode_manager is not None
                or runtime.grad_replaced
            ):
                raise TaichiRuntimeError(
                    "offload execution plans cannot launch inside an "
                    "automatic differentiation context"
                )
            combined = (*self._bound_args, *args)
            processed = _process_args(self._kernel, combined, kwargs)
            expected_key = self._specialization_key(processed)
            fast_specialization = self._fast_specialization
            fast_runtime, fast_key, fast_kernel_cpp = fast_specialization
            if (
                fast_runtime is runtime
                and fast_key == expected_key
                and fast_kernel_cpp is not None
                and self._kernel.compiled_kernels.get(fast_key) is fast_kernel_cpp
            ):
                retained = self._prepare_retained_plan(processed, fast_specialization)
                if retained is not None:
                    return self._kernel._launch_with_ordinary_plan(retained, processed)
                result = self._kernel.launch_kernel(fast_kernel_cpp, *processed)
                self._prepare_retained_plan(processed, fast_specialization)
                return result
            _, key, _ = self._prepare_processed_exact(processed)
            kernel_cpp = self._kernel.compiled_kernels[key]
            fast_specialization = (runtime, key, kernel_cpp)
            result = self._kernel.launch_kernel(kernel_cpp, *processed)
            self._prepare_retained_plan(processed, fast_specialization)
            return result
        except (TaichiCompilationError, TaichiRuntimeError) as exc:
            if impl.get_runtime().print_full_traceback:
                raise
            raise type(exc)("\n" + str(exc)) from None

    def report(self, *args, **kwargs):
        from taichi_forge.lang.task_launch import (
            TaskLaunchPolicy,
            TaskLaunchReport,
            _task_launch_resource_reports,
        )

        backend = self._validate_backend()
        processed, key, tasks = self._prepare_exact(args, kwargs)
        kernel_cpp = self._kernel.compiled_kernels[key]
        self._prepare_retained_plan(processed, (self._kernel.runtime, key, kernel_cpp))
        policy = TaskLaunchPolicy.auto()
        return TaskLaunchReport(
            policy=policy,
            backend=backend,
            status="applied",
            reason=(
                "complete task-indexed offload execution plan materialized "
                "with exact topology and identity validation"
            ),
            tasks=tasks,
            resources=_task_launch_resource_reports(
                tasks, policy, "auto", impl.current_cfg()
            ),
        )

    def task_manifest(self, *args, **kwargs):
        return self.report(*args, **kwargs).tasks

    def _gpu_semantics_snapshot(self, *args, **kwargs):
        from taichi_forge.lang._gpu_semantics_snapshot import (
            _build_resident_gpu_semantics,
        )

        _, key, _ = self._prepare_exact(args, kwargs)
        raw = self._kernel.runtime.prog._kernel_gpu_semantics_snapshot(
            self._kernel.compiled_kernels[key]
        )
        return _build_resident_gpu_semantics(raw)

    def _gpu_semantics_qualification(self, *args, **kwargs):
        from taichi_forge.lang._gpu_semantics_qualification import (
            _build_gpu_artifact_qualification,
        )
        from taichi_forge.lang._gpu_semantics_snapshot import (
            _build_resident_gpu_semantics,
        )

        _, key, _ = self._prepare_exact(args, kwargs)
        kernel_cpp = self._kernel.compiled_kernels[key]
        snapshot = _build_resident_gpu_semantics(
            self._kernel.runtime.prog._kernel_gpu_semantics_snapshot(kernel_cpp)
        )
        started = time.perf_counter_ns()
        raw = self._kernel.runtime.prog._kernel_gpu_artifact_qualification(kernel_cpp)
        fixed_cost_seconds = (time.perf_counter_ns() - started) * 1.0e-9
        return _build_gpu_artifact_qualification(snapshot, raw, fixed_cost_seconds)


def _inside_class(depth):
    # A class body executes in a named, unoptimized scope. Inspect the frame
    # applying the decorator directly, including when its source is unavailable.
    try:
        code = sys._getframe(depth).f_code
    except ValueError:
        return False
    return code.co_name != "<module>" and not (code.co_flags & inspect.CO_OPTIMIZED)


def _kernel_impl(_func, verbose=False, opt_level=None):
    compiled_template = getattr(_func, "_taichi_compiled_template", None)
    is_classkernel = (
        compiled_template.is_class
        if compiled_template is not None
        else _inside_class(3)
    )

    if verbose:
        print(f"kernel={_func.__name__} is_classkernel={is_classkernel}")
    primal = Kernel(
        _func,
        autodiff_mode=AutodiffMode.NONE,
        _classkernel=is_classkernel,
        opt_level=opt_level,
    )
    adjoint = Kernel(
        _func,
        autodiff_mode=AutodiffMode.REVERSE,
        _classkernel=is_classkernel,
        opt_level=opt_level,
    )
    # Having |primal| contains |grad| makes the tape work.
    primal.grad = adjoint
    adjoint._gpu_semantics_primal_ref = weakref.ref(primal)

    if is_classkernel:
        # For class kernels, their primal/adjoint callables are constructed
        # when the kernel is accessed via the instance inside
        # _BoundedDifferentiableMethod.
        # This is because we need to bind the kernel or |grad| to the instance
        # owning the kernel, which is not known until the kernel is accessed.
        #
        # See also: _BoundedDifferentiableMethod, data_oriented.
        @functools.wraps(_func)
        def wrapped(*args, **kwargs):
            # If we reach here (we should never), it means the class is not decorated
            # with @ti.data_oriented, otherwise getattr would have intercepted the call.
            clsobj = type(args[0])
            assert not hasattr(clsobj, "_data_oriented")
            raise TaichiSyntaxError(
                f"Please decorate class {clsobj.__name__} with @ti.data_oriented"
            )

    else:

        @functools.wraps(_func)
        def wrapped(*args, **kwargs):
            try:
                return primal(*args, **kwargs)
            except (TaichiCompilationError, TaichiRuntimeError) as e:
                if getattr(impl.get_runtime(), "print_full_traceback", False):
                    raise e
                raise type(e)("\n" + str(e) + _kernel_failure_context(_func, e)) from None
            except RuntimeError as error:
                if hasattr(error, "add_note"):
                    error.add_note(_kernel_failure_context(_func, error))
                raise

        wrapped.grad = adjoint

    wrapped._is_wrapped_kernel = True
    wrapped._is_classkernel = is_classkernel
    wrapped._primal = primal
    wrapped._adjoint = adjoint
    if not is_classkernel:
        wrapped.task_manifest = primal.task_manifest
        wrapped.with_launch_policy = primal.with_launch_policy
    return wrapped


def kernel(fn=None, *, opt_level=None):
    """Marks a function as a Taichi kernel.

    A Taichi kernel is a function written in Python, and gets JIT compiled by
    Taichi into native CPU/GPU instructions (e.g. a series of CUDA kernels).
    The top-level ``for`` loops are automatically parallelized, and distributed
    to either a CPU thread pool or massively parallel GPUs.

    Kernel's gradient kernel would be generated automatically by the AutoDiff system.

    See also https://docs.taichi-lang.org/docs/syntax#kernel.

    Args:
        fn (Callable): the Python function to be decorated
        opt_level (Optional[str]): per-kernel ``compile_tier`` override.
            One of ``"fast"`` / ``"balanced"`` / ``"full"`` or ``None`` (default,
            inherits ``ti.init(compile_tier=...)``). ``"fast"`` skips expensive
            IR + LLVM passes — recommended for cold-path / serial / I/O-bound
            kernels where compile time dominates and runtime is insensitive.

    Returns:
        Callable: The decorated function

    Example::

        >>> x = ti.field(ti.i32, shape=(4, 8))
        >>>
        >>> @ti.kernel
        >>> def run():
        >>>     for i in x:
        >>>         x[i] = i
        >>>
        >>> @ti.kernel(opt_level="fast")
        >>> def cold_path_kernel():
        >>>     # Compiled with reduced optimization for faster compile time.
        >>>     pass
    """
    # Both decorator forms call _kernel_impl from the same application depth.
    if fn is not None:
        return _kernel_impl(fn, opt_level=opt_level)

    def _decorator(_fn):
        return _kernel_impl(_fn, opt_level=opt_level)

    return _decorator


class _BoundedDifferentiableMethod:
    def __init__(self, kernel_owner, wrapped_kernel_func):
        clsobj = type(kernel_owner)
        if not getattr(clsobj, "_data_oriented", False):
            raise TaichiSyntaxError(
                f"Please decorate class {clsobj.__name__} with @ti.data_oriented"
            )
        self._kernel_owner = kernel_owner
        self._primal = wrapped_kernel_func._primal
        self._adjoint = wrapped_kernel_func._adjoint
        self._is_staticmethod = wrapped_kernel_func._is_staticmethod
        self.__name__ = None

    @property
    def __signature__(self):
        signature = self._primal._definition.signature
        if self._is_staticmethod:
            return signature
        return signature.replace(parameters=list(signature.parameters.values())[1:])

    def __call__(self, *args, **kwargs):
        try:
            if self._is_staticmethod:
                return self._primal(*args, **kwargs)
            return self._primal(self._kernel_owner, *args, **kwargs)
        except (TaichiCompilationError, TaichiRuntimeError) as e:
            if impl.get_runtime().print_full_traceback:
                raise e
            raise type(e)("\n" + str(e) + _kernel_failure_context(self._primal.func, e)) from None
        except RuntimeError as error:
            if hasattr(error, "add_note"):
                error.add_note(_kernel_failure_context(self._primal.func, error))
            raise

    def grad(self, *args, **kwargs):
        return self._adjoint(self._kernel_owner, *args, **kwargs)

    def task_manifest(self, *args, **kwargs):
        if self._is_staticmethod:
            return self._primal.task_manifest(*args, **kwargs)
        return self._primal.task_manifest(self._kernel_owner, *args, **kwargs)

    def with_launch_policy(self, policy):
        from taichi_forge.lang.task_launch import TaskLaunchPolicy

        if not isinstance(policy, TaskLaunchPolicy):
            raise TypeError("with_launch_policy expects a TaskLaunchPolicy")
        bound_args = () if self._is_staticmethod else (self._kernel_owner,)
        return _TaskLaunchBinding(self._primal, policy, bound_args)


def data_oriented(cls):
    """Marks a class as Taichi compatible.

    To allow for modularized code, Taichi provides this decorator so that
    Taichi kernels can be defined inside a class.

    See also https://docs.taichi-lang.org/docs/odop

    Example::

        >>> @ti.data_oriented
        >>> class TiArray:
        >>>     def __init__(self, n):
        >>>         self.x = ti.field(ti.f32, shape=n)
        >>>
        >>>     @ti.kernel
        >>>     def inc(self):
        >>>         for i in self.x:
        >>>             self.x[i] += 1.0
        >>>
        >>> a = TiArray(32)
        >>> a.inc()

    Args:
        cls (Class): the class to be decorated

    Returns:
        The decorated class.
    """

    def _getattr(self, item):
        method = cls.__dict__.get(item, None)
        is_property = method.__class__ == property
        is_staticmethod = method.__class__ == staticmethod
        if is_property:
            x = method.fget
        else:
            x = super(cls, self).__getattribute__(item)
        if hasattr(x, "_is_wrapped_kernel"):
            if inspect.ismethod(x):
                wrapped = x.__func__
            else:
                wrapped = x
            wrapped._is_staticmethod = is_staticmethod
            assert inspect.isfunction(wrapped)
            if wrapped._is_classkernel:
                ret = _BoundedDifferentiableMethod(self, wrapped)
                ret.__name__ = wrapped.__name__
                if is_property:
                    return ret()
                return ret
        if is_property:
            return x(self)
        return x

    cls.__getattribute__ = _getattr
    cls._data_oriented = True

    return cls


__all__ = ["data_oriented", "func", "kernel", "pyfunc", "real_func"]
