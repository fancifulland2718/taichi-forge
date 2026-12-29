import atexit
import gc
import json
import numbers
import operator
import os
import sys
import threading
import time
import weakref
from collections import OrderedDict, deque
from contextlib import contextmanager
from types import FunctionType, MethodType
from typing import Any, Iterable, Sequence

import numpy as np
from taichi_forge._lib import core as _ti_core
from taichi_forge._snode.fields_builder import FieldsBuilder
from taichi_forge.lang._ndarray import ScalarNdarray, StructNdarray
from taichi_forge.lang._ndrange import GroupedNDRange, _Ndrange
from taichi_forge.lang._texture import RWTextureAccessor
from taichi_forge.lang.any_array import AnyArray, ModelTensorArray
from taichi_forge.lang.enums import SNodeGradType
from taichi_forge.lang.exception import (
    TaichiCompilationError,
    TaichiRuntimeError,
    TaichiSyntaxError,
    TaichiTypeError,
)
from taichi_forge.lang.expr import Expr, make_expr_group
from taichi_forge.lang.field import Field, ScalarField
from taichi_forge.lang.kernel_arguments import SparseMatrixProxy
from taichi_forge.lang.matrix import (
    Matrix,
    MatrixField,
    MatrixNdarray,
    MatrixType,
    Vector,
    VectorNdarray,
    make_matrix,
)
from taichi_forge.geometry._mesh.native import (
    ConvType,
    MeshElementFieldProxy,
    MeshInstance,
    MeshRelationAccessProxy,
    MeshReorderedMatrixFieldProxy,
    MeshReorderedScalarFieldProxy,
    element_type_name,
)
from taichi_forge.lang.simt.block import SharedArray
from taichi_forge.lang.snode import SNode
from taichi_forge.lang.struct import Struct, StructField, StructType, _IntermediateStruct
from taichi_forge.lang.util import (
    cook_dtype,
    get_traceback,
    is_taichi_class,
    python_scope,
    taichi_scope,
    warning,
)
from taichi_forge.types.primitive_types import (
    all_types,
    f16,
    f32,
    f64,
    i32,
    i64,
    u8,
    u32,
    u64,
)


_RUNTIME_SUBMISSION_OWNER_POLL_BUDGET = 8


_sync_diagnostics_enabled = bool(
    int(os.environ.get("TAICHI_FORGE_SYNC_DIAGNOSTICS", "0"))
)
_sync_diagnostics = {"count": 0, "total_ms": 0.0}


def clear_sync_diagnostics():
    _sync_diagnostics["count"] = 0
    _sync_diagnostics["total_ms"] = 0.0


def set_sync_diagnostics_enabled(enabled, clear=False):
    global _sync_diagnostics_enabled
    _sync_diagnostics_enabled = bool(enabled)
    if clear:
        clear_sync_diagnostics()


def get_sync_diagnostics(reset=False):
    stats = dict(_sync_diagnostics)
    if reset:
        clear_sync_diagnostics()
    return stats

@taichi_scope
def expr_init_shared_array(shape, element_type):
    return (
        get_runtime()
        .compiling_callable.ast_builder()
        .expr_alloca_shared_array(shape, element_type, _ti_core.DebugInfo(get_runtime().get_current_src_info()))
    )


@taichi_scope
def expr_init(rhs):
    if rhs is None:
        return Expr(
            get_runtime()
            .compiling_callable.ast_builder()
            .expr_alloca(_ti_core.DebugInfo(get_runtime().get_current_src_info()))
        )
    if isinstance(rhs, Matrix) and (hasattr(rhs, "_DIM")):
        return Matrix(*rhs.to_list(), ndim=rhs.ndim)
    if isinstance(rhs, Matrix):
        return make_matrix(rhs.to_list())
    if isinstance(rhs, SharedArray):
        return rhs
    if hasattr(rhs, "_ti_expr_init"):
        return rhs._ti_expr_init()
    if isinstance(rhs, Struct):
        return Struct(rhs.to_dict(include_methods=True, include_ndim=True))
    if isinstance(rhs, list):
        return [expr_init(e) for e in rhs]
    if isinstance(rhs, tuple):
        return tuple(expr_init(e) for e in rhs)
    if isinstance(rhs, dict):
        return dict((key, expr_init(val)) for key, val in rhs.items())
    if isinstance(rhs, _ti_core.DataType):
        return rhs
    if isinstance(rhs, _ti_core.Arch):
        return rhs
    if isinstance(rhs, _Ndrange):
        return rhs
    if isinstance(rhs, MeshElementFieldProxy):
        return rhs
    if isinstance(rhs, MeshRelationAccessProxy):
        return rhs
    if hasattr(rhs, "_data_oriented"):
        return rhs
    return Expr(
        get_runtime()
        .compiling_callable.ast_builder()
        .expr_var(Expr(rhs).ptr, _ti_core.DebugInfo(get_runtime().get_current_src_info()))
    )


@taichi_scope
def expr_init_func(rhs):
    # Storage arguments are references, including Fields lowered to an array
    # view by component capture. Copying the view as a scalar loses that ABI.
    if isinstance(rhs, (Field, AnyArray)):
        return rhs
    return expr_init(rhs)


def begin_frontend_struct_for(ast_builder, group, loop_range):
    if not isinstance(loop_range, (AnyArray, Field, SNode, RWTextureAccessor, _Root)):
        raise TypeError(
            f"Cannot loop over the object {type(loop_range)} in Taichi scope. Only Taichi fields (via template) or dense arrays (via types.ndarray) are supported."
        )
    if group.size() != len(loop_range.shape):
        raise IndexError(
            "Number of struct-for indices does not match loop variable dimensionality "
            f"({group.size()} != {len(loop_range.shape)}). Maybe you wanted to "
            'use "for I in ti.grouped(x)" to group all indices into a single vector I?'
        )
    dbg_info = _ti_core.DebugInfo(get_runtime().get_current_src_info())
    if isinstance(loop_range, (AnyArray, RWTextureAccessor)):
        ast_builder.begin_frontend_struct_for_on_external_tensor(group, loop_range._loop_range(), dbg_info)
    else:
        ast_builder.begin_frontend_struct_for_on_snode(group, loop_range._loop_range(), dbg_info)


def begin_frontend_if(ast_builder, cond, stmt_dbg_info):
    assert ast_builder is not None
    if is_taichi_class(cond):
        raise ValueError(
            "The truth value of vectors/matrices is ambiguous.\n"
            "Consider using `any` or `all` when comparing vectors/matrices:\n"
            "    if all(x == y):\n"
            "or\n"
            "    if any(x != y):\n"
        )
    if getattr(cond, "_portable_prepare_condition", False):
        ast_builder.begin_frontend_if(Expr(cond).ptr, stmt_dbg_info, True)
    else:
        ast_builder.begin_frontend_if(Expr(cond).ptr, stmt_dbg_info)


@taichi_scope
def _calc_slice(index, default_stop):
    start, stop, step = index.start or 0, index.stop or default_stop, index.step or 1

    def check_validity(x):
        #  TODO(mzmzm): support variable in slice
        if isinstance(x, Expr):
            raise TaichiCompilationError(
                "Taichi does not support variables in slice now, please use constant instead of it."
            )

    check_validity(start), check_validity(stop), check_validity(step)
    return [_ for _ in range(start, stop, step)]


def validate_subscript_index(value, index):
    if isinstance(value, Field):
        # field supports negative indices
        return

    if isinstance(index, Expr):
        return

    if isinstance(index, Iterable):
        for ind in index:
            validate_subscript_index(value, ind)

    if isinstance(index, slice):
        validate_subscript_index(value, index.start)
        validate_subscript_index(value, index.stop)

    if isinstance(index, numbers.Number) and index < 0:
        raise TaichiSyntaxError("Negative indices are not supported in Taichi kernels.")


def _make_struct_ndarray_member_scalar_expr(value, indices_expr_group, root_struct_type, dtype, path, dbg_info):
    byte_offset = _ti_core.data_type_element_offset(root_struct_type.dtype, path)
    byte_stride = _ti_core.data_type_size(root_struct_type.dtype)
    member_ptr = _ti_core.make_external_tensor_member_expr(value.ptr, cook_dtype(dtype), byte_offset, byte_stride)
    return Expr(
        get_runtime()
        .compiling_callable.ast_builder()
        .expr_subscript(member_ptr, indices_expr_group, dbg_info)
    )


def _make_strided_tensor_member_scalar_expr(value, indices_expr_group, dtype, byte_offset, byte_stride, dbg_info):
    member_ptr = _ti_core.make_external_tensor_member_expr(value.ptr, cook_dtype(dtype), byte_offset, byte_stride)
    return Expr(
        get_runtime()
        .compiling_callable.ast_builder()
        .expr_subscript(member_ptr, indices_expr_group, dbg_info)
    )


def _tensor_index_group(*indices):
    # Tensor component offsets have an i32 IR contract even under default_ip=i64.
    # Only type literal components here. Field coordinates and dynamic indices
    # must retain the types supplied by the caller.
    return make_expr_group(*(Expr(i, dtype=i32) if type(i) is int else i for i in indices))


def _subscript_tensor_expr(expr, *indices):
    return Expr(
        get_runtime()
        .compiling_callable.ast_builder()
        .expr_subscript(
            expr.ptr,
            _tensor_index_group(*indices),
            _ti_core.DebugInfo(get_runtime().get_current_src_info()),
        )
    )


def _struct_tensor_assignment_entry(value, ndim, i, j=None):
    if isinstance(value, Expr) and value.is_tensor():
        if ndim == 1:
            return _subscript_tensor_expr(value, i)
        return _subscript_tensor_expr(value, i, j)
    if isinstance(value, (list, tuple, np.ndarray)):
        value = Matrix(value)
    if isinstance(value, Matrix):
        return value[i] if ndim == 1 else value[i, j]
    raise TaichiTypeError(
        "StructNdarray vector/matrix member assignment expects a Taichi "
        "Vector/Matrix, tensor Expr, or array-like value."
    )


class _StructNdarrayTensorMember(Matrix):
    def _update_entries(self, other, update_entry):
        if self.ndim == 1:
            for i in range(self.n):
                update_entry(self[i], _struct_tensor_assignment_entry(other, self.ndim, i))
            return self

        for i in range(self.n):
            for j in range(self.m):
                update_entry(self[i, j], _struct_tensor_assignment_entry(other, self.ndim, i, j))
        return self

    def _assign(self, other):
        return self._update_entries(other, lambda lhs, rhs: lhs._assign(rhs))

    def _atomic_add(self, other):
        return self._update_entries(other, lambda lhs, rhs: lhs._atomic_add(rhs))

    def _atomic_sub(self, other):
        return self._update_entries(other, lambda lhs, rhs: lhs._atomic_sub(rhs))


def _make_struct_ndarray_tensor_member(value, indices_expr_group, root_struct_type, dtype, path, dbg_info):
    entries = []
    if dtype.ndim == 1:
        for i in range(dtype.n):
            entries.append(
                _make_struct_ndarray_member_scalar_expr(
                    value, indices_expr_group, root_struct_type, dtype.dtype, path + (i,), dbg_info
                )
            )
        return _StructNdarrayTensorMember(entries)

    for i in range(dtype.n):
        for j in range(dtype.m):
            entries.append(
                _make_struct_ndarray_member_scalar_expr(
                    value, indices_expr_group, root_struct_type, dtype.dtype, path + (i * dtype.m + j,), dbg_info
                )
            )
    rows = [[entries[i * dtype.m + j] for j in range(dtype.m)] for i in range(dtype.n)]
    return _StructNdarrayTensorMember(rows)


def _make_struct_ndarray_tensor_member_arg(value, indices_expr_group, dtype, byte_offset, byte_stride, dbg_info):
    entries = []
    scalar_size = _ti_core.data_type_size(cook_dtype(dtype.dtype))
    if dtype.ndim == 1:
        for i in range(dtype.n):
            entries.append(
                _make_strided_tensor_member_scalar_expr(
                    value, indices_expr_group, dtype.dtype, byte_offset + i * scalar_size, byte_stride, dbg_info
                )
            )
        return _StructNdarrayTensorMember(entries)

    for i in range(dtype.n):
        for j in range(dtype.m):
            flat_index = i * dtype.m + j
            entries.append(
                _make_strided_tensor_member_scalar_expr(
                    value,
                    indices_expr_group,
                    dtype.dtype,
                    byte_offset + flat_index * scalar_size,
                    byte_stride,
                    dbg_info,
                )
            )
    rows = [[entries[i * dtype.m + j] for j in range(dtype.m)] for i in range(dtype.n)]
    return _StructNdarrayTensorMember(rows)


def _make_struct_ndarray_element_proxy(value, indices_expr_group, root_struct_type, current_struct_type, dbg_info, path=()):
    entries = {}
    for index, (name, dtype) in enumerate(current_struct_type.members.items()):
        member_path = path + (index,)
        if isinstance(dtype, StructType):
            entries[name] = _make_struct_ndarray_element_proxy(
                value, indices_expr_group, root_struct_type, dtype, dbg_info, member_path
            )
        elif isinstance(dtype, MatrixType):
            entries[name] = _make_struct_ndarray_tensor_member(
                value, indices_expr_group, root_struct_type, dtype, member_path, dbg_info
            )
        else:
            entries[name] = _make_struct_ndarray_member_scalar_expr(
                value, indices_expr_group, root_struct_type, dtype, member_path, dbg_info
            )
    entries["__struct_methods"] = current_struct_type.methods
    return _IntermediateStruct(entries)


@taichi_scope
def subscript(ast_builder, value, *_indices, skip_reordered=False):
    dbg_info = _ti_core.DebugInfo(get_runtime().get_current_src_info())
    ast_builder = get_runtime().compiling_callable.ast_builder()
    # Directly evaluate in Python for non-Taichi types
    if not isinstance(
        value,
        (
            Expr,
            Field,
            AnyArray,
            SparseMatrixProxy,
            MeshElementFieldProxy,
            MeshRelationAccessProxy,
            SharedArray,
        ),
    ):
        if len(_indices) == 1:
            _indices = _indices[0]
        return value.__getitem__(_indices)

    has_slice = False

    flattened_indices = []
    for _index in _indices:
        if isinstance(_index, Matrix):
            ind = _index.to_list()
        elif isinstance(_index, slice):
            ind = [_index]
            has_slice = True
        else:
            ind = [_index]
        flattened_indices += ind
    indices = tuple(flattened_indices)
    validate_subscript_index(value, indices)

    if len(indices) == 1 and indices[0] is None:
        indices = ()

    if has_slice:
        if not (isinstance(value, Expr) and value.is_tensor()):
            raise TaichiSyntaxError(f"The type {type(value)} do not support index of slice type")
    elif isinstance(value, Expr) and value.is_tensor():
        indices_expr_group = _tensor_index_group(*indices)
    else:
        indices_expr_group = make_expr_group(*indices)

    if isinstance(value, SharedArray):
        return value.subscript(*indices)
    if isinstance(value, MeshElementFieldProxy):
        return value.subscript(*indices)
    if isinstance(value, MeshRelationAccessProxy):
        return value.subscript(*indices)
    if isinstance(value, (MeshReorderedScalarFieldProxy, MeshReorderedMatrixFieldProxy)) and not skip_reordered:
        reordered_index = tuple(
            [
                Expr(
                    ast_builder.mesh_index_conversion(
                        value.mesh_ptr, value.element_type, Expr(indices[0]).ptr, ConvType.g2r, dbg_info
                    )
                )
            ]
        )
        return subscript(ast_builder, value, *reordered_index, skip_reordered=True)
    if isinstance(value, SparseMatrixProxy):
        return value.subscript(*indices)
    if isinstance(value, Field):
        _var = value._get_field_members()[0].ptr
        snode = _var.snode()
        if snode is None:
            if _var.is_primal():
                raise RuntimeError(f"{_var.get_expr_name()} has not been placed.")
            else:
                raise RuntimeError(
                    f"Gradient {_var.get_expr_name()} has not been placed, check whether `needs_grad=True`"
                )

        if isinstance(value, MatrixField):
            return Expr(ast_builder.expr_subscript(value.ptr, indices_expr_group, dbg_info))
        if isinstance(value, StructField):
            entries = {k: subscript(ast_builder, v, *indices) for k, v in value._items}
            entries["__struct_methods"] = value.struct_methods
            return _IntermediateStruct(entries)
        return Expr(ast_builder.expr_subscript(_var, indices_expr_group, dbg_info))
    if isinstance(value, ModelTensorArray):
        return value.subscript(indices)
    if isinstance(value, AnyArray):
        if isinstance(value.element_type_hint, StructType):
            return _make_struct_ndarray_element_proxy(
                value, indices_expr_group, value.element_type_hint, value.element_type_hint, dbg_info
            )
        if (
            isinstance(value.element_type_hint, tuple)
            and len(value.element_type_hint) == 4
            and value.element_type_hint[0] == "struct_tensor_member"
        ):
            _, byte_offset, byte_stride, tensor_type = value.element_type_hint
            return _make_struct_ndarray_tensor_member_arg(
                value, indices_expr_group, tensor_type, byte_offset, byte_stride, dbg_info
            )
        element = Expr(ast_builder.expr_subscript(value.ptr, indices_expr_group, dbg_info))
        return element
    assert isinstance(value, Expr)
    # Index into TensorType
    # value: IndexExpression with ret_type = TensorType
    assert value.is_tensor()

    if has_slice:
        shape = value.get_shape()
        dim = len(shape)
        assert dim == len(indices)
        indices = [
            _calc_slice(index, shape[i]) if isinstance(index, slice) else index for i, index in enumerate(indices)
        ]
        if dim == 1:
            assert isinstance(indices[0], list)
            multiple_indices = [_tensor_index_group(i) for i in indices[0]]
            return_shape = (len(indices[0]),)
        else:
            assert dim == 2
            if isinstance(indices[0], list) and isinstance(indices[1], list):
                multiple_indices = [_tensor_index_group(i, j) for i in indices[0] for j in indices[1]]
                return_shape = (len(indices[0]), len(indices[1]))
            elif isinstance(indices[0], list):  # indices[1] is not list
                multiple_indices = [_tensor_index_group(i, indices[1]) for i in indices[0]]
                return_shape = (len(indices[0]),)
            else:  # indices[0] is not list while indices[1] is list
                multiple_indices = [_tensor_index_group(indices[0], j) for j in indices[1]]
                return_shape = (len(indices[1]),)
        return Expr(
            _ti_core.subscript_with_multiple_indices(
                value.ptr,
                multiple_indices,
                return_shape,
                dbg_info,
            )
        )
    return Expr(ast_builder.expr_subscript(value.ptr, indices_expr_group, dbg_info))


class SrcInfoGuard:
    def __init__(self, info_stack, info):
        self.info_stack = info_stack
        self.info = info

    def __enter__(self):
        self.info_stack.append(self.info)

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.info_stack.pop()


class _FieldLayoutLifetime:
    live = True


def _validate_default_fp(fp):
    if fp not in (f16, f32, f64):
        raise ValueError(f"default_fp must be ti.f16, ti.f32 or ti.f64, got {fp}")


def _validate_default_ip(ip):
    if ip not in (i32, i64):
        raise ValueError(f"default_ip must be ti.i32 or ti.i64, got {ip}")


class PyTaichi:
    def __init__(self, kernels=None):
        self.materialized = False
        # R4.a — fast path for PyTaichi.materialize() on the kernel hot path.
        # Original behavior: every kernel call ran the full validate/check
        # sequence (~3.4 µs/call on x64) even when nothing changed. With the
        # fast path on, materialize() short-circuits when no field/snode/
        # builder modification happened since the previous materialize().
        # Default ON; can be disabled via ti.init(materialize_fast_path=False)
        # or ti.tools.set_materialize_fast_path(False) for behavior parity
        # with vanilla 1.7.4 / older fork builds. _materialize_dirty starts
        # True so the first materialize() does run all checks.
        self._materialize_fast_path = True
        self._materialize_dirty = True
        self._pending_aot_snode_trees = deque()
        self._field_layout_lifetimes = {}
        self.prog = None
        self.src_info_stack = []
        self.inside_kernel = False
        self.compiling_callable = None  # pointer to instance of lang::Kernel/Function
        self.current_kernel = None
        self.global_vars = []
        self.grad_vars = []
        self.dual_vars = []
        self.matrix_fields = []
        self.default_fp = f32
        self.default_ip = i32
        self.default_up = u32
        self.target_tape = None
        self.fwd_mode_manager = None
        # Positive values count active Graph.run() host submissions; -1 means
        # Tape/FwdMode is entering and may release the GIL before publishing
        # its manager. The compact state machine closes both cross-thread
        # directions without a device wait or global Graph submission lock.
        self._active_graph_submissions = 0
        self._temporary_cuda_imports_since_completion = 0
        self._retired_gpu_ndarrays = 0
        self._retired_gpu_ndarray_bytes = 0
        self.grad_replaced = False
        self.kernels = weakref.WeakSet() if kernels is None else kernels
        # Cold specialization creation is serialized so the global safety
        # budget remains exact even when separate Python threads compile.
        self._kernel_compilation_lock = threading.RLock()
        # Persistent ownership prevents dropping the last domain handle from
        # accidentally finalizing a borrower and waiting on the hot path.
        self._graph_execution_runtime_lock = threading.RLock()
        self._graph_execution_runtime = None
        self._package_execution_session = None
        self.kernel_specialization_limit = 1024
        # Program owns every native Kernel until ti.reset(), even after the
        # defining Python Kernel is garbage-collected or its cache is cleared
        # by SNodeTree destruction. Keep a monotonic runtime-lifetime count so
        # dropping Python wrappers cannot bypass the native memory budget.
        self._compiled_specialization_count = 0
        self._resident_specialization_count = 0
        self._specialization_reclaims = 0
        self._specialization_budget_rejections = 0
        self._signal_handler_registry = None
        self.unfinalized_fields_builder = {}
        # P3 — frontend IR size-control knobs. Default 0 = disabled (no
        # behavior change). Set via ti.init(...) in misc.py.
        self.unrolling_limit = 0
        self.unrolling_kernel_warning_limit = 0
        self.unrolling_hard_limit = 0
        self.unrolling_kernel_hard_limit = 0
        self.func_inline_depth_limit = 0
        self.inline_ir_cache = False
        self.jit_function_library = False
        # Live counters used by the enforcement hooks; reset per kernel compile.
        self.func_inline_depth = 0
        # P9.A-1 (F1) — auto-promotion telemetry.
        # Per-func_id wall-time stats for @ti.func AST inline expansion.
        # dict: func_id -> {"name": str, "call_count": int,
        #                   "cumulative_ns": int, "max_ns": int,
        #                   "promoted": bool}
        # Populated only when self._ti_func_expansion_profile is True OR
        # cfg.auto_real_function is True. Default OFF (no measurement
        # overhead). Used by F2 heuristic and optional offline JSON dump.
        self._ti_func_expansion_stats: dict = {}
        # Env flag: TI_FUNC_EXPANSION_PROFILE=1 turns on measurement even
        # when auto_real_function=False. Useful for offline analysis.
        self._ti_func_expansion_profile: bool = bool(
            int(os.environ.get("TI_FUNC_EXPANSION_PROFILE", "0"))
        )
        # Runtime wrappers need invalidation on reset/SNodeTree retirement, but
        # dead wrappers must not leave one weakref object per historical
        # allocation. WeakValueDictionary supports unhashable wrappers by
        # keying on object identity and removes entries automatically.
        self._runtime_object_refs = weakref.WeakValueDictionary()
        # Native Graph nodes own Python workspaces/plans that are not part of
        # the C++ ndarray/texture completion batch. Keep those owners alive in
        # a bounded registry even if the user drops a SubmissionTicket early.
        self._runtime_submission_owner_lock = threading.Lock()
        self._runtime_submission_owners = OrderedDict()
        self._runtime_submission_owner_poll_budget = (
            _RUNTIME_SUBMISSION_OWNER_POLL_BUDGET
        )

    @property
    def recording_tape(self):
        return None if self.grad_replaced else self.target_tape

    @contextmanager
    def suppress_grad_recording(self):
        previous = self.grad_replaced
        self.grad_replaced = True
        try:
            yield
        finally:
            self.grad_replaced = previous

    def register_runtime_object(self, obj):
        self._runtime_object_refs[id(obj)] = obj

    @staticmethod
    def _runtime_submission_key(completion):
        return (completion.program_domain, completion.sequence)

    def retain_runtime_submission_owner(self, completion, owner):
        key = self._runtime_submission_key(completion)
        with self._runtime_submission_owner_lock:
            current = self._runtime_submission_owners.get(key)
            if current is not None and current[0] is not completion:
                raise RuntimeError(
                    "runtime submission completion key was reused before the "
                    "previous completion retired"
                )
            self._runtime_submission_owners[key] = (completion, owner)
        # Publish the new owner before driver polling. If an older completion
        # reports an error, the just-submitted native Graph remains retained
        # even though its caller observes that sticky backend failure.
        self.collect_ready_runtime_submission_owners(
            _limit=self._runtime_submission_owner_poll_budget
        )

    def transfer_runtime_submission_owner(self, completion, owner):
        """Replace an already-published owner without a second driver poll."""

        key = self._runtime_submission_key(completion)
        with self._runtime_submission_owner_lock:
            current = self._runtime_submission_owners.get(key)
            if current is None:
                return False
            if current[0] is completion:
                self._runtime_submission_owners[key] = (completion, owner)
                return True
        raise RuntimeError(
            "runtime submission owner changed before ownership transfer"
        )

    def release_runtime_submission_owner(self, completion):
        key = self._runtime_submission_key(completion)
        with self._runtime_submission_owner_lock:
            current = self._runtime_submission_owners.get(key)
            if current is not None and current[0] is completion:
                self._runtime_submission_owners.pop(key, None)

    def collect_ready_runtime_submission_owner(self, completion):
        """Poll and release one exact completion without scanning the backlog."""

        key = self._runtime_submission_key(completion)
        with self._runtime_submission_owner_lock:
            current = self._runtime_submission_owners.get(key)
            if current is None:
                return False
            if current[0] is not completion:
                raise RuntimeError(
                    "runtime submission completion key was reused before the "
                    "previous completion retired"
                )
        if not completion.done():
            return False
        with self._runtime_submission_owner_lock:
            current = self._runtime_submission_owners.get(key)
            if current is not None and current[0] is completion:
                self._runtime_submission_owners.pop(key, None)
                return True
        return False

    def collect_ready_runtime_submission_owners(
        self, *, _limit=_RUNTIME_SUBMISSION_OWNER_POLL_BUDGET
    ):
        # Poll outside the registry lock: CUDA/Vulkan completion queries are
        # driver calls and pybind releases the GIL around them.
        with self._runtime_submission_owner_lock:
            owner_count = len(self._runtime_submission_owners)
            poll_count = owner_count if _limit is None else min(owner_count, _limit)
            snapshot = []
            # OrderedDict is both the owner registry and its rotating work
            # queue. Moving selected entries to the tail gives incremental
            # collection without accumulating stale queue records after an
            # explicit release or a runtime reset.
            for _ in range(poll_count):
                key = next(iter(self._runtime_submission_owners))
                completion = self._runtime_submission_owners[key][0]
                snapshot.append((key, completion))
                self._runtime_submission_owners.move_to_end(key)
        ready = []
        for key, completion in snapshot:
            if completion.done():
                ready.append((key, completion))
        if not ready:
            return
        with self._runtime_submission_owner_lock:
            for key, completion in ready:
                current = self._runtime_submission_owners.get(key)
                if current is not None and current[0] is completion:
                    self._runtime_submission_owners.pop(key, None)

    def clear_runtime_submission_owners(self):
        with self._runtime_submission_owner_lock:
            self._runtime_submission_owners.clear()

    def field_layout_lifetime(self, field):
        return field.snode._lifetime

    def snode_layout_lifetime(self, ptr):
        root = ptr
        while root.parent is not None:
            root = root.parent
        # A node can be retained before finalize() assigns a tree id. Reuse
        # its builder's token instead of treating the provisional id as live.
        for builder in self.unfinalized_fields_builder:
            if builder.ptr == root:
                return builder._lifetime
        tree_id = root.get_snode_tree_id()
        lifetime = self._field_layout_lifetimes.get(tree_id)
        if lifetime is None:
            lifetime = self._field_layout_lifetimes[tree_id] = _FieldLayoutLifetime()
        return lifetime

    def retire_field_layout(self, tree_id):
        lifetime = self._field_layout_lifetimes.pop(tree_id, None)
        if lifetime is not None:
            lifetime.live = False

    def begin_snode_tree_destroy(self, dependency):
        notified = []
        # Hold a stable strong snapshot while callbacks prepare retirement.
        # WeakValueDictionary itself may shrink as unrelated wrappers die.
        live_objects = list(self._runtime_object_refs.values())
        try:
            for obj in live_objects:
                retire = getattr(obj, "_retire_snode_tree", None)
                if retire is not None and retire(dependency):
                    notified.append(obj)
        except BaseException:
            # Retirement is the prepare phase of SNodeTree.destroy(). If any
            # participant fails, restore every object already prepared before
            # surfacing the original error; the C++ tree is still live here.
            self.cancel_snode_tree_destroy(dependency, reversed(notified))
            raise
        return notified

    @staticmethod
    def cancel_snode_tree_destroy(dependency, notified):
        for obj in notified:
            cancel = getattr(obj, "_cancel_snode_tree_retirement", None)
            if cancel is not None:
                cancel(dependency)

    def invalidate_runtime_objects(self):
        objects = list(self._runtime_object_refs.values())
        self._runtime_object_refs = weakref.WeakValueDictionary()
        for obj in objects:
            invalidate = getattr(obj, "_invalidate_runtime", None)
            if invalidate is not None:
                invalidate()

    def initialize_fields_builder(self, builder):
        self.unfinalized_fields_builder[builder] = get_traceback(2)
        # R4.a — non-_root_fb builders need validate_fields_builder to run on
        # the next materialize() so we mark dirty here. _root_fb builders
        # created inside materialize() also pass through this path; that's
        # fine because materialize() resets the flag at its tail after the
        # new _root_fb has been registered.
        self._materialize_dirty = True

    def clear_compiled_functions(self):
        reclaimed = 0
        for k in tuple(self.kernels):
            # A source-only retirement leaves an already compiled field-free
            # specialization valid. Keep its identity instead of rebuilding
            # the Python closure with a destroyed captured Field.
            retired = tuple(
                key
                for key, kernel in k.compiled_kernels.items()
                if kernel.definition_retired() and not kernel._has_field_free_executable()
            )
            k.mapper.retire_instance_ids(
                {key[1] for key in retired if isinstance(key, tuple) and len(key) > 1}
            )
            for key in retired:
                kernel = k.compiled_kernels.pop(key)
                k._external_grad_accesses.pop(key, None)
                # A relocatable alias borrows the already charged native
                # archive; it never incremented Python resident ownership.
                if key in k._relocatable_alias_keys:
                    k._relocatable_alias_keys.discard(key)
                else:
                    reclaimed += kernel._release_specialization_charge()
        self._release_specialization_charges(reclaimed)
        self.collect_unused_kernel_definitions(force=True)

    def collect_unused_kernel_definitions(self, force=False):
        if self.prog is not None:
            reclaimed = self.prog._collect_unused_kernel_definitions(force)
            self._release_specialization_charges(reclaimed)

    def _release_specialization_charges(self, reclaimed):
        if reclaimed:
            if reclaimed > self._resident_specialization_count:
                raise RuntimeError(
                    "resident kernel specialization accounting underflow"
                )
            self._resident_specialization_count -= reclaimed
            self._specialization_reclaims += reclaimed

    def finalize_fields_builder(self, builder):
        self.unfinalized_fields_builder.pop(builder)

    def validate_fields_builder(self):
        for builder, tb in self.unfinalized_fields_builder.items():
            if builder == _root_fb:
                continue

            raise TaichiRuntimeError(
                f"Field builder {builder} is not finalized. " f"Please call finalize() on it. Traceback:\n{tb}"
            )

    def get_num_compiled_functions(self):
        return self._compiled_specialization_count

    def set_kernel_executable_lifecycle_telemetry_enabled(self, enabled):
        """Enable cold-path SNode executable lifecycle attribution.

        Disabled mode adds only one predictable Python boolean branch to
        dynamic template lookup and one native relaxed-boolean branch to
        compilation-cache lookup. It never instruments warm device work.
        """

        from taichi_forge.lang import kernel_impl

        enabled = bool(enabled)
        kernel_impl._set_executable_lifecycle_telemetry_enabled(enabled)
        if self.prog is not None:
            self.prog._set_kernel_executable_lifecycle_telemetry_enabled(enabled)

    def debug_kernel_executable_lifecycle_stats(self, reset=False):
        from taichi_forge.lang import kernel_impl

        python_stats = kernel_impl._executable_lifecycle_telemetry_snapshot(reset)
        live_mapper_keys = 0
        dead_mapper_keys = 0
        for kernel in tuple(self.kernels):
            for key in kernel.mapper.mapping:
                if kernel.mapper._cache_key_is_dead(key):
                    dead_mapper_keys += 1
                else:
                    live_mapper_keys += 1
        if self.prog is None:
            native_stats = {
                "schema_version": 1,
                "enabled": False,
                "memory_cache_hits": 0,
                "loaded_cache_hits": 0,
                "disk_loads": 0,
                "compiler_invocations": 0,
                "templates_installed": 0,
                "templates_retired": 0,
                "resident_templates": 0,
                "in_progress_compiles": 0,
                "live_handles": 0,
                "pinned_handles": 0,
                "retired_handles": 0,
                "retired_generation_bound_handles": 0,
                "relocatable_templates": 0,
                "relocatable_template_hits": 0,
                "relocatable_bindings_created": 0,
                "relocatable_template_reclaims": 0,
                "handle_inline_bytes": 0,
                "registered_executables": 0,
            }
        else:
            native_stats = dict(self.prog._debug_kernel_executable_lifecycle_stats(reset))
        native_stats.update(python_stats)
        native_stats["mapper_live_keys"] = live_mapper_keys
        native_stats["mapper_dead_keys"] = dead_mapper_keys
        native_stats["historical_materializations"] = self._compiled_specialization_count
        native_stats["resident_specializations"] = self._resident_specialization_count
        native_stats["specialization_reclaims"] = self._specialization_reclaims
        native_stats["budget_rejections"] = self._specialization_budget_rejections
        return native_stats

    def src_info_guard(self, info):
        return SrcInfoGuard(self.src_info_stack, info)

    def get_current_src_info(self):
        return self.src_info_stack[-1]

    def set_default_fp(self, fp):
        _validate_default_fp(fp)
        self.default_fp = fp
        default_cfg().default_fp = self.default_fp

    def set_default_ip(self, ip):
        _validate_default_ip(ip)
        self.default_ip = ip
        self.default_up = u32 if ip == i32 else u64
        default_cfg().default_ip = self.default_ip
        default_cfg().default_up = self.default_up

    def create_program(self):
        if self.prog is None:
            self.prog = _ti_core.Program()

    @staticmethod
    def materialize_root_fb(is_first_call):
        if root.finalized:
            return
        if root.empty and (
            not is_first_call
            or get_runtime().prog.get_active_snode_tree_ids()
        ):
            # We have to forcefully finalize when `is_first_call` is True (even
            # if the root itself is empty) only when no explicit FieldsBuilder
            # tree exists. An active explicit tree already provides a valid
            # struct llvm::Module; appending a default empty tree would change
            # GFX kernel metadata after an AOT builder snapshot. Field-free
            # example:
            # https://github.com/taichi-dev/taichi/blob/27bb1dc3227d9273a79fcb318fdb06fd053068f5/tests/python/test_ad_basics.py#L260-L266
            return

        if get_runtime().prog.config().debug:
            if not root.finalized:
                root._allocate_adjoint_checkbit()

        root.finalize(raise_warning=not is_first_call)
        global _root_fb
        _root_fb = FieldsBuilder()

    @staticmethod
    def _finalize_root_fb_for_aot():
        global _root_fb
        if _root_fb.finalized:
            raise RuntimeError("AOT: can only finalize the root FieldsBuilder once")
        if _root_fb.empty and get_runtime().prog.get_active_snode_tree_ids():
            # The first kernel materialization already created the required
            # empty root layout. Finalizing the fresh trailing builder here
            # would append an unused SNodeTree after the kernel was compiled,
            # so its serialized layout count could no longer match the kernel
            # metadata captured by GFX backends.
            return
        _root_fb._finalize_for_aot()
        # Keep a fresh builder for fields created after this export, just as
        # ordinary materialization does. The empty trailing builder is skipped
        # while an active layout exists.
        _root_fb = FieldsBuilder()

    @staticmethod
    def _get_tb(_var):
        return getattr(_var, "declaration_tb", str(_var.ptr))

    def _check_field_not_placed(self):
        not_placed = []
        for _var in self.global_vars:
            if not _var.ptr._snode_retired() and _var.ptr.snode() is None:
                not_placed.append(self._get_tb(_var))

        if len(not_placed):
            bar = "=" * 44 + "\n"
            raise RuntimeError(
                f"These field(s) are not placed:\n{bar}"
                + f"{bar}".join(not_placed)
                + f"{bar}Please consider specifying a shape for them. E.g.,"
                + "\n\n  x = ti.field(float, shape=(2, 3))"
            )

    def _check_gradient_field_not_placed(self, gradient_type):
        not_placed = set()
        gradient_vars = []
        if gradient_type == "grad":
            gradient_vars = self.grad_vars
        elif gradient_type == "dual":
            gradient_vars = self.dual_vars
        for _var in gradient_vars:
            if not _var.ptr._snode_retired() and _var.ptr.snode() is None:
                not_placed.add(self._get_tb(_var))

        if len(not_placed):
            bar = "=" * 44 + "\n"
            raise RuntimeError(
                f"These field(s) requrie `needs_{gradient_type}=True`, however their {gradient_type} field(s) are not placed:\n{bar}"
                + f"{bar}".join(not_placed)
                + f"{bar}Please consider place the {gradient_type} field(s). E.g.,"
                + "\n\n  ti.root.dense(ti.i, 1).place(x.{gradient_type})"
                + "\n\n Or specify a shape for the field(s). E.g.,"
                + "\n\n  x = ti.field(float, shape=(2, 3), needs_{gradient_type}=True)"
            )

    def _check_matrix_field_member_shape(self):
        for _field in self.matrix_fields:
            shapes = [_field.get_scalar_field(i, j).shape for i in range(_field.n) for j in range(_field.m)]
            if any(shape != shapes[0] for shape in shapes):
                raise RuntimeError(
                    "Members of the following field have different shapes "
                    + f"{shapes}:\n{self._get_tb(_field._get_field_members()[0])}"
                )

    def _calc_matrix_field_dynamic_index_stride(self):
        for _field in self.matrix_fields:
            _field._calc_dynamic_index_stride()

    def materialize(self, *, for_aot=False):
        # R4.a fast path: skip the full validate/check sequence when nothing
        # has changed since the previous materialize(). All mutating entry
        # points (field member registration, FieldsBuilder.__init__, matrix field
        # registration, clear/reset) flip _materialize_dirty back to True.
        # _materialize_fast_path is the user-facing kill switch.
        if (
            self._materialize_fast_path
            and not self._materialize_dirty
            and (for_aot or not self._pending_aot_snode_trees)
        ):
            return
        self.materialize_root_fb(not self.materialized)
        self.materialized = True

        self.validate_fields_builder()

        self._check_field_not_placed()
        self._check_gradient_field_not_placed("grad")
        self._check_gradient_field_not_placed("dual")
        self.matrix_fields = [
            field for field in self.matrix_fields if not any(var.ptr._snode_retired() for var in field.vars)
        ]
        self._check_matrix_field_member_shape()
        self._calc_matrix_field_dynamic_index_stride()
        self.global_vars = []
        self.grad_vars = []
        self.dual_vars = []
        self.matrix_fields = []
        # All pending state has been validated and consumed; further
        # kernel-call-driven materialize() invocations can short-circuit
        # until a new field/snode/builder is created.
        self._materialize_dirty = False
        if not for_aot and self._pending_aot_snode_trees:
            # Export compiles layouts without allocating LLVM field storage.
            # Resume that cold transition before JIT/Graph preparation or host
            # field access. Reuse the layout; never repeat it on warm launches.
            with self._kernel_compilation_lock:
                while self._pending_aot_snode_trees:
                    tree = self._pending_aot_snode_trees[0]
                    if not tree.destroyed:
                        self.prog._materialize_compiled_snode_tree(tree.id, tree.generation)
                    self._pending_aot_snode_trees.popleft()

    def _register_signal_handlers(self):
        if self._signal_handler_registry is None:
            self._signal_handler_registry = _ti_core.HackedSignalRegister()

    def clear(self):
        with self._graph_execution_runtime_lock:
            self._clear()

    def _clear(self):
        if self._package_execution_session is not None:
            session, self._package_execution_session = self._package_execution_session, None
            session.close()
        # Graph invalidation may release a native workspace. If an opt-in
        # submission still owns one, complete it before invalidating weakly
        # registered Graph wrappers. Program.finalize() would otherwise sync
        # too late, after the Python owner had already been destroyed.
        with self._runtime_submission_owner_lock:
            has_submission_owners = bool(self._runtime_submission_owners)
        runtime_faulted = bool(
            self.prog and self.prog._runtime_has_fatal_fault()
        )
        if has_submission_owners and self.prog and not runtime_faulted:
            self.prog.synchronize()
        if has_submission_owners:
            self.clear_runtime_submission_owners()
        for lifetime in self._field_layout_lifetimes.values():
            lifetime.live = False
        self._field_layout_lifetimes.clear()
        self.invalidate_runtime_objects()
        self._graph_execution_runtime = None
        self._pending_aot_snode_trees.clear()
        # Structured Graph definitions and locally defined kernels can form
        # Python reference cycles. Collect unreachable cycles while the
        # Program and backend device still exist, so pybind kernel/graph
        # wrappers never perform their final native release after finalize().
        # Live user objects remain untouched and are reset through
        # ``old_kernels`` below.
        if self.prog:
            gc.collect()
            self.prog.finalize()
            self.prog = None
        self._signal_handler_registry = None
        self.materialized = False
        # R4.a — after clear() the program is gone; the next materialize()
        # must re-run the full sequence (root re-finalize etc.).
        self._materialize_dirty = True

    def try_submit_pending(self):
        # reset() retires the Program under this lock. A scheduling hint
        # should yield to another thread's Graph execution or reset.
        lock = self._graph_execution_runtime_lock
        if not lock.acquire(blocking=False):
            return False
        try:
            if self.prog is None:
                raise TaichiRuntimeError("ti.runtime.submit_pending() requires ti.init()")
            submit = getattr(self.prog, "_try_submit_pending", None)
            return submit() if submit is not None else False
        finally:
            lock.release()

    def sync(self, *, _readback=None):
        start = time.perf_counter() if _sync_diagnostics_enabled else None
        try:
            self.materialize()
            if _readback is None:
                self.prog.synchronize()
            else:
                # A nonempty snapshot synchronizes the Program inside the
                # submission lock, allowing the producer and copy to share it.
                src, dst = _readback
                self.prog.copy_ndarrays_to_host([src], [dst], snapshot=True)
            self.clear_runtime_submission_owners()
        finally:
            if start is not None:
                _sync_diagnostics["count"] += 1
                _sync_diagnostics["total_ms"] += (time.perf_counter() - start) * 1000.0


_runtime_generation = 0
pytaichi = PyTaichi()


def get_runtime():
    return pytaichi


def runtime_generation():
    return _runtime_generation


def _clear_runtime():
    """Retire Python owners before their Program and backend libraries."""
    _dump_func_expansion_stats(pytaichi)
    window_module = sys.modules.get("taichi_forge.ui.window")
    if window_module is not None:
        window_module._destroy_all_windows()
    staging_module = sys.modules.get("taichi_forge.ui.staging_buffer")
    if staging_module is not None:
        staging_module.clear_staging_caches()
    scene_module = sys.modules.get("taichi_forge.ui.scene")
    if scene_module is not None:
        scene_module.clear_scene_caches()
    algorithms_module = sys.modules.get("taichi_forge.algorithms._algorithms")
    if algorithms_module is not None and hasattr(
        algorithms_module, "clear_default_workspaces"
    ):
        algorithms_module.clear_default_workspaces()
    pytaichi.clear()


def reset():
    global pytaichi, _runtime_generation
    old_kernels = pytaichi.kernels
    _clear_runtime()
    pytaichi = PyTaichi(old_kernels)
    _runtime_generation += 1
    for k in tuple(old_kernels):
        k.reset()
    _ti_core.reset_default_compile_config()


def _dump_func_expansion_stats(runtime):
    """P9.A-1 (F1) — dump @ti.func inline expansion telemetry to JSON.

    Triggered on `reset()` (i.e. ti.reset() / ti.init()) and via atexit.
    Written only when env TI_FUNC_EXPANSION_OUT is set OR profile flag is on.
    Silently no-ops on errors (telemetry must never break user programs).
    """
    try:
        if not runtime._ti_func_expansion_stats:
            return
        out_path = os.environ.get("TI_FUNC_EXPANSION_OUT", "")
        if not out_path and not runtime._ti_func_expansion_profile:
            return
        if not out_path:
            return  # profile flag alone doesn't auto-dump
        payload = {
            "schema_version": 1,
            "stats": [
                {
                    "func_id": fid,
                    **entry,
                    # ns -> us for human readability while keeping ns precision.
                    "cumulative_us": entry["cumulative_ns"] / 1000.0,
                    "max_us": entry["max_ns"] / 1000.0,
                }
                for fid, entry in runtime._ti_func_expansion_stats.items()
            ],
        }
        with open(out_path, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=2, sort_keys=True)
    except Exception:  # pylint: disable=broad-except
        pass


@atexit.register
def _atexit_clear_runtime():
    # Python/pybind cycles can keep the Program alive through module teardown.
    # In particular, Vulkan validation still owns device state at DLL detach
    # if we rely on the native Program destructor alone. Retire while Python
    # callbacks and backend libraries are usable, in explicit reset order.
    # Do not create a replacement runtime or reset kernels during shutdown.
    _clear_runtime()


@taichi_scope
def static_print(*args, __p=print, **kwargs):
    """The print function in Taichi scope.

    This function is called at compile time and has no runtime overhead.
    """
    __p(*args, **kwargs)


# we don't add @taichi_scope decorator for @ti.pyfunc to work
def static_assert(cond, msg=None):
    """Throw AssertionError when `cond` is False.

    This function is called at compile time and has no runtime overhead.
    The bool value in `cond` must can be determined at compile time.

    Args:
        cond (bool): an expression with a bool value.
        msg (str): assertion message.

    Example::

        >>> year = 2001
        >>> @ti.kernel
        >>> def test():
        >>>     ti.static_assert(year % 4 == 0, "the year must be a lunar year")
        AssertionError: the year must be a lunar year
    """
    if isinstance(cond, Expr):
        raise TaichiTypeError("Static assert with non-static condition")
    if msg is not None:
        assert cond, msg
    else:
        assert cond


def inside_kernel():
    return pytaichi.inside_kernel


def index_nd(dim):
    return axes(*range(dim))


class _UninitializedRootFieldsBuilder:
    def __getattr__(self, item):
        if item == "__qualname__":
            # For sphinx docstring extraction.
            return "_UninitializedRootFieldsBuilder"
        raise TaichiRuntimeError("Please call init() first")


# `root` initialization must be delayed until after the program is
# created. Unfortunately, `root` exists in both taichi_forge.lang.impl module and
# the top-level taichi module at this point; so if `root` itself is written, we
# would have to make sure that `root` in all the modules get updated to the same
# instance. This is an error-prone process.
#
# To avoid this situation, we create `root` once during the import time, and
# never write to it. The core part, `_root_fb`, is the one whose initialization
# gets delayed. `_root_fb` will only exist in the taichi_forge.lang.impl module, so
# writing to it is would result in less for maintenance cost.
#
# `_root_fb` will be overridden inside :func:`taichi_forge.lang.init`.
_root_fb = _UninitializedRootFieldsBuilder()


def deactivate_all_snodes():
    """Recursively deactivate all SNodes."""
    for root_fb in FieldsBuilder._finalized_roots():
        root_fb.deactivate_all()


class _Root:
    """Wrapper around the default root FieldsBuilder instance."""

    @staticmethod
    def parent(n=1):
        """Same as :func:`taichi_forge.SNode.parent`"""
        return _root_fb.root.parent(n)

    @staticmethod
    def _loop_range():
        """Same as :func:`taichi_forge.SNode.loop_range`"""
        return _root_fb.root._loop_range()

    @staticmethod
    def _get_children():
        """Same as :func:`taichi_forge.SNode.get_children`"""
        return _root_fb.root._get_children()

    # TODO: Record all of the SNodeTrees that finalized under 'ti.root'
    @staticmethod
    def deactivate_all():
        warning("""'ti.root.deactivate_all()' would deactivate all finalized snodes.""")
        deactivate_all_snodes()

    @property
    def shape(self):
        """Same as :func:`taichi_forge.SNode.shape`"""
        return _root_fb.root.shape

    @property
    def _id(self):
        return _root_fb.root._id

    def __getattr__(self, item):
        return getattr(_root_fb, item)

    def __repr__(self):
        return "ti.root"


root = _Root()
"""Root of the declared Taichi :func:`~taichi_forge.lang.impl.field`s.

See also https://docs.taichi-lang.org/docs/layout

Example::

    >>> x = ti.field(ti.f32)
    >>> ti.root.pointer(ti.ij, 4).dense(ti.ij, 8).place(x)
"""


def _field_layout_axes(shape, order):
    """The ordinary Field factory's index ordering, shared with AOT witnesses."""
    dim = len(shape)
    if order is None:
        return list(range(dim)), list(shape), True
    if dim != len(order):
        raise TaichiSyntaxError(f"The dimensionality of shape and order must be the same ({dim} != {len(order)})")
    if dim != len(set(order)):
        raise TaichiSyntaxError("The axes in order must be different")
    axis_seq = []
    for ch in order:
        axis = ord(ch) - ord("i")
        if axis < 0 or axis >= dim:
            raise TaichiSyntaxError(f"Invalid axis {ch}")
        axis_seq.append(axis)
    return axis_seq, [shape[axis] for axis in axis_seq], False


def _prepare_field_layout(shape, offset, order=None):
    """Prepare a factory layout before publishing fields or mutating the root."""
    if shape is None:
        if offset is not None:
            raise TaichiSyntaxError("shape cannot be None when offset is set")
        if order is not None:
            raise TaichiSyntaxError("shape cannot be None when order is set")
        return None, None, None
    if isinstance(shape, numbers.Number):
        shape = (shape,)
    if isinstance(offset, numbers.Number):
        offset = (offset,)
    shape = tuple(shape)
    offset = None if offset is None else tuple(offset)
    if offset is not None and len(shape) != len(offset):
        raise TaichiSyntaxError(
            f"The dimensionality of shape and offset must be the same ({len(shape)} != {len(offset)})"
        )
    # Native SNode creation attaches a child before checking dimensions, and
    # placement converts offsets only after that child exists. Prepare these
    # native int32 arguments here so failure cannot leave a broken root tree.
    if len(shape) > _ti_core.get_max_num_indices():
        raise TaichiRuntimeError("Too many dimensions for a Taichi field")
    shape = tuple(operator.index(size) for size in shape)
    for axis, size in enumerate(shape):
        if not -(2**31) <= size < 2**31:
            raise TypeError(f"Field dimension must be an int32 integer, got {size!r}")
        if size <= 0:
            raise _ti_core.TaichiRuntimeError(
                f"Every dimension of a Taichi field should be positive, got {size} in dimension {axis}."
            )
    if offset is not None:
        offset = tuple(operator.index(value) for value in offset)
        for value in offset:
            if not -(2**31) <= value < 2**31:
                raise TypeError(f"Field offset must be an int32 integer, got {value!r}")
    return shape, offset, _field_layout_axes(shape, order)


def _prepare_field_dtype(dtype, needs_grad, needs_dual):
    dtype = cook_dtype(dtype)
    if (needs_grad or needs_dual) and not _ti_core.is_real(dtype):
        raise TaichiRuntimeError(f"{dtype} is not supported for field with `needs_grad=True` or `needs_dual=True`.")
    return dtype


def _create_snode(axis_seq: Sequence[int], shape_seq: Sequence[numbers.Number], same_level: bool, *, root_node=None):
    dim = len(axis_seq)
    assert dim == len(shape_seq)
    snode = root if root_node is None else root_node
    if same_level:
        snode = snode.dense(axes(*axis_seq), shape_seq)
    else:
        for i in range(dim):
            snode = snode.dense(axes(axis_seq[i]), (shape_seq[i],))
    return snode


@python_scope
def create_field_member(dtype, name, needs_grad, needs_dual):
    """Construct unpublished members; the field factory registers on success."""
    dtype = _prepare_field_dtype(dtype, needs_grad, needs_dual)

    # primal
    prog = get_runtime().prog
    if prog is None:
        raise TaichiRuntimeError("Cannont create field, maybe you forgot to call `ti.init()` first?")

    x = Expr(prog.make_id_expr(""))
    x.declaration_tb = get_traceback(stacklevel=4)
    x.ptr = _ti_core.expr_field(x.ptr, dtype)
    x.ptr.set_name(name)
    x.ptr.set_grad_type(SNodeGradType.PRIMAL)

    x_grad = None
    x_dual = None
    # The x_grad_checkbit is used for global data access rule checker
    x_grad_checkbit = None
    if _ti_core.is_real(dtype):
        # adjoint
        x_grad = Expr(get_runtime().prog.make_id_expr(""))
        x_grad.declaration_tb = get_traceback(stacklevel=4)
        x_grad.ptr = _ti_core.expr_field(x_grad.ptr, dtype)
        x_grad.ptr.set_name(name + ".grad")
        x_grad.ptr.set_grad_type(SNodeGradType.ADJOINT)
        x.ptr.set_adjoint(x_grad.ptr)

        if prog.config().debug:
            # adjoint checkbit
            x_grad_checkbit = Expr(get_runtime().prog.make_id_expr(""))
            checkbit_dtype = u8
            if prog.config().arch in (_ti_core.opengl, _ti_core.vulkan, _ti_core.gles):
                checkbit_dtype = i32
            x_grad_checkbit.ptr = _ti_core.expr_field(x_grad_checkbit.ptr, cook_dtype(checkbit_dtype))
            x_grad_checkbit.ptr.set_name(name + ".grad_checkbit")
            x_grad_checkbit.ptr.set_grad_type(SNodeGradType.ADJOINT_CHECKBIT)
            x.ptr.set_adjoint_checkbit(x_grad_checkbit.ptr)

        # dual
        x_dual = Expr(get_runtime().prog.make_id_expr(""))
        x_dual.ptr = _ti_core.expr_field(x_dual.ptr, dtype)
        x_dual.ptr.set_name(name + ".dual")
        x_dual.ptr.set_grad_type(SNodeGradType.DUAL)
        x.ptr.set_dual(x_dual.ptr)
    return x, x_grad, x_dual


def _register_field_members(members, needs_grad, needs_dual):
    runtime = get_runtime()
    for primal, grad, dual in members:
        runtime.global_vars.append(primal)
        if needs_grad:
            runtime.grad_vars.append(grad)
        if needs_dual:
            runtime.dual_vars.append(dual)
    runtime._materialize_dirty = True


@python_scope
def _field(
    dtype,
    shape=None,
    order=None,
    name="",
    offset=None,
    needs_grad=False,
    needs_dual=False,
):
    shape, offset, layout = _prepare_field_layout(shape, offset, order)
    members = create_field_member(dtype, name, needs_grad, needs_dual)
    x, x_grad, x_dual = members
    x = ScalarField(x)
    if x_grad:
        x_grad = ScalarField(x_grad)
        x._set_grad(x_grad)
    if x_dual:
        x_dual = ScalarField(x_dual)
        x._set_dual(x_dual)

    if shape is not None:
        axis_seq, shape_seq, same_level = layout
        _create_snode(axis_seq, shape_seq, same_level).place(x, offset=offset)
        if needs_grad:
            _create_snode(axis_seq, shape_seq, same_level).place(x_grad, offset=offset)
        if needs_dual:
            _create_snode(axis_seq, shape_seq, same_level).place(x_dual, offset=offset)
    _register_field_members([members], needs_grad, needs_dual)
    return x


@python_scope
def field(dtype, *args, **kwargs):
    """Defines a Taichi field.

    A Taichi field can be viewed as an abstract N-dimensional array, hiding away
    the complexity of how its underlying :class:`~taichi_forge.lang.snode.SNode` are
    actually defined. The data in a Taichi field can be directly accessed by
    a Taichi :func:`~taichi_forge.lang.kernel_impl.kernel`.

    See also https://docs.taichi-lang.org/docs/field

    Args:
        dtype (DataType): data type of the field. Note it can be vector or matrix types as well.
        shape (Union[int, tuple[int]], optional): shape of the field.
        order (str, optional): order of the shape laid out in memory.
        name (str, optional): name of the field.
        offset (Union[int, tuple[int]], optional): offset of the field domain.
        needs_grad (bool, optional): whether this field participates in autodiff (reverse mode)
            and thus needs an adjoint field to store the gradients.
        needs_dual (bool, optional): whether this field participates in autodiff (forward mode)
            and thus needs an dual field to store the gradients.

    Example::

        The code below shows how a Taichi field can be declared and defined::

            >>> x1 = ti.field(ti.f32, shape=(16, 8))
            >>> # Equivalently
            >>> x2 = ti.field(ti.f32)
            >>> ti.root.dense(ti.ij, shape=(16, 8)).place(x2)
            >>>
            >>> x3 = ti.field(ti.f32, shape=(16, 8), order='ji')
            >>> # Equivalently
            >>> x4 = ti.field(ti.f32)
            >>> ti.root.dense(ti.j, shape=8).dense(ti.i, shape=16).place(x4)
            >>>
            >>> x5 = ti.field(ti.math.vec3, shape=(16, 8))

    """
    if isinstance(dtype, MatrixType):
        if dtype.ndim == 1:
            return Vector.field(dtype.n, dtype.dtype, *args, **kwargs)
        return Matrix.field(dtype.n, dtype.m, dtype.dtype, *args, **kwargs)
    return _field(dtype, *args, **kwargs)


@python_scope
def ndarray(dtype, shape, needs_grad=False, *, zero_fill=True):
    """Defines a Taichi ndarray with scalar elements.

    Args:
        dtype (Union[DataType, MatrixType]): Data type of each element. This can be either a scalar type like ti.f32 or a compound type like ti.types.vector(3, ti.i32).
        shape (Union[int, tuple[int]]): Shape of the ndarray.
        zero_fill (bool): Initialize the primal array to zero. With False, write
            every element before reading it. Gradient storage starts at zero.

    Example:
        The code below shows how a Taichi ndarray with scalar elements can be declared and defined::

            >>> x = ti.ndarray(ti.f32, shape=(16, 8))  # ndarray of shape (16, 8), each element is ti.f32 scalar.
            >>> vec3 = ti.types.vector(3, ti.i32)
            >>> y = ti.ndarray(vec3, shape=(10, 2))  # ndarray of shape (10, 2), each element is a vector of 3 ti.i32 scalars.
            >>> matrix_ty = ti.types.matrix(3, 4, float)
            >>> z = ti.ndarray(matrix_ty, shape=(4, 5))  # ndarray of shape (4, 5), each element is a matrix of (3, 4) ti.float scalars.
    """
    if not isinstance(zero_fill, bool):
        raise TypeError("zero_fill must be a bool")
    # primal
    prog = get_runtime().prog
    if prog is None:
        raise TaichiRuntimeError("Cannont create ndarray, maybe you forgot to call `ti.init()` first?")

    if isinstance(shape, numbers.Number):
        shape = (shape,)
    if not all((isinstance(x, int) or isinstance(x, np.integer)) and x > 0 and x <= 2**31 - 1 for x in shape):
        raise TaichiRuntimeError(f"{shape} is not a valid shape for ndarray")
    if dtype in all_types:
        dt = cook_dtype(dtype)
        x = ScalarNdarray(dt, shape) if zero_fill else ScalarNdarray._private_scratch_storage(dt, shape)
    elif isinstance(dtype, MatrixType):
        if dtype.ndim == 1:
            x = VectorNdarray(dtype.n, dtype.dtype, shape, zero_fill=zero_fill)
        else:
            x = MatrixNdarray(dtype.n, dtype.m, dtype.dtype, shape, zero_fill=zero_fill)
        dt = dtype.dtype
    elif isinstance(dtype, StructType):
        if needs_grad:
            raise TaichiRuntimeError("Struct ndarray does not support `needs_grad=True` yet.")
        x = StructNdarray(dtype, shape, zero_fill=zero_fill)
        dt = dtype.dtype
    else:
        raise TaichiRuntimeError(f"{dtype} is not supported as ndarray element type")
    if needs_grad:
        if not _ti_core.is_real(dt):
            raise TaichiRuntimeError(f"{dt} is not supported for ndarray with `needs_grad=True` or `needs_dual=True`.")
        x_grad = ndarray(dtype, shape, needs_grad=False)
        x._set_grad(x_grad)
    return x


@taichi_scope
def ti_format_list_to_content_entries(raw):
    # return a pair of [content, format]
    def entry2content(_var):
        if isinstance(_var, str):
            return [_var, None]
        if isinstance(_var, list):
            assert len(_var) == 2 and (isinstance(_var[1], str) or _var[1] is None)
            _var[0] = Expr(_var[0]).ptr
            return _var
        return [Expr(_var).ptr, None]

    def list_ti_repr(_var):
        yield "["  # distinguishing tuple & list will increase maintenance cost
        for i, v in enumerate(_var):
            if i:
                yield ", "
            yield v
        yield "]"

    def vars2entries(_vars):
        for _var in _vars:
            # If the first element is '__ti_fmt_value__', this list is an Expr and its format.
            if isinstance(_var, list) and len(_var) == 3 and isinstance(_var[0], str) and _var[0] == "__ti_fmt_value__":
                # yield [Expr, format] as a whole and don't pass it to vars2entries() again
                yield _var[1:]
                continue
            elif hasattr(_var, "__ti_repr__"):
                res = _var.__ti_repr__()
            elif isinstance(_var, (list, tuple)):
                # If the first element is '__ti_format__', this list is the result of ti_format.
                if len(_var) > 0 and isinstance(_var[0], str) and _var[0] == "__ti_format__":
                    res = _var[1:]
                else:
                    res = list_ti_repr(_var)
            else:
                yield _var
                continue

            for v in vars2entries(res):
                yield v

    def fused_string(entries):
        accumated = ""
        for entry in entries:
            if isinstance(entry, str):
                accumated += entry
            else:
                if accumated:
                    yield accumated
                    accumated = ""
                yield entry
        if accumated:
            yield accumated

    def extract_formats(entries):
        contents, formats = zip(*entries)
        return list(contents), list(formats)

    entries = vars2entries(raw)
    entries = fused_string(entries)
    entries = [entry2content(entry) for entry in entries]
    return extract_formats(entries)


@taichi_scope
def ti_print(*_vars, sep=" ", end="\n"):
    def add_separators(_vars):
        for i, _var in enumerate(_vars):
            if i:
                yield sep
            yield _var
        yield end

    _vars = add_separators(_vars)
    contents, formats = ti_format_list_to_content_entries(_vars)
    get_runtime().compiling_callable.ast_builder().create_print(
        contents, formats, _ti_core.DebugInfo(get_runtime().get_current_src_info())
    )


@taichi_scope
def ti_format(*args):
    content = args[0]
    mixed = args[1:]
    new_mixed = []
    args = []
    for x in mixed:
        # x is a (formatted) Expr
        if isinstance(x, Expr) or (isinstance(x, list) and len(x) == 3 and x[0] == "__ti_fmt_value__"):
            new_mixed.append("{}")
            args.append(x)
        else:
            new_mixed.append(x)
    content = content.format(*new_mixed)
    res = content.split("{}")
    assert len(res) == len(args) + 1, "Number of args is different from number of positions provided in string"

    for i, arg in enumerate(args):
        res.insert(i * 2 + 1, arg)
    res.insert(0, "__ti_format__")
    return res


@taichi_scope
def ti_assert(cond, msg, extra_args, dbg_info):
    # Mostly a wrapper to help us convert from Expr (defined in Python) to
    # _ti_core.Expr (defined in C++)
    get_runtime().compiling_callable.ast_builder().create_assert_stmt(Expr(cond).ptr, msg, extra_args, dbg_info)


@taichi_scope
def ti_int(_var):
    if hasattr(_var, "__ti_int__"):
        return _var.__ti_int__()
    return int(_var)


@taichi_scope
def ti_bool(_var):
    if hasattr(_var, "__ti_bool__"):
        return _var.__ti_bool__()
    return bool(_var)


@taichi_scope
def ti_float(_var):
    if hasattr(_var, "__ti_float__"):
        return _var.__ti_float__()
    return float(_var)


@taichi_scope
def zero(x):
    # TODO: get dtype from Expr and Matrix:
    """Returns an array of zeros with the same shape and type as the input. It's also a scalar
    if the input is a scalar.

    Args:
        x (Union[:mod:`~taichi_forge.types.primitive_types`, :class:`~taichi_forge.Matrix`]): The input.

    Returns:
        A new copy of the input but filled with zeros.

    Example::

        >>> x = ti.Vector([1, 1])
        >>> @ti.kernel
        >>> def test():
        >>>     y = ti.zero(x)
        >>>     print(y)
        [0, 0]
    """
    return x * 0


@taichi_scope
def one(x):
    """Returns an array of ones with the same shape and type as the input. It's also a scalar
    if the input is a scalar.

    Args:
        x (Union[:mod:`~taichi_forge.types.primitive_types`, :class:`~taichi_forge.Matrix`]): The input.

    Returns:
        A new copy of the input but filled with ones.

    Example::

        >>> x = ti.Vector([0, 0])
        >>> @ti.kernel
        >>> def test():
        >>>     y = ti.one(x)
        >>>     print(y)
        [1, 1]
    """
    return zero(x) + 1


def axes(*x: Iterable[int]):
    """Defines a list of axes to be used by a field.

    Args:
        *x: A list of axes to be activated

    Note that Taichi has already provided a set of commonly used axes. For example,
    `ti.ij` is just `axes(0, 1)` under the hood.
    """
    return [_ti_core.Axis(i) for i in x]


Axis = _ti_core.Axis


def static(x, *xs) -> Any:
    """Evaluates a Taichi-scope expression at compile time.

    `static()` is what enables the so-called metaprogramming in Taichi. It is
    in many ways similar to ``constexpr`` in C++.

    See also https://docs.taichi-lang.org/docs/meta.

    Args:
        x (Any): an expression to be evaluated
        *xs (Any): for Python-ish swapping assignment

    Example:
        The most common usage of `static()` is for compile-time evaluation::

            >>> cond = False
            >>>
            >>> @ti.kernel
            >>> def run():
            >>>     if ti.static(cond):
            >>>         do_a()
            >>>     else:
            >>>         do_b()

        Depending on the value of ``cond``, ``run()`` will be directly compiled
        into either ``do_a()`` or ``do_b()``. Thus there won't be a runtime
        condition check.

        Another common usage is for compile-time loop unrolling::

            >>> @ti.kernel
            >>> def run():
            >>>     for i in ti.static(range(3)):
            >>>         print(i)
            >>>
            >>> # The above will be unrolled to:
            >>> @ti.kernel
            >>> def run():
            >>>     print(0)
            >>>     print(1)
            >>>     print(2)
    """
    if len(xs):  # for python-ish pointer assign: x, y = ti.static(y, x)
        return [static(x)] + [static(x) for x in xs]

    if (
        isinstance(
            x,
            (
                bool,
                int,
                float,
                range,
                list,
                tuple,
                enumerate,
                GroupedNDRange,
                _Ndrange,
                zip,
                filter,
                map,
            ),
        )
        or x is None
    ):
        return x
    if isinstance(x, (np.bool_, np.integer, np.floating)):
        return x

    if isinstance(x, AnyArray):
        return x
    if isinstance(x, Field):
        return x
    if isinstance(x, (FunctionType, MethodType)):
        return x
    raise ValueError(f"Input to ti.static must be compile-time constants or global pointers, instead of {type(x)}")


@taichi_scope
def grouped(x):
    """Groups the indices in the iterator returned by `ndrange()` into a 1-D vector.

    This is often used when you want to iterate over all indices returned by `ndrange()`
    in one `for` loop and a single index.

    Args:
        x (:func:`~taichi_forge.ndrange`): an iterator object returned by `ti.ndrange`.

    Example::
        >>> # without ti.grouped
        >>> for I in ti.ndrange(2, 3):
        >>>     print(I)
        prints 0, 1, 2, 3, 4, 5

        >>> # with ti.grouped
        >>> for I in ti.grouped(ti.ndrange(2, 3)):
        >>>     print(I)
        prints [0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]
    """
    if isinstance(x, _Ndrange):
        return x.grouped()
    return x


def stop_grad(x):
    """Stops computing gradients during back propagation.

    Args:
        x (:class:`~taichi_forge.Field`): A field.
    """
    get_runtime().compiling_callable.ast_builder().stop_grad(x.snode.ptr)


def current_cfg():
    return get_runtime().prog.config()


def default_cfg():
    return _ti_core.default_compile_config()


def inside_portable_capture():
    kernel = get_runtime().current_kernel
    return getattr(getattr(kernel, "_package_compilation", None), "portable", False)


def call_internal(name, *args, with_runtime_context=True):
    return expr_init(_ti_core.insert_internal_func_call(getattr(_ti_core.InternalOp, name), make_expr_group(args)))


def get_cuda_compute_capability():
    return _ti_core.query_int64("cuda_compute_capability")


@taichi_scope
def mesh_relation_access(mesh, from_index, to_element_type):
    # to support ti.mesh_local and access mesh attribute as field
    if isinstance(from_index, MeshInstance):
        return getattr(from_index, element_type_name(to_element_type))
    if isinstance(mesh, MeshInstance):
        return MeshRelationAccessProxy(mesh, from_index, to_element_type)
    raise RuntimeError("Relation access should be with a mesh instance!")


__all__ = [
    "axes",
    "deactivate_all_snodes",
    "field",
    "grouped",
    "ndarray",
    "one",
    "root",
    "static",
    "static_assert",
    "static_print",
    "stop_grad",
    "zero",
]
