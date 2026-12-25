import inspect

import taichi_forge.lang
from taichi_forge._lib import core as _ti_core
from taichi_forge.lang import impl, ops
from taichi_forge.lang._texture import (
    RWTextureAccessor,
    TextureCollectionAccessor,
    TextureSampler,
)
from taichi_forge.lang._ray_query import AccelerationStructureAccessor
from taichi_forge.lang.any_array import AnyArray
from taichi_forge.lang.exception import TaichiTypeError
from taichi_forge.lang.expr import Expr
from taichi_forge.lang.matrix import MatrixType
from taichi_forge.lang.struct import StructType
from taichi_forge.lang.util import cook_dtype
from taichi_forge.types._argument_descriptor import describe_element_type
from taichi_forge.types.primitive_types import RefType, i32, u64


class KernelArgument:
    def __init__(self, _annotation, _name, _default=inspect.Parameter.empty):
        self.annotation = _annotation
        self.name = _name
        self.default = _default


class SparseMatrixEntry:
    def __init__(self, ptr, i, j, dtype):
        self.ptr = ptr
        self.i = i
        self.j = j
        self.dtype = dtype

    def _augassign(self, value, op):
        if isinstance(self.ptr, AnyArray):
            from taichi_forge.lang._sparse_builder_ops import (
                insert_triplet_i32_storage,
            )

            if op == "Add":
                insert_triplet_i32_storage(self.ptr, self.i, self.j, ops.cast(value, self.dtype))
            elif op == "Sub":
                insert_triplet_i32_storage(self.ptr, self.i, self.j, -ops.cast(value, self.dtype))
            else:
                assert False, "Only operations '+=' and '-=' are supported on sparse matrices."
            return
        call_func = f"insert_triplet_{self.dtype}"
        if op == "Add":
            taichi_forge.lang.impl.call_internal(call_func, self.ptr, self.i, self.j, ops.cast(value, self.dtype))
        elif op == "Sub":
            taichi_forge.lang.impl.call_internal(call_func, self.ptr, self.i, self.j, -ops.cast(value, self.dtype))
        else:
            assert False, "Only operations '+=' and '-=' are supported on sparse matrices."


class SparseMatrixProxy:
    def __init__(self, ptr, dtype):
        self.ptr = ptr
        self.dtype = dtype

    def subscript(self, i, j):
        return SparseMatrixEntry(self.ptr, i, j, self.dtype)


def _record_argument_origin(physical, origin):
    if origin is not None:
        logical, name, kind = origin
        impl.get_runtime().compiling_callable.record_argument_origin(physical, logical, name, kind)


def decl_scalar_arg(dtype, name, arg_depth, *, _origin=None):
    is_ref = False
    if isinstance(dtype, RefType):
        is_ref = True
        dtype = dtype.tp
    dtype = cook_dtype(dtype)
    if is_ref:
        arg_id = impl.get_runtime().compiling_callable.insert_pointer_param(dtype, name)
    else:
        arg_id = impl.get_runtime().compiling_callable.insert_scalar_param(dtype, name)
    _record_argument_origin(arg_id, _origin)

    argload_di = _ti_core.DebugInfo(impl.get_runtime().get_current_src_info())
    return Expr(
        _ti_core.make_arg_load_expr(arg_id, dtype, is_ref, create_load=True, arg_depth=arg_depth, dbg_info=argload_di)
    )


def get_type_for_kernel_args(dtype, name):
    if isinstance(dtype, MatrixType):
        # Compiling the matrix type to a struct type because the support for the matrix type is not ready yet on SPIR-V based backends.
        if dtype.ndim == 1:
            elements = [(dtype.dtype, f"{name}_{i}") for i in range(dtype.n)]
        else:
            elements = [(dtype.dtype, f"{name}_{i}_{j}") for i in range(dtype.n) for j in range(dtype.m)]
        return _ti_core.get_type_factory_instance().get_struct_type(elements)
    if isinstance(dtype, StructType):
        elements = []
        for k, element_type in dtype.members.items():
            descriptor = describe_element_type(element_type)
            if descriptor.category in ("tensor", "struct"):
                new_dtype = get_type_for_kernel_args(element_type, k)
                elements.append([new_dtype, k])
            else:
                elements.append([descriptor.logical_type, k])
        return _ti_core.get_type_factory_instance().get_struct_type(elements)
    # Assuming dtype is a primitive type
    return dtype


def decl_matrix_arg(matrixtype, name, arg_depth, *, _origin=None):
    arg_type = get_type_for_kernel_args(matrixtype, name)
    arg_id = impl.get_runtime().compiling_callable.insert_value_param(arg_type, matrixtype.tensor_type, name)
    _record_argument_origin(arg_id, _origin)
    argload_di = _ti_core.DebugInfo(impl.get_runtime().get_current_src_info())
    arg_load = Expr(
        _ti_core.make_arg_load_expr(arg_id, arg_type, create_load=False, arg_depth=arg_depth, dbg_info=argload_di)
    )
    return matrixtype.from_taichi_object(arg_load)


def decl_struct_arg(structtype, name, arg_depth, *, _origin=None):
    arg_type = get_type_for_kernel_args(structtype, name)
    arg_id = impl.get_runtime().compiling_callable.insert_value_param(arg_type, structtype.dtype, name)
    _record_argument_origin(arg_id, _origin)
    argload_di = _ti_core.DebugInfo(impl.get_runtime().get_current_src_info())
    arg_load = Expr(
        _ti_core.make_arg_load_expr(arg_id, arg_type, create_load=False, arg_depth=arg_depth, dbg_info=argload_di)
    )
    return structtype.from_taichi_object(arg_load)


def push_argpack_arg(name, *, _origin=None):
    arg_id = impl.get_runtime().compiling_callable.insert_argpack_param_and_push(name)
    _record_argument_origin(arg_id, _origin)


def decl_argpack_arg(argpacktype, member_dict):
    impl.get_runtime().compiling_callable.pop_argpack_stack()
    return argpacktype.from_taichi_object(member_dict)


def decl_sparse_matrix(dtype, name, *, _origin=None):
    value_type = cook_dtype(dtype)
    if impl.current_cfg().arch == _ti_core.Arch.vulkan:
        return SparseMatrixProxy(
            decl_ndarray_arg(
                i32,
                1,
                name,
                False,
                _ti_core.BoundaryMode.UNSAFE,
                _origin=_origin,
            ),
            value_type,
        )
    ptr_type = cook_dtype(u64)
    # Treat the sparse matrix argument as a scalar since we only need to pass in the base pointer
    arg_id = impl.get_runtime().compiling_callable.insert_scalar_param(ptr_type, name)
    _record_argument_origin(arg_id, _origin)
    argload_di = _ti_core.DebugInfo(impl.get_runtime().get_current_src_info())
    return SparseMatrixProxy(
        _ti_core.make_arg_load_expr(arg_id, ptr_type, is_ptr=False, dbg_info=argload_di), value_type
    )


def decl_ndarray_arg(
    element_type,
    ndim,
    name,
    needs_grad,
    boundary,
    byte_offset=0,
    byte_stride=0,
    logical_element_type=None,
    runtime_affine=True,
    *,
    _origin=None,
):
    arg_id = impl.get_runtime().compiling_callable.insert_ndarray_param(element_type, ndim, name, needs_grad)
    _record_argument_origin(arg_id, _origin)
    if byte_stride:
        return AnyArray(
            _ti_core.make_external_tensor_strided_expr(
                element_type, ndim, arg_id, needs_grad, 0, boundary, byte_offset, byte_stride
            ),
            logical_element_type,
        )
    return AnyArray(
        _ti_core.make_external_tensor_expr(
            element_type,
            ndim,
            arg_id,
            needs_grad,
            0,
            boundary,
            runtime_affine,
        ),
        logical_element_type,
    )


def decl_texture_arg(num_dimensions, name, *, _origin=None):
    # FIXME: texture_arg doesn't have element_shape so better separate them
    arg_id = impl.get_runtime().compiling_callable.insert_texture_param(num_dimensions, name)
    _record_argument_origin(arg_id, _origin)
    dbg_info = _ti_core.DebugInfo(impl.get_runtime().get_current_src_info())
    return TextureSampler(_ti_core.make_texture_ptr_expr(arg_id, num_dimensions, 0, dbg_info), num_dimensions)


def decl_texture_collection_arg(num_dimensions, capacity, name, *, _origin=None):
    arg_id = impl.get_runtime().compiling_callable.insert_texture_collection_param(
        num_dimensions, capacity, name
    )
    _record_argument_origin(arg_id, _origin)
    return TextureCollectionAccessor(arg_id, num_dimensions, capacity)


def decl_rw_texture_arg(num_dimensions, buffer_format, lod, name, *, _origin=None):
    # FIXME: texture_arg doesn't have element_shape so better separate them
    arg_id = impl.get_runtime().compiling_callable.insert_rw_texture_param(num_dimensions, buffer_format, name, lod)
    _record_argument_origin(arg_id, _origin)
    dbg_info = _ti_core.DebugInfo(impl.get_runtime().get_current_src_info())
    return RWTextureAccessor(
        _ti_core.make_rw_texture_ptr_expr(arg_id, num_dimensions, 0, buffer_format, lod, dbg_info),
        num_dimensions,
        buffer_format,
        lod,
    )


def decl_acceleration_structure_arg(name, *, _origin=None):
    arg_id = impl.get_runtime().compiling_callable.insert_acceleration_structure_param(name)
    _record_argument_origin(arg_id, _origin)
    dbg_info = _ti_core.DebugInfo(impl.get_runtime().get_current_src_info())
    return AccelerationStructureAccessor(
        _ti_core.make_acceleration_structure_ptr_expr(arg_id, 0, dbg_info, impl.inside_portable_capture())
    )


def decl_ret(dtype):
    if isinstance(dtype, RefType):
        raise TaichiTypeError("Returning ti.ref() is unsupported. Use a reference parameter for writeback.")
    if isinstance(dtype, StructType):
        dtype = dtype.dtype
    if isinstance(dtype, MatrixType):
        dtype = dtype.tensor_type
    else:
        dtype = cook_dtype(dtype)
    impl.get_runtime().compiling_callable.insert_ret(dtype)
