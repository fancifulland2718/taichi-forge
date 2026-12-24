"""Primitive storage views, field layouts and payload compatibility."""

import numpy as np
from taichi_forge._lib import core as _ti_core
from taichi_forge.algorithms._autodiff import is_tape_active
from taichi_forge.algorithms._planning._primitive_definitions import (
    NATIVE_VALUE_TYPE as _REDUCE_VALUE_TYPE,
    NATIVE_VALUE_TYPE as _SCATTER_ADD_VALUE_TYPE,
)
from taichi_forge._kernels import copy_i32_field_indices
from taichi_forge.lang.impl import get_runtime
from taichi_forge.lang._ndarray import (
    Ndarray,
    ScalarNdarray,
    StructNdarray,
    StructNdarrayScalarMemberView,
    StructNdarrayTensorMemberView,
)
from taichi_forge.lang.field import _dense_native_field_layout_supported
from taichi_forge.lang._storage_view import describe_storage
from taichi_forge.algorithms._operations._scan_executor import _scan_layout
from taichi_forge.lang.matrix import MatrixField
from taichi_forge.types.primitive_types import f32, f64, i32, i64, u32, u64

_SCAN_VALUE_DTYPES = (u32, i32, f32, u64, i64, f64)


def _is_opaque_raw_payload(arr):
    return isinstance(arr, StructNdarray)


def _is_struct_scalar_member_view(arr):
    return isinstance(arr, StructNdarrayScalarMemberView)


def _is_struct_tensor_member_view(arr):
    return isinstance(arr, StructNdarrayTensorMemberView)


def _is_matrix_field(arr):
    return isinstance(arr, MatrixField)


class _PrimitiveView:
    __slots__ = (
        "storage",
        "arr",
        "description",
        "dtype",
        "shape",
        "element_shape",
        "payload_arr",
        "offset",
        "stride",
        "snode",
    )

    def __init__(
        self,
        storage,
        arr,
        dtype,
        shape,
        element_shape=(),
        payload_arr=None,
        offset=0,
        stride=0,
        snode=None,
        description=None,
    ):
        self.storage = storage
        self.arr = arr
        self.description = description
        self.dtype = dtype
        self.shape = shape
        self.element_shape = element_shape
        self.payload_arr = payload_arr
        self.offset = offset
        self.stride = stride
        self.snode = snode

    @property
    def is_plain_ndarray(self):
        return self.storage == "ndarray"

    @property
    def is_struct_scalar_member(self):
        return self.storage == "struct_scalar_member"

    @property
    def is_struct_tensor_member(self):
        return self.storage == "struct_tensor_member"

    @property
    def is_dense_field(self):
        return self.storage == "dense_field"

    @property
    def is_scalar_field(self):
        return self.storage == "scalar_field"

    @property
    def is_native_numeric_dense(self):
        return self.is_plain_ndarray or self.is_struct_scalar_member

    @property
    def num_elements(self):
        if len(self.shape) == 0:
            return 1
        return int(np.prod(self.shape, dtype=np.int64))


def _tuple_shape(value):
    if value is None:
        return ()
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)
    return (value,)


def _dense_field_view(arr):
    if not (
        hasattr(arr, "_get_field_members")
        and hasattr(arr, "_snode")
        and hasattr(arr, "dtype")
        and hasattr(arr, "shape")
    ):
        return None
    members = arr._get_field_members()
    if len(members) != 1:
        return None
    snode = arr._snode
    if snode.ptr.type != _ti_core.SNodeType.place:
        return None
    if not _dense_native_field_layout_supported(arr):
        return None
    shape = _tuple_shape(arr.shape)
    from taichi_forge.lang import impl as ti_impl  # pylint: disable=import-outside-toplevel

    if len(shape) == 0:
        parent = snode.parent()
        if parent is ti_impl.root:
            return _PrimitiveView(
                "scalar_field",
                arr,
                arr.dtype,
                shape,
                snode=snode.ptr,
            )
        if (
            parent is None
            or parent.ptr.type != _ti_core.SNodeType.dense
            or snode.parent(2) is not ti_impl.root
        ):
            return None
        return _PrimitiveView(
            "scalar_field",
            arr,
            arr.dtype,
            shape,
            snode=snode.ptr,
            offset=snode._offset_bytes_in_parent_cell,
            stride=parent._cell_size_bytes,
        )
    if len(shape) != 1:
        return None
    parent = snode.parent()
    if parent is None or parent.ptr.type != _ti_core.SNodeType.dense:
        return None
    if snode.parent(2) is not ti_impl.root:
        return None
    return _PrimitiveView(
        "dense_field",
        arr,
        arr.dtype,
        shape,
        snode=snode.ptr,
        offset=snode._offset_bytes_in_parent_cell,
        stride=parent._cell_size_bytes,
    )


def _primitive_view_legacy(arr):
    if _is_struct_scalar_member_view(arr):
        return _PrimitiveView(
            "struct_scalar_member",
            arr,
            arr.dtype,
            _tuple_shape(arr.shape),
            payload_arr=arr.base.arr,
            offset=arr.offset,
            stride=arr.stride,
        )
    if _is_struct_tensor_member_view(arr):
        return _PrimitiveView(
            "struct_tensor_member",
            arr,
            arr.scalar_dtype,
            _tuple_shape(arr.shape),
            _tuple_shape(arr.element_shape),
            arr.base.arr,
            arr.offset,
            arr.stride,
        )
    if _is_opaque_raw_payload(arr):
        return _PrimitiveView(
            "struct_ndarray",
            arr,
            arr.dtype,
            _tuple_shape(arr.shape),
            _tuple_shape(getattr(arr, "element_shape", ())),
            arr.arr,
            0,
            arr._get_element_size(),
        )
    if isinstance(arr, Ndarray):
        return _PrimitiveView(
            "ndarray",
            arr,
            arr.dtype,
            _tuple_shape(arr.shape),
            _tuple_shape(getattr(arr, "element_shape", ())),
            arr.arr,
            0,
            arr._get_element_size(),
        )
    dense_field = _dense_field_view(arr)
    if dense_field is not None:
        return dense_field
    return None


def _primitive_view_from_description(
    storage, arr, description, *, payload_arr=None, snode=None
):
    descriptor = description.descriptor
    if descriptor is None:
        return None
    properties = description.properties
    return _PrimitiveView(
        storage,
        arr,
        descriptor.scalar_type,
        tuple(int(extent) for extent in descriptor.index_shape),
        tuple(int(extent) for extent in descriptor.element_shape),
        payload_arr=payload_arr,
        offset=int(descriptor.byte_offset),
        stride=int(properties["record_stride"]),
        snode=snode,
        description=description,
    )


def _primitive_view(arr, *, allow_dense_nd=False):
    """Build a provider-role view from authoritative storage metadata.

    Native algorithms still need the concrete ndarray/SNode handle selected by
    their provider. Dtype, shape, offset, stride, owner generation, and cache
    identity come from the shared descriptor instead of being parsed again.
    """

    if _is_opaque_raw_payload(arr):
        # Opaque StructNdarray payload is a provider-owned record, not one
        # logical dense member. It remains outside DenseStorageDescriptor.
        return _primitive_view_legacy(arr)

    if _is_struct_scalar_member_view(arr):
        description = describe_storage(arr)
        if not description.supported:
            return None
        return _primitive_view_from_description(
            "struct_scalar_member",
            arr,
            description,
            payload_arr=arr.base.arr,
        )

    if _is_struct_tensor_member_view(arr):
        description = describe_storage(arr)
        if not description.supported:
            return None
        return _primitive_view_from_description(
            "struct_tensor_member",
            arr,
            description,
            payload_arr=arr.base.arr,
        )

    if isinstance(arr, Ndarray):
        description = describe_storage(arr)
        if not description.supported:
            return None
        return _primitive_view_from_description(
            "ndarray", arr, description, payload_arr=arr.arr
        )

    if not (
        hasattr(arr, "_get_field_members")
        and hasattr(arr, "_snode")
        and hasattr(arr, "shape")
        and len(arr._get_field_members()) == 1
        and arr._snode.ptr.type == _ti_core.SNodeType.place
        and _dense_native_field_layout_supported(arr)
    ):
        return None
    shape = _tuple_shape(arr.shape)
    if len(shape) > 1 and not allow_dense_nd:
        return None
    description = describe_storage(arr)
    if not description.supported:
        return None
    if len(shape) > 1:
        properties = description.properties
        parent = arr._snode.ptr.parent
        if (
            not properties["single_record_stride_compatible"]
            or properties["has_negative_stride"]
            or properties["uniqueness"] != "kProvenUnique"
            or parent is None
            or parent.type != _ti_core.SNodeType.dense
            or parent.parent is None
            or parent.parent.type != _ti_core.SNodeType.root
        ):
            return None
    return _primitive_view_from_description(
        "scalar_field" if len(shape) == 0 else "dense_field",
        arr,
        description,
        snode=arr._snode.ptr,
    )


def _snode_descriptor_key(snode):
    return (int(snode.get_snode_tree_id()), int(snode.id))


def _primitive_view_descriptor_key(view):
    if view.description is not None:
        return (
            "storage_descriptor",
            view.storage,
            int(view.description.descriptor.fingerprint),
        )
    dtype_key = str(view.dtype)
    shape_key = tuple(view.shape)
    element_shape_key = tuple(view.element_shape)
    if view.is_plain_ndarray:
        return (
            "ndarray",
            id(view.payload_arr),
            dtype_key,
            shape_key,
            element_shape_key,
            view.stride,
        )
    if view.is_struct_scalar_member:
        return (
            "struct_scalar_member",
            id(view.payload_arr),
            dtype_key,
            shape_key,
            view.offset,
            view.stride,
        )
    if view.is_struct_tensor_member:
        return (
            "struct_tensor_member",
            id(view.payload_arr),
            dtype_key,
            shape_key,
            element_shape_key,
            view.offset,
            view.stride,
        )
    if view.storage == "struct_ndarray":
        return (
            "struct_ndarray",
            id(view.payload_arr),
            dtype_key,
            shape_key,
            element_shape_key,
            view.stride,
        )
    if view.is_dense_field or view.is_scalar_field:
        return (
            view.storage,
            _snode_descriptor_key(view.snode),
            dtype_key,
            shape_key,
            view.offset,
            view.stride,
        )
    return (view.storage, id(view.arr), dtype_key, shape_key)


def _primitive_plan_object_key(obj):
    # Cache identity describes storage even when an operation separately rejects
    # its rank. Multidimensional transform plans retain the same owner proof.
    view = _primitive_view(obj, allow_dense_nd=True)
    if view is None:
        return ("object", id(obj))
    return _primitive_view_descriptor_key(view)


def _primitive_plan_object_keys(objects):
    return tuple(_primitive_plan_object_key(obj) for obj in objects)


def _same_ndarray_storage(lhs, rhs):
    return lhs is rhs or getattr(lhs, "arr", None) is getattr(rhs, "arr", None)


def _struct_tensor_member_components(view):
    for component in np.ndindex(view.element_shape):
        yield view.base.field(view.path, component=component)


def _matrix_field_element_shape(view):
    if not _is_matrix_field(view):
        return ()
    if view.ndim == 1:
        return (view.n,)
    return (view.n, view.m)


def _matrix_field_components(view):
    if view.ndim == 1:
        for i in range(view.n):
            yield view.get_scalar_field(i)
    else:
        for i in range(view.n):
            for j in range(view.m):
                yield view.get_scalar_field(i, j)


def _check_matching_matrix_fields(op_name, src, dst, *, require_same_shape=True):
    if not (_is_matrix_field(src) and _is_matrix_field(dst)):
        raise TypeError(
            f"{op_name} whole vector/matrix field views must be used on both "
            "source and destination."
        )
    if src.dtype != dst.dtype or _matrix_field_element_shape(src) != _matrix_field_element_shape(dst):
        raise TypeError(
            f"{op_name} whole vector/matrix field source and destination "
            "dtype/element_shape must match."
        )
    if require_same_shape and _shape_tuple(src) != _shape_tuple(dst):
        raise ValueError(f"{op_name} source and destination shapes differ.")


def _packed_tensor_member_payload(view):
    if not _is_struct_tensor_member_view(view):
        return None
    components = list(_struct_tensor_member_components(view))
    if not components:
        return None
    first_arr, first_offset, first_stride = _scalar_ndarray_payload(components[0])
    scalar_dtype = components[0].dtype
    scalar_bytes = _dtype_nbytes(scalar_dtype)
    if scalar_bytes <= 0:
        return None
    for i, component in enumerate(components):
        arr, offset, stride = _scalar_ndarray_payload(component)
        if (
            arr is not first_arr
            or component.dtype != scalar_dtype
            or stride != first_stride
            or offset != first_offset + i * scalar_bytes
        ):
            return None
    item_bytes = scalar_bytes * len(components)
    if item_bytes % 4 != 0:
        return None
    return first_arr, first_offset, first_stride, item_bytes


def _check_matching_struct_tensor_member_views(op_name, src, dst):
    if not (_is_struct_tensor_member_view(src) and _is_struct_tensor_member_view(dst)):
        raise TypeError(
            f"{op_name} whole vector/matrix StructNdarray member views must be "
            "used on both source and destination."
        )
    if src.scalar_dtype != dst.scalar_dtype or src.element_shape != dst.element_shape:
        raise TypeError(
            f"{op_name} whole vector/matrix member source and destination "
            "dtype/element_shape must match."
        )


def _supports_opaque_raw_payload(arr, supported_dtypes):
    return _is_opaque_raw_payload(arr) or arr.dtype in supported_dtypes


def _raw_payload_value_type(arr, value_type_map, op_name):
    if _is_opaque_raw_payload(arr):
        # Native backends receive the real element byte size separately. Use
        # i32 as a valid scalar tag so 4-byte structs keep the scalar fast path
        # and wider structs fall through to raw-word copy paths.
        return 0
    if arr.dtype in value_type_map:
        return value_type_map[arr.dtype]
    raise TypeError(f"unsupported {op_name} value dtype.")


def _raw_payload_value_type_or_none(arr, value_type_map):
    if _is_opaque_raw_payload(arr):
        return 0
    return value_type_map.get(getattr(arr, "dtype", None))


def _shape0_or_none(arr):
    shape = getattr(arr, "shape", None)
    if shape is None or len(shape) == 0:
        return None
    n = shape[0]
    if isinstance(n, (int, np.integer)):
        return int(n)
    return None


def _reject_struct_numeric_primitive(op_name):
    raise TypeError(
        f"{op_name} does not support StructNdarray directly. Structured "
        "elements are opaque raw payloads here; use a scalar ndarray/member "
        "view or copy a scalar member into a numeric ndarray before calling "
        "numeric primitives."
    )


def _check_no_struct_numeric_payload(op_name, *arrays):
    for arr in arrays:
        if _is_opaque_raw_payload(arr):
            _reject_struct_numeric_primitive(op_name)


def _ad_grad(arr):
    return getattr(arr, "grad", None)


def _ad_scalar_dtype(arr):
    dtype = getattr(arr, "dtype", None)
    if dtype in _SCATTER_ADD_VALUE_TYPE:
        return dtype
    if hasattr(dtype, "dtype"):
        scalar_dtype = getattr(dtype, "dtype")
        if scalar_dtype in _SCATTER_ADD_VALUE_TYPE:
            return scalar_dtype
    if hasattr(dtype, "element_type"):
        try:
            scalar_dtype = dtype.element_type()
        except TypeError:
            scalar_dtype = None
        if scalar_dtype in _SCATTER_ADD_VALUE_TYPE:
            return scalar_dtype
    element_type = getattr(arr, "element_type", None)
    if hasattr(element_type, "element_type"):
        try:
            scalar_dtype = element_type.element_type()
        except TypeError:
            scalar_dtype = None
        if scalar_dtype in _SCATTER_ADD_VALUE_TYPE:
            return scalar_dtype
    return dtype


def _ad_payload_compatible(src, dst):
    if getattr(src, "element_shape", ()) != getattr(dst, "element_shape", ()):
        return False
    if hasattr(src, "layout") and hasattr(dst, "layout") and src.layout != dst.layout:
        return False
    if hasattr(src, "_get_element_size") and hasattr(dst, "_get_element_size"):
        if src._get_element_size() != dst._get_element_size():
            return False
        scalar_dtype = _ad_scalar_dtype(src)
        value_type = _SCATTER_ADD_VALUE_TYPE.get(scalar_dtype)
        if value_type is None:
            return False
        value_size = 8 if value_type in (3, 4, 5) else 4
        return src._get_element_size() % value_size == 0
    return True


def _save_ad_indices(indices):
    # Each Tape invocation owns its mapping. Keep the copy on the same
    # Program queue as the primal and adjoint, without waiting on the host.
    saved_indices = ScalarNdarray._private_scratch_storage(i32, indices.shape)
    runtime = get_runtime()
    if isinstance(indices, Ndarray):
        runtime.prog.copy_ndarray(saved_indices.arr, indices.arr)
    elif _is_contiguous_dense_field_view(_primitive_view(indices)):
        runtime.prog._copy_dense_field_to_ndarray(
            saved_indices.arr, indices.snode.ptr, _REDUCE_VALUE_TYPE[i32], indices.shape[0], 1
        )
    else:
        # Field helpers also accept strided layouts and nonzero offsets.
        with runtime.suppress_grad_recording():
            copy_i32_field_indices(indices, saved_indices)
    return saved_indices


def _helper_ad_indices(src, indices, dst):
    # Kernel AD retains its launch arguments. Pass the saved map directly so
    # the primal and its generated adjoint both read that invocation's values.
    if is_tape_active() and _ad_grad(src) is not None and _ad_grad(dst) is not None:
        return _save_ad_indices(indices)
    return indices


def _dtype_nbytes(dtype):
    text = str(dtype)
    if "64" in text:
        return 8
    if "16" in text:
        return 2
    if "8" in text:
        return 1
    return 4


def _is_contiguous_dense_field_view(view):
    return (
        view is not None
        and view.is_dense_field
        and view.stride == _dtype_nbytes(view.dtype)
    )


def _scan_workspace_size(length):
    return _scan_layout(length)[2]


def _is_1d(obj):
    return hasattr(obj, "shape") and len(obj.shape) == 1


def _shape_tuple(obj):
    if not hasattr(obj, "shape"):
        return None
    return tuple(int(dim) for dim in obj.shape)


def _shape_numel(obj):
    shape = _shape_tuple(obj)
    if shape is None:
        raise ValueError("object has no shape")
    if len(shape) == 0:
        return 1
    return int(np.prod(shape, dtype=np.int64))


def _check_ndarray_payload_compatible(src, dst, op_name):
    if src.element_shape != dst.element_shape:
        raise TypeError(
            f"{op_name} source and destination element_shape must match."
        )
    if src.layout != dst.layout:
        raise TypeError(f"{op_name} source and destination layout must match.")
    if src._get_element_size() != dst._get_element_size():
        raise TypeError(
            f"{op_name} source and destination element byte size must match."
        )
    if src._get_element_size() % 4 != 0:
        raise TypeError(
            f"{op_name} native ndarray payloads must be 4-byte aligned."
        )

_RLE_KEY_DTYPES = (u32, i32, u64, i64)


def _scalar_ndarray_payload(arr):
    if _is_struct_scalar_member_view(arr):
        return arr.base.arr, arr.offset, arr.stride
    return arr.arr, 0, arr._get_element_size()
