import math

import taichi_forge.lang
from taichi_forge._lib import core as _ti_core
from taichi_forge._logging import warn
from taichi_forge.lang import impl
from taichi_forge.lang.exception import TaichiRuntimeError, TaichiSyntaxError
from taichi_forge.lang.util import (
    in_python_scope,
    python_scope,
    to_numpy_type,
    to_paddle_type,
    to_pytorch_type,
)


def _dense_host_copy_value_type(dtype):
    from taichi_forge.types.primitive_types import (  # pylint: disable=C0415
        f32,
        f64,
        i32,
        i64,
        u32,
        u64,
    )

    return {
        i32: 0,
        f32: 1,
        u32: 2,
        u64: 3,
        i64: 4,
        f64: 5,
    }.get(dtype)


def _dense_value_type_size(value_type):
    if value_type is None:
        return 0
    if 0 <= value_type <= 2:
        return 4
    if 3 <= value_type <= 5:
        return 8
    return 0


def _dense_fill_value_bits(dtype, val):
    import numpy as np  # pylint: disable=C0415

    np_dtype = to_numpy_type(dtype)
    try:
        scalar = np.array(val, dtype=np_dtype)
    except (TypeError, ValueError, OverflowError):
        return None
    if scalar.ndim != 0:
        return None
    if scalar.dtype.itemsize == 4:
        return int(scalar.view(np.uint32).item())
    if scalar.dtype.itemsize == 8:
        return int(scalar.view(np.uint64).item())
    return None


_DENSE_NATIVE_METHOD_MISSING = object()
_DENSE_NATIVE_METHOD_CACHE = {}
_DENSE_NATIVE_LAYOUT_SUPPORT_CACHE = {}
_DENSE_NATIVE_LAYOUT_SUPPORT_CACHE_GENERATION = -1


def _dense_native_method_descriptor(prog, name):
    key = (type(prog), name)
    cached = _DENSE_NATIVE_METHOD_CACHE.get(key, _DENSE_NATIVE_METHOD_MISSING)
    if cached is _DENSE_NATIVE_METHOD_MISSING:
        cached = getattr(type(prog), name, None)
        _DENSE_NATIVE_METHOD_CACHE[key] = cached
    return cached


def _dense_native_bulk_arch_enabled():
    from taichi_forge.lang.misc import arm64, cuda, vulkan, x64  # pylint: disable=C0415

    return impl.current_cfg().arch in (x64, arm64, cuda, vulkan)


def _dense_native_bulk_host_copy_needs_sync():
    from taichi_forge.lang.misc import cuda, vulkan  # pylint: disable=C0415

    return impl.current_cfg().arch in (cuda, vulkan)


def _dense_native_device_host_copy_requires_contiguous():
    from taichi_forge.lang.misc import cuda, vulkan  # pylint: disable=C0415

    return impl.current_cfg().arch in (cuda, vulkan)


def _dense_native_uses_compiled_field_offsets():
    from taichi_forge.lang.misc import vulkan  # pylint: disable=C0415

    return impl.current_cfg().arch in (vulkan,)


def _dense_native_root_child_ptr(field):
    snode_ptr = field.snode.ptr
    parent_ptr = snode_ptr.parent
    if parent_ptr is None:
        return None, None
    if parent_ptr.type == _ti_core.SNodeType.root:
        return parent_ptr, snode_ptr
    if parent_ptr.type != _ti_core.SNodeType.dense:
        return None, None
    root_ptr = parent_ptr.parent
    if root_ptr is None or root_ptr.type != _ti_core.SNodeType.root:
        return None, None
    return root_ptr, parent_ptr


def _dense_native_field_layout_supported(field):
    global _DENSE_NATIVE_LAYOUT_SUPPORT_CACHE_GENERATION  # pylint: disable=global-statement

    if _dense_native_uses_compiled_field_offsets():
        return True

    root_ptr, root_child_ptr = _dense_native_root_child_ptr(field)
    if root_ptr is None or root_child_ptr is None:
        return False
    generation = impl.runtime_generation()
    if _DENSE_NATIVE_LAYOUT_SUPPORT_CACHE_GENERATION != generation:
        _DENSE_NATIVE_LAYOUT_SUPPORT_CACHE.clear()
        _DENSE_NATIVE_LAYOUT_SUPPORT_CACHE_GENERATION = generation
    cache_key = root_child_ptr.id
    cached = _DENSE_NATIVE_LAYOUT_SUPPORT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    if root_child_ptr.type not in (_ti_core.SNodeType.place, _ti_core.SNodeType.dense):
        _DENSE_NATIVE_LAYOUT_SUPPORT_CACHE[cache_key] = False
        return False

    for i in range(root_ptr.get_num_ch()):
        child_ptr = root_ptr.get_ch(i)
        if child_ptr.id == root_child_ptr.id:
            _DENSE_NATIVE_LAYOUT_SUPPORT_CACHE[cache_key] = True
            return True
        if child_ptr.type not in (_ti_core.SNodeType.place, _ti_core.SNodeType.dense):
            _DENSE_NATIVE_LAYOUT_SUPPORT_CACHE[cache_key] = False
            return False
    _DENSE_NATIVE_LAYOUT_SUPPORT_CACHE[cache_key] = False
    return False


def _dense_native_field_is_contiguous(field, value_type):
    item_bytes = _dense_value_type_size(value_type)
    if item_bytes == 0:
        return False
    snode = field.snode
    parent = snode.parent()
    if parent is None:
        return False
    if parent.ptr.type == _ti_core.SNodeType.root:
        return True
    if parent.ptr.type != _ti_core.SNodeType.dense:
        return False
    grandparent = snode.parent(2)
    if grandparent is None or grandparent.ptr.type != _ti_core.SNodeType.root:
        return False
    return parent._cell_size_bytes == item_bytes


def _dense_native_packed_plan(components, value_type):
    """Validate that the scalar fields cover every byte of one dense record."""
    lane_count = len(components)
    value_size = _dense_value_type_size(value_type)
    if not lane_count or not value_size:
        return None
    expected_stride = lane_count * value_size
    snodes = tuple(component.snode for component in components)
    first_parent = snodes[0].parent()
    if (
        first_parent is None
        or first_parent.ptr.type != _ti_core.SNodeType.dense
        or snodes[0].parent(2) is not impl.root
        or first_parent._cell_size_bytes != expected_stride
        or snodes[0]._offset_bytes_in_parent_cell != 0
    ):
        return None
    if not _dense_native_field_layout_supported(components[0]):
        return None
    parent_key = (first_parent._snode_tree_id, first_parent._id)
    for lane, snode in enumerate(snodes[1:], start=1):
        parent = snode.parent()
        if (
            parent is None
            or (parent._snode_tree_id, parent._id) != parent_key
            or snode._offset_bytes_in_parent_cell != lane * value_size
        ):
            return None
    n = math.prod(components[0].shape)
    return components[0], value_type, n, lane_count


def _native_fill_supported(value_type, value_bits):
    # Both GPU backends implement nonzero native fills as 32-bit patterns.
    return (value_bits == 0 or value_type <= 2
            or impl.current_cfg().arch not in (_ti_core.Arch.cuda, _ti_core.Arch.vulkan))


def _try_fill_dense_packed(plan, value_bits):
    first_component, value_type, n, lane_count = plan
    if not _native_fill_supported(value_type, value_bits):
        return False
    prog = impl.get_runtime().prog
    method = _dense_native_method_descriptor(prog, "fill_dense_field_packed")
    if method is None:
        return False
    impl.get_runtime().materialize()
    try:
        method(
            prog,
            first_component.snode.ptr,
            value_type,
            value_bits,
            n,
            lane_count,
        )
    except RuntimeError as exc:
        message = str(exc)
        if (
            "Native packed dense field fill" not in message
            and "Native dense field path" not in message
        ):
            raise
        return False
    return True


def _try_copy_dense_packed(plan, other_plan):
    prog = impl.get_runtime().prog
    method = _dense_native_method_descriptor(prog, "copy_dense_field_packed")
    if method is None:
        return False
    impl.get_runtime().materialize()
    try:
        method(
            prog,
            plan[0].snode.ptr,
            other_plan[0].snode.ptr,
            plan[1],
            plan[2],
            plan[3],
        )
    except RuntimeError as exc:
        message = str(exc)
        if (
            "Native packed dense field copy" not in message
            and "Native dense field path" not in message
        ):
            raise
        return False
    return True


def _dense_native_copy_ad_required(src, dst):
    if impl.get_runtime().recording_tape is None:
        return False
    return (
        getattr(src, "grad", None) is not None
        and getattr(dst, "grad", None) is not None
    )


def _dense_native_copy_ad_supported(src, dst):
    if not _dense_native_copy_ad_required(src, dst):
        return True
    from taichi_forge.algorithms._algorithms import (  # pylint: disable=C0415
        _can_native_ad_copy,
    )

    return _can_native_ad_copy(src, dst)


def _dense_native_record_copy_ad(src, dst):
    if not _dense_native_copy_ad_required(src, dst):
        return True
    from taichi_forge.algorithms._algorithms import (  # pylint: disable=C0415
        _record_native_copy_ad,
    )

    return _record_native_copy_ad(src, dst)


class Field:
    """Taichi field class.

    A field is constructed by a list of field members.
    For example, a scalar field has 1 field member, while a 3x3 matrix field has 9 field members.
    A field member is a Python Expr wrapping a C++ FieldExpression.

    Args:
        vars (List[Expr]): Field members.
    """

    def __init__(self, _vars):
        assert all(_vars)
        self._runtime_generation = impl.runtime_generation()
        self.vars = _vars
        self.host_accessors = None
        self.grad = None
        self.dual = None

    def _check_runtime(self):
        if self._runtime_generation != impl.runtime_generation():
            raise TaichiRuntimeError("Field cannot be used after its Taichi runtime has been reset")

    @property
    def snode(self):
        """Gets representative SNode for info purposes.

        Returns:
            SNode: Representative SNode (SNode of first field member).
        """
        return self._snode

    @property
    def _snode(self):
        """Gets representative SNode for info purposes.

        Returns:
            SNode: Representative SNode (SNode of first field member).
        """
        self._check_runtime()
        return taichi_forge.lang.snode.SNode(self.vars[0].ptr.snode())

    @property
    def shape(self):
        """Gets field shape.

        Returns:
            Tuple[Int]: Field shape.
        """
        return self._snode.shape

    @property
    def dtype(self):
        """Gets data type of each individual value.

        Returns:
            DataType: Data type of each individual value.
        """
        return self._snode._dtype

    @property
    def _name(self):
        """Gets field name.

        Returns:
            str: Field name.
        """
        return self._snode._name

    def parent(self, n=1):
        """Gets an ancestor of the representative SNode in the SNode tree.

        Args:
            n (int): the number of levels going up from the representative SNode.

        Returns:
            SNode: The n-th parent of the representative SNode.
        """
        return self.snode.parent(n)

    def _get_field_members(self):
        """Gets field members.

        Returns:
            List[Expr]: Field members.
        """
        self._check_runtime()
        return self.vars

    def _loop_range(self):
        """Gets SNode of representative field member for loop range info.

        Returns:
            taichi_python.SNode: SNode of representative (first) field member.
        """
        self._check_runtime()
        return self.vars[0].ptr.snode()

    def _set_grad(self, grad):
        """Sets corresponding grad field (reverse mode).
        Args:
            grad (Field): Corresponding grad field.
        """
        self.grad = grad

    def _set_dual(self, dual):
        """Sets corresponding dual field (forward mode).

        Args:
            dual (Field): Corresponding dual field.
        """
        self.dual = dual

    @python_scope
    def write_at(self, coordinates, values):
        """Write distinct logical coordinates, activating sparse cells as needed.

        This cold host transfer accepts arrays shaped (count, field rank) and
        (count, *element_shape). It does not clear existing values/activation.
        """
        from taichi_forge.lang._field_coordinates import transfer

        transfer(self, coordinates, values)

    @python_scope
    def read_at(self, coordinates):
        """Read logical coordinates without activating sparse cells."""
        from taichi_forge.lang._field_coordinates import transfer

        return transfer(self, coordinates)

    @python_scope
    def fill(self, val):
        """Fills `self` with a specific value.

        Args:
            val (Union[int, float]): Value to fill.
        """
        raise NotImplementedError()

    @python_scope
    def to_numpy(self, dtype=None):
        """Converts `self` to a numpy array.

        Args:
            dtype (DataType, optional): The desired data type of returned numpy array.

        Returns:
            numpy.ndarray: The result numpy array.
        """
        raise NotImplementedError()

    @python_scope
    def to_torch(self, device=None):
        """Converts `self` to a torch tensor.

        Args:
            device (torch.device, optional): The desired device of returned tensor.

        Returns:
            torch.tensor: The result torch tensor.
        """
        raise NotImplementedError()

    @python_scope
    def to_paddle(self, place=None):
        """Converts `self` to a paddle tensor.

        Args:
            place (paddle.CPUPlace()/CUDAPlace(n), optional): The desired place of returned tensor.

        Returns:
            paddle.Tensor: The result paddle tensor.
        """
        raise NotImplementedError()

    @python_scope
    def from_numpy(self, arr):
        """Loads all elements from a numpy array.

        The shape of the numpy array needs to be the same as `self`.

        Args:
            arr (numpy.ndarray): The source numpy array.
        """
        raise NotImplementedError()

    @python_scope
    def _from_external_arr(self, arr):
        raise NotImplementedError()

    @python_scope
    def from_torch(self, arr):
        """Loads all elements from a torch tensor.

        The shape of the torch tensor needs to be the same as `self`.

        Args:
            arr (torch.tensor): The source torch tensor.
        """
        self._from_external_arr(arr.contiguous())

    @python_scope
    def from_paddle(self, arr):
        """Loads all elements from a paddle tensor.

        The shape of the paddle tensor needs to be the same as `self`.

        Args:
            arr (paddle.Tensor): The source paddle tensor.
        """
        self.from_numpy(arr)

    @python_scope
    def copy_from(self, other):
        """Copies all elements from another field.

        The shape of the other field needs to be the same as `self`.

        Args:
            other (Field): The source field.
        """
        if not isinstance(other, Field):
            raise TypeError("Cannot copy from a non-field object")
        if self.shape != other.shape:
            raise ValueError(f"ti.field shape {self.shape} does not match" f" the source field shape {other.shape}")
        native_copy = getattr(self, "_try_native_dense_copy_from", None)
        if native_copy is not None and native_copy(other):
            return
        from taichi_forge._kernels import tensor_to_tensor  # pylint: disable=C0415

        tensor_to_tensor(self, other)

    @python_scope
    def __setitem__(self, key, value):
        """Sets field element in Python scope.

        Args:
            key (Union[List[int], int, None]): Coordinates of the field element.
            value (element type): Value to set.
        """
        raise NotImplementedError()

    @python_scope
    def __getitem__(self, key):
        """Gets field element in Python scope.

        Args:
            key (Union[List[int], int, None]): Coordinates of the field element.

        Returns:
            element type: Value retrieved.
        """
        raise NotImplementedError()

    def __str__(self):
        if taichi_forge.lang.impl.inside_kernel():
            return self.__repr__()  # make pybind11 happy, see Matrix.__str__
        if self._snode.ptr is None:
            return "<Field: Definition of this field is incomplete>"
        return str(self.to_numpy())

    def _pad_key(self, key):
        if key is None:
            key = ()
        if not isinstance(key, (tuple, list)):
            key = (key,)

        if len(key) != len(self.shape):
            raise AssertionError("Slicing is not supported on ti.field")

        return key + ((0,) * (_ti_core.get_max_num_indices() - len(key)))

    def _initialize_host_accessors(self):
        self._check_runtime()
        if self.host_accessors:
            return
        taichi_forge.lang.impl.get_runtime().materialize()
        runtime = impl.get_runtime()
        self.host_accessors = [
            SNodeHostAccessor(e.ptr.snode(), runtime.field_layout_lifetime(ScalarField(e))) for e in self.vars
        ]

    def _host_access(self, key):
        return [SNodeHostAccess(e, key) for e in self.host_accessors]

    def __iter__(self):
        raise NotImplementedError("Struct for is only available in Taichi scope.")


class ScalarField(Field):
    """Taichi scalar field with SNode implementation.

    Args:
        var (Expr): Field member.
    """

    def __init__(self, var):
        super().__init__([var])

    def fill(self, val):
        """Fills this scalar field with a specified value."""
        if in_python_scope():
            self._check_runtime()
            if self._try_native_dense_fill(val):
                return
            from taichi_forge.lang._field_fill import try_wide_fill  # pylint: disable=C0415

            if try_wide_fill(self, val):
                return
            from taichi_forge._kernels import fill_field  # pylint: disable=C0415

            fill_field(self, val)
        else:
            from taichi_forge.lang._field_fill import field_fill_taichi_scope  # pylint: disable=C0415

            field_fill_taichi_scope(self, val)

    @python_scope
    def to_numpy(self, dtype=None):
        """Converts this field to a `numpy.ndarray`."""
        if self.parent()._snode.ptr.type == _ti_core.SNodeType.dynamic:
            warn(
                "You are trying to convert a dynamic snode to a numpy array, be aware that inactive items in the snode will be converted to zeros in the resulting array."
            )
        if dtype is None:
            dtype = to_numpy_type(self.dtype)
        import numpy as np  # pylint: disable=C0415

        arr = np.zeros(shape=self.shape, dtype=dtype)
        if self._try_native_dense_to_numpy(arr):
            return arr
        from taichi_forge._kernels import tensor_to_ext_arr  # pylint: disable=C0415

        tensor_to_ext_arr(self, arr)
        taichi_forge.lang.runtime_ops.sync()
        return arr

    @python_scope
    def to_torch(self, device=None):
        """Converts this field to a `torch.tensor`."""
        import torch  # pylint: disable=C0415

        import numpy as np  # pylint: disable=C0415

        arr_np = np.empty(shape=self.shape, dtype=to_numpy_type(self.dtype))
        if self._try_native_dense_to_numpy(arr_np):
            return torch.as_tensor(
                arr_np, dtype=to_pytorch_type(self.dtype), device=device
            )
        # pylint: disable=E1101
        arr = torch.zeros(size=self.shape, dtype=to_pytorch_type(self.dtype), device=device)
        from taichi_forge._kernels import tensor_to_ext_arr  # pylint: disable=C0415

        tensor_to_ext_arr(self, arr)
        taichi_forge.lang.runtime_ops.sync()
        return arr

    @python_scope
    def to_paddle(self, place=None):
        """Converts this field to a `paddle.Tensor`."""
        import paddle  # pylint: disable=C0415

        import numpy as np  # pylint: disable=C0415

        arr_np = np.empty(shape=self.shape, dtype=to_numpy_type(self.dtype))
        if self._try_native_dense_to_numpy(arr_np):
            return paddle.to_tensor(arr_np, place=place)
        # pylint: disable=E1101
        # paddle.empty() doesn't support argument `place``
        arr = paddle.to_tensor(paddle.zeros(self.shape, to_paddle_type(self.dtype)), place=place)
        from taichi_forge._kernels import tensor_to_ext_arr  # pylint: disable=C0415

        tensor_to_ext_arr(self, arr)
        taichi_forge.lang.runtime_ops.sync()
        return arr

    @python_scope
    def _from_external_arr(self, arr):
        if len(self.shape) != len(arr.shape):
            raise ValueError(f"ti.field shape {self.shape} does not match" f" the numpy array shape {arr.shape}")
        for i, _ in enumerate(self.shape):
            if self.shape[i] != arr.shape[i]:
                raise ValueError(f"ti.field shape {self.shape} does not match" f" the numpy array shape {arr.shape}")
        if self._try_native_dense_from_numpy(arr):
            return
        from taichi_forge._kernels import ext_arr_to_tensor  # pylint: disable=C0415

        ext_arr_to_tensor(arr, self)
        taichi_forge.lang.runtime_ops.sync()

    def _try_native_dense_from_numpy(self, arr):
        if not hasattr(arr, "flags") or not arr.flags.c_contiguous:
            return False

        if not _dense_native_bulk_arch_enabled():
            return False
        value_type = _dense_host_copy_value_type(self.dtype)
        if value_type is None:
            return False
        if (
            _dense_native_device_host_copy_requires_contiguous()
            and not _dense_native_field_is_contiguous(self, value_type)
        ):
            return False
        if not _dense_native_field_layout_supported(self):
            return False
        if arr.dtype != to_numpy_type(self.dtype):
            return False
        prog = impl.get_runtime().prog
        method = _dense_native_method_descriptor(prog, "copy_dense_field_from_host")
        if method is None:
            return False
        impl.get_runtime().materialize()
        if _dense_native_bulk_host_copy_needs_sync():
            impl.get_runtime().sync()
        try:
            method(prog, self.snode.ptr, arr, value_type, int(arr.size))
        except RuntimeError as exc:
            message = str(exc)
            if (
                "Native dense field host copy" not in message
                and "Native dense field path" not in message
            ):
                raise
            return False
        return True

    def _try_native_dense_to_numpy(self, arr, *, sync_before=True):
        if not hasattr(arr, "flags") or not arr.flags.c_contiguous:
            return False

        if not _dense_native_bulk_arch_enabled():
            return False
        value_type = _dense_host_copy_value_type(self.dtype)
        if value_type is None:
            return False
        if (
            _dense_native_device_host_copy_requires_contiguous()
            and not _dense_native_field_is_contiguous(self, value_type)
        ):
            return False
        if not _dense_native_field_layout_supported(self):
            return False
        if arr.dtype != to_numpy_type(self.dtype):
            return False
        prog = impl.get_runtime().prog
        method = _dense_native_method_descriptor(prog, "copy_dense_field_to_host")
        if method is None:
            return False
        impl.get_runtime().materialize()
        if sync_before and _dense_native_bulk_host_copy_needs_sync():
            impl.get_runtime().sync()
        try:
            method(prog, self.snode.ptr, arr, value_type, int(arr.size))
        except RuntimeError as exc:
            message = str(exc)
            if (
                "Native dense field host readback" not in message
                and "Native dense field path" not in message
            ):
                raise
            return False
        return True

    def _try_native_dense_fill(self, val):
        if not _dense_native_bulk_arch_enabled():
            return False
        value_type = _dense_host_copy_value_type(self.dtype)
        if value_type is None:
            return False
        value_bits = _dense_fill_value_bits(self.dtype, val)
        if value_bits is None or not _native_fill_supported(value_type, value_bits):
            return False
        if not _dense_native_field_layout_supported(self):
            return False
        prog = impl.get_runtime().prog
        method = _dense_native_method_descriptor(prog, "fill_dense_field")
        if method is None:
            return False
        impl.get_runtime().materialize()
        import numpy as np  # pylint: disable=C0415

        n = int(np.prod(self.shape, dtype=np.int64))
        try:
            method(prog, self.snode.ptr, value_type, value_bits, n)
        except RuntimeError as exc:
            message = str(exc)
            if (
                "Native dense field fill" not in message
                and "Native dense field path" not in message
            ):
                raise
            return False
        return True

    def _native_dense_copy_plan_from(self, other):
        # As for MatrixField, a subclass may remap indices (MeshTaichi g2r).
        if type(self) is not type(other):
            return None
        if self.dtype != other.dtype:
            return None
        if not _dense_native_copy_ad_supported(other, self):
            return None
        if not _dense_native_bulk_arch_enabled():
            return None
        value_type = _dense_host_copy_value_type(self.dtype)
        if value_type is None:
            return None
        if not _dense_native_field_layout_supported(self):
            return None
        if not _dense_native_field_layout_supported(other):
            return None
        prog = impl.get_runtime().prog
        method = _dense_native_method_descriptor(prog, "copy_dense_field")
        if method is None:
            return None
        import numpy as np  # pylint: disable=C0415

        n = int(np.prod(self.shape, dtype=np.int64))
        return prog, method, value_type, n

    def _try_native_dense_copy_from(self, other, plan=None):
        if plan is None:
            plan = self._native_dense_copy_plan_from(other)
        if plan is None:
            return False
        impl.get_runtime().materialize()
        prog, method, value_type, n = plan
        try:
            method(prog, self.snode.ptr, other.snode.ptr, value_type, n)
        except RuntimeError as exc:
            message = str(exc)
            if (
                "Native dense field copy" not in message
                and "Native dense field path" not in message
            ):
                raise
            return False
        if not _dense_native_record_copy_ad(other, self):
            raise RuntimeError(
                "Native dense field copy could not record an autodiff "
                "backward launcher after a successful native forward copy."
            )
        return True

    @python_scope
    def from_numpy(self, arr):
        """Copies the data from a `numpy.ndarray` into this field."""
        if not arr.flags.c_contiguous:
            import numpy as np  # pylint: disable=C0415

            arr = np.ascontiguousarray(arr)
        self._from_external_arr(arr)

    @python_scope
    def __setitem__(self, key, value):
        self._initialize_host_accessors()
        self.host_accessors[0].setter(value, *self._pad_key(key))

    @python_scope
    def __getitem__(self, key):
        self._initialize_host_accessors()
        # Check for potential slicing behaviour
        # for instance: x[0, :]
        padded_key = self._pad_key(key)
        import numpy as np  # pylint: disable=C0415

        for key in padded_key:
            if not isinstance(key, (int, np.integer)):
                raise TypeError(
                    f"Detected illegal element of type: {type(key)}. "
                    f"Please be aware that slicing a ti.field is not supported so far."
                )
        return self.host_accessors[0].getter(*padded_key)

    def __repr__(self):
        # make interactive shell happy, prevent materialization
        return "<ti.field>"


class SNodeHostAccessor:
    def __init__(self, snode, lifetime):
        runtime_generation = impl.runtime_generation()

        def check_runtime():
            # Saved vector/struct elements can outlive their Field wrapper.
            # Check before calling the native SNode methods captured below.
            if runtime_generation != impl.runtime_generation():
                raise TaichiRuntimeError("Field cannot be used after its Taichi runtime has been reset")
            if not lifetime.live:
                raise TaichiRuntimeError("Field's SNodeTree has been destroyed; rebuild the Field.")

        if _ti_core.is_real(snode.data_type()):
            write_func = snode.write_float
            read_func = snode.read_float
        else:

            def write_func(key, value):
                if value >= 0:
                    snode.write_uint(key, value)
                else:
                    snode.write_int(key, value)

            if _ti_core.is_signed(snode.data_type()):
                read_func = snode.read_int
            else:
                read_func = snode.read_uint

        def getter(*key):
            check_runtime()
            assert len(key) == _ti_core.get_max_num_indices()
            return read_func(key)

        def setter(value, *key):
            check_runtime()
            assert len(key) == _ti_core.get_max_num_indices()
            write_func(key, value)
            # same as above
            if (
                impl.get_runtime().target_tape
                and impl.get_runtime().target_tape.grad_checker
                and not impl.get_runtime().grad_replaced
            ):
                for x in impl.get_runtime().target_tape.grad_checker.to_check:
                    assert snode != x.snode.ptr, "Overwritten is prohibitive when doing grad check."
                impl.get_runtime().target_tape.insert(write_func, (key, value))

        self.getter = getter
        self.setter = setter


class SNodeHostAccess:
    def __init__(self, accessor, key):
        self.accessor = accessor
        self.key = key


class BitpackedFields:
    """Taichi bitpacked fields, where fields with quantized types are packed together.

    Args:
        max_num_bits (int): Maximum number of bits all fields inside can occupy in total. Only 32 or 64 is allowed.
    """

    def __init__(self, max_num_bits):
        self.fields = []
        self.bit_struct_type_builder = _ti_core.BitStructTypeBuilder(max_num_bits)

    def place(self, *args, shared_exponent=False):
        """Places a list of fields with quantized types inside.

        Args:
            *args (List[Field]): A list of fields with quantized types to place.
            shared_exponent (bool): Whether the fields have a shared exponent.
        """
        if shared_exponent:
            self.bit_struct_type_builder.begin_placing_shared_exponent()
        count = 0
        for arg in args:
            assert isinstance(arg, Field)
            for var in arg._get_field_members():
                self.fields.append((var.ptr, self.bit_struct_type_builder.add_member(var.ptr.get_dt())))
                count += 1
        if shared_exponent:
            self.bit_struct_type_builder.end_placing_shared_exponent()
            if count <= 1:
                raise TaichiSyntaxError("At least 2 fields need to be placed when shared_exponent=True")


__all__ = ["BitpackedFields", "Field", "ScalarField"]
