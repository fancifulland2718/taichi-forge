"""Sort selection, staging, workspaces and host fallback."""

import numpy as np
from taichi_forge.algorithms._autodiff import reject_unsupported_automatic_ad
from taichi_forge.algorithms._planning._primitive_capabilities import supported_primitive_methods
from taichi_forge._kernels import (
    complement_sort_keys,
    fill_i32_arange_ndarray,
    sort_copy_key_buffer_to_field_u32,
    sort_copy_key_buffer_to_ndarray_u32,
    sort_copy_value_buffer_to_field,
    sort_copy_value_buffer_to_i32_ndarray,
    sort_init_key_buffer_u32,
    sort_init_key_buffer_u32_ndarray,
    sort_init_value_buffer,
    sort_init_value_buffer_i32_ndarray,
    sort_radix_count_zero_bits_u32,
    sort_radix_count_zero_bits_u32_ndarray,
    sort_radix_scatter_keys_u32_ndarray,
    sort_radix_scatter_u32,
    sort_radix_scatter_u32_i32_ndarray,
    sort_radix_store_zero_count,
    sort_radix_store_zero_count_ndarray,
    uniform_add_ndarray,
)
from taichi_forge.lang.impl import current_cfg, field, get_runtime, ndarray as ti_ndarray
from taichi_forge.lang._ndarray import Ndarray, ScalarNdarray
from taichi_forge.lang.field import ScalarField
from taichi_forge.lang._storage_view import describe_storage
from taichi_forge.algorithms._operations._scan_executor import PrefixSumExecutor, _scan_layout, scan_add_inclusive_ndarray
from taichi_forge.algorithms._operations._sort_network import _parallel_sort_legacy
from taichi_forge.lang.matrix import MatrixField, MatrixNdarray, VectorNdarray
from taichi_forge.lang.misc import arm64, cuda, vulkan, x64
from taichi_forge.lang.runtime_ops import sync
from taichi_forge.types.primitive_types import f32, f64, i32, i64, u32, u64
from taichi_forge.algorithms._planning._diagnostics import _CUDA_CUB_SORT_METHODS, _warn_cuda_toolkit_reference_method
from ._differentiable import experimental_gather, experimental_transform
from ._indexed import IndexedCopyWorkspace
from taichi_forge.algorithms._planning._plans import _component_group_semantic_key, _record_native_plan_group, _try_native_plan_group_from_cache
from taichi_forge.algorithms._planning._providers import _call_optional_prog_method, _prog_available, _prog_method
from ._transform import TransformWorkspace
from taichi_forge.algorithms._planning._views import (
    _dtype_nbytes,
    _is_opaque_raw_payload,
    _is_struct_scalar_member_view,
    _is_struct_tensor_member_view,
    _primitive_view,
    _raw_payload_value_type,
    _scan_workspace_size,
    _struct_tensor_member_components,
    _supports_opaque_raw_payload,
)

_SUPPORTED_SORT_METHODS = supported_primitive_methods("sort")

_SUPPORTED_SORT_PRECISIONS = {"exact"}

_SUPPORTED_NAN_POLICIES = {"last", "bitwise"}

_SORT_KEY_DTYPES = (u32, i32, f32, u64, i64, f64)

_SORT_VALUE_DTYPES = (u32, i32, f32, u64, i64, f64)

_SORT_KEY_TYPE = {u32: 0, i32: 1, f32: 2, u64: 3, i64: 4, f64: 5}

_SORT_VALUE_TYPE = {i32: 0, f32: 1, u32: 2, u64: 3, i64: 4, f64: 5}


class _OrderApplyWorkspaceMixin:
    def _init_order_apply_workspace(self, op_name):
        self._order_apply_op_name = op_name
        self._order_apply_buffers = {}
        self._order_apply_pairs = {}
        self._order_apply_pair = None
        self._order_apply_scalar_temp_buffers = {}
        self._order_apply_tensor_temp_buffers = {}
        self._order_apply_identity_buffers = {}
        self._order_apply_indexed_copy_workspace = None
        self._order_apply_transform_workspace = None
        self._order_apply_inplace_plan_group = None
        self._order_apply_inplace_plan_groups = {}

    def _clear_order_apply_workspace(self):
        if self._order_apply_indexed_copy_workspace is not None:
            self._order_apply_indexed_copy_workspace.clear()
        if self._order_apply_transform_workspace is not None:
            self._order_apply_transform_workspace.clear()
        self._order_apply_buffers.clear()
        self._order_apply_pairs.clear()
        self._order_apply_pair = None
        self._order_apply_scalar_temp_buffers.clear()
        self._order_apply_tensor_temp_buffers.clear()
        self._order_apply_identity_buffers.clear()
        self._order_apply_indexed_copy_workspace = None
        self._order_apply_transform_workspace = None
        self._order_apply_inplace_plan_group = None
        self._order_apply_inplace_plan_groups.clear()

    def _check_order_apply_items(self, n):
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} {self._order_apply_op_name} items, "
                f"exceeding max_items={self.max_items}."
            )

    def _reserve_order_apply_bytes(self, bytes_used):
        if hasattr(self, "_reserve_bytes"):
            self._reserve_bytes(bytes_used)
            return
        self.workspace_bytes_current += bytes_used
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak, self.workspace_bytes_current
        )

    def _get_order_apply_buffer(self, n):
        self._check_order_apply_items(n)
        key = int(n)
        if key not in self._order_apply_buffers:
            self._order_apply_buffers[key] = ti_ndarray(i32, shape=n)
            self._reserve_order_apply_bytes(n * 4)
        return self._order_apply_buffers[key]

    def _get_order_apply_pair(self, n):
        self._check_order_apply_items(n)
        key = int(n)
        pair = self._order_apply_pairs.get(key)
        if pair is None:
            pair = {
                "in": ti_ndarray(i32, shape=n),
                "out": ti_ndarray(i32, shape=n),
            }
            fill_i32_arange_ndarray(pair["in"], n)
            self._order_apply_pairs[key] = pair
            self._reserve_order_apply_bytes(2 * n * 4)
        self._order_apply_pair = pair
        return pair["in"], pair["out"]

    def _get_order_apply_scalar_temp_buffer(self, dtype, n):
        self._check_order_apply_items(n)
        key = (str(dtype), int(n))
        if key not in self._order_apply_scalar_temp_buffers:
            self._order_apply_scalar_temp_buffers[key] = ti_ndarray(dtype, shape=n)
            self._reserve_order_apply_bytes(n * _dtype_nbytes(dtype))
        return self._order_apply_scalar_temp_buffers[key]

    def _get_order_apply_indexed_copy_workspace(self, n):
        self._check_order_apply_items(n)
        if self._order_apply_indexed_copy_workspace is None:
            self._order_apply_indexed_copy_workspace = IndexedCopyWorkspace(
                max_items=self.max_items
            )
        return self._order_apply_indexed_copy_workspace

    def _get_order_apply_tensor_temp_buffer(self, values):
        n, shape = values.shape[0], tuple(values.element_shape)
        self._check_order_apply_items(n)
        key = (str(values.dtype), int(n), shape)
        temp = self._order_apply_tensor_temp_buffers.get(key)
        if temp is None:
            temp = (
                VectorNdarray(shape[0], values.dtype, (n,))
                if len(shape) == 1
                else MatrixNdarray(*shape, values.dtype, (n,))
            )
            self._order_apply_tensor_temp_buffers[key] = temp
            self._reserve_order_apply_bytes(n * temp._get_element_size())
        return temp

    def _get_order_apply_identity_buffer(self, n):
        self._check_order_apply_items(n)
        identity = self._order_apply_identity_buffers.get(n)
        if identity is None:
            identity = ti_ndarray(i32, shape=n)
            fill_i32_arange_ndarray(identity, n)
            self._order_apply_identity_buffers[n] = identity
            self._reserve_order_apply_bytes(n * 4)
        return identity

    def _get_order_apply_transform_workspace(self, n):
        self._check_order_apply_items(n)
        if self._order_apply_transform_workspace is None:
            self._order_apply_transform_workspace = TransformWorkspace(
                max_items=self.max_items
            )
        return self._order_apply_transform_workspace

    def _record_order_apply_child_workspace(self, child_workspace):
        if child_workspace is None:
            return
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak,
            self.workspace_bytes_current + child_workspace.workspace_bytes_peak,
        )

    def _order_apply_backend_for_method(self, method):
        arch = current_cfg().arch
        if arch == cuda and method in ("auto", "cuda_device"):
            return "cuda_device"
        if arch == vulkan and method in ("auto", "vulkan_native"):
            return "vulkan_native"
        if arch in [x64, arm64] and method in ("auto", "cpu_native"):
            return "cpu_native"
        return None

    def _order_apply_inplace_semantic_key(self, values, copy_method):
        return _component_group_semantic_key(
            "inplace_order_apply",
            copy_method,
            int(values.shape[0]),
            str(values.scalar_dtype),
            values.element_shape,
        )

    def _try_order_apply_inplace_plan_group(self, values, order, output, copy_method):
        backend = self._order_apply_backend_for_method(copy_method)
        semantic_key = self._order_apply_inplace_semantic_key(values, copy_method)
        return _try_native_plan_group_from_cache(
            self._order_apply_inplace_plan_group,
            self._order_apply_inplace_plan_groups,
            backend,
            (values, order, output),
            semantic_key,
            self._activate_order_apply_inplace_plan_group,
        )

    def _activate_order_apply_inplace_plan_group(self, group, temp_bytes):
        self._order_apply_inplace_plan_group = group
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak,
            self.workspace_bytes_current + temp_bytes,
        )

    def _record_order_apply_inplace_plan_group(
        self, values, order, output, copy_method, plans
    ):
        backend = self._order_apply_backend_for_method(copy_method)
        if backend is None or not plans:
            return
        semantic_key = self._order_apply_inplace_semantic_key(values, copy_method)
        self._order_apply_inplace_plan_group = _record_native_plan_group(
            self._order_apply_inplace_plan_groups,
            backend,
            (values, order, output),
            semantic_key,
            plans,
        )


class SortWorkspace(_OrderApplyWorkspaceMixin):
    """Workspace handle for native sort and order/apply paths."""

    def __init__(self, max_items=None, device=None):
        self.max_items = max_items
        self.device = device
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._radix_u32_buffers = {}
        self._vulkan_graph_u32_buffers = {}
        self._vulkan_graph_u32_execs = {}
        self._prepared_storage_sort_plan = None
        self._init_order_apply_workspace("sort")
        self._cuda_device_active = False
        self._cuda_cub_active = False
        self._vulkan_native_active = False

    def reserve(self, dtype=None, value_dtype=None, n=None):
        if n is not None and n < 0:
            raise ValueError("SortWorkspace.reserve() expects n >= 0.")
        if self.max_items is not None and n is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} sort items, exceeding max_items={self.max_items}."
            )
        # Backend buffers are allocated lazily by their concrete descriptors.
        # Keeping a reservation history here retains unused metadata on every
        # replay without reserving any additional storage.
        return self

    def clear(self):
        if self._prepared_storage_sort_plan is not None:
            self._prepared_storage_sort_plan.close()
            self._prepared_storage_sort_plan = None
        if self._cuda_device_active:
            self._clear_cuda_device_backend_workspace()
        if self._cuda_cub_active:
            self._clear_cuda_cub_backend_workspace()
        if self._vulkan_native_active:
            self._clear_vulkan_native_backend_workspace()
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._radix_u32_buffers.clear()
        self._vulkan_graph_u32_buffers.clear()
        self._vulkan_graph_u32_execs.clear()
        self._clear_order_apply_workspace()
        self._cuda_device_active = False
        self._cuda_cub_active = False
        self._vulkan_native_active = False

    def _clear_cuda_device_backend_workspace(self):
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        prog = impl.get_runtime().prog
        _call_optional_prog_method(prog, "cuda_device_radix_sort_clear_workspace")

    def _clear_cuda_cub_backend_workspace(self):
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        prog = impl.get_runtime().prog
        _call_optional_prog_method(prog, "cuda_cub_radix_sort_clear_workspace")

    def _clear_vulkan_native_backend_workspace(self):
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        prog = impl.get_runtime().prog
        _call_optional_prog_method(prog, "vulkan_radix_sort_clear_workspace")

    def _get_radix_u32_buffers(self, n, value_dtype, use_values):
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} sort items, exceeding max_items={self.max_items}."
            )
        key = (n, str(value_dtype), use_values)
        if key not in self._radix_u32_buffers:
            buffers = {
                "key_in": field(u32, shape=n),
                "key_out": field(u32, shape=n),
                "zero_prefix": field(i32, shape=n),
                "zero_count": field(i32, shape=()),
                "scanner": PrefixSumExecutor(n),
            }
            if use_values:
                buffers["value_in"] = field(value_dtype, shape=n)
                buffers["value_out"] = field(value_dtype, shape=n)
            self._radix_u32_buffers[key] = buffers
            bytes_used = 2 * n * 4 + n * 4 + 4
            if use_values:
                bytes_used += 2 * n * _dtype_nbytes(value_dtype)
            self.workspace_bytes_current += bytes_used
            self.workspace_bytes_peak = max(
                self.workspace_bytes_peak, self.workspace_bytes_current
            )
        return self._radix_u32_buffers[key]

    def _get_vulkan_graph_u32_buffers(self, n, use_values):
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} sort items, exceeding max_items={self.max_items}."
            )
        key = (n, use_values)
        if key not in self._vulkan_graph_u32_buffers:
            scan_size = _scan_workspace_size(n)
            buffers = {
                "key_in": ti_ndarray(u32, shape=n),
                "key_out": ti_ndarray(u32, shape=n),
                "scan_arr": ti_ndarray(i32, shape=scan_size),
                "zero_count": ti_ndarray(i32, shape=1),
            }
            if use_values:
                buffers["value_in"] = ti_ndarray(i32, shape=n)
                buffers["value_out"] = ti_ndarray(i32, shape=n)
            self._vulkan_graph_u32_buffers[key] = buffers
            bytes_used = 2 * n * 4 + scan_size * 4 + 4
            if use_values:
                bytes_used += 2 * n * 4
            self.workspace_bytes_current += bytes_used
            self.workspace_bytes_peak = max(
                self.workspace_bytes_peak, self.workspace_bytes_current
            )
        return self._vulkan_graph_u32_buffers[key]

    def _get_order_buffer(self, n):
        return self._get_order_apply_buffer(n)

    def _get_scalar_temp_buffer(self, dtype, n):
        return self._get_order_apply_scalar_temp_buffer(dtype, n)


def _check_sort_request(
    keys,
    values,
    stable,
    descending,
    method,
    precision,
    workspace,
    nan_policy,
):
    if not hasattr(keys, "shape") or len(keys.shape) != 1:
        raise ValueError("sort() currently expects a 1D Taichi field or ndarray.")
    if _is_opaque_raw_payload(keys):
        raise TypeError(
            "sort() keys must be scalar values; StructNdarray is supported only as a payload."
        )
    if values is not None:
        if not hasattr(values, "shape") or len(values.shape) != 1:
            raise ValueError("sort() values must be a 1D Taichi field or ndarray.")
        if values.shape[0] != keys.shape[0]:
            raise ValueError("sort() keys and values must have the same length.")
        if _is_struct_tensor_member_view(values):
            member_dtype = values.scalar_dtype
            if member_dtype not in _SORT_VALUE_DTYPES:
                raise TypeError(
                    "sort() whole vector/matrix StructNdarray member values "
                    "currently support ti.u32, ti.i32, ti.f32, ti.u64, "
                    "ti.i64, and ti.f64 lanes."
                )
    if stable is not True:
        raise NotImplementedError("Only stable sort is currently implemented.")
    if method not in _SUPPORTED_SORT_METHODS:
        raise NotImplementedError(f"sort method '{method}' is not implemented yet.")
    if descending and method not in ("auto", "cpu_native", "host_stable"):
        raise NotImplementedError(
            "descending=True is currently supported only by method='auto', "
            "method='cpu_native', and method='host_stable'."
        )
    if precision not in _SUPPORTED_SORT_PRECISIONS:
        raise NotImplementedError(f"sort precision '{precision}' is not implemented yet.")
    if nan_policy not in _SUPPORTED_NAN_POLICIES:
        raise ValueError(
            f"nan_policy must be one of {sorted(_SUPPORTED_NAN_POLICIES)}, got {nan_policy!r}."
        )
    if workspace is not None and not isinstance(workspace, SortWorkspace):
        raise TypeError("workspace must be a SortWorkspace instance or None.")
    if (
        workspace is not None
        and workspace.max_items is not None
        and keys.shape[0] > workspace.max_items
    ):
        raise ValueError(
            f"Requested {keys.shape[0]} sort items, exceeding "
            f"max_items={workspace.max_items}."
        )


def _stable_sort_order(keys_np, descending=False):
    if descending:
        # Complement reverses integer order even at the signed minimum. Float
        # negation keeps equal zeros tied and NumPy's stable sort puts NaNs last.
        keys_np = -keys_np if keys_np.dtype.kind == "f" else ~keys_np
    return np.argsort(keys_np, kind="stable")


def _host_stable_sort(keys, values=None, descending=False, nan_policy="last"):
    if nan_policy == "bitwise":
        raise NotImplementedError("nan_policy='bitwise' needs a device sortable-key path.")
    keys_np = keys.to_numpy()
    order = _stable_sort_order(keys_np, descending=descending)
    if values is None:
        keys.from_numpy(np.ascontiguousarray(keys_np[order]))
        sync()
        return

    values_np = values.to_numpy()
    keys.from_numpy(np.ascontiguousarray(keys_np[order]))
    values.from_numpy(np.ascontiguousarray(values_np[order]))
    sync()


def _host_stable_sort_by_key_parts(key_parts, values=None):
    for part in key_parts:
        if _is_opaque_raw_payload(part):
            raise TypeError(
                "sort_by_key() key parts must be scalar values; StructNdarray is supported only as a payload."
            )
    key_arrays = [part.to_numpy() for part in key_parts]
    if len(key_arrays) == 1:
        order = np.argsort(key_arrays[0], kind="stable")
    else:
        stable_tie_breaker = np.arange(key_arrays[0].shape[0])
        order = np.lexsort((stable_tie_breaker, *reversed(key_arrays)))
    for part, part_np in zip(key_parts, key_arrays):
        part.from_numpy(part_np[order])
    if values is not None:
        values_np = values.to_numpy()
        values.from_numpy(np.ascontiguousarray(values_np[order]))
    sync()


def _radix_sort_u32(keys, values=None, workspace=None):
    arch = current_cfg().arch
    if arch not in (cuda, vulkan):
        raise RuntimeError(
            "method='radix_u32' is currently supported only on CUDA/Vulkan."
        )
    if keys.dtype not in (i32, u32):
        raise TypeError("method='radix_u32' currently supports only ti.i32 and ti.u32 keys.")
    N = keys.shape[0]
    if N <= 1:
        return

    signed = 1 if keys.dtype == i32 else 0
    use_values = values is not None
    if workspace is None:
        workspace = SortWorkspace(max_items=N)
    buffers = workspace._get_radix_u32_buffers(
        N, values.dtype if use_values else u32, use_values
    )
    key_in = buffers["key_in"]
    key_out = buffers["key_out"]
    zero_prefix = buffers["zero_prefix"]
    zero_count = buffers["zero_count"]
    scanner = buffers["scanner"]
    if use_values:
        value_in = buffers["value_in"]
        value_out = buffers["value_out"]
        sort_init_value_buffer(values, value_in, N)
    else:
        value_in = key_in
        value_out = key_out

    sort_init_key_buffer_u32(keys, key_in, N, signed)
    for bit in range(32):
        sort_radix_count_zero_bits_u32(key_in, zero_prefix, N, bit)
        scanner.run(zero_prefix)
        sort_radix_store_zero_count(zero_prefix, zero_count, N)
        sort_radix_scatter_u32(
            key_in,
            key_out,
            zero_prefix,
            value_in,
            value_out,
            1 if use_values else 0,
            N,
            bit,
            zero_count,
        )
        key_in, key_out = key_out, key_in
        if use_values:
            value_in, value_out = value_out, value_in

    sort_copy_key_buffer_to_field_u32(key_in, keys, N, signed)
    if use_values:
        sort_copy_value_buffer_to_field(value_in, values, N)
    sync()


class _VulkanGraphRadixU32Executor:
    def __init__(self, n, key_dtype, use_values, buffers):
        from taichi_forge import graph  # pylint: disable=import-outside-toplevel

        self.n = n
        self.key_dtype = key_dtype
        self.use_values = use_values
        self.buffers = buffers
        self.arg_values = {
            "N": n,
            "signed": 1 if key_dtype == i32 else 0,
            "use_values": 1 if use_values else 0,
        }

        key_arg = graph.Arg(graph.ArgKind.NDARRAY, "keys", key_dtype, ndim=1)
        key_in_arg = graph.Arg(graph.ArgKind.NDARRAY, "key_in", u32, ndim=1)
        key_out_arg = graph.Arg(graph.ArgKind.NDARRAY, "key_out", u32, ndim=1)
        scan_arg = graph.Arg(graph.ArgKind.NDARRAY, "scan_arr", i32, ndim=1)
        zero_count_arg = graph.Arg(
            graph.ArgKind.NDARRAY, "zero_count", i32, ndim=1
        )
        n_arg = graph.Arg(graph.ArgKind.SCALAR, "N", i32)
        signed_arg = graph.Arg(graph.ArgKind.SCALAR, "signed", i32)

        builder = graph.GraphBuilder()
        builder.dispatch(sort_init_key_buffer_u32_ndarray, key_arg, key_in_arg, n_arg, signed_arg)
        if use_values:
            values_arg = graph.Arg(graph.ArgKind.NDARRAY, "values", i32, ndim=1)
            value_in_arg = graph.Arg(graph.ArgKind.NDARRAY, "value_in", i32, ndim=1)
            value_out_arg = graph.Arg(graph.ArgKind.NDARRAY, "value_out", i32, ndim=1)
            use_values_arg = graph.Arg(graph.ArgKind.SCALAR, "use_values", i32)
            builder.dispatch(sort_init_value_buffer_i32_ndarray, values_arg, value_in_arg, n_arg)
        else:
            value_in_arg = None
            value_out_arg = None
            use_values_arg = None

        ele_nums, ele_nums_pos, _ = _scan_layout(n)
        scan_stage_args = []
        for level in range(len(ele_nums) - 1):
            beg_name = f"scan_beg_{level}"
            end_name = f"scan_end_{level}"
            single_name = f"scan_single_{level}"
            self.arg_values[beg_name] = ele_nums_pos[level]
            self.arg_values[end_name] = ele_nums_pos[level + 1]
            self.arg_values[single_name] = 1 if level == len(ele_nums) - 2 else 0
            scan_stage_args.append(
                (
                    graph.Arg(graph.ArgKind.SCALAR, beg_name, i32),
                    graph.Arg(graph.ArgKind.SCALAR, end_name, i32),
                    graph.Arg(graph.ArgKind.SCALAR, single_name, i32),
                )
            )

        key_read_arg = key_in_arg
        key_write_arg = key_out_arg
        value_read_arg = value_in_arg
        value_write_arg = value_out_arg
        for bit in range(32):
            bit_name = f"bit_{bit}"
            self.arg_values[bit_name] = bit
            bit_arg = graph.Arg(graph.ArgKind.SCALAR, bit_name, i32)
            builder.dispatch(
                sort_radix_count_zero_bits_u32_ndarray,
                key_read_arg,
                scan_arg,
                n_arg,
                bit_arg,
            )
            for beg_arg, end_arg, single_arg in scan_stage_args:
                builder.dispatch(
                    scan_add_inclusive_ndarray,
                    scan_arg,
                    beg_arg,
                    end_arg,
                    single_arg,
                )
            for level in range(len(ele_nums) - 3, -1, -1):
                beg_arg, end_arg, _ = scan_stage_args[level]
                builder.dispatch(uniform_add_ndarray, scan_arg, beg_arg, end_arg)
            builder.dispatch(
                sort_radix_store_zero_count_ndarray,
                scan_arg,
                zero_count_arg,
                n_arg,
            )
            if use_values:
                builder.dispatch(
                    sort_radix_scatter_u32_i32_ndarray,
                    key_read_arg,
                    key_write_arg,
                    scan_arg,
                    value_read_arg,
                    value_write_arg,
                    use_values_arg,
                    n_arg,
                    bit_arg,
                    zero_count_arg,
                )
            else:
                builder.dispatch(
                    sort_radix_scatter_keys_u32_ndarray,
                    key_read_arg,
                    key_write_arg,
                    scan_arg,
                    n_arg,
                    bit_arg,
                    zero_count_arg,
                )
            key_read_arg, key_write_arg = key_write_arg, key_read_arg
            if use_values:
                value_read_arg, value_write_arg = value_write_arg, value_read_arg

        builder.dispatch(
            sort_copy_key_buffer_to_ndarray_u32,
            key_read_arg,
            key_arg,
            n_arg,
            signed_arg,
        )
        if use_values:
            builder.dispatch(
                sort_copy_value_buffer_to_i32_ndarray,
                value_read_arg,
                values_arg,
                n_arg,
            )
        self.graph = builder.compile()

    def run(self, keys, values=None):
        args = {
            "keys": keys,
            "key_in": self.buffers["key_in"],
            "key_out": self.buffers["key_out"],
            "scan_arr": self.buffers["scan_arr"],
            "zero_count": self.buffers["zero_count"],
            **self.arg_values,
        }
        if self.use_values:
            args["values"] = values
            args["value_in"] = self.buffers["value_in"]
            args["value_out"] = self.buffers["value_out"]
        self.graph.run(args)
        sync()


def _vulkan_graph_radix_sort_u32(keys, values=None, workspace=None):
    arch = current_cfg().arch
    if arch != vulkan:
        raise RuntimeError("method='vulkan_graph_radix_u32' is supported only on Vulkan.")
    if not isinstance(keys, Ndarray):
        raise NotImplementedError(
            "method='vulkan_graph_radix_u32' currently supports only ti.ndarray keys."
        )
    if keys.dtype not in (i32, u32):
        raise TypeError(
            "method='vulkan_graph_radix_u32' currently supports only ti.i32 and ti.u32 keys."
        )
    use_values = values is not None
    if use_values:
        if not isinstance(values, Ndarray):
            raise NotImplementedError(
                "method='vulkan_graph_radix_u32' currently supports only ti.ndarray values."
            )
        if values.dtype != i32:
            raise TypeError(
                "method='vulkan_graph_radix_u32' currently supports only ti.i32 values."
            )
    n = keys.shape[0]
    if n <= 1:
        return
    if workspace is None:
        workspace = SortWorkspace(max_items=n)
    buffers = workspace._get_vulkan_graph_u32_buffers(n, use_values)
    cache_key = (n, str(keys.dtype), use_values)
    executor = workspace._vulkan_graph_u32_execs.get(cache_key)
    if executor is None:
        executor = _VulkanGraphRadixU32Executor(n, keys.dtype, use_values, buffers)
        workspace._vulkan_graph_u32_execs[cache_key] = executor
    executor.run(keys, values)


def _vulkan_native_radix_sort_u32(
    keys, values=None, workspace=None, nan_policy="last"
):
    arch = current_cfg().arch
    if arch != vulkan:
        raise RuntimeError("method='vulkan_native_radix_u32' is supported only on Vulkan.")
    if not isinstance(keys, Ndarray):
        raise NotImplementedError(
            "method='vulkan_native_radix_u32' currently supports only ti.ndarray keys."
        )
    if keys.dtype not in _SORT_KEY_DTYPES:
        raise TypeError(
            "method='vulkan_native_radix_u32' currently supports ti.u32, "
            "ti.i32, ti.f32, ti.u64, ti.i64, and ti.f64 keys."
        )
    if nan_policy != "last" and keys.dtype in (f32, f64):
        raise NotImplementedError(
            "method='vulkan_native_radix_u32' currently supports floating-point "
            "keys only with nan_policy='last'."
        )
    use_values = values is not None
    if use_values:
        if not isinstance(values, Ndarray):
            raise NotImplementedError(
                "method='vulkan_native_radix_u32' currently supports only ti.ndarray values."
            )
        if not _supports_opaque_raw_payload(values, _SORT_VALUE_DTYPES):
            raise TypeError(
                "method='vulkan_native_radix_u32' currently supports ti.u32, "
                "ti.i32, ti.f32, ti.u64, ti.i64, ti.f64, and StructNdarray values."
            )
    if keys.shape[0] <= 1:
        return

    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "vulkan_radix_sort_available"):
        raise RuntimeError("method='vulkan_native_radix_u32' requires Vulkan sort support.")
    key_type = _SORT_KEY_TYPE[keys.dtype]
    value_type = (
        _raw_payload_value_type(values, _SORT_VALUE_TYPE, "sort()")
        if values is not None
        else 0
    )
    temp_bytes = (
        _prog_method(prog, "vulkan_radix_sort_u32_ndarray")(
            keys.arr, values.arr, key_type, value_type
        )
        if values is not None
        else _prog_method(prog, "vulkan_radix_sort_u32_keys_ndarray")(
            keys.arr, key_type
        )
    )
    if workspace is not None:
        workspace._vulkan_native_active = True
        workspace.workspace_bytes_current = max(
            workspace.workspace_bytes_current, temp_bytes
        )
        workspace.workspace_bytes_peak = max(
            workspace.workspace_bytes_peak, workspace.workspace_bytes_current
        )


def _cpu_native_stable_sort(keys, values=None, workspace=None, descending=False, nan_policy="last"):
    arch = current_cfg().arch
    if arch not in (x64, arm64):
        raise RuntimeError("method='cpu_native' is supported only on CPU backends.")
    if not isinstance(keys, Ndarray):
        raise NotImplementedError(
            "method='cpu_native' currently supports only 1D ti.ndarray keys."
        )
    if values is not None and not isinstance(values, Ndarray):
        raise NotImplementedError(
            "method='cpu_native' currently supports only ti.ndarray payloads."
        )
    if keys.dtype not in _SORT_KEY_DTYPES:
        raise TypeError(
            "method='cpu_native' currently supports ti.u32, ti.i32, ti.f32, "
            "ti.u64, ti.i64, and ti.f64 keys."
        )
    if values is not None and not _supports_opaque_raw_payload(values, _SORT_VALUE_DTYPES):
        raise TypeError(
            "method='cpu_native' currently supports ti.u32, ti.i32, ti.f32, "
            "ti.u64, ti.i64, ti.f64, and StructNdarray values."
        )
    if keys.shape[0] <= 1:
        return

    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cpu_stable_sort_available"):
        raise RuntimeError("method='cpu_native' requires CPU sort support.")
    key_type = _SORT_KEY_TYPE[keys.dtype]
    value_type = (
        _raw_payload_value_type(values, _SORT_VALUE_TYPE, "sort()")
        if values is not None
        else 0
    )
    nan_policy_id = {"last": 0, "bitwise": 1}[nan_policy]
    temp_bytes = (
        _prog_method(prog, "cpu_stable_sort_ndarray")(
            keys.arr, values.arr, key_type, value_type, descending, nan_policy_id
        )
        if values is not None
        else _prog_method(prog, "cpu_stable_sort_keys_ndarray")(
            keys.arr, key_type, descending, nan_policy_id
        )
    )
    if workspace is not None:
        workspace.workspace_bytes_current = max(
            workspace.workspace_bytes_current, temp_bytes
        )
        workspace.workspace_bytes_peak = max(
            workspace.workspace_bytes_peak, workspace.workspace_bytes_current
        )


def _cuda_device_sort_native(
    keys,
    values=None,
    workspace=None,
    nan_policy="last",
):
    if current_cfg().arch != cuda:
        raise RuntimeError("method='cuda_device' is supported only on CUDA.")
    if not isinstance(keys, Ndarray):
        raise NotImplementedError(
            "method='cuda_device' currently supports only 1D ti.ndarray keys."
        )
    if values is not None and not isinstance(values, Ndarray):
        raise NotImplementedError(
            "method='cuda_device' currently supports only ti.ndarray payloads."
        )
    if keys.dtype not in _SORT_KEY_DTYPES:
        raise TypeError(
            "method='cuda_device' supports ti.u32, ti.i32, ti.f32, ti.u64, "
            "ti.i64, and ti.f64 keys."
        )
    if values is not None and not _supports_opaque_raw_payload(
        values, _SORT_VALUE_DTYPES
    ):
        raise TypeError(
            "method='cuda_device' supports scalar numeric and "
            "StructNdarray payloads."
        )
    if keys.shape[0] <= 1:
        return
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cuda_device_radix_sort_available"):
        raise RuntimeError(
            "method='cuda_device' requires the CUDA Driver stable-sort provider."
        )
    key_type = _SORT_KEY_TYPE[keys.dtype]
    value_type = (
        _raw_payload_value_type(values, _SORT_VALUE_TYPE, "sort()")
        if values is not None
        else 0
    )
    nan_policy_id = {"last": 0, "bitwise": 1}[nan_policy]
    temp_bytes = (
        _prog_method(prog, "cuda_device_radix_sort_ndarray")(
            keys.arr, values.arr, key_type, value_type, nan_policy_id
        )
        if values is not None
        else _prog_method(prog, "cuda_device_radix_sort_keys_ndarray")(
            keys.arr, key_type, nan_policy_id
        )
    )
    if workspace is not None:
        workspace._cuda_device_active = True
        workspace.workspace_bytes_current = max(
            workspace.workspace_bytes_current, temp_bytes
        )
        workspace.workspace_bytes_peak = max(
            workspace.workspace_bytes_peak, workspace.workspace_bytes_current
        )


def _cuda_cub_sort_native(
    keys,
    values=None,
    workspace=None,
    method="cuda_cub_native",
    nan_policy="last",
):
    arch = current_cfg().arch
    if arch != cuda:
        raise RuntimeError(f"method='{method}' is supported only on CUDA.")
    if not isinstance(keys, Ndarray):
        raise NotImplementedError(
            f"method='{method}' currently supports only 1D ti.ndarray keys."
        )
    if values is not None and not isinstance(values, Ndarray):
        raise NotImplementedError(
            f"method='{method}' currently supports only ti.ndarray payloads."
        )
    if keys.dtype not in _SORT_KEY_DTYPES:
        raise TypeError(
            f"method='{method}' currently supports ti.u32, ti.i32, ti.f32, "
            "ti.u64, ti.i64, and ti.f64 keys."
        )
    if values is not None and not _supports_opaque_raw_payload(values, _SORT_VALUE_DTYPES):
        raise TypeError(
            f"method='{method}' currently supports ti.u32, ti.i32, ti.f32, "
            "ti.u64, ti.i64, ti.f64, and StructNdarray values."
        )
    if method == "cuda_cub_split32" and keys.dtype not in (u64, i64, f64):
        raise TypeError(
            "method='cuda_cub_split32' supports only ti.u64, ti.i64, and ti.f64 keys."
        )
    if keys.shape[0] <= 1:
        return
    # Keep the implementation tied to Program instead of adding Python-side
    # per-pass behavior. `impl.get_runtime()` is imported lazily to avoid
    # expanding the algorithms module's public surface.
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cuda_cub_radix_sort_available"):
        raise RuntimeError(
            f"method='{method}' requires a reference-enabled developer build, "
            "an explicitly configured CUDART, and a compatible NVIDIA driver. "
            "Standard runtime wheels intentionally omit this deprecated "
            "Toolkit reference provider."
        )
    key_type = _SORT_KEY_TYPE[keys.dtype]
    value_type = (
        _raw_payload_value_type(values, _SORT_VALUE_TYPE, "sort()")
        if values is not None
        else 0
    )
    mode = 1 if method == "cuda_cub_split32" else 0
    nan_policy_id = {"last": 0, "bitwise": 1}[nan_policy]
    temp_bytes = (
        _prog_method(prog, "cuda_cub_radix_sort_ndarray")(
            keys.arr, values.arr, key_type, value_type, mode, nan_policy_id
        )
        if values is not None
        else _prog_method(prog, "cuda_cub_radix_sort_keys_ndarray")(
            keys.arr, key_type, mode, nan_policy_id
        )
    )
    if workspace is not None:
        workspace._cuda_cub_active = True
        workspace.workspace_bytes_current = max(
            workspace.workspace_bytes_current, temp_bytes
        )
        workspace.workspace_bytes_peak = max(
            workspace.workspace_bytes_peak, workspace.workspace_bytes_current
        )


def _member_sort_backend_method(method):
    arch = current_cfg().arch
    if method == "cpu_native" or (method == "auto" and arch in (x64, arm64)):
        return "cpu_native", "cpu_native"
    if method == "cuda_device" or (method == "auto" and arch == cuda):
        return "cuda_device", "cuda_device"
    if method in _CUDA_CUB_SORT_METHODS:
        return method, "cuda_device"
    if method in ("vulkan_native_radix_u32", "vulkan_radix_u32") or (
        method == "auto" and arch == vulkan
    ):
        return "vulkan_native_radix_u32", "vulkan_native"
    raise RuntimeError(
        "sort() whole tensor member native path is available only on CPU, CUDA, "
        "or Vulkan native ndarray backends."
    )


def _prepare_identity_order(workspace, n):
    order = workspace._get_order_buffer(n)
    fill_i32_arange_ndarray(order, n)
    return order


def _prepare_order_apply_pair(workspace, n):
    order_in, order_out = workspace._get_order_buffers(n)
    return order_in, order_out


def _apply_order_to_tensor_member_values(
    values,
    order,
    output,
    *,
    copy_method,
    workspace,
    use_temp,
):
    if not use_temp:
        copy_workspace = None
        if hasattr(workspace, "_get_order_apply_indexed_copy_workspace"):
            copy_workspace = workspace._get_order_apply_indexed_copy_workspace(
                values.shape[0]
            )
        experimental_gather(
            values,
            order,
            output,
            method=copy_method,
            workspace=copy_workspace,
        )
        if hasattr(workspace, "_record_order_apply_child_workspace"):
            workspace._record_order_apply_child_workspace(copy_workspace)
        return
    if not hasattr(workspace, "_get_scalar_temp_buffer"):
        raise RuntimeError("tensor member order apply requires scalar temp buffers.")
    if hasattr(workspace, "_try_order_apply_inplace_plan_group"):
        if workspace._try_order_apply_inplace_plan_group(
            values, order, output, copy_method
        ):
            return
    copy_workspace = None
    transform_workspace = None
    if hasattr(workspace, "_get_order_apply_indexed_copy_workspace"):
        copy_workspace = workspace._get_order_apply_indexed_copy_workspace(
            values.shape[0]
        )
    if hasattr(workspace, "_get_order_apply_transform_workspace"):
        transform_workspace = workspace._get_order_apply_transform_workspace(
            values.shape[0]
        )
    component_plans = []
    for value_component, output_component in zip(
        _struct_tensor_member_components(values),
        _struct_tensor_member_components(output),
    ):
        temp = workspace._get_scalar_temp_buffer(value_component.dtype, values.shape[0])
        experimental_gather(
            value_component,
            order,
            temp,
            method=copy_method,
            workspace=copy_workspace,
        )
        if copy_workspace is not None and copy_workspace._native_indexed_copy_plan:
            component_plans.append(copy_workspace._native_indexed_copy_plan)
        experimental_transform(
            temp,
            output_component,
            scale=1,
            bias=0,
            method=copy_method,
            workspace=transform_workspace,
        )
        if transform_workspace is not None and transform_workspace._native_transform_plan:
            component_plans.append(transform_workspace._native_transform_plan)
    if hasattr(workspace, "_record_order_apply_child_workspace"):
        workspace._record_order_apply_child_workspace(copy_workspace)
        workspace._record_order_apply_child_workspace(transform_workspace)
    if hasattr(workspace, "_record_order_apply_inplace_plan_group"):
        expected_plans = 2 * int(np.prod(values.element_shape, dtype=np.int64))
        if len(component_plans) == expected_plans:
            workspace._record_order_apply_inplace_plan_group(
                values, order, output, copy_method, component_plans
            )


def _apply_order_to_values(
    values,
    order,
    output,
    *,
    copy_method,
    workspace,
    use_temp,
):
    if _is_struct_tensor_member_view(values) or _is_struct_tensor_member_view(output):
        _apply_order_to_tensor_member_values(
            values,
            order,
            output,
            copy_method=copy_method,
            workspace=workspace,
            use_temp=use_temp,
        )
        return
    if use_temp and (type(values) in (VectorNdarray, MatrixNdarray)
                     or (type(values) is ScalarNdarray and values.dtype in (f32, f64))):
        # Move complete records, including NaN payloads and signed zero. The
        # identity gather copies back through the same capture-safe native
        # path, without a host synchronization or one launch per component.
        temp = (workspace._get_scalar_temp_buffer(values.dtype, values.shape[0])
                if type(values) is ScalarNdarray else workspace._get_order_apply_tensor_temp_buffer(values))
        identity = workspace._get_order_apply_identity_buffer(values.shape[0])
        copy_workspace = workspace._get_order_apply_indexed_copy_workspace(values.shape[0])
        experimental_gather(values, order, temp, method=copy_method, workspace=copy_workspace)
        experimental_gather(temp, identity, output, method=copy_method, workspace=copy_workspace)
        workspace._record_order_apply_child_workspace(copy_workspace)
        return
    if use_temp:
        if _is_opaque_raw_payload(values) or _is_opaque_raw_payload(output):
            raise RuntimeError(
                "in-place order apply for whole StructNdarray payloads needs a "
                "dedicated raw-payload staging buffer."
            )
        if not hasattr(workspace, "_get_scalar_temp_buffer"):
            raise RuntimeError("in-place order apply requires a scalar temp buffer.")
        temp = workspace._get_scalar_temp_buffer(values.dtype, values.shape[0])
        copy_workspace = None
        transform_workspace = None
        if hasattr(workspace, "_get_order_apply_indexed_copy_workspace"):
            copy_workspace = workspace._get_order_apply_indexed_copy_workspace(
                values.shape[0]
            )
        if hasattr(workspace, "_get_order_apply_transform_workspace"):
            transform_workspace = workspace._get_order_apply_transform_workspace(
                values.shape[0]
            )
        experimental_gather(
            values,
            order,
            temp,
            method=copy_method,
            workspace=copy_workspace,
        )
        experimental_transform(
            temp,
            output,
            scale=1,
            bias=0,
            method=copy_method,
            workspace=transform_workspace,
        )
        if hasattr(workspace, "_record_order_apply_child_workspace"):
            workspace._record_order_apply_child_workspace(copy_workspace)
            workspace._record_order_apply_child_workspace(transform_workspace)
        return
    copy_workspace = None
    if hasattr(workspace, "_get_order_apply_indexed_copy_workspace"):
        copy_workspace = workspace._get_order_apply_indexed_copy_workspace(
            values.shape[0]
        )
    experimental_gather(
        values,
        order,
        output,
        method=copy_method,
        workspace=copy_workspace,
    )
    if hasattr(workspace, "_record_order_apply_child_workspace"):
        workspace._record_order_apply_child_workspace(copy_workspace)


def _native_sort_tensor_member_values(
    keys,
    values,
    *,
    method,
    workspace,
    descending,
    nan_policy,
):
    if descending and method not in ("auto", "cpu_native"):
        raise NotImplementedError(
            "sort() descending whole tensor member values are currently "
            "supported only by method='cpu_native' or method='auto' on CPU."
        )
    if workspace is None:
        workspace = SortWorkspace(max_items=keys.shape[0])
    n = keys.shape[0]
    if n <= 1:
        return workspace

    sort_method, copy_method = _member_sort_backend_method(method)
    order = _prepare_identity_order(workspace, n)
    sort(
        keys,
        order,
        stable=True,
        descending=descending,
        method=sort_method,
        workspace=workspace,
        nan_policy=nan_policy,
    )

    _apply_order_to_values(
        values,
        order,
        values,
        copy_method=copy_method,
        workspace=workspace,
        use_temp=True,
    )
    return workspace


def _prepared_storage_sort_capability(method, descending, nan_policy):
    arch = current_cfg().arch
    if descending:
        return None
    if arch in (x64, arm64) and method in ("auto", "cpu_native") and nan_policy == "last":
        return "cpu_stable_sort_available"
    if arch == cuda and method in ("auto", "cuda_device"):
        return "cuda_device_radix_sort_available"
    if arch == vulkan and method in ("auto", "vulkan_native_radix_u32") and nan_policy == "last":
        return "vulkan_radix_sort_available"
    return None


def _prepared_storage_sort_pair(keys, values):
    return (
        isinstance(keys, ScalarNdarray) and isinstance(values, ScalarField)
        or isinstance(keys, ScalarField) and isinstance(values, ScalarNdarray)
        or isinstance(keys, ScalarField) and isinstance(values, MatrixField)
    )


def _native_prepared_sort_supported(keys, values, *, method, descending, nan_policy):
    """Qualify mixed scalar and tensor Field records without executing a sort."""
    capability = _prepared_storage_sort_capability(method, descending, nan_policy)
    if capability is None or not _prepared_storage_sort_pair(keys, values):
        return False
    if keys.dtype not in _SORT_KEY_DTYPES or values.dtype not in _SORT_VALUE_DTYPES:
        return False
    descriptions = tuple(describe_storage(a, access="readwrite") for a in (keys, values))
    if not all(
        description.supported
        and len(description.descriptor.index_shape) == 1
        and all(description.properties[key] for key in ("compact_contiguous", "ndarray_abi_compatible", "aligned"))
        for description in descriptions
    ):
        return False
    key, value = (description.descriptor for description in descriptions)
    return (
        not key.element_shape
        and tuple(key.index_shape) == tuple(value.index_shape)
        and _prog_available(get_runtime().prog, capability)
    )


def _try_native_prepared_storage_sort(keys, values, *, method, workspace, descending, nan_policy):
    if not _prepared_storage_sort_pair(keys, values):
        return False
    if _prepared_storage_sort_capability(method, descending, nan_policy) is None:
        return False
    plan = None if workspace is None else workspace._prepared_storage_sort_plan
    if not (
        plan is not None
        and plan._command is not None
        and plan._program is get_runtime().prog
        and plan._owners[0] is keys
        and plan._owners[1] is values
        and plan._description["nan_policy"] == nan_policy
    ):
        if not _native_prepared_sort_supported(
            keys, values, method=method, descending=descending, nan_policy=nan_policy
        ):
            return False
        from taichi_forge.algorithms._prepared._prepared_primitive import PreparedSortPlan

        replacement = PreparedSortPlan(keys, values, nan_policy=nan_policy)
        if plan is not None:
            plan.close()
        plan = replacement
        if workspace is not None:
            # Retain only the current bindings. Rebinding replaces this plan;
            # clearing the workspace releases its owners and storage lease.
            workspace._prepared_storage_sort_plan = plan
    plan.run()
    if workspace is not None:
        if current_cfg().arch == cuda:
            workspace._cuda_device_active = True
        elif current_cfg().arch == vulkan:
            workspace._vulkan_native_active = True
        workspace.workspace_bytes_current = max(workspace.workspace_bytes_current, plan._workspace_bytes)
        workspace.workspace_bytes_peak = max(workspace.workspace_bytes_peak, workspace.workspace_bytes_current)
    return True


def _try_native_dense_field_sort(
    keys,
    values,
    *,
    method,
    workspace,
    descending,
    nan_policy,
):
    key_view = _primitive_view(keys)
    value_view = _primitive_view(values) if values is not None else None
    if key_view is None or not key_view.is_dense_field:
        return False
    if values is not None and (value_view is None or not value_view.is_dense_field):
        return False
    key_type = _SORT_KEY_TYPE.get(keys.dtype)
    if key_type is None:
        return False
    value_type = 0
    if values is not None:
        value_type = _SORT_VALUE_TYPE.get(values.dtype)
        if value_type is None:
            return False
    key_size = _dtype_nbytes(keys.dtype)
    if key_view.stride != key_size:
        return False
    if values is not None and value_view.stride != _dtype_nbytes(values.dtype):
        return False
    n = key_view.num_elements
    if values is not None and value_view.num_elements != n:
        return False
    if n <= 1:
        return True

    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    arch = current_cfg().arch
    temp_bytes = None
    if arch in (x64, arm64) and method in ("auto", "cpu_native"):
        if not _prog_available(prog, "cpu_stable_sort_available"):
            return False
        if values is None:
            method_obj = _prog_method(prog, "cpu_stable_sort_keys_dense_field")
            call_args = (key_view.snode, key_type, n, descending, {"last": 0, "bitwise": 1}[nan_policy])
        else:
            method_obj = _prog_method(prog, "cpu_stable_sort_dense_field")
            call_args = (
                key_view.snode,
                value_view.snode,
                key_type,
                value_type,
                n,
                descending,
                {"last": 0, "bitwise": 1}[nan_policy],
            )
        if method_obj is None:
            return False
        temp_bytes = method_obj(*call_args)
    elif arch == cuda and method in ("auto", "cuda_device"):
        if descending:
            return False
        if not _prog_available(prog, "cuda_device_radix_sort_available"):
            return False
        if values is None:
            method_obj = _prog_method(
                prog, "cuda_device_radix_sort_keys_dense_field"
            )
            call_args = (
                key_view.snode,
                key_type,
                n,
                {"last": 0, "bitwise": 1}[nan_policy],
            )
        else:
            method_obj = _prog_method(prog, "cuda_device_radix_sort_dense_field")
            call_args = (
                key_view.snode,
                value_view.snode,
                key_type,
                value_type,
                n,
                {"last": 0, "bitwise": 1}[nan_policy],
            )
        if method_obj is None:
            return False
        temp_bytes = method_obj(*call_args)
    elif arch == cuda and method in _CUDA_CUB_SORT_METHODS:
        if descending:
            return False
        if not _prog_available(prog, "cuda_cub_radix_sort_available"):
            return False
        if values is None:
            method_obj = _prog_method(
                prog, "cuda_cub_radix_sort_keys_dense_field"
            )
            call_args = (
                key_view.snode,
                key_type,
                n,
                1 if method == "cuda_cub_split32" else 0,
                {"last": 0, "bitwise": 1}[nan_policy],
            )
        else:
            method_obj = _prog_method(prog, "cuda_cub_radix_sort_dense_field")
            call_args = (
                key_view.snode,
                value_view.snode,
                key_type,
                value_type,
                n,
                1 if method == "cuda_cub_split32" else 0,
                {"last": 0, "bitwise": 1}[nan_policy],
            )
        if method_obj is None:
            return False
        temp_bytes = method_obj(*call_args)
    elif arch == vulkan and method in (
        "auto",
        "vulkan_native_radix_u32",
        "vulkan_radix_u32",
    ):
        if descending:
            return False
        if nan_policy != "last" and keys.dtype in (f32, f64):
            return False

        if not _prog_available(prog, "vulkan_radix_sort_available"):
            return False
        if values is None:
            method_obj = _prog_method(prog, "vulkan_radix_sort_u32_keys_dense_field")
            call_args = (key_view.snode, key_type, n)
        else:
            method_obj = _prog_method(prog, "vulkan_radix_sort_u32_dense_field")
            call_args = (key_view.snode, value_view.snode, key_type, value_type, n)
        if method_obj is None:
            return False
        temp_bytes = method_obj(*call_args)
    else:
        return False
    if workspace is not None:
        if arch == cuda:
            if method in ("auto", "cuda_device"):
                workspace._cuda_device_active = True
            else:
                workspace._cuda_cub_active = True
        elif arch == vulkan:
            workspace._vulkan_native_active = True
        workspace.workspace_bytes_current = max(
            workspace.workspace_bytes_current, temp_bytes
        )
        workspace.workspace_bytes_peak = max(
            workspace.workspace_bytes_peak, workspace.workspace_bytes_current
        )
    return True


def _can_native_sort_by_key_parts(parts, values):
    if not all(isinstance(part, Ndarray) and part.dtype in _SORT_KEY_DTYPES for part in parts):
        return False
    if values is None:
        return True
    if _is_opaque_raw_payload(values):
        return False
    if _is_struct_tensor_member_view(values):
        return values.scalar_dtype in _SORT_VALUE_DTYPES
    if _is_struct_scalar_member_view(values):
        return values.dtype in _SORT_VALUE_DTYPES
    return isinstance(values, Ndarray) and values.dtype in _SORT_VALUE_DTYPES


def _native_stable_sort_by_key_parts(parts, values, *, method, workspace):
    if not _can_native_sort_by_key_parts(parts, values):
        return None
    if workspace is None:
        workspace = SortWorkspace(max_items=parts[0].shape[0])
    n = parts[0].shape[0]
    workspace.reserve(n=n)
    if n <= 1:
        return workspace
    sort_method, copy_method = _member_sort_backend_method(method)
    apply_targets = list(parts)
    if values is not None:
        apply_targets.append(values)
    for current_key in reversed(parts):
        order = _prepare_identity_order(workspace, n)
        sort(
            current_key,
            order,
            stable=True,
            method=sort_method,
            workspace=workspace,
        )
        for target in apply_targets:
            if target is current_key:
                continue
            _apply_order_to_values(
                target,
                order,
                target,
                copy_method=copy_method,
                workspace=workspace,
                use_temp=True,
            )
    return workspace


def _device_descending_sort_supported(keys, values, nan_policy, *, for_export=False):
    arch = current_cfg().arch
    if nan_policy != "last" or (arch not in (cuda, vulkan) and not (for_export and arch in (x64, arm64))):
        return False
    if type(keys) is not ScalarNdarray or keys.dtype not in (i32, u32):
        return False
    if values is not None and (
        type(values) is not ScalarNdarray or values.dtype not in _SORT_VALUE_DTYPES or keys.arr is values.arr
    ):
        return False
    # Below the measured crossover, staging and starting the radix pipeline
    # cost more than the short host sort. Keep small first uses lightweight.
    if not for_export and keys.shape[0] < (16384 if arch == cuda else 8192):
        return False
    if arch in (x64, arm64):
        return _prog_available(get_runtime().prog, "cpu_stable_sort_available")
    capability = "cuda_device_radix_sort_available" if arch == cuda else "vulkan_radix_sort_available"
    return _prog_available(get_runtime().prog, capability)


def _auto_sort(keys, values=None, workspace=None, nan_policy="last", descending=False):
    arch = current_cfg().arch

    if _is_struct_tensor_member_view(values):
        if descending and arch not in (x64, arm64):
            _host_stable_sort(
                keys, values, descending=True, nan_policy=nan_policy
            )
            return
        _native_sort_tensor_member_values(
            keys,
            values,
            method="auto",
            workspace=workspace,
            descending=descending,
            nan_policy=nan_policy,
        )
        return

    if _try_native_dense_field_sort(
        keys,
        values,
        method="auto",
        workspace=workspace,
        descending=descending,
        nan_policy=nan_policy,
    ):
        return

    if (
        arch in (x64, arm64)
        and isinstance(keys, Ndarray)
        and (values is None or isinstance(values, Ndarray))
        and keys.dtype in _SORT_KEY_DTYPES
        and (values is None or _supports_opaque_raw_payload(values, _SORT_VALUE_DTYPES))
    ):
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        prog = impl.get_runtime().prog
        if _prog_available(prog, "cpu_stable_sort_available"):
            _cpu_native_stable_sort(
                keys,
                values,
                workspace=workspace,
                descending=descending,
                nan_policy=nan_policy,
            )
            return

    if descending:
        if _device_descending_sort_supported(keys, values, nan_policy):
            # Complement reverses integer order including both extrema. Sort
            # private keys so equal-key payloads retain their original order.
            encoded = ScalarNdarray._private_scratch_storage(keys.dtype, keys.shape)
            complement_sort_keys(keys, encoded)
            sort_native = _cuda_device_sort_native if arch == cuda else _vulkan_native_radix_sort_u32
            sort_native(encoded, values, workspace=workspace)
            complement_sort_keys(encoded, keys)
            return
        _host_stable_sort(keys, values, descending=True, nan_policy=nan_policy)
        return

    if (
        arch == cuda
        and isinstance(keys, Ndarray)
        and (values is None or isinstance(values, Ndarray))
        and keys.dtype in _SORT_KEY_DTYPES
        and (values is None or _supports_opaque_raw_payload(values, _SORT_VALUE_DTYPES))
    ):
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        prog = impl.get_runtime().prog
        if _prog_available(prog, "cuda_device_radix_sort_available"):
            _cuda_device_sort_native(
                keys,
                values,
                workspace=workspace,
                nan_policy=nan_policy,
            )
            return

    if (
        arch == vulkan
        and isinstance(keys, Ndarray)
        and (values is None or isinstance(values, Ndarray))
        and keys.dtype in _SORT_KEY_DTYPES
        and (values is None or _supports_opaque_raw_payload(values, _SORT_VALUE_DTYPES))
        and nan_policy == "last"
    ):
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        prog = impl.get_runtime().prog
        if _prog_available(prog, "vulkan_radix_sort_available"):
            _vulkan_native_radix_sort_u32(
                keys, values, workspace=workspace, nan_policy=nan_policy
            )
            return

    _host_stable_sort(keys, values, nan_policy=nan_policy)


def sort(
    keys,
    values=None,
    *,
    stable=True,
    descending=False,
    method="auto",
    precision="exact",
    workspace=None,
    nan_policy="last",
):
    """Sort keys, optionally carrying a value payload.

    This is a Taichi Forge extension. `auto` selects the native CPU stable sort,
    CUDA Driver stable radix fallback on CUDA when available, the native
    Vulkan radix8 path for supported dense key dtypes on Vulkan. CPU/CUDA/Vulkan
    also accept compact scalar Field/ndarray pairs in either direction and scalar
    Field keys with packed vector/matrix Field payloads. These share prepared
    native storage and preserve complete payload records without host readback. Other
    supported storage and order combinations fall back to a host stable sort.
    Use ``method="legacy"`` for the original
    odd-even merge implementation.
    """

    _warn_cuda_toolkit_reference_method(method)
    reject_unsupported_automatic_ad("sort")
    _check_sort_request(
        keys, values, stable, descending, method, precision, workspace, nan_policy
    )
    if _try_native_prepared_storage_sort(
        keys, values, method=method, workspace=workspace, descending=descending, nan_policy=nan_policy
    ):
        return
    if method == "auto":
        _auto_sort(
            keys,
            values,
            workspace=workspace,
            nan_policy=nan_policy,
            descending=descending,
        )
    elif method == "host_stable":
        _host_stable_sort(keys, values, descending=descending, nan_policy=nan_policy)
    elif _is_struct_tensor_member_view(values):
        _native_sort_tensor_member_values(
            keys,
            values,
            method=method,
            workspace=workspace,
            descending=descending,
            nan_policy=nan_policy,
        )
    elif method == "cpu_native":
        if _try_native_dense_field_sort(
            keys,
            values,
            method=method,
            workspace=workspace,
            descending=descending,
            nan_policy=nan_policy,
        ):
            return
        _cpu_native_stable_sort(
            keys,
            values,
            workspace=workspace,
            descending=descending,
            nan_policy=nan_policy,
        )
    elif method == "legacy":
        if _is_opaque_raw_payload(values):
            raise TypeError("method='legacy' does not support StructNdarray payloads.")
        _parallel_sort_legacy(keys, values)
    elif method in ("radix_u32", "vulkan_radix_u32"):
        if _is_opaque_raw_payload(values):
            raise TypeError(f"method='{method}' does not support StructNdarray payloads.")
        _radix_sort_u32(keys, values, workspace=workspace)
    elif method == "vulkan_graph_radix_u32":
        _vulkan_graph_radix_sort_u32(keys, values, workspace=workspace)
    elif method == "vulkan_native_radix_u32":
        if _try_native_dense_field_sort(
            keys,
            values,
            method=method,
            workspace=workspace,
            descending=descending,
            nan_policy=nan_policy,
        ):
            return
        _vulkan_native_radix_sort_u32(
            keys, values, workspace=workspace, nan_policy=nan_policy
        )
    elif method == "cuda_device":
        if _try_native_dense_field_sort(
            keys,
            values,
            method=method,
            workspace=workspace,
            descending=descending,
            nan_policy=nan_policy,
        ):
            return
        _cuda_device_sort_native(
            keys, values, workspace=workspace, nan_policy=nan_policy
        )
    elif method in _CUDA_CUB_SORT_METHODS:
        if _try_native_dense_field_sort(
            keys,
            values,
            method=method,
            workspace=workspace,
            descending=descending,
            nan_policy=nan_policy,
        ):
            return
        _cuda_cub_sort_native(
            keys, values, workspace=workspace, method=method, nan_policy=nan_policy
        )
    else:
        _host_stable_sort(keys, values, descending=descending, nan_policy=nan_policy)


def sort_by_key(
    key_parts,
    values=None,
    *,
    stable=True,
    order="lexicographic",
    method="auto",
    workspace=None,
):
    """Sort values by key parts.

    Single-part keys route to :func:`sort`. Multi-part exact lexicographic sort
    uses stable native sort passes for ndarray key parts when the current
    backend has a matching native sort and order/apply path; otherwise it falls
    back to the host stable path for compatibility.
    """

    _warn_cuda_toolkit_reference_method(method)
    reject_unsupported_automatic_ad("sort")
    if order != "lexicographic":
        raise ValueError("sort_by_key() currently only supports order='lexicographic'.")
    if isinstance(key_parts, (list, tuple)):
        parts = list(key_parts)
    else:
        parts = [key_parts]
    if len(parts) == 0:
        raise ValueError("sort_by_key() expects at least one key part.")
    _check_sort_request(parts[0], values, stable, False, method, "exact", workspace, "last")
    for part in parts[1:]:
        if not hasattr(part, "shape") or len(part.shape) != 1:
            raise ValueError("sort_by_key() key parts must be 1D Taichi fields or ndarrays.")
        if _is_opaque_raw_payload(part):
            raise TypeError(
                "sort_by_key() key parts must be scalar values; StructNdarray is supported only as a payload."
            )
        if part.shape[0] != parts[0].shape[0]:
            raise ValueError("sort_by_key() key parts must have the same length.")
    if len(parts) > 1 and method == "legacy":
        raise NotImplementedError("Multi-part sort_by_key() needs a stable backend.")
    if len(parts) > 1:
        cpu_auto_uses_host = method == "auto" and current_cfg().arch in (x64, arm64)
        if method != "host_stable" and not cpu_auto_uses_host:
            native_workspace = _native_stable_sort_by_key_parts(
                parts, values, method=method, workspace=workspace
            )
            if native_workspace is not None:
                return
            if method != "auto":
                raise RuntimeError(
                    "Multi-part sort_by_key() native mode requires ndarray key "
                    "parts and a native sort plus order/apply backend for the "
                    "current arch."
                )
        _host_stable_sort_by_key_parts(parts, values)
        return
    sort(
        parts[0],
        values,
        stable=stable,
        method=method,
        workspace=workspace,
    )


def parallel_sort(keys, values=None):
    """Compatibility wrapper for the legacy public sorting API."""

    sort(keys, values, stable=True, method="legacy", precision="exact")
