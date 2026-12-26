"""Multiply a mutable, bounded CSR prefix by a dense vector on the current device."""

from functools import lru_cache
from itertools import combinations

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError


def prepare_csr_matvec(row_offsets, column_indices, values, x, out, status, extent, upstream_status, *, transpose):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device CSR products do not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device CSR products require CPU, CUDA or Vulkan")
    if not isinstance(extent, DeviceExtent):
        raise TypeError("extent must be a DeviceExtent")
    arrays = dict(
        row_offsets=row_offsets,
        column_indices=column_indices,
        values=values,
        x=x,
        out=out,
        status=status,
        state=extent.state,
    )
    if upstream_status is not None:
        arrays["upstream_status"] = upstream_status
    for name, array in arrays.items():
        dtype = ti.f32 if name in ("values", "x", "out") else ti.i32
        if not isinstance(array, ScalarNdarray) or len(array.shape) != 1 or array.dtype != dtype:
            raise TypeError(f"{name} must be a one-dimensional scalar {dtype} ndarray")
        array._check_runtime()
    capacity = extent.capacity
    if capacity <= 0 or values.shape != (capacity,) or column_indices.shape != (capacity,):
        raise ValueError("column_indices and values must match the positive extent capacity")
    rows = int(row_offsets.shape[0]) - 1
    row_vector, column_vector = (x, out) if transpose else (out, x)
    cols = int(column_vector.shape[0])
    if not 0 < rows < 0x7FFFFFFF or row_vector.shape != (rows,):
        raise ValueError("row_offsets must have one more entry than the positive row dimension")
    if not 0 < cols <= 0x7FFFFFFF:
        raise ValueError("The column dimension must be positive and fit in i32")
    if status.shape != (1,) or (upstream_status is not None and upstream_status.shape != (1,)):
        raise ValueError("Each status must have length one")
    for left, right in combinations(arrays, 2):
        if _same_ndarray_storage(arrays[left], arrays[right]):
            raise ValueError(f"Device CSR product {left} and {right} must not alias")
    kernel = _product_kernel(rows, cols, capacity, transpose, upstream_status is not None)
    return kernel, arrays


def _csr_index_check(rows, cols, capacity):
    """Validate the full active prefix before any indirect vector access."""

    @ti.func
    def check(offsets: ti.template(), columns: ti.template(), state: ti.template(), upstream: ti.i32):
        size = ti.device_extent_count(state)
        error = 0
        if upstream != 0:
            error = 5
        elif size < 0 or size > capacity or ti.device_extent_overflowed(state):
            error = 1
        elif offsets[0] != 0 or offsets[rows] != size:
            error = 2
        else:
            for r in range(rows):
                if offsets[r] < 0 or offsets[r] > offsets[r + 1] or offsets[r + 1] > size:
                    error = 2
            if error == 0:
                for i in range(size):
                    if columns[i] < 0 or columns[i] >= cols:
                        error = 3
        return error

    return check


@lru_cache(maxsize=128)
def _product_kernel(rows, cols, capacity, transpose, chained):
    index_error = _csr_index_check(rows, cols, capacity)
    index = ti.types.ndarray(ti.i32, 1)
    vector = ti.types.ndarray(ti.f32, 1)
    output_size = cols if transpose else rows

    @ti.func
    def nonfinite(value):
        return (ti.bit_cast(value, ti.i32) & 0x7F800000) == 0x7F800000

    @ti.func
    def apply(
        offsets: ti.template(),
        columns: ti.template(),
        values: ti.template(),
        x: ti.template(),
        out: ti.template(),
        status: ti.template(),
        state: ti.template(),
        upstream: ti.i32,
    ):
        error = index_error(offsets, columns, state, upstream)

        for j in range(output_size):
            out[j] = ti.f32(0.0)
        if error == 0:
            # One writer visits entries in storage order. In transpose mode
            # this also serializes contributions to a column shared by rows.
            for r in range(rows):
                for i in range(offsets[r], offsets[r + 1]):
                    src = columns[i]
                    dst = r
                    if ti.static(transpose):
                        src = r
                        dst = columns[i]
                    a = values[i]
                    b = x[src]
                    product = a * b
                    acc = out[dst] + product
                    if nonfinite(a) or nonfinite(b) or nonfinite(product) or nonfinite(acc):
                        error = 4
                        break
                    out[dst] = acc
                if error != 0:
                    break
            if error != 0:
                for j in range(output_size):
                    out[j] = ti.f32(0.0)
        status[0] = error

    if chained:

        @ti.kernel
        def after(
            offsets: index,
            columns: index,
            values: vector,
            x: vector,
            out: vector,
            status: index,
            state: index,
            upstream: index,
        ):
            for writer in range(1):
                apply(offsets, columns, values, x, out, status, state, upstream[0])

        return after

    @ti.kernel
    def standalone(
        offsets: index,
        columns: index,
        values: vector,
        x: vector,
        out: vector,
        status: index,
        state: index,
    ):
        for writer in range(1):
            apply(offsets, columns, values, x, out, status, state, 0)

    return standalone


def device_csr_matvec(row_offsets, column_indices, values, x, out, status, *, extent, upstream_status=None):
    """Overwrite out with J x using the current device CSR prefix.

    Use disjoint rank-one arrays. Row offsets (including the terminal count),
    column indices and one-element statuses are i32. Coefficients, x and out
    are f32. The lengths of out and x define the row and column dimensions.
    Within each row every stored entry contributes, including repeats.

    Check status[0] before consuming out. Zero means success. Failure clears
    out. Codes are 1 for invalid count or overflow, 2 for invalid offsets,
    3 for a column outside the vector domain, 4 for a nonfinite operand,
    product or sum, and 5 for a nonzero optional upstream_status[0].
    """
    kernel, arrays = prepare_csr_matvec(
        row_offsets, column_indices, values, x, out, status, extent, upstream_status, transpose=False
    )
    kernel(*arrays.values())


def device_csr_transpose_matvec(row_offsets, column_indices, values, x, out, status, *, extent, upstream_status=None):
    """Overwrite out with J^T x using the same CSR arrays as device_csr_matvec.

    Here x has one entry per row and out has one entry per column. Sum
    contributions in storage order, leaving untouched columns at zero.
    The same status and failure rules apply. When x is a prior product,
    pass its status as upstream_status to propagate failure on device.
    """
    kernel, arrays = prepare_csr_matvec(
        row_offsets, column_indices, values, x, out, status, extent, upstream_status, transpose=True
    )
    kernel(*arrays.values())
