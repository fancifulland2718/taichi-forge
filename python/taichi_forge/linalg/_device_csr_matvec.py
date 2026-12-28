"""Multiply a mutable, bounded scalar or block CSR prefix by a dense vector on the current device."""

from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._operations._device_sparse import check_record_arrays, check_sparse_arrays, sparse_float_checks
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.lang.matrix import MatrixNdarray, VectorNdarray


def prepare_csr_matvec(
    row_offsets, column_indices, values, x, out, status, extent, upstream_status, *, transpose, blocked=False
):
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
    block_shape = ()
    if blocked:
        if not isinstance(values, MatrixNdarray) or values.dtype not in (ti.f32, ti.f64):
            raise TypeError("values must be a one-dimensional f32 or f64 MatrixNdarray")
        dtype = values.dtype
        kinds = {"values": MatrixNdarray, "x": VectorNdarray, "out": VectorNdarray}
        check_record_arrays(arrays, dict.fromkeys(kinds, dtype), payloads=kinds, record_types=kinds)
        block_shape = (values.n, values.m)
        if min(block_shape) <= 0 or ((x.n, out.n) if transpose else (out.n, x.n)) != block_shape:
            raise ValueError("Vector widths must match the positive block shape and product direction")
    else:
        dtype = check_sparse_arrays(arrays, arrays.keys() - {"values", "x", "out"})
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
    kernel = _product_kernel(rows, cols, capacity, dtype, transpose, upstream_status is not None, block_shape)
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
def _product_kernel(rows, cols, capacity, dtype, transpose, chained, block_shape):
    index_error = _csr_index_check(rows, cols, capacity)
    index = ti.types.ndarray(ti.i32, 1)
    if block_shape:
        output_width, input_width = block_shape[::-1] if transpose else block_shape
        coefficients = ti.types.ndarray(ti.types.matrix(*block_shape, dtype), 1)
        inputs = ti.types.ndarray(ti.types.vector(input_width, dtype), 1)
        outputs = ti.types.ndarray(ti.types.vector(output_width, dtype), 1)
    else:
        output_width = input_width = 1
        coefficients = inputs = outputs = ti.types.ndarray(dtype, 1)
    output_size = cols if transpose else rows

    nonfinite, _ = sparse_float_checks(dtype)
    blocked = bool(block_shape)

    @ti.func
    def clear(out: ti.template()):
        for j in range(output_size):
            if ti.static(blocked):
                out[j] = ti.Vector.zero(dtype, output_width)
            else:
                out[j] = dtype(0.0)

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

        clear(out)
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
                    if ti.static(blocked):
                        # Finish each dot before adding its contribution to the destination.
                        acc = out[dst]
                        for d in ti.static(range(output_width)):
                            dot = dtype(0.0)
                            for j in ti.static(range(input_width)):
                                a = dtype(0.0)
                                if ti.static(transpose):
                                    a = values[i][j, d]
                                else:
                                    a = values[i][d, j]
                                b = x[src][j]
                                product = a * b
                                dot = dot + product
                                if nonfinite(a) or nonfinite(b) or nonfinite(product) or nonfinite(dot):
                                    error = 4
                            acc[d] = acc[d] + dot
                            if nonfinite(acc[d]):
                                error = 4
                        if error != 0:
                            break
                        out[dst] = acc
                    else:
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
                clear(out)
        status[0] = error

    if chained:

        @ti.kernel
        def after(
            offsets: index,
            columns: index,
            values: coefficients,
            x: inputs,
            out: outputs,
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
        values: coefficients,
        x: inputs,
        out: outputs,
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
    share one dtype (f32 or f64). The lengths of out and x define the row
    and column dimensions.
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


def device_bsr_matvec(row_offsets, column_indices, values, x, out, status, *, extent, upstream_status=None):
    """Overwrite out with A x for a mutable prefix of p-by-q blocks.

    Use disjoint rank-one arrays. Each stored block is a matrix in values.
    x and out hold q- and p-vectors respectively, all in the same f32 or f64
    precision. The i32 offsets count blocks, including repeated or unsorted
    columns. extent counts active blocks, not scalar coefficients.
    Each dot product visits input components in increasing order. Add the
    resulting vectors in storage order. Failures clear all of out and use
    the same status codes as device_csr_matvec. Keep inputs stable until done.
    """
    kernel, arrays = prepare_csr_matvec(
        row_offsets, column_indices, values, x, out, status, extent, upstream_status, transpose=False, blocked=True
    )
    kernel(*arrays.values())


def device_bsr_transpose_matvec(row_offsets, column_indices, values, x, out, status, *, extent, upstream_status=None):
    """Overwrite out with A^T x from the original block rows and matrices.

    For p-by-q blocks, x holds a p-vector per block row and out a q-vector
    per block column. Use device_bsr_matvec ordering and failure semantics.
    Pass the preceding operation's status as upstream_status for chaining.
    """
    kernel, arrays = prepare_csr_matvec(
        row_offsets, column_indices, values, x, out, status, extent, upstream_status, transpose=True, blocked=True
    )
    kernel(*arrays.values())
