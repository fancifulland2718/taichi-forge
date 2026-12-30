"""Structure-preserving operations on a mutable CSR prefix."""

from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._operations._device_sparse import check_sparse_arrays, sparse_float_checks
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.linalg._device_csr_matvec import _check_csr_prefix


def _transform(
    op, row_offsets, column_indices, values, out, status, extent, upstream_status,
    *, row_scale=None, column_scale=None, cols=None,
):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device CSR transforms do not support automatic differentiation")
    arch = ti.cfg.arch
    if arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device CSR transforms require CPU, CUDA or Vulkan")
    if not isinstance(extent, DeviceExtent):
        raise TypeError("extent must be a DeviceExtent")
    arrays = dict(
        row_offsets=row_offsets, column_indices=column_indices, values=values,
        out=out, status=status, state=extent.state,
    )
    if upstream_status is not None:
        arrays["upstream_status"] = upstream_status
    if row_scale is not None:
        arrays["delta" if op == "add" else "row_scale"] = row_scale
    if column_scale is not None:
        arrays["column_scale"] = column_scale
    dtype = check_sparse_arrays(arrays, {"row_offsets", "column_indices", "status", "state", "upstream_status"})
    rows = int(row_offsets.shape[0]) - 1
    if cols is None:
        cols = rows if column_scale is None else int(column_scale.shape[0])
    if isinstance(cols, bool) or not isinstance(cols, int) or not 0 < cols <= 0x7FFFFFFF or rows <= 0:
        raise ValueError("CSR dimensions must be positive and fit i32")
    if row_scale is not None and row_scale.shape != (rows,):
        raise ValueError("Expected one value per row")
    if column_scale is not None and column_scale.shape != (cols,):
        raise ValueError("Expected one scale per column")
    capacity = extent.capacity
    if capacity <= 0 or column_indices.shape != (capacity,) or values.shape != (capacity,):
        raise ValueError("column_indices and values must match the positive extent capacity")
    size = rows if op == "diagonal" else capacity
    if out.shape != (size,):
        raise ValueError(f"Expected out of length {size}")
    if status.shape != (1,) or (upstream_status is not None and upstream_status.shape != (1,)):
        raise ValueError("Each status must have length one")
    # Keep small CPU row and tail loops local instead of waking the worker
    # pool for each dynamic range. Larger matrices still use parallel rows.
    serial = arch in (ti.x64, ti.arm64) and rows <= 4096 and capacity <= 32768
    transform = _kernel(
        op, dtype, row_scale is not None, column_scale is not None, upstream_status is not None, serial
    )
    # Unused read-only parameters disappear at specialization. No dummy allocations.
    transform(
        row_offsets, column_indices, values, out, status, extent.state,
        extent.state if upstream_status is None else upstream_status,
        values if row_scale is None else row_scale, values if column_scale is None else column_scale, cols,
    )


@lru_cache(maxsize=128)
def _kernel(op, dtype, left, right, chained, serial):
    index = ti.types.ndarray(ti.i32, 1)
    vector = ti.types.ndarray(dtype, 1)
    nonfinite, flushed = sparse_float_checks(dtype)

    @ti.kernel
    def transform(
        offsets: index, columns: index, values: vector, out: vector, status: index,
        state: index, upstream: index, row_values: vector, col_values: vector, cols: ti.i32,
    ):
        rows = offsets.shape[0] - 1
        size = out.shape[0]
        for _ in range(1):
            prior = 0
            if ti.static(chained):
                prior = upstream[0]
            status[0] = _check_csr_prefix(offsets, columns, state, prior, rows, cols, values.shape[0])
        valid = status[0] == 0
        # A row owns its entire output range, including any repeated diagonal.
        if ti.static(serial):
            ti.loop_config(serialize=True)
        for r in range(rows):
            if valid:
                accumulator = dtype(0.0)
                found = False
                bad = False
                if ti.static(left):
                    accumulator = row_values[r]
                    bad = nonfinite(accumulator)
                for i in range(offsets[r], offsets[r + 1]):
                    c = columns[i]
                    v = values[i]
                    if ti.static(op == "diagonal"):
                        if r == c:
                            accumulator = accumulator + v
                            bad = bad or nonfinite(v) or nonfinite(accumulator)
                    else:
                        bad = bad or nonfinite(v)
                        if ti.static(op == "add"):
                            if r == c and not found:
                                v = v + accumulator
                                found = True
                        else:
                            if ti.static(left):
                                v = v * accumulator
                                bad = bad or nonfinite(v)
                            if ti.static(right):
                                scale = col_values[c]
                                v = v * scale
                                bad = bad or nonfinite(scale)
                        out[i] = v
                        bad = bad or nonfinite(v)
                if ti.static(op == "diagonal"):
                    out[r] = accumulator
                if bad:
                    ti.atomic_max(status[0], 4)
                if ti.static(op == "add"):
                    if not found and not bad and (accumulator != 0 or flushed(accumulator)):
                        ti.atomic_max(status[0], 6)
        # No unvalidated count is used to form a loop boundary.
        start = size
        if status[0] != 0:
            start = 0
        else:
            if ti.static(op != "diagonal"):
                start = state[0]
        if ti.static(serial):
            ti.loop_config(serialize=True)
        for i in range(start, size):
            out[i] = dtype(0.0)

    return transform


def device_csr_diagonal(row_offsets, column_indices, values, out, status, *, extent, upstream_status=None):
    """Extract a square CSR diagonal, summing repeats in storage order. Missing entries give zero.

    Use disjoint arrays as in device_csr_matvec. Only diagonal values participate.
    The same status codes apply and failure clears the entire output.
    """
    _transform("diagonal", row_offsets, column_indices, values, out, status, extent, upstream_status)


def device_csr_add_diagonal(
    row_offsets, column_indices, values, delta, out, status, *, extent, upstream_status=None,
):
    """Copy square CSR values and add delta[r] to the first stored diagonal in row r.

    Reuse the input structure with the new disjoint values. A missing slot for
    a nonzero increment returns status 6. Otherwise use device_csr_matvec codes.
    The unused tail and all output on failure are zero.
    """
    if delta is None:
        raise TypeError("delta must be a one-dimensional scalar ndarray")
    _transform("add", row_offsets, column_indices, values, out, status, extent, upstream_status, row_scale=delta)


def device_csr_scale(
    row_offsets, column_indices, values, out, status, *, extent, row_scale=None, column_scale=None,
    cols=None, upstream_status=None,
):
    """Scale the stored entries by row, column or both, in that order.

    Pass disjoint buffers and at least one scale. The column count defaults to
    len(column_scale), or the row count when only row_scale is supplied.
    Reuse offsets and columns with the resulting values. Status codes follow
    device_csr_matvec. Unused capacity and all output on failure are zero.
    """
    if row_scale is None and column_scale is None:
        raise ValueError("Supply row_scale, column_scale or both")
    _transform("scale", row_offsets, column_indices, values, out, status, extent, upstream_status,
               row_scale=row_scale, column_scale=column_scale, cols=cols)
