"""Expand a bounded block-row prefix into scalar CSR in stored order."""

from functools import lru_cache
from numbers import Integral

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.linalg._device_coo_to_csr import check_block_records, invalid_sparse_value
from taichi_forge.linalg._device_csr_matvec import _csr_index_check


def prepare_expansion(
    row_offsets, column_indices, values, csr_offsets, csr_columns, csr_values, status,
    extent, output_extent, ncols, upstream_status,
):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("BSR expansion does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("BSR expansion requires CPU, CUDA or Vulkan")
    if not isinstance(extent, DeviceExtent) or not isinstance(output_extent, DeviceExtent):
        raise TypeError("extent and output_extent must be DeviceExtent objects")
    if isinstance(ncols, bool) or not isinstance(ncols, Integral) or ncols <= 0:
        raise ValueError("ncols must be a positive block column count")
    arrays = dict(
        row_offsets=row_offsets, column_indices=column_indices, values=values,
        csr_offsets=csr_offsets, csr_columns=csr_columns, csr_values=csr_values, status=status,
        state=extent.state, output_state=output_extent.state,
    )
    if upstream_status is not None:
        arrays["upstream_status"] = upstream_status
    dtype, (p, q) = check_block_records(arrays, "csr_values", block_output=False)
    rows, cols = int(row_offsets.shape[0]) - 1, int(ncols)
    inputs, outputs = extent.capacity, output_extent.capacity
    # Each active scalar count fits i32 because the entire input matrix
    # buffer, including all components, already passed the i32 byte limit.
    if rows <= 0 or rows * p + 1 > 0x7FFFFFFF // 4 or cols * q > 0x7FFFFFFF:
        raise ValueError("Expanded dimensions must fit i32 and offsets must fit the i32 byte range")
    if inputs <= 0 or outputs <= 0:
        raise ValueError("Both extent capacities must be positive")
    sizes = dict(
        values=inputs, column_indices=inputs, csr_offsets=rows*p + 1, csr_columns=outputs,
        csr_values=outputs, status=1, upstream_status=1,
    )
    for name, size in sizes.items():
        if name in arrays and arrays[name].shape != (size,):
            raise ValueError(f"{name} must have length {size}")
    ports = tuple(arrays) if upstream_status is not None else (*arrays, "state")
    kernel = _expand_kernel(rows, cols, inputs, outputs, p, q, dtype, upstream_status is not None)
    return kernel, ports, arrays


@lru_cache(maxsize=128)
def _expand_kernel(rows, cols, inputs, outputs, p, q, dtype, chained):
    index = ti.types.ndarray(ti.i32, 1)
    blocks = ti.types.ndarray(ti.types.matrix(p, q, dtype), 1)
    scalars = ti.types.ndarray(dtype, 1)
    check = _csr_index_check(rows, cols, inputs)
    invalid = invalid_sparse_value(dtype)

    @ti.kernel
    def expand(
        offsets: index, columns: index, values: blocks, out_rows: index, out_cols: index,
        out_values: scalars, status: index, state: index, result: index, upstream: index,
    ):
        for _ in range(1):
            prior = 0
            if ti.static(chained):
                prior = upstream[0]
            code = check(offsets, columns, state, prior)
            # Map matvec structure errors to assembly status codes.
            if code == 1:
                code = 4
            elif code == 3:
                code = 2
            size = ti.device_extent_count(state)
            used = 0
            if code == 0:
                for k in range(size):
                    for a, b in ti.static(ti.ndrange(p, q)):
                        if invalid(values[k][a, b]):
                            code = 3
                if code == 0 and size > outputs // (p * q):
                    code = 1
            if code == 0:
                for r in range(rows):
                    for a in ti.static(range(p)):
                        out_rows[r * p + a] = used
                        for k in range(offsets[r], offsets[r + 1]):
                            for b in ti.static(range(q)):
                                out_cols[used] = q * columns[k] + b
                                out_values[used] = values[k][a, b]
                                used += 1
                out_rows[rows * p] = used
            else:
                for r in range(rows * p + 1):
                    out_rows[r] = 0
            for k in range(used, outputs):
                out_cols[k] = -1
                out_values[k] = dtype(0.0)
            status[0] = code
            result[0] = used
            result[1] = ti.cast(code != 0, ti.i32)

    return expand


def device_bsr_to_csr(
    row_offsets, column_indices, values, csr_offsets, csr_columns, csr_values, status,
    *, extent, output_extent, ncols, upstream_status=None,
):
    """Expand each active p-by-q matrix to p*q scalar entries including zeros.

    Supply the original block column count as ncols. Each scalar row visits
    blocks in stored order, then components in increasing column order. No
    sorting or merging is performed. The input extent counts blocks and the
    independent output extent counts scalars. Arrays must be disjoint.
    Status follows device_coo_to_bsr, with code 2 for bad offsets or columns.
    Keep arrays alive and inputs unchanged through completion.
    """
    kernel, ports, arrays = prepare_expansion(
        row_offsets, column_indices, values, csr_offsets, csr_columns, csr_values, status,
        extent, output_extent, ncols, upstream_status,
    )
    kernel(*(arrays[name] for name in ports))
