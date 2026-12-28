"""Stable device assembly of small, bounded coordinate lists."""

from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._operations._device_sparse import (
    check_record_arrays,
    check_sparse_arrays,
)
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.lang.matrix import MatrixNdarray


@dataclass(frozen=True)
class AssemblyOptions:
    slots: int
    rows: int
    cols: int
    inputs: int
    outputs: int
    dtype: object
    batched: bool
    chained: bool
    rectangular: bool
    block_shape: tuple = ()


def prepare_coo(
    row_indices, column_indices, values, row_offsets, csr_columns, csr_values, status,
    source, target, orders, ncols, upstream_status, *, batched, shapes=None, blocked=False,
):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device COO assembly does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device COO assembly requires CPU, CUDA or Vulkan")
    rectangular = shapes is not None
    if batched and (orders is None) == (shapes is None):
        raise ValueError("Specify exactly one of orders or shapes")
    if not batched:
        if not isinstance(source, DeviceExtent) or not isinstance(target, DeviceExtent):
            raise TypeError("extent and output_extent must be DeviceExtent objects")
    if not batched or rectangular:
        if isinstance(ncols, bool) or not isinstance(ncols, Integral) or not 0 < ncols <= 0x7FFFFFFF:
            raise ValueError("ncols must be a positive i32 dimension")
    elif ncols is not None:
        raise ValueError("ncols is only needed with shapes for a batch")
    arrays = dict(
        row_indices=row_indices, column_indices=column_indices, values=values, row_offsets=row_offsets,
        csr_columns=csr_columns, csr_values=csr_values, status=status,
        states=source if batched else source.state, output_states=target if batched else target.state,
    )
    ports = tuple(arrays)
    if rectangular:
        arrays["shapes"] = shapes
    elif batched:
        arrays["orders"] = orders
    if upstream_status is not None:
        arrays["upstream_status"] = upstream_status
    block_shape = ()
    if blocked:
        if batched:
            raise ValueError("Block assembly requires a single coordinate list")
        dtype, block_shape = check_block_records(arrays, "csr_values", block_output=True)
    else:
        dtype = check_sparse_arrays(arrays, arrays.keys() - {"values", "csr_values"})
    if rectangular:
        slots, odd = divmod(int(shapes.shape[0]), 2)
        if odd:
            raise ValueError("shapes must have two elements per slot")
    else:
        slots = int(orders.shape[0]) if batched else 1
    if slots <= 0:
        raise ValueError("At least one slot is required")
    # All allocations, including offsets and interleaved states, have already
    # passed the signed i32 byte limit. Compute strides on the host in Python ints.
    def stride(buf, name):
        size, remainder = divmod(int(buf.shape[0]), slots)
        if size <= 0 or remainder:
            raise ValueError(f"{name} must have positive length divisible by the slot count")
        return size

    inputs = stride(values, "values")
    outputs = stride(csr_values, "csr_values")
    rows = stride(row_offsets, "row_offsets") - 1
    if rows <= 0:
        raise ValueError("row_offsets must include a positive row count and a terminal offset per slot")
    if not batched and (source.capacity != inputs or target.capacity != outputs):
        raise ValueError("Input and output extent capacities must match their respective buffers")
    sizes = dict(
        row_indices=inputs, column_indices=inputs, csr_columns=outputs, states=2,
        output_states=2, status=1, upstream_status=1,
    )
    for name, size in sizes.items():
        if name in arrays and arrays[name].shape != (slots * size,):
            raise ValueError(f"{name} must have length {slots * size}")
    options = AssemblyOptions(
        slots, rows, rows if ncols is None else int(ncols), inputs, outputs, dtype,
        batched, upstream_status is not None, rectangular, block_shape,
    )
    # Static branches eliminate unused read-only ports.
    dimensions = "shapes" if rectangular else "orders"
    ports += (dimensions if batched else "states", "upstream_status" if options.chained else "states")
    return _assembly_kernel(options), ports, arrays, options


def check_block_records(arrays, output, *, block_output):
    values = arrays["values"]
    if not isinstance(values, MatrixNdarray) or values.dtype not in (ti.f32, ti.f64):
        raise TypeError("values must be a one-dimensional f32 or f64 MatrixNdarray")
    kinds = {"values": MatrixNdarray}
    if block_output:
        kinds[output] = MatrixNdarray
    columns = dict.fromkeys(("values", output), values.dtype)
    check_record_arrays(arrays, columns, payloads=columns, record_types=kinds)
    shape = tuple(map(int, values.element_type.shape()))
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError("Block dimensions must be positive")
    if block_output and arrays[output].element_type != values.element_type:
        raise TypeError("Input and output block shapes must match")
    return values.dtype, shape


def invalid_sparse_value(dtype):
    bits = ti.i64 if dtype == ti.f64 else ti.i32
    exponent = 0x7FF0000000000000 if dtype == ti.f64 else 0x7F800000
    fraction = 0x000FFFFFFFFFFFFF if dtype == ti.f64 else 0x007FFFFF

    @ti.func
    def invalid(value):
        # Test the raw fields separately. Clearing the sign bit can lower
        # to abs.ftz.f32 on CUDA and erase a subnormal before the check.
        raw = ti.bit_cast(value, bits)
        field = raw & bits(exponent)
        return field == bits(exponent) or (field == 0 and (raw & bits(fraction)) != 0)

    return invalid


@ti.func
def coo_position(rows: ti.template(), cols: ti.template(), keys: ti.template(), base, count, i):
    # Until publication, keys holds the source index of the first
    # contribution at each coordinate. Never pack two i32 coordinates.
    r = rows[i]
    c = cols[i]
    lo = 0
    hi = count
    while lo < hi:
        mid = lo + (hi - lo) // 2
        j = keys[base + mid]
        if rows[j] < r or (rows[j] == r and cols[j] < c):
            lo = mid + 1
        else:
            hi = mid
    found = False
    if lo < count:
        j = keys[base + lo]
        found = rows[j] == r and cols[j] == c
    return lo, found


def coo_record_checks(dtype, block_shape):
    blocked = bool(block_shape)
    p, q = block_shape or (1, 1)
    invalid = invalid_sparse_value(dtype)

    @ti.func
    def invalid_record(value):
        bad = False
        if ti.static(blocked):
            for u, v in ti.static(ti.ndrange(p, q)):
                if invalid(value[u, v]):
                    bad = True
        else:
            bad = invalid(value)
        return bad

    @ti.func
    def invalid_sum(previous, value, total):
        bad = invalid_record(total)
        # A zero result is valid only for exact cancellation, even with FTZ.
        if ti.static(blocked):
            for u, v in ti.static(ti.ndrange(p, q)):
                if total[u, v] == 0 and previous[u, v] != -value[u, v]:
                    bad = True
        else:
            if total == 0 and previous != -value:
                bad = True
        return bad

    return invalid_record, invalid_sum


@lru_cache(maxsize=128)
def _assembly_kernel(options):
    index = ti.types.ndarray(ti.i32, 1)
    dtype = options.dtype
    blocked = bool(options.block_shape)
    p, q = options.block_shape or (1, 1)
    payload = ti.types.ndarray(ti.types.matrix(p, q, dtype) if blocked else dtype, 1)
    invalid_record, invalid_sum = coo_record_checks(dtype, options.block_shape)

    @ti.func
    def insert(
        rows: ti.template(), cols: ti.template(), values: ti.template(),
        keys: ti.template(), sums: ti.template(), base, count, i,
    ):
        lo, found = coo_position(rows, cols, keys, base, count, i)

        code = 0
        used = count
        if found:
            # Sequential read/modify/write in input order, even at capacity.
            previous = sums[base + lo]
            total = previous + values[i]
            if invalid_sum(previous, values[i], total):
                code = 3
            sums[base + lo] = total
        elif count == options.outputs:
            code = 1
        else:
            for d in range(count - lo):
                dst = base + count - d
                keys[dst] = keys[dst - 1]
                sums[dst] = sums[dst - 1]
            keys[base + lo] = i
            sums[base + lo] = values[i]
            used += 1
        return used, code

    @ti.kernel
    def assemble(
        rows: index, cols: index, values: payload, offsets: index, keys: index, sums: payload,
        status: index, states: index, result: index, dimensions: index, upstream: index,
    ):
        for slot in range(options.slots):
            src = slot * options.inputs
            dst = slot * options.outputs
            rb = slot * (options.rows + 1)
            nrows = options.rows
            ncols = options.cols
            if ti.static(options.rectangular):
                nrows = dimensions[2 * slot]
                ncols = dimensions[2 * slot + 1]
            elif ti.static(options.batched):
                nrows = dimensions[slot]
                ncols = nrows
            prior = 0
            if ti.static(options.chained):
                prior = upstream[slot]
            size = states[2 * slot]
            code = 0
            if nrows == 0 and ncols == 0:
                code = 6
            elif prior != 0:
                code = 5
            elif nrows <= 0 or nrows > options.rows or ncols <= 0 or ncols > options.cols:
                code = 2
            elif size < 0 or size > options.inputs or states[2 * slot + 1] != 0:
                code = 4
            else:
                for k in range(size):
                    i = src + k
                    if rows[i] < 0 or rows[i] >= nrows or cols[i] < 0 or cols[i] >= ncols:
                        code = 2
                        break
                    if invalid_record(values[i]):
                        code = 3
                        break

            used = 0
            if code == 0:
                for k in range(size):
                    used, code = insert(rows, cols, values, keys, sums, dst, used, src + k)
                    if code != 0:
                        break
            if code != 0:
                used = 0

            # The sorted prefix also gives row counts, including empty rows.
            # Failed frames publish a poisoned extent and no reusable prefix.
            for r in range(options.rows + 1):
                offsets[rb + r] = 0
            for k in range(used):
                i = keys[dst + k]
                pos = rb + rows[i] + 1
                offsets[pos] = offsets[pos] + 1
                keys[dst + k] = cols[i]
            for r in range(options.rows):
                offsets[rb + r + 1] = offsets[rb + r] + offsets[rb + r + 1]
            for k in range(used, options.outputs):
                keys[dst + k] = -1
                if ti.static(blocked):
                    sums[dst + k] = ti.Matrix.zero(dtype, p, q)
                else:
                    sums[dst + k] = dtype(0.0)
            status[slot] = code
            result[2 * slot] = used
            result[2 * slot + 1] = ti.cast(code != 0, ti.i32)

    return assemble


def device_coo_to_csr(
    row_indices, column_indices, values, row_offsets, csr_columns, csr_values, status,
    *, extent, output_extent, ncols, upstream_status=None,
):
    """Assemble one bounded rectangular COO prefix into sorted local CSR.

    Supply disjoint scalar 1D arrays. Use i32 indices, offsets and one-element
    statuses, and a common f32 or f64 for values. The row count is len(row_offsets)-1.
    Each DeviceExtent capacity matches its own storage. Duplicate contributions
    add in input order. A zero sum still occupies one position. Output capacity
    bounds unique positions only.

    Status 0 publishes an exact count, including zero. Codes 1 (output full),
    2 (invalid coordinate), 3 (numerical error), 4 (bad input count/overflow)
    and 5 (upstream error) publish [0, 1] and clear all offsets and values.
    Unused columns are -1. Pass status downstream as upstream_status.
    """
    kernel, ports, arrays, _ = prepare_coo(
        row_indices, column_indices, values, row_offsets, csr_columns, csr_values, status,
        extent, output_extent, None, ncols, upstream_status, batched=False,
    )
    kernel(*(arrays[name] for name in ports))


def device_coo_to_bsr(
    row_indices, column_indices, values, row_offsets, bsr_columns, bsr_values, status,
    *, extent, output_extent, ncols, upstream_status=None,
):
    """Sum an active prefix of matrix records into sorted, unique block rows.

    Count contributions and output positions in blocks. The number of block
    rows is len(row_offsets)-1 and ncols counts block columns. Use disjoint
    compact 1D arrays, i32 indices and status, and matching f32 or f64 matrices.
    Add duplicates componentwise in input order, even at capacity. Keep zero
    sums. Use device_coo_to_csr status codes and pass status downstream.
    """
    kernel, ports, arrays, _ = prepare_coo(
        row_indices, column_indices, values, row_offsets, bsr_columns, bsr_values, status,
        extent, output_extent, None, ncols, upstream_status, batched=False, blocked=True,
    )
    kernel(*(arrays[name] for name in ports))


def device_coo_batch_to_csr(
    row_indices, column_indices, values, row_offsets, csr_columns, csr_values, status,
    *, orders=None, states, output_states, upstream_status=None, shapes=None, ncols=None,
):
    """Assemble independent slots using device_coo_to_csr semantics.

    Supply orders for square systems or interleaved i32 shapes (rows, cols)
    and a fixed ncols upper bound for rectangular systems. Each slot owns an
    equal slice of each flat array. The row bound is the per-slot offset
    length minus one. Coordinates and offsets are local. In each slot states
    and output_states store i32 (count, overflow), statuses occupy one i32.
    Order zero or shape (0, 0) disables a slot (code 6). Other dimensions
    outside the positive bounds give code 2. Offset tails repeat the final
    count. Errors and disabled slots publish [0, 1].
    """
    kernel, ports, arrays, _ = prepare_coo(
        row_indices, column_indices, values, row_offsets, csr_columns, csr_values, status,
        states, output_states, orders, ncols, upstream_status, batched=True, shapes=shapes,
    )
    kernel(*(arrays[name] for name in ports))
