"""Mutable bounded CSR times a compact dense block, in either direction."""

from dataclasses import dataclass
from functools import lru_cache
import math

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._operations._device_sparse import check_sparse_arrays
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.linalg._device_csr_krylov import _arithmetic, _batch_index_check
from taichi_forge.linalg._device_csr_matvec import _csr_index_check


@dataclass(frozen=True)
class _Options:
    rows: int
    cols: int
    width: int
    capacity: int
    slots: int
    dtype: object
    batched: bool
    rectangular: bool
    transpose: bool
    chained: bool
    column_status: bool


def _dense_layout(x, out, dtype, batched, transpose):
    rank = 3 if batched else 2
    for shape in (x, out):
        if len(shape) != rank or min(shape) <= 0:
            raise ValueError(f"Expected positive rank-{rank} dense blocks")
        if math.prod(map(int, shape)) * (8 if dtype == ti.f64 else 4) > 0x7FFFFFFF:
            raise ValueError("Dense block exceeds the signed 32-bit byte range")
    if x[:-2] != out[:-2] or x[-1] != out[-1]:
        raise ValueError("Dense blocks must have matching slot and column counts")
    rows, cols = (x[-2], out[-2]) if transpose else (out[-2], x[-2])
    return int(rows), int(cols), int(x[-1]), int(x[0]) if batched else 1


def prepare_csr_matmul(
    row_offsets, column_indices, values, x, out, status, source, upstream_status,
    *, batched, transpose, orders=None, shapes=None, column_status=False,
):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device CSR products do not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device CSR products require CPU, CUDA or Vulkan")
    if not isinstance(transpose, bool):
        raise TypeError("transpose must be a bool")
    if not isinstance(column_status, bool):
        raise TypeError("column_status must be a bool")
    if batched and (orders is None) == (shapes is None):
        raise ValueError("Specify exactly one of orders or shapes")
    if not batched and not isinstance(source, DeviceExtent):
        raise TypeError("extent must be a DeviceExtent")
    arrays = dict(row_offsets=row_offsets, column_indices=column_indices, values=values, status=status)
    arrays["states"] = source if batched else source.state
    if batched:
        arrays["orders" if shapes is None else "shapes"] = orders if shapes is None else shapes
    if upstream_status is not None:
        arrays["upstream_status"] = upstream_status
    dtype = check_sparse_arrays(arrays, arrays.keys() - {"values"})
    for name, buf in (("x", x), ("out", out)):
        if not isinstance(buf, ScalarNdarray) or buf.dtype != dtype:
            raise TypeError(f"{name} must be a scalar ndarray with the same dtype as values")
        buf._check_runtime()
        for other, array in arrays.items():
            if _same_ndarray_storage(buf, array):
                raise ValueError(f"{name} and {other} must not alias")
        arrays[name] = buf
    rows, cols, width, slots = _dense_layout(x.shape, out.shape, dtype, batched, transpose)
    capacity, remainder = divmod(int(values.shape[0]), slots)
    if capacity <= 0 or remainder or column_indices.shape != values.shape:
        raise ValueError("Each slot needs equal positive capacity for columns and values")
    if not batched and capacity != source.capacity:
        raise ValueError("extent capacity must match the CSR storage")
    if orders is not None and rows != cols:
        raise ValueError("orders requires square storage bounds")
    codes = width if column_status else 1
    for name, size in (
        ("row_offsets", rows + 1), ("orders", 1), ("shapes", 2),
        ("states", 2), ("status", codes), ("upstream_status", codes),
    ):
        if name in arrays and arrays[name].shape != (slots * size,):
            raise ValueError(f"{name} must have length {slots * size}")
    options = _Options(
        rows, cols, width, capacity, slots, dtype, batched, shapes is not None, transpose, upstream_status is not None,
        column_status,
    )
    # Optional read-only ports use state as an unused placeholder, as in batch matvec.
    dims = ("shapes" if shapes is not None else "orders") if batched else "states"
    ports = ("row_offsets", "column_indices", "values", "x", "out", "status", "states", dims,
             "upstream_status" if upstream_status is not None else "states")
    return _kernel(options), ports, arrays, options


@lru_cache(maxsize=128)
def _kernel(o):
    dtype = o.dtype
    groups = o.width if o.column_status else 1
    span = 1 if o.column_status else o.width
    outputs = o.cols if o.transpose else o.rows
    index = ti.types.ndarray(ti.i32, 1)
    vector = ti.types.ndarray(dtype, 1)
    block = ti.types.ndarray(dtype, 3 if o.batched else 2)
    single_check = _csr_index_check(o.rows, o.cols, o.capacity)
    batch_check = _batch_index_check(o.rows, o.capacity, o.cols)
    nonfinite, invalid, _, _, _, _, accumulate, _, _ = _arithmetic(dtype, o.rows, o.capacity)

    @ti.func
    def at(slot, i, c):
        if ti.static(o.batched):
            return ti.Vector([slot, i, c])
        else:
            return ti.Vector([i, c])

    @ti.func
    def clear(out: ti.template(), slot, first):
        for j in range(outputs):
            for c in range(first, first + span):
                out[at(slot, j, c)] = dtype(0.0)

    @ti.kernel
    def multiply(
        offsets: index, columns: index, values: vector, x: block, out: block,
        status: index, states: index, dimensions: index, upstream: index,
    ):
        # Each worker owns either a block or a single column, including
        # all repeated entries and transpose destinations for that range.
        for group in range(o.slots * groups):
            slot = group // groups
            first = group % groups
            m, n = o.rows, o.cols
            rb = slot * (o.rows + 1)
            eb = slot * o.capacity
            prior = 0
            if ti.static(o.chained):
                prior = upstream[group]
            code = 0
            if ti.static(o.batched):
                if ti.static(o.rectangular):
                    m, n = dimensions[2 * slot], dimensions[2 * slot + 1]
                else:
                    m, n = dimensions[slot], dimensions[slot]
                code = batch_check(offsets, columns, states, prior, slot, m, n)
                if code == 0:
                    # Batch matvec checks the entire active input, including
                    # coordinates with no incident entries.
                    for j in range(states[2 * slot]):
                        v = values[eb + j]
                        if nonfinite(v):
                            code = 2
                        elif invalid(v) and code == 0:
                            code = 3
                    for i in range(m if ti.static(o.transpose) else n):
                        for c in range(first, first + span):
                            v = x[at(slot, i, c)]
                            if nonfinite(v):
                                code = 2
                            elif invalid(v) and code == 0:
                                code = 3
            else:
                code = single_check(offsets, columns, states, prior)

            clear(out, slot, first)
            if code == 0:
                for i in range(m):
                    for j in range(offsets[rb + i], offsets[rb + i + 1]):
                        k = eb + j
                        src, dst = columns[k], i
                        if ti.static(o.transpose):
                            src, dst = i, columns[k]
                        a = values[k]
                        for c in range(first, first + span):
                            b = x[at(slot, src, c)]
                            old = out[at(slot, dst, c)]
                            if ti.static(o.batched):
                                value, bad = accumulate(old, a, b)
                                if bad:
                                    code = 3
                                out[at(slot, dst, c)] = value
                            else:
                                product = a * b
                                value = old + product
                                if nonfinite(a) or nonfinite(b) or nonfinite(product) or nonfinite(value):
                                    code = 4
                                out[at(slot, dst, c)] = value
                if code != 0:
                    clear(out, slot, first)
            status[group] = code

    return multiply


def device_csr_matmul(
    row_offsets, column_indices, values, x, out, status, *, extent, transpose=False, upstream_status=None,
    column_status=False,
):
    """Write J X or J.T X for one mutable M by N CSR prefix.

    X and out are compact (N,K) and (M,K) arrays, swapped for transpose.
    Keep K >= 1. Use disjoint storage, including the DeviceExtent state.
    The same status codes and participating-value checks as device_csr_matvec
    apply to the entire block by default. With column_status=True, status
    and optional upstream_status have K entries. Failure zeros only the
    affected column.
    """
    kernel, ports, arrays, _ = prepare_csr_matmul(
        row_offsets, column_indices, values, x, out, status, extent, upstream_status,
        batched=False, transpose=transpose, column_status=column_status,
    )
    kernel(*(arrays[name] for name in ports))


def device_csr_batch_matmul(
    row_offsets, column_indices, values, x, out, status,
    *, orders=None, states, upstream_status=None, shapes=None, transpose=False, column_status=False,
):
    """Write independent J X or J.T X products for equal-capacity CSR slots.

    Use the flat metadata and per-slot status rules of device_csr_batch_matvec.
    Dense bounds are (P,N,K) and (P,M,K), swapped for transpose. Supply
    square orders or interleaved (rows, cols) shapes. All active dense inputs
    are checked. Inactive tails, disabled slots and failed slots produce zeros.
    With column_status=True, status and optional upstream_status use P*K
    entries indexed by slot*K + column. Failures are local to a column.
    """
    kernel, ports, arrays, _ = prepare_csr_matmul(
        row_offsets, column_indices, values, x, out, status, states, upstream_status,
        batched=True, transpose=transpose, orders=orders, shapes=shapes, column_status=column_status,
    )
    kernel(*(arrays[name] for name in ports))
