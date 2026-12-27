"""Dynamic CSR linear combinations and symmetric elimination of prescribed values."""

from dataclasses import dataclass
from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._operations._device_sparse import check_sparse_arrays
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.linalg._device_csr_assembly import check_storage, column_count, csr_tuple, publisher, row_inserter
from taichi_forge.linalg._device_csr_krylov import _arithmetic
from taichi_forge.linalg._device_csr_matvec import _csr_index_check


@dataclass(frozen=True)
class _Layout:
    rows: int
    cols: int
    ca: int
    cb: int
    capacity: int
    dtype: object
    chained_a: bool
    chained_b: bool


_A = ("a_offsets", "a_columns", "a_values", "a_state")
_B = ("b_offsets", "b_columns", "b_values", "b_state")
_OUT = ("offsets", "columns", "values", "state", "status")


def _table(arrays, prefix, buffers, extent):
    if not isinstance(extent, DeviceExtent):
        raise TypeError("Each matrix requires a DeviceExtent")
    arrays[prefix + "offsets"], arrays[prefix + "columns"], arrays[prefix + "values"] = csr_tuple(buffers)
    arrays[prefix + "state"] = extent.state


def _validate(arrays, tables, payloads):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device CSR assembly does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device CSR assembly requires CPU, CUDA or Vulkan")
    dtype = check_sparse_arrays(arrays, arrays.keys() - payloads)
    rows = int(arrays["offsets"].shape[0]) - 1
    if rows <= 0:
        raise ValueError("Expected positive row count")
    for prefix, extent in tables:
        check_storage(arrays, prefix, extent, dtype)
        if arrays[prefix + "offsets"].shape != (rows + 1,):
            raise ValueError("Each matrix must have the same number of rows")
    for key in ("a_status", "b_status", "status"):
        if key in arrays and arrays[key].shape != (1,):
            raise ValueError("Each status must have length one")
    return rows, dtype


def prepare_combine(left, right, coefficients, out, status, left_extent, right_extent, extent, cols,
                    left_status, right_status):
    arrays = dict(coefficients=coefficients, status=status)
    _table(arrays, "a_", left, left_extent)
    _table(arrays, "b_", right, right_extent)
    _table(arrays, "", out, extent)
    if left_status is not None:
        arrays["a_status"] = left_status
    if right_status is not None:
        arrays["b_status"] = right_status
    rows, dtype = _validate(arrays, (("a_", left_extent), ("b_", right_extent), ("", extent)),
                            {"a_values", "b_values", "coefficients", "values"})
    if coefficients.shape != (2,):
        raise ValueError("Provide exactly two coefficients")
    o = _Layout(rows, column_count(cols), left_extent.capacity, right_extent.capacity, extent.capacity,
                dtype, left_status is not None, right_status is not None)
    # An absent status reuses a read port compiled out of the specialization.
    ports = _A + _B + ("coefficients", "a_status" if o.chained_a else "a_state",
                       "b_status" if o.chained_b else "b_state") + _OUT
    return _combine(o), ports, arrays, o


def prepare_eliminate(source, rhs, fixed, prescribed, out, out_rhs, status, source_extent, extent, upstream_status):
    arrays = dict(rhs=rhs, fixed=fixed, prescribed=prescribed, out_rhs=out_rhs, status=status)
    _table(arrays, "a_", source, source_extent)
    _table(arrays, "", out, extent)
    if upstream_status is not None:
        arrays["a_status"] = upstream_status
    rows, dtype = _validate(arrays, (("a_", source_extent), ("", extent)),
                            {"a_values", "rhs", "prescribed", "values", "out_rhs"})
    for k in ("fixed", "prescribed", "rhs", "out_rhs"):
        if arrays[k].shape != (rows,):
            raise ValueError(f"{k} must have one entry per row")
    o = _Layout(rows, rows, source_extent.capacity, 0, extent.capacity, dtype, upstream_status is not None, False)
    ports = _A + ("rhs", "fixed", "prescribed", "a_status" if o.chained_a else "a_state") + _OUT + ("out_rhs",)
    return _eliminate(o), ports, arrays, o


@lru_cache(maxsize=128)
def _combine(o):
    index = ti.types.ndarray(ti.i32, 1)
    vector = ti.types.ndarray(o.dtype, 1)
    check_a = _csr_index_check(o.rows, o.cols, o.ca)
    check_b = _csr_index_check(o.rows, o.cols, o.cb)
    _, invalid, product, add, _, _, _, _, _ = _arithmetic(o.dtype, o.rows, o.capacity)
    insert = row_inserter(o.capacity, add)
    finish = publisher(o.rows, o.capacity)

    @ti.func
    def append_row(offsets: ti.template(), columns: ti.template(), values: ti.template(), scale,
                   cols: ti.template(), vals: ti.template(), row, start, end):
        code = 0
        for j in range(offsets[row], offsets[row + 1]):
            value, bad = product(values[j], scale)
            if invalid(values[j]) or bad:
                code = 4
            else:
                end, code = insert(cols, vals, start, end, columns[j], value)
            if code != 0:
                break
        return end, code

    @ti.kernel
    def combine(ao: index, aj: index, av: vector, sa: index, bo: index, bj: index, bv: vector, sb: index,
                factors: vector, pa: index, pb: index, offsets: index, cols: index, vals: vector,
                state: index, status: index):
        for writer in range(1):
            upstream = 0
            if ti.static(o.chained_a):
                if pa[0] != 0:
                    upstream = 5
            if ti.static(o.chained_b):
                if pb[0] != 0:
                    upstream = 5
            code = check_a(ao, aj, sa, upstream)
            if code == 0:
                code = check_b(bo, bj, sb, 0)
            if code == 0:
                if invalid(factors[0]) or invalid(factors[1]):
                    code = 4
            total = 0
            if code == 0:
                for r in range(o.rows):
                    start = total
                    offsets[r] = start
                    total, code = append_row(ao, aj, av, factors[0], cols, vals, r, start, total)
                    if code == 0:
                        total, code = append_row(bo, bj, bv, factors[1], cols, vals, r, start, total)
                    if code != 0:
                        break
            finish(offsets, cols, vals, state, status, total, code)

    return combine


@lru_cache(maxsize=128)
def _eliminate(o):
    dtype = o.dtype
    index = ti.types.ndarray(ti.i32, 1)
    vector = ti.types.ndarray(dtype, 1)
    check = _csr_index_check(o.rows, o.rows, o.ca)
    _, invalid, product, add, _, _, _, _, _ = _arithmetic(dtype, o.rows, o.capacity)
    insert = row_inserter(o.capacity, add)
    finish = publisher(o.rows, o.capacity)

    @ti.kernel
    def eliminate(ao: index, aj: index, av: vector, sa: index, rhs: vector, fixed: index, given: vector,
                  prior: index, offsets: index, cols: index, vals: vector, state: index, status: index,
                  out_rhs: vector):
        for writer in range(1):
            upstream = 0
            if ti.static(o.chained_a):
                upstream = prior[0]
            code = check(ao, aj, sa, upstream)
            if code == 0:
                for r in range(o.rows):
                    if fixed[r] != 0 and fixed[r] != 1:
                        code = 7
            if code == 0:
                for j in range(sa[0]):
                    if invalid(av[j]):
                        code = 4
                for r in range(o.rows):
                    if fixed[r] == 1:
                        if invalid(given[r]):
                            code = 4
                    elif invalid(rhs[r]):
                        code = 4
            total = 0
            if code == 0:
                for r in range(o.rows):
                    start = total
                    offsets[r] = start
                    if fixed[r] == 1:
                        total, code = insert(cols, vals, start, total, r, dtype(1.0))
                        out_rhs[r] = given[r]
                    else:
                        value = rhs[r]
                        for j in range(ao[r], ao[r + 1]):
                            col = aj[j]
                            if fixed[col] == 1:
                                term, lost = product(av[j], given[col])
                                updated, bad = add(value, -term)
                                if lost or bad:
                                    code = 4
                                value = updated
                            else:
                                total, code = insert(cols, vals, start, total, col, av[j])
                            if code != 0:
                                break
                        out_rhs[r] = value
                    if code != 0:
                        break
            if code != 0:
                for r in range(o.rows):
                    out_rhs[r] = dtype(0.0)
            finish(offsets, cols, vals, state, status, total, code)

    return eliminate


def device_csr_combine(left, right, coefficients, out, status, *, left_extent, right_extent, extent, cols,
                       left_status=None, right_status=None):
    """Form coefficients[0] * left + coefficients[1] * right on the device.

    All CSR triples have the same stored shape. Sorted output preserves the
    structural union even for zero coefficients or cancelling contributions.
    """
    kernel, ports, arrays, _ = prepare_combine(
        left, right, coefficients, out, status, left_extent, right_extent, extent, cols, left_status, right_status,
    )
    kernel(*(arrays[k] for k in ports))


def device_csr_eliminate(source, rhs, fixed, prescribed, out, out_rhs, status, *,
                         source_extent, extent, upstream_status=None):
    """Eliminate rows and columns with fixed[i] == 1 from a square CSR system.

    Retain the original dimension and insert unit diagonals on prescribed rows.
    Correct each free RHS by subtracting contributions of prescribed columns.
    Input and output arrays must be disjoint. No positive definiteness test is performed.
    """
    kernel, ports, arrays, _ = prepare_eliminate(
        source, rhs, fixed, prescribed, out, out_rhs, status, source_extent, extent, upstream_status,
    )
    kernel(*(arrays[k] for k in ports))
