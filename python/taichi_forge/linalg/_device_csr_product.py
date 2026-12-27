"""Bounded CSR composition with sorted structural output on the current device."""

from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._operations._device_sparse import check_sparse_arrays
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.linalg._device_csr_krylov import _arithmetic
from taichi_forge.linalg._device_csr_matvec import _csr_index_check


@dataclass(frozen=True)
class _Layout:
    ar: int
    ac: int
    br: int
    bc: int
    ca: int
    cb: int
    capacity: int
    dtype: object
    transpose_left: bool
    transpose_right: bool
    chained_left: bool
    chained_right: bool
    gram: bool


def _csr(buffers):
    if not isinstance(buffers, tuple) or len(buffers) != 3:
        raise TypeError("Each CSR must be a tuple of offsets, columns and values")
    return buffers


def _columns(n):
    if isinstance(n, bool) or not isinstance(n, Integral) or not 0 < n <= 0x7FFFFFFF:
        raise ValueError("Column counts must be positive i32 dimensions")
    return int(n)


def prepare_product(left, right, out, status, left_extent, right_extent, extent, left_cols, right_cols,
                    transpose_left, transpose_right, left_status, right_status, diagonal, gram):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device CSR composition does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device CSR composition requires CPU, CUDA or Vulkan")
    if not all(isinstance(e, DeviceExtent) for e in (left_extent, extent) + (() if gram else (right_extent,))):
        raise TypeError("Expected DeviceExtent objects for inputs and output")
    if not isinstance(transpose_left, bool) or not isinstance(transpose_right, bool):
        raise TypeError("Transpose flags must be boolean")
    ac = _columns(left_cols)
    bc = ac if gram else _columns(right_cols)
    arrays = {}
    arrays["a_offsets"], arrays["a_columns"], arrays["a_values"] = _csr(left)
    arrays["a_state"] = left_extent.state
    if gram:
        arrays["diagonal"] = diagonal
    else:
        arrays["b_offsets"], arrays["b_columns"], arrays["b_values"] = _csr(right)
        arrays["b_state"] = right_extent.state
    arrays["offsets"], arrays["columns"], arrays["values"] = _csr(out)
    arrays.update(state=extent.state, status=status)
    for name, buf in (("left_status", left_status), ("right_status", right_status)):
        if buf is not None:
            arrays[name] = buf
    dtype = check_sparse_arrays(arrays, arrays.keys() - {"a_values", "b_values", "values", "diagonal"})
    ar = int(arrays["a_offsets"].shape[0]) - 1
    br = ar if gram else int(arrays["b_offsets"].shape[0]) - 1
    m, inner = (ac, ar) if transpose_left else (ar, ac)
    if min(ar, br) <= 0 or inner != (bc if transpose_right else br):
        raise ValueError("Expected compatible positive matrix dimensions after transposition")
    if (m + 1) * 4 > 0x7FFFFFFF:
        raise ValueError("Output offsets exceed the signed 32-bit byte range")
    if arrays["offsets"].shape != (m + 1,):
        raise ValueError("Output offsets must have one more entry than output rows")
    if gram and diagonal.shape != (ar,):
        raise ValueError("Provide one diagonal weight per source row")
    for prefix, count in (("a_", left_extent), ("b_", right_extent), ("", extent)):
        if gram and prefix == "b_":
            continue
        cap = count.capacity
        if cap <= 0 or cap * (8 if dtype == ti.f64 else 4) > 0x7FFFFFFF:
            raise ValueError("Expected positive capacities within signed 32-bit byte range")
        if arrays[prefix + "columns"].shape != (cap,) or arrays[prefix + "values"].shape != (cap,):
            raise ValueError("Column and value storage must match the corresponding capacity")
        if count.state.shape != (2,):
            raise ValueError("Each extent requires two state entries")
    for key in ("left_status", "right_status", "status"):
        if key in arrays and arrays[key].shape != (1,):
            raise ValueError("Each status must have length one")

    options = _Layout(ar, ac, br, bc, left_extent.capacity, left_extent.capacity if gram else right_extent.capacity,
                      extent.capacity, dtype, transpose_left, transpose_right,
                      left_status is not None, right_status is not None, gram)
    a = ("a_offsets", "a_columns", "a_values", "a_state")
    # Gram reuses a single validated set of read ports. Absent optional
    # arguments use existing read ports that the specialization never reads.
    b = a if gram else ("b_offsets", "b_columns", "b_values", "b_state")
    ports = a + b + (
        "diagonal" if gram else "a_values",
        "left_status" if options.chained_left else "a_state",
        "right_status" if options.chained_right else "a_state",
        "offsets", "columns", "values", "state", "status",
    )
    return _kernel(options), ports, arrays, options


@lru_cache(maxsize=128)
def _kernel(o):
    dtype = o.dtype
    index = ti.types.ndarray(ti.i32, 1)
    vector = ti.types.ndarray(dtype, 1)
    rows = o.ac if o.transpose_left else o.ar
    check_a = _csr_index_check(o.ar, o.ac, o.ca)
    check_b = _csr_index_check(o.br, o.bc, o.cb)
    _, invalid, product, add, _, _, _, _, _ = _arithmetic(dtype, rows, o.capacity)

    @ti.func
    def insert(cols: ti.template(), vals: ti.template(), start, end, col, value):
        # Search the sorted part of the current row before testing capacity.
        # Even a full output may still receive duplicate contributions.
        lo, hi = start, end
        while lo < hi:
            mid = lo + (hi - lo) // 2
            if cols[mid] < col:
                lo = mid + 1
            else:
                hi = mid
        found = False
        if lo < end:
            found = cols[lo] == col
        code = 0
        if found:
            updated, bad = add(vals[lo], value)
            if bad:
                code = 4
            else:
                vals[lo] = updated
        elif end >= o.capacity:
            code = 6
        else:
            j = end
            while j > lo:
                cols[j], vals[j] = cols[j - 1], vals[j - 1]
                j -= 1
            cols[lo], vals[lo] = col, value
            end += 1
        return end, code

    @ti.func
    def contribute(cols: ti.template(), vals: ti.template(), start, end, col, x, y, weight):
        value, code = dtype(0.0), 0
        if x != 0 and y != 0 and weight != 0:
            value, bad = product(x, y)
            if bad:
                code = 4
            elif ti.static(o.gram):
                value, lost = product(value, weight)
                if lost:
                    code = 4
        if code == 0:
            end, code = insert(cols, vals, start, end, col, value)
        return end, code

    @ti.func
    def bounds(offsets: ti.template(), row, count: ti.template(), transpose: ti.template()):
        if ti.static(transpose):
            return 0, offsets[count]
        else:
            return offsets[row], offsets[row + 1]

    @ti.func
    def position(offsets: ti.template(), columns: ti.template(), entry, row, cursor, transpose: ti.template()):
        # In a transpose, stream the stored prefix and recover the source
        # row only for matching columns. Validated end offsets bound cursor.
        match, col = True, columns[entry]
        if ti.static(transpose):
            match = col == row
            if match:
                while entry >= offsets[cursor + 1]:
                    cursor += 1
                col = cursor
        return match, col, cursor

    @ti.kernel
    def multiply(ao: index, aj: index, av: vector, sa: index, bo: index, bj: index, bv: vector, sb: index,
                 diagonal: vector, pa: index, pb: index, offsets: index, cols: index, vals: vector,
                 state: index, status: index):
        for writer in range(1):
            upstream = 0
            if ti.static(o.chained_left):
                if pa[0] != 0:
                    upstream = 5
            if ti.static(o.chained_right):
                if pb[0] != 0:
                    upstream = 5
            code = check_a(ao, aj, sa, upstream)
            if ti.static(not o.gram):
                if code == 0:
                    code = check_b(bo, bj, sb, 0)
            if code == 0:
                for i in range(sa[0]):
                    if invalid(av[i]):
                        code = 4
                if ti.static(o.gram):
                    for r in range(o.ar):
                        if ao[r] != ao[r + 1] and invalid(diagonal[r]):
                            code = 4
                else:
                    for i in range(sb[0]):
                        if invalid(bv[i]):
                            code = 4
            total = 0
            if code == 0:
                for r in range(rows):
                    start = total
                    offsets[r] = start
                    first, last = bounds(ao, r, o.ar, o.transpose_left)
                    left_row = 0
                    for a in range(first, last):
                        use_a, k, left_row = position(ao, aj, a, r, left_row, o.transpose_left)
                        if use_a:
                            weight = dtype(1.0)
                            if ti.static(o.gram):
                                weight = diagonal[k]
                            begin, stop = bounds(bo, k, o.br, o.transpose_right)
                            right_row = 0
                            for b in range(begin, stop):
                                use_b, col, right_row = position(bo, bj, b, k, right_row, o.transpose_right)
                                if use_b:
                                    total, code = contribute(cols, vals, start, total, col, av[a], bv[b], weight)
                                    if code != 0:
                                        break
                            if code != 0:
                                break
                    if code != 0:
                        break
            if code != 0:
                total = 0
                for r in range(rows):
                    offsets[r] = 0
            offsets[rows] = total
            for e in range(total, o.capacity):
                cols[e], vals[e] = -1, dtype(0.0)
            state[0], state[1] = total, ti.cast(code != 0, ti.i32)
            status[0] = code

    return multiply


def device_csr_product(left, right, out, status, *, left_extent, right_extent, extent, left_cols, right_cols,
                       transpose_left=False, transpose_right=False, left_status=None, right_status=None):
    """Compose disjoint CSR triples (offsets, columns, values) into a third triple.

    Column counts describe the stored operands before transposition. Output
    columns increase strictly within each row, including structural zeros.
    No workspace is required. Chain status and extent into the next operation.
    """
    kernel, ports, arrays, _ = prepare_product(
        left, right, out, status, left_extent, right_extent, extent, left_cols, right_cols,
        transpose_left, transpose_right, left_status, right_status, None, False,
    )
    kernel(*(arrays[k] for k in ports))


def device_csr_gram(source, diagonal, out, status, *, source_extent, extent, cols, upstream_status=None):
    """Form A.T @ diag(diagonal) @ A using a single CSR source binding.

    Supply one same-precision weight per stored row. Only nonempty rows use
    their weights. A zero weight preserves the structural contributions.
    """
    kernel, ports, arrays, _ = prepare_product(
        source, None, out, status, source_extent, None, extent, cols, None,
        True, False, upstream_status, None, diagonal, True,
    )
    kernel(*(arrays[k] for k in ports))
