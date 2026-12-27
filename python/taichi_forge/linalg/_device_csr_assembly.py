"""Storage checks and bounded sorted rows shared by the CSR assembly kernels."""

from numbers import Integral

import taichi_forge as ti


def csr_tuple(buffers):
    if not isinstance(buffers, tuple) or len(buffers) != 3:
        raise TypeError("Each CSR must be a tuple of offsets, columns and values")
    return buffers


def column_count(n):
    if isinstance(n, bool) or not isinstance(n, Integral) or not 0 < n <= 0x7FFFFFFF:
        raise ValueError("Column counts must be positive i32 dimensions")
    return int(n)


def check_storage(arrays, prefix, count, dtype):
    cap = count.capacity
    if cap <= 0 or cap * (8 if dtype == ti.f64 else 4) > 0x7FFFFFFF:
        raise ValueError("Expected positive capacities within signed 32-bit byte range")
    if arrays[prefix + "columns"].shape != (cap,) or arrays[prefix + "values"].shape != (cap,):
        raise ValueError("Column and value storage must match the corresponding capacity")
    if count.state.shape != (2,):
        raise ValueError("Each extent requires two state entries")


def row_inserter(capacity, add):
    insert_at = slot_row_inserter(capacity, add)

    @ti.func
    def insert(cols: ti.template(), vals: ti.template(), start, end, col, value):
        return insert_at(cols, vals, start, end, col, value, 0)

    return insert


def slot_row_inserter(capacity, add):
    @ti.func
    def insert(cols: ti.template(), vals: ti.template(), start, end, col, value, base):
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
        elif end >= base + capacity:
            code = 6
        else:
            j = end
            while j > lo:
                cols[j], vals[j] = cols[j - 1], vals[j - 1]
                j -= 1
            cols[lo], vals[lo] = col, value
            end += 1
        return end, code

    return insert


def publisher(rows, capacity):
    @ti.func
    def finish(offsets: ti.template(), cols: ti.template(), vals: ti.template(),
               state: ti.template(), status: ti.template(), size, code):
        total = size
        if code != 0:
            total = 0
            for r in range(rows):
                offsets[r] = 0
        offsets[rows] = total
        for e in range(total, capacity):
            cols[e], vals[e] = -1, 0
        state[0], state[1] = total, ti.cast(code != 0, ti.i32)
        status[0] = code

    return finish
