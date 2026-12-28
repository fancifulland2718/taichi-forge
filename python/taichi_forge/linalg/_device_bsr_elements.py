"""Shared finite-element connectivity and slot-local BSR assembly."""

from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._operations._device_sparse import check_record_arrays
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.lang.matrix import MatrixNdarray, VectorNdarray
from taichi_forge.linalg._device_coo_to_csr import coo_record_checks
from taichi_forge.linalg._device_csr_matvec import _csr_index_check


def _topology(connectivity, row_offsets, columns, targets, pattern_status, extent, pattern_extent):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device element assembly does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device element assembly requires CPU, CUDA or Vulkan")
    if not isinstance(extent, DeviceExtent) or not isinstance(pattern_extent, DeviceExtent):
        raise TypeError("Both extents must be DeviceExtent objects")
    return dict(
        connectivity=connectivity, row_offsets=row_offsets, columns=columns, targets=targets,
        pattern_status=pattern_status, state=extent.state, pattern_state=pattern_extent.state,
    )


def _layout(arrays, extent, pattern_extent, upstream_status, records=None):
    kinds = {"connectivity": VectorNdarray}
    types = {"connectivity": ti.i32}
    if records:
        kinds.update(records)
        types.update(dict.fromkeys(records, arrays["values"].dtype))
    if upstream_status is not None:
        arrays["upstream_status"] = upstream_status
    check_record_arrays(arrays, types, payloads=records or (), record_types=kinds)
    m = arrays["connectivity"].n
    rows = int(arrays["row_offsets"].shape[0]) - 1
    elements, capacity = extent.capacity, pattern_extent.capacity
    if m not in (2, 4) or min(rows, elements, capacity) <= 0:
        raise ValueError("Expected two or four nodes per element and positive dimensions")
    sizes = dict(connectivity=elements, columns=capacity, targets=rows+elements*m*m, pattern_status=1)
    for key, length in sizes.items():
        if arrays[key].shape != (length,):
            raise ValueError(f"{key} must have length {length}")
    return rows, m, elements, capacity


def prepare_element_pattern(
    connectivity, row_offsets, columns, targets, pattern_status, extent, pattern_extent, upstream_status,
):
    arrays = _topology(connectivity, row_offsets, columns, targets, pattern_status, extent, pattern_extent)
    layout = _layout(arrays, extent, pattern_extent, upstream_status)
    if upstream_status is not None and upstream_status.shape != (1,):
        raise ValueError("upstream_status must have length one")
    ports = tuple(arrays) if upstream_status is not None else (*arrays, "state")
    return _pattern_kernel(*layout, upstream_status is not None), ports, arrays


def prepare_batch_assemble(
    connectivity, row_offsets, columns, targets, pattern_status, local_blocks, local_loads, diagonal, loads,
    values, rhs, status, extent, pattern_extent, active, upstream_status,
):
    if not isinstance(values, MatrixNdarray) or values.dtype not in (ti.f32, ti.f64):
        raise TypeError("values must contain f32 or f64 matrix records")
    arrays = _topology(connectivity, row_offsets, columns, targets, pattern_status, extent, pattern_extent)
    arrays.update(local_blocks=local_blocks, local_loads=local_loads, diagonal=diagonal, loads=loads,
                  values=values, rhs=rhs, status=status, active=active)
    matrices = ("local_blocks", "diagonal", "values")
    vectors = ("local_loads", "loads", "rhs")
    records = {**dict.fromkeys(matrices, MatrixNdarray), **dict.fromkeys(vectors, VectorNdarray)}
    layout = _layout(arrays, extent, pattern_extent, upstream_status, records)
    rows, m, elements, capacity = layout
    slots, d = int(active.shape[0]), values.n
    if slots <= 0 or d not in (2, 3):
        raise ValueError("Expected positive batch size and 2x2 or 3x3 blocks")
    if any((arrays[k].n, arrays[k].m) != (d, d) for k in matrices) or any(arrays[k].n != d for k in vectors):
        raise ValueError("All block and load widths must agree")
    sizes = dict(local_blocks=elements*m*(m+1)//2, local_loads=elements*m, diagonal=rows,
                 loads=rows, values=capacity, rhs=rows, status=1, upstream_status=1)
    for key, length in sizes.items():
        if key in arrays and arrays[key].shape != (slots*length,):
            raise ValueError(f"{key} must have length {slots*length}")
    ports = tuple(arrays) if upstream_status is not None else (*arrays, "active")
    return _assemble_kernel(*layout, slots, d, values.dtype, upstream_status is not None), ports, arrays


def _connectivity(rows, m):
    @ti.func
    def valid(nodes: ti.template(), count):
        ok = True
        for e in range(count):
            for i in range(m):
                r = nodes[e][i]
                if r < 0 or r >= rows:
                    ok = False
                for j in range(i):
                    if nodes[e][j] == r:
                        ok = False
        return ok

    @ti.func
    def coordinate(nodes: ti.template(), key):
        # Implicit stream of node diagonals followed by directed local pairs.
        r, c = key, key
        if key >= rows:
            p = key - rows
            e = p // (m*m)
            r, c = nodes[e][p // m % m], nodes[e][p % m]
        return r, c

    return valid, coordinate


@lru_cache(maxsize=128)
def _pattern_kernel(rows, m, elements, capacity, chained):
    index = ti.types.ndarray(ti.i32, 1)
    cells = ti.types.ndarray(ti.types.vector(m, ti.i32), 1)
    valid, coordinate = _connectivity(rows, m)

    @ti.func
    def locate(nodes: ti.template(), keys: ti.template(), used, key):
        r, c = coordinate(nodes, key)
        lo, hi = 0, used
        while lo < hi:
            mid = lo + (hi-lo)//2
            a, b = coordinate(nodes, keys[mid])
            if a < r or (a == r and b < c):
                lo = mid + 1
            else:
                hi = mid
        found = False
        if lo < used:
            a, b = coordinate(nodes, keys[lo])
            found = a == r and b == c
        return lo, found

    @ti.kernel
    def build(
        nodes: cells, offsets: index, columns: index, targets: index, status: index,
        state: index, result: index, upstream: index,
    ):
        for _ in range(1):
            size = state[0]
            code = 0
            if ti.static(chained):
                if upstream[0] != 0:
                    code = 5
            if code == 0:
                if size < 0 or size > elements or state[1] != 0:
                    code = 4
                elif not valid(nodes, size):
                    code = 2
            used, count = 0, 0
            if code == 0:
                count = rows + size*m*m
                # Use columns as sorted source IDs until all positions settle.
                for key in range(count):
                    pos, found = locate(nodes, columns, used, key)
                    if not found:
                        if used == capacity:
                            code = 1
                            break
                        for j in range(used-pos):
                            columns[used-j] = columns[used-j-1]
                        columns[pos] = key
                        used += 1
            if code != 0:
                used, count = 0, 0
            for key in range(count):
                pos, _found = locate(nodes, columns, used, key)
                targets[key] = pos
            for key in range(count, rows + elements*m*m):
                targets[key] = -1
            for r in range(rows+1):
                offsets[r] = 0
            for k in range(used):
                r, c = coordinate(nodes, columns[k])
                offsets[r+1] = offsets[r+1] + 1
                columns[k] = c
            for r in range(rows):
                offsets[r+1] = offsets[r+1] + offsets[r]
            for k in range(used, capacity):
                columns[k] = -1
            result[0] = used
            result[1] = ti.cast(code != 0, ti.i32)
            status[0] = code

    return build


@lru_cache(maxsize=128)
def _assemble_kernel(rows, m, elements, capacity, slots, d, dtype, chained):
    index = ti.types.ndarray(ti.i32, 1)
    cells = ti.types.ndarray(ti.types.vector(m, ti.i32), 1)
    vectors = ti.types.ndarray(ti.types.vector(d, dtype), 1)
    blocks = ti.types.ndarray(ti.types.matrix(d, d, dtype), 1)
    valid, coordinate = _connectivity(rows, m)
    check = _csr_index_check(rows, rows, capacity)
    invalid, invalid_sum = coo_record_checks(dtype, ())
    upper = m*(m+1)//2

    @ti.func
    def validate(
        nodes: ti.template(), offsets: ti.template(), columns: ti.template(), targets: ti.template(),
        state: ti.template(), pattern: ti.template(), values: ti.template(), base,
    ):
        code = 0
        size, used = state[0], pattern[0]
        if size < 0 or size > elements or state[1] != 0 or used < 0 or used > capacity or pattern[1] != 0:
            code = 4
        elif check(offsets, columns, pattern, 0) != 0 or not valid(nodes, size):
            code = 2
        if code == 0:
            for r in range(rows):
                for k in range(offsets[r]+1, offsets[r+1]):
                    if columns[k-1] >= columns[k]:
                        code = 2
            count = rows + size*m*m
            if size < elements:
                if targets[count] != -1:
                    code = 2
            # A valid target must still point to this exact directed pair.
            # Mark coverage in the slot's output before writing numerical data.
            for key in range(count):
                r, c = coordinate(nodes, key)
                k = targets[key]
                if k < offsets[r] or k >= offsets[r+1]:
                    code = 2
                elif columns[k] != c:
                    code = 2
                else:
                    values[base+k][0, 0] = dtype(1.0)
            for k in range(used):
                if values[base+k][0, 0] == 0:
                    code = 2
                values[base+k][0, 0] = dtype(0.0)
        return code

    @ti.func
    def clear(values: ti.template(), rhs: ti.template(), base, vb):
        for k in range(capacity):
            values[base+k] = ti.Matrix.zero(dtype, d, d)
        for r in range(rows):
            rhs[vb+r] = ti.Vector.zero(dtype, d)

    @ti.func
    def add_load(src: ti.template(), i, out: ti.template(), j):
        failed = False
        for u in range(d):
            a, b = out[j][u], src[i][u]
            total = a + b
            if invalid(b) or invalid_sum(a, b, total):
                failed = True
            out[j][u] = total
        return failed

    @ti.func
    def add_block(src: ti.template(), i, out: ti.template(), forward, reverse):
        failed = False
        for u, v in ti.ndrange(d, d):
            a, b = out[forward][u, v], src[i][u, v]
            total = a + b
            if invalid(b) or invalid_sum(a, b, total):
                failed = True
            if forward == reverse:
                if b != src[i][v, u]:
                    failed = True
            else:
                out[reverse][v, u] = total
            out[forward][u, v] = total
        return failed

    @ti.kernel
    def assemble(
        nodes: cells, offsets: index, columns: index, targets: index, built: index,
        state: index, pattern: index, local_blocks: blocks, local_loads: vectors,
        diagonal: blocks, loads: vectors, values: blocks, rhs: vectors, status: index,
        active: index, upstream: index,
    ):
        for slot in range(slots):
            base, vb = slot*capacity, slot*rows
            clear(values, rhs, base, vb)
            code = 0
            if active[slot] == 0:
                code = 6
            elif active[slot] != 1:
                code = 2
            elif built[0] != 0:
                code = 5
            if ti.static(chained):
                if code == 0 and upstream[slot] != 0:
                    code = 5
            if code == 0:
                code = validate(nodes, offsets, columns, targets, state, pattern, values, base)
            if code == 0:
                for r in range(rows):
                    pos = base + targets[r]
                    if add_block(diagonal, vb+r, values, pos, pos):
                        code = 3
                    if add_load(loads, vb+r, rhs, vb+r):
                        code = 3
                for e in range(state[0]):
                    if code != 0:
                        break
                    src = slot*elements + e
                    start = rows + e*m*m
                    k = src*upper
                    for i in range(m):
                        if add_load(local_loads, src*m+i, rhs, vb+nodes[e][i]):
                            code = 3
                        for j in range(i, m):
                            fwd = base + targets[start+i*m+j]
                            rev = base + targets[start+j*m+i]
                            if add_block(local_blocks, k, values, fwd, rev):
                                code = 3
                            k += 1
            if code != 0:
                clear(values, rhs, base, vb)
            status[slot] = code

    return assemble


def device_bsr_element_pattern(
    connectivity, row_offsets, columns, targets, pattern_status, *, extent, pattern_extent, upstream_status=None,
):
    """Build a shared BSR pattern from an active prefix of distinct local node IDs.

    Use i32 vectors of width m (2 or 4). R = len(row_offsets)-1 includes
    isolated nodes. targets has R diagonal entries then extent.capacity*m*m
    directed positions in local row-major order. Rebuild after any topology,
    order or active count change. Retain all arrays disjoint until completion.
    """
    kernel, ports, arrays = prepare_element_pattern(
        connectivity, row_offsets, columns, targets, pattern_status, extent, pattern_extent, upstream_status,
    )
    kernel(*(arrays[name] for name in ports))


def device_bsr_batch_assemble(
    connectivity, row_offsets, columns, targets, pattern_status, local_blocks, local_loads, diagonal, loads,
    values, rhs, status, *, extent, pattern_extent, active, upstream_status=None,
):
    """Overwrite BSR values and RHS from nodal data and upper block triangles.

    Store each slot at full capacity. Per element supply m*(m+1)//2 blocks
    (i,j) in row order with j >= i and m loads. Diagonal blocks must be
    symmetric. Sum nodal data first, then elements in order. A failed slot
    clears both outputs. Chain status to the solve. Inputs and pattern stay
    read-only in flight. Keep all disjoint buffers alive until completion.
    """
    kernel, ports, arrays = prepare_batch_assemble(
        connectivity, row_offsets, columns, targets, pattern_status, local_blocks, local_loads, diagonal, loads,
        values, rhs, status, extent, pattern_extent, active, upstream_status,
    )
    kernel(*(arrays[name] for name in ports))
