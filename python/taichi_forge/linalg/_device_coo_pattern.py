"""Prepare a bounded coordinate pattern once and refill its values on device."""

from functools import lru_cache
from numbers import Integral

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._operations._device_sparse import check_record_arrays, check_sparse_arrays
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.lang.matrix import MatrixNdarray
from taichi_forge.linalg._device_coo_to_csr import check_block_records, coo_position, coo_record_checks
from taichi_forge.linalg._device_csr_matvec import _csr_index_check


def _validate(arrays, extent, pattern_extent, ncols, upstream_status, active=None):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("COO patterns do not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("COO patterns require CPU, CUDA or Vulkan")
    if not isinstance(extent, DeviceExtent) or not isinstance(pattern_extent, DeviceExtent):
        raise TypeError("Both extents must be DeviceExtent objects")
    if isinstance(ncols, bool) or not isinstance(ncols, Integral) or not 0 < ncols <= 0x7FFFFFFF:
        raise ValueError("ncols must be a positive i32 dimension")
    arrays.update(state=extent.state, pattern_state=pattern_extent.state)
    if upstream_status is not None:
        arrays["upstream_status"] = upstream_status
    if active is not None:
        arrays["active"] = active
    dtype, shape = None, ()
    if "values" not in arrays:
        check_record_arrays(arrays, {})
    elif isinstance(arrays["values"], MatrixNdarray):
        dtype, shape = check_block_records(arrays, "output_values", block_output=True)
    else:
        dtype = check_sparse_arrays(arrays, arrays.keys() - {"values", "output_values"})
    rows = int(arrays["row_offsets"].shape[0]) - 1
    inputs, outputs = extent.capacity, pattern_extent.capacity
    if min(rows, inputs, outputs) <= 0:
        raise ValueError("Row count and extent capacities must be positive")
    slots = int(active.shape[0]) if active is not None else 1
    if active is not None and (slots <= 0 or rows != ncols or shape not in ((2, 2), (3, 3))):
        raise ValueError("Batch update requires positive slots and a square BSR pattern of 2x2 or 3x3 blocks")
    sizes = dict(
        row_indices=inputs, column_indices=inputs, targets=inputs, columns=outputs,
        values=slots*inputs, output_values=slots*outputs, status=slots, pattern_status=1, upstream_status=slots,
        state=2, pattern_state=2,
    )
    for name, size in sizes.items():
        if name in arrays and arrays[name].shape != (size,):
            raise ValueError(f"{name} must have length {size}")
    ports = tuple(k for k in arrays if k != "active")
    if upstream_status is None:
        ports += ("state",)
    if active is not None:
        ports += ("active",)
    return ports, (rows, int(ncols), inputs, outputs, upstream_status is not None), dtype, shape


def prepare_pattern(
    row_indices, column_indices, row_offsets, columns, targets, status, extent, output_extent, ncols, upstream_status,
):
    arrays = dict(
        row_indices=row_indices, column_indices=column_indices, row_offsets=row_offsets,
        columns=columns, targets=targets, status=status,
    )
    ports, options, _, _ = _validate(arrays, extent, output_extent, ncols, upstream_status)
    return _pattern_kernel(*options), ports, arrays


def prepare_update(
    values, row_offsets, columns, targets, pattern_status, output_values, status,
    extent, pattern_extent, ncols, upstream_status, active=None,
):
    arrays = dict(
        values=values, row_offsets=row_offsets, columns=columns, targets=targets,
        pattern_status=pattern_status, output_values=output_values, status=status,
    )
    ports, options, dtype, shape = _validate(arrays, extent, pattern_extent, ncols, upstream_status, active)
    slots = int(active.shape[0]) if active is not None else 0
    return _update_kernel(*options, dtype, shape, slots), ports, arrays


@lru_cache(maxsize=128)
def _pattern_kernel(rows, cols, inputs, outputs, chained):
    index = ti.types.ndarray(ti.i32, 1)

    @ti.kernel
    def build(
        rr: index, cc: index, offsets: index, keys: index, targets: index, status: index,
        state: index, result: index, upstream: index,
    ):
        for _ in range(1):
            size = state[0]
            code = 0
            if ti.static(chained):
                if upstream[0] != 0:
                    code = 5
            if code == 0 and (size < 0 or size > inputs or state[1] != 0):
                code = 4

            # Use offsets as row heads and targets as links until publication.
            # Prepend in reverse so each row visits sources in input order.
            if code == 0:
                for r in range(rows):
                    offsets[r] = -1
                for k in range(size):
                    i = size - 1 - k
                    r = rr[i]
                    if r < 0 or r >= rows or cc[i] < 0 or cc[i] >= cols:
                        code = 2
                        break
                    targets[i] = offsets[r]
                    offsets[r] = i

            used = 0
            if code == 0:
                for r in range(rows):
                    i = offsets[r]
                    start = used
                    offsets[r] = start
                    max_col = -1
                    while i >= 0:
                        link = targets[i]
                        col = cc[i]
                        pos = used
                        found = False
                        if col > max_col:
                            max_col = col
                        elif col == max_col:
                            pos = used - 1
                            found = True
                        else:
                            local, found = coo_position(rr, cc, keys, start, used - start, i)
                            pos = start + local

                        # A moving key heads a chain of equal contributions.
                        # The links use source indices, independent of position.
                        if found:
                            head = keys[pos]
                            targets[i] = targets[head]
                            targets[head] = i
                        else:
                            if used == outputs:
                                code = 1
                                break
                            for k in range(used - pos):
                                keys[used - k] = keys[used - k - 1]
                            keys[pos] = i
                            targets[i] = -1
                            used += 1
                        i = link
                    if code != 0:
                        break

            if code != 0:
                used = 0
                size = 0
                for r in range(rows):
                    offsets[r] = 0
            offsets[rows] = used
            # Publish each column once and give every duplicate its final ID.
            for k in range(used):
                i = keys[k]
                keys[k] = cc[i]
                while i >= 0:
                    link = targets[i]
                    targets[i] = k
                    i = link
            for i in range(size, inputs):
                targets[i] = -1
            for k in range(used, outputs):
                keys[k] = -1
            result[0] = used
            result[1] = ti.cast(code != 0, ti.i32)
            status[0] = code

    return build


@lru_cache(maxsize=128)
def _update_kernel(rows, cols, inputs, outputs, chained, dtype, shape, slots):
    index = ti.types.ndarray(ti.i32, 1)
    blocked = bool(shape)
    p, q = shape or (1, 1)
    payload = ti.types.ndarray(ti.types.matrix(p, q, dtype) if blocked else dtype, 1)
    check = _csr_index_check(rows, cols, outputs)
    invalid, invalid_sum = coo_record_checks(dtype, shape)

    @ti.func
    def clear(sums: ti.template(), base):
        for k in range(outputs):
            if ti.static(blocked):
                sums[base + k] = ti.Matrix.zero(dtype, p, q)
            else:
                sums[base + k] = dtype(0.0)

    @ti.func
    def refill(
        values: ti.template(), offsets: ti.template(), columns: ti.template(), targets: ti.template(),
        built: ti.template(), sums: ti.template(), status: ti.template(), state: ti.template(),
        pattern: ti.template(), upstream: ti.template(), slot, enabled,
    ):
        base = slot * outputs
        size, used = state[0], pattern[0]
        prior = built[0] != 0
        if ti.static(chained):
            prior = prior or upstream[slot] != 0
        code = 0
        if enabled == 0:
            code = 6
        elif enabled != 1:
            code = 2
        elif prior:
            code = 5
        elif size < 0 or size > inputs or state[1] != 0 or used < 0 or used > outputs or pattern[1] != 0:
            code = 4
        elif used > size or check(offsets, columns, pattern, 0) != 0:
            code = 2
        if code == 0:
            for r in range(rows):
                previous_col = -1
                for j in range(offsets[r], offsets[r + 1]):
                    if previous_col >= columns[j]:
                        code = 2
                    previous_col = columns[j]
            for i in range(size):
                if targets[i] < 0 or targets[i] >= used:
                    code = 2
            # The first unused map entry is the pattern's end marker. A
            # shortened count can otherwise silently discard a duplicate.
            if size < inputs:
                if targets[size] != -1:
                    code = 2

        clear(sums, base)
        if code == 0:
            # Every unique position must still have a contributor. Use the
            # private output as temporary marks only after checking all IDs.
            for i in range(size):
                if ti.static(blocked):
                    sums[base + targets[i]][0, 0] = dtype(1.0)
                else:
                    sums[base + targets[i]] = dtype(1.0)
            for k in range(used):
                if ti.static(blocked):
                    if sums[base + k][0, 0] == 0:
                        code = 2
                else:
                    if sums[base + k] == 0:
                        code = 2
            clear(sums, base)
        if code == 0:
            for i in range(size):
                value = values[slot * inputs + i]
                if invalid(value):
                    code = 3
                    break
                k = targets[i]
                previous = sums[base + k]
                total = previous + value
                if invalid_sum(previous, value, total):
                    code = 3
                    break
                sums[base + k] = total
            if code != 0:
                clear(sums, base)
        status[slot] = code

    if slots:
        @ti.kernel
        def batch(
            values: payload, offsets: index, columns: index, targets: index, built: index,
            sums: payload, status: index, state: index, pattern: index, upstream: index, active: index,
        ):
            for slot in range(slots):
                refill(values, offsets, columns, targets, built, sums, status, state, pattern, upstream,
                       slot, active[slot])

        return batch

    @ti.kernel
    def update(
        values: payload, offsets: index, columns: index, targets: index, built: index,
        sums: payload, status: index, state: index, pattern: index, upstream: index,
    ):
        for _ in range(1):
            refill(values, offsets, columns, targets, built, sums, status, state, pattern, upstream, 0, 1)

    return update


def device_coo_pattern(
    row_indices, column_indices, row_offsets, columns, targets, status,
    *, extent, output_extent, ncols, upstream_status=None,
):
    """Build sorted unique CSR or BSR coordinates and one target per input.

    All arrays are disjoint, compact 1D i32. The row count is len(row_offsets)-1.
    Keep both extents, offsets, columns, targets and status intact for updates.
    Rebuild explicitly if coordinates, order or count change.
    """
    kernel, ports, arrays = prepare_pattern(
        row_indices, column_indices, row_offsets, columns, targets, status,
        extent, output_extent, ncols, upstream_status,
    )
    kernel(*(arrays[name] for name in ports))


def device_coo_update(
    values, row_offsets, columns, targets, pattern_status, output_values, status,
    *, extent, pattern_extent, ncols, upstream_status=None,
):
    """Overwrite compressed scalars or matrices in original contribution order.

    Pass the pattern's input extent, output extent and status. Positions come
    from targets, not coordinates. The caller owns the contribution order.
    On failure only this output is zeroed. Pass status to the next consumer.
    """
    kernel, ports, arrays = prepare_update(
        values, row_offsets, columns, targets, pattern_status, output_values, status,
        extent, pattern_extent, ncols, upstream_status,
    )
    kernel(*(arrays[name] for name in ports))
