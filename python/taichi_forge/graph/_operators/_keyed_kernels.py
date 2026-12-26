"""Device kernels shared by ordinary and Graph reductions over unsorted IDs."""

from functools import lru_cache

import taichi_forge as ti
from taichi_forge.graph._operators._reduction_ops import indexed_combiner, partition_identity, reduction_combiner


@lru_cache(maxsize=128)
def keyed_kernels(dtype, op, count, groups, *, indexed=False, bounded=False):
    initial = partition_identity(dtype, op)
    combine = reduction_combiner(dtype, op)

    @ti.kernel
    def clear(output: ti.types.ndarray(dtype, ndim=1)):
        for group in range(groups):
            output[group] = initial()

    @ti.kernel
    def aggregate(
        keys: ti.types.ndarray(ti.i32, ndim=1),
        values: ti.types.ndarray(dtype, ndim=1),
        output: ti.types.ndarray(dtype, ndim=1),
    ):
        if ti.static(dtype in (ti.i32, ti.u32)):
            for i in range(count):
                key = keys[i]
                if 0 <= key < groups:
                    if ti.static(op == "sum"):
                        ti.atomic_add(output[key], values[i])
                    elif ti.static(op == "min"):
                        ti.atomic_min(output[key], values[i])
                    else:
                        ti.atomic_max(output[key], values[i])
        else:
            # A single device writer visits each item once. This preserves
            # input order for floating sums and needs no 64-bit atomics.
            for _ in range(1):
                for i in range(count):
                    key = keys[i]
                    if 0 <= key < groups:
                        previous = output[key]
                        output[key] = combine(previous, values[i])

    if not indexed and not bounded:
        return clear, aggregate

    @ti.func
    def limit(state: ti.template()):
        # DeviceExtent.publish already clamps. Protect against a raw AOT
        # binding outside that contract without altering the producer state.
        return ti.min(count, ti.max(0, ti.device_extent_count(state)))

    if not indexed:
        @ti.kernel
        def bounded_values(
            keys: ti.types.ndarray(ti.i32, 1),
            values: ti.types.ndarray(dtype, 1),
            output: ti.types.ndarray(dtype, 1),
            state: ti.types.ndarray(ti.i32, 1),
        ):
            for _ in range(1):
                for i in range(limit(state)):
                    key = keys[i]
                    if 0 <= key < groups:
                        output[key] = combine(output[key], values[i])

        return clear, bounded_values

    select_pair = indexed_combiner(dtype, op)

    @ti.kernel
    def clear_pairs(output: ti.types.ndarray(dtype, 1), indices: ti.types.ndarray(ti.i32, 1)):
        for group in range(groups):
            output[group], indices[group] = initial(), -1

    @ti.func
    def fold(keys: ti.template(), values: ti.template(), output: ti.template(), indices: ti.template(), end):
        # One writer owns both fields throughout the fold. A pair of
        # independent atomics would permit a value and index to disagree.
        for i in range(end):
            key = keys[i]
            if 0 <= key < groups:
                best, origin = select_pair(output[key], indices[key], values[i], i)
                output[key], indices[key] = best, origin

    @ti.kernel
    def pairs(
        keys: ti.types.ndarray(ti.i32, 1),
        values: ti.types.ndarray(dtype, 1),
        output: ti.types.ndarray(dtype, 1),
        indices: ti.types.ndarray(ti.i32, 1),
    ):
        for _ in range(1):
            fold(keys, values, output, indices, count)

    @ti.kernel
    def bounded_pairs(
        keys: ti.types.ndarray(ti.i32, 1),
        values: ti.types.ndarray(dtype, 1),
        output: ti.types.ndarray(dtype, 1),
        indices: ti.types.ndarray(ti.i32, 1),
        state: ti.types.ndarray(ti.i32, 1),
    ):
        for _ in range(1):
            fold(keys, values, output, indices, limit(state))

    return clear_pairs, bounded_pairs if bounded else pairs
