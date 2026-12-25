"""Fixed-array Graph kernels for unsorted dense group IDs."""

from functools import lru_cache

import taichi_forge as ti
from taichi_forge.graph._operators._reduction_ops import partition_identity, reduction_combiner


@lru_cache(maxsize=128)
def keyed_kernels(dtype, op, count, groups):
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

    return clear, aggregate
