"""Overwrite target columns with sums of device-indexed contributions."""

from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._operations._device_indexed import columns, prepare_indexed


def prepare_scatter_sum(sources, indices, outputs, output_extent, status, contribution_extent, target_extent):
    dispatches, arrays = prepare_indexed(
        sources, indices, outputs, output_extent, status, target_extent, contribution_extent, scatter_sum=True
    )
    for i, src in enumerate(sources):
        args = (f"src{i}", "indices", f"dst{i}", "contribution_state", "output_state")
        dispatches.append((_sum_kernel(src.dtype), args))
    return dispatches, arrays


@lru_cache(maxsize=6)
def _sum_kernel(dtype):
    payload = ti.types.ndarray(dtype, 1)
    vector = ti.types.ndarray(ti.i32, 1)

    @ti.kernel
    def sum_column(values: payload, indices: vector, output: payload, records: vector, result: vector):
        # A single writer preserves contribution order without requiring atomics.
        for _ in range(1):
            for i in range(output.shape[0]):
                output[i] = ti.cast(0, dtype)
            if not ti.device_extent_overflowed(result):
                for j in range(ti.device_extent_count(records)):
                    target = indices[j]
                    output[target] = output[target] + values[j]

    return sum_column


def device_scatter_sum(values, indices, output, output_extent, status, *, contribution_extent, target_extent):
    """Sum one or more scalar columns by target, overwriting all output slots.

    Supply disjoint 1D ndarrays. Values and i32 indices have the contribution
    capacity. Outputs and their independent extent have the target capacity.
    Only active records contribute, in input order and in the column dtype.
    All integer partial sums must fit. Keep inputs stable through completion.

    status[0] is 0 on success, 1 on invalid lengths or upstream overflow,
    2 on an invalid active target. Success publishes the target count even
    without contributions. Failure zeroes all columns and publishes [0, 1].
    """
    dispatches, arrays = prepare_scatter_sum(
        columns(values), indices, columns(output), output_extent, status, contribution_extent, target_extent
    )
    for kernel, arguments in dispatches:
        kernel(*(arrays[name] for name in arguments))
