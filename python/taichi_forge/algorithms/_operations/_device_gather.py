"""Gather scalar columns using two independently published device extents."""

from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._operations._device_indexed import columns, prepare_indexed


def prepare_gather(sources, indices, outputs, output_extent, status, source_extent, index_extent):
    dispatches, arrays = prepare_indexed(
        sources, indices, outputs, output_extent, status, source_extent, index_extent, scatter_sum=False
    )
    for i, src in enumerate(sources):
        dispatches.append((_copy_kernel(src.dtype), (f"src{i}", "indices", f"dst{i}", "output_state")))
    return dispatches, arrays


@lru_cache(maxsize=6)
def _copy_kernel(dtype):
    @ti.kernel
    def copy_column(
        source: ti.types.ndarray(dtype, 1),
        indices: ti.types.ndarray(ti.i32, 1),
        output: ti.types.ndarray(dtype, 1),
        output_state: ti.types.ndarray(ti.i32, 1),
    ):
        for j in output:
            if j < ti.device_extent_count(output_state):
                output[j] = source[indices[j]]
            else:
                output[j] = ti.cast(0, dtype)

    return copy_column


def device_gather(values, indices, output, output_extent, status, *, source_extent, index_extent):
    """Gather one column or matching sequences of scalar columns in index order.

    Supply disjoint 1D ndarrays. All inputs have source_extent.capacity
    elements. The i32 indices, each output and output_extent have the same
    positive capacity as index_extent. The active indices may repeat and
    must each be below the current source count and nonnegative.

    status[0] is 0 for success, 1 for an invalid count or upstream overflow,
    and 2 for an invalid active index. Success zeroes the unused tail.
    Failure zeroes every output column and publishes an overflowed empty
    extent. Keep the bindings and input contents stable through completion.
    """
    dispatches, arrays = prepare_gather(
        columns(values), indices, columns(output), output_extent, status, source_extent, index_extent
    )
    for kernel, arguments in dispatches:
        kernel(*(arrays[name] for name in arguments))
