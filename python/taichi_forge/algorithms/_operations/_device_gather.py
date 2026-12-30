"""Gather records using two independently published device extents."""

from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._operations._device_indexed import columns, prepare_indexed, record_zero


def prepare_gather(sources, indices, outputs, output_extent, status, source_extent, index_extent):
    dispatches, arrays = prepare_indexed(
        sources, indices, outputs, output_extent, status, source_extent, index_extent, scatter_op=None
    )
    for i, src in enumerate(sources):
        # Avoid waking the whole CPU pool for small columns, but leave
        # bandwidth-heavy gathers on the default schedule.
        small_cpu = ti.cfg.arch == ti.cpu and output_extent.capacity * src._get_element_size() <= (1 << 20)
        args = (f"src{i}", "indices", f"dst{i}", "output_state")
        dispatches.append((_copy_kernel(src.element_type, small_cpu), args))
    return dispatches, arrays


@lru_cache(maxsize=128)
def _copy_kernel(dtype, small_cpu):
    zero = record_zero(dtype)

    @ti.kernel
    def copy_column(
        source: ti.types.ndarray(dtype, 1),
        indices: ti.types.ndarray(ti.i32, 1),
        output: ti.types.ndarray(dtype, 1),
        output_state: ti.types.ndarray(ti.i32, 1),
    ):
        if ti.static(small_cpu):
            ti.loop_config(parallelize=4)
        for j in output:
            if j < ti.device_extent_count(output_state):
                output[j] = source[indices[j]]
            else:
                output[j] = zero()

    return copy_column


def device_gather(values, indices, output, output_extent, status, *, source_extent, index_extent):
    """Gather one or more scalar, vector or matrix columns in index order.

    Supply disjoint 1D ndarrays with matching element types per pair.
    Source columns have source_extent.capacity records. The i32 indices,
    outputs and output_extent have the same positive capacity as index_extent. The active indices may repeat and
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
