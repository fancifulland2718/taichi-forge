"""Overwrite target columns by reducing device-indexed contributions."""

from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._operations._device_indexed import columns, prepare_indexed, record_zero


def prepare_scatter_sum(sources, indices, outputs, output_extent, status, contribution_extent, target_extent):
    return _prepare_scatter(sources, indices, outputs, output_extent, status, contribution_extent, target_extent, "sum")


def _prepare_scatter(sources, indices, outputs, output_extent, status, contribution_extent, target_extent, op):
    dispatches, arrays = prepare_indexed(
        sources, indices, outputs, output_extent, status, target_extent, contribution_extent, scatter_op=op
    )
    # A separate initialization task only pays for itself on large targets.
    parallel_clear = target_extent.capacity >= 16384 and ti.cfg.arch in (ti.cuda, ti.vulkan)
    for i, src in enumerate(sources):
        args = (f"src{i}", "indices", f"dst{i}", "contribution_state", "output_state")
        dispatches.append((_scatter_kernel(src.element_type, op, parallel_clear), args))
    return dispatches, arrays


@lru_cache(maxsize=128)
def _scatter_kernel(dtype, op, parallel_clear):
    from taichi_forge.graph._operators._reduction_ops import partition_identity, reduction_combiner

    zero = record_zero(dtype)
    combine = reduction_combiner(dtype, op)
    initial = zero if op == "sum" else partition_identity(dtype, op)
    payload = ti.types.ndarray(dtype, 1)
    vector = ti.types.ndarray(ti.i32, 1)

    @ti.func
    def initialize(output: ti.template(), result: ti.template(), i):
        if ti.static(op == "sum"):
            output[i] = zero()
        else:
            # Empty targets receive the identity. Padding and failed frames are zero.
            output[i] = initial() if i < ti.device_extent_count(result) else zero()

    @ti.kernel
    def scatter_column(values: payload, indices: vector, output: payload, records: vector, result: vector):
        if ti.static(parallel_clear):
            for i in range(output.shape[0]):
                initialize(output, result, i)
        # Duplicate targets still accumulate in input order.
        if ti.static(ti.cfg.arch == ti.cpu):
            ti.loop_config(serialize=True)
        for _ in range(1):
            if ti.static(not parallel_clear):
                for i in range(output.shape[0]):
                    initialize(output, result, i)
            if not ti.device_extent_overflowed(result):
                for j in range(ti.device_extent_count(records)):
                    target = indices[j]
                    output[target] = combine(output[target], values[j])

    return scatter_column


def device_scatter_sum(values, indices, output, output_extent, status, *, contribution_extent, target_extent):
    """Sum scalar, vector or matrix columns by target, overwriting all slots.

    Supply disjoint 1D ndarrays with matching element types per pair.
    Values and i32 indices have the contribution capacity. Outputs and
    their independent extent have the target capacity.
    Sum each component of active records in input order in its own dtype.
    All integer partial sums must fit. Keep inputs stable through completion.

    status[0] is 0 on success, 1 on invalid lengths or upstream overflow,
    2 on an invalid active target. Success publishes the target count even
    without contributions. Failure zeroes all columns and publishes [0, 1].
    """
    _scatter(values, indices, output, output_extent, status, contribution_extent, target_extent, "sum")


def device_scatter_min(values, indices, output, output_extent, status, *, contribution_extent, target_extent):
    """Take the minimum of one or more scalar columns per active target.

    Extents, layout, status and failure clearing follow device_scatter_sum.
    Empty targets receive NaN or the largest representable integer. Ignore
    NaNs when numbers are present and order negative zero below positive zero.
    Inactive output slots are zero.
    """
    _scatter(values, indices, output, output_extent, status, contribution_extent, target_extent, "min")


def device_scatter_max(values, indices, output, output_extent, status, *, contribution_extent, target_extent):
    """Take per-target maxima with the layout and ordering of device_scatter_min.

    The empty value is NaN or the smallest representable integer.
    """
    _scatter(values, indices, output, output_extent, status, contribution_extent, target_extent, "max")


def _scatter(values, indices, output, output_extent, status, contribution_extent, target_extent, op):
    dispatches, arrays = _prepare_scatter(
        columns(values), indices, columns(output), output_extent, status, contribution_extent, target_extent, op
    )
    for kernel, arguments in dispatches:
        kernel(*(arrays[name] for name in arguments))
