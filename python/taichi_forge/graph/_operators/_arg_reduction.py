"""Device folds shared by ordinary calls and recorded argmin/argmax."""

from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.graph._operators._reduction_ops import indexed_combiner, partition_identity, reduction_backend
from taichi_forge.graph._optimization import _strided_fold_lanes
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.exception import TaichiRuntimeError


def check_extrema(values, output, indices, op, *, layout=None):
    if is_fwd_mode_active() or is_tape_active():
        raise TaichiRuntimeError("Extremum location does not support automatic differentiation")
    if op not in ("min", "max"):
        raise ValueError("Extremum location requires min or max")
    arrays = [values, output]
    if indices is not None:
        arrays.append(indices)
    for array in arrays:
        if not isinstance(array, ScalarNdarray) or len(array.shape) != 1:
            raise TypeError("Extrema require rank-one scalar ndarrays")
        array._check_runtime()
    if values.dtype not in (ti.f32, ti.i32, ti.u32, ti.i64, ti.u64, ti.f64) or output.dtype != values.dtype:
        raise TypeError("Extrema require matching 32- or 64-bit input and output dtypes")
    reduction_backend(values.dtype, op)
    if indices is not None and indices.dtype != ti.i32:
        raise TypeError("Extremum indices must have dtype i32")
    if layout is not None:
        if indices is not None and indices.shape != output.shape:
            raise ValueError("Extremum indices length must match the segment count")
        arrays.extend((layout._offsets, layout._segment_ids))
    for i, array in enumerate(arrays):
        if any(_same_ndarray_storage(array, other) for other in arrays[:i]):
            raise ValueError("Extremum inputs, outputs and layout storage must not alias")


@lru_cache(maxsize=None)
def indexed_kernels(dtype, op):
    combine = indexed_combiner(dtype, op)
    initial = partition_identity(dtype, op)

    @ti.kernel
    def fold(
        values: ti.types.ndarray(dtype, 1),
        output: ti.types.ndarray(dtype, 1),
        indices: ti.types.ndarray(ti.i32, 1),
        count: ti.i32,
        lanes: ti.i32,
    ):
        for lane in range(lanes):
            index = lane
            best, origin = combine(initial(), ti.i32(-1), values[index], index)
            # Check before adding so even INT32_MAX is a legal count.
            while index < count - lanes:
                index += lanes
                best, origin = combine(best, origin, values[index], index)
            output[lane], indices[lane] = best, origin

    @ti.kernel
    def merge(
        partials: ti.types.ndarray(dtype, 1),
        origins: ti.types.ndarray(ti.i32, 1),
        output: ti.types.ndarray(dtype, 1),
        indices: ti.types.ndarray(ti.i32, 1),
    ):
        for _ in range(1):
            best, origin = initial(), ti.i32(-1)
            for lane in range(origins.shape[0]):
                best, origin = combine(best, origin, partials[lane], origins[lane])
            output[0], indices[0] = best, origin

    return fold, merge


def locate(values, output, indices, count, op):
    if indices is None:
        raise TypeError("Extremum location needs an i32 index output")
    check_extrema(values, output, indices, op)
    if count is None:
        count = values.shape[0]
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError("Extremum count must be an integer")
    if not 1 <= count <= min(values.shape[0], 0x7FFFFFFF) or min(output.shape[0], indices.shape[0]) < 1:
        raise ValueError("Invalid extremum count or insufficient array capacity")
    lanes = _strided_fold_lanes(count)
    fold, merge = indexed_kernels(values.dtype, op)
    if lanes == 1:
        fold(values, output, indices, count, lanes)
    else:
        partials, origins = ti.ndarray(values.dtype, lanes), ti.ndarray(ti.i32, lanes)
        fold(values, partials, origins, count, lanes)
        merge(partials, origins, output, indices)
