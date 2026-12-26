"""Ordered scalar reductions over the current device partition."""

from functools import lru_cache
from itertools import combinations

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.lang import impl
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError

from ._device_segments import check_partition


def prepare_reduce(values, offsets, output, status, extent, op, indices):
    from taichi_forge.graph._operators._reduction_ops import reduction_backend

    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device segmented reduction does not support automatic differentiation")
    if not isinstance(extent, DeviceExtent):
        raise TypeError("Device segmented reduction requires a DeviceExtent")
    if op not in ("sum", "min", "max"):
        raise ValueError("Device segmented reduction requires sum, min or max")
    arrays = dict(values=values, offsets=offsets, output=output, status=status, state=extent.state)
    if indices is not None:
        if op == "sum":
            raise ValueError("Indices require min or max")
        arrays["indices"] = indices
    for name, array in arrays.items():
        if not isinstance(array, ScalarNdarray) or len(array.shape) != 1:
            raise TypeError(f"Device segmented reduction {name} must be a one-dimensional scalar ndarray")
        array._check_runtime()
        if name not in ("values", "output") and array.dtype != ti.i32:
            raise TypeError(f"Device segmented reduction {name} must have dtype i32")
    dtype = values.dtype
    if dtype not in (ti.i32, ti.u32, ti.i64, ti.u64, ti.f32, ti.f64) or output.dtype != dtype:
        raise TypeError("Values and output must share a 32- or 64-bit integer or floating dtype")
    capacity, groups = extent.capacity, int(output.shape[0])
    if capacity <= 0 or values.shape != (capacity,):
        raise ValueError("Values must match the positive extent capacity")
    if not 0 < groups < 0x7FFFFFFF or offsets.shape != (groups + 1,):
        raise ValueError("Offsets must have one more entry than the nonempty output and fit i32")
    if indices is not None and indices.shape != output.shape:
        raise ValueError("Indices must have one entry per group")
    if status.shape != (1,):
        raise ValueError("Device segmented reduction status must have length one")
    for left, right in combinations(arrays, 2):
        if _same_ndarray_storage(arrays[left], arrays[right]):
            raise ValueError(f"Device segmented reduction {left} and {right} must not alias")
    backend = reduction_backend(dtype, op)
    if backend == "vulkan" and dtype == ti.f64 and not impl.get_runtime().prog.get_device_caps().get("spirv_has_int64"):
        raise TaichiRuntimeError("Vulkan f64 reduction array storage requires shaderInt64")
    return _reduce_kernel(dtype, capacity, groups, op, indices is not None), arrays


@lru_cache(maxsize=128)
def _reduce_kernel(dtype, capacity, groups, op, indexed):
    from taichi_forge.graph._operators._reduction_ops import indexed_combiner, partition_identity, reduction_combiner

    initial = partition_identity(dtype, op)
    combine = indexed_combiner(dtype, op) if indexed else reduction_combiner(dtype, op)
    vector = ti.types.ndarray(ti.i32, 1)
    payload = ti.types.ndarray(dtype, 1)

    @ti.func
    def fold(values: ti.template(), offsets: ti.template(), group, error):
        best, origin = initial(), ti.i32(-1)
        if error == 0:
            begin, end = offsets[group], offsets[group + 1]
            for i in range(begin, end):
                if ti.static(indexed):
                    best, origin = combine(best, origin, values[i], i)
                else:
                    if i == begin:
                        best = values[i]
                    else:
                        best = combine(best, values[i])
        return best, origin

    # One writer validates the entire frame before the first payload read.
    # Keep separate signatures so an omitted index needs no dummy binding.
    if indexed:
        @ti.kernel
        def reduce(values: payload, offsets: vector, output: payload, status: vector, state: vector, indices: vector):
            for _ in range(1):
                count, error = check_partition(state, offsets, capacity, groups)
                for g in range(groups):
                    output[g], indices[g] = fold(values, offsets, g, error)
                status[0] = error
    else:
        @ti.kernel
        def reduce(values: payload, offsets: vector, output: payload, status: vector, state: vector):
            for _ in range(1):
                count, error = check_partition(state, offsets, capacity, groups)
                for g in range(groups):
                    result, origin = fold(values, offsets, g, error)
                    output[g] = result
                status[0] = error

    return reduce


def device_segmented_reduce(values, offsets, output, status, *, extent, op="sum", indices=None):
    """Reduce one device-defined interval per output, reading values in input order.

    Supply disjoint 1D scalar ndarrays and a DeviceExtent with the same positive
    capacity as values. Each frame needs nondecreasing i32 offsets from zero
    through the active count. Integer sums wrap at the input width. Min/max
    optionally write the first global input index to i32 indices, or -1 when
    empty or all NaN. Numbers precede NaNs and negative zero is below positive zero.

    status[0] is 0 on success, 1 for invalid length or upstream overflow, and
    2 for invalid offsets. On failure all groups receive the empty result
    (zero sum, NaN or integer identity for extrema, index -1). Only the
    producer may clear the upstream overflow flag when publishing a new frame.
    """
    kernel, arrays = prepare_reduce(values, offsets, output, status, extent, op, indices)
    kernel(*arrays.values())
