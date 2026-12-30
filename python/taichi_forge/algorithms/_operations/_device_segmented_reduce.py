"""Ordered reductions over the current device partition."""

from functools import lru_cache
from itertools import combinations
from math import prod

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.lang import impl
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.lang.matrix import MatrixNdarray, VectorNdarray

from ._device_indexed import record_zero
from ._device_segments import check_partition, check_partition_parallel


def prepare_reduce(values, offsets, output, status, extent, op, indices, *, ordinary=False):
    from taichi_forge.graph._operators._reduction_ops import reduction_backend

    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device segmented reduction does not support automatic differentiation")
    if not isinstance(extent, DeviceExtent):
        raise TypeError("Device segmented reduction requires a DeviceExtent")
    # Retained Graph reductions keep their scalar-only operation contract.
    operations = ("sum", "min", "max", "mean", "sum_sq") if ordinary else ("sum", "min", "max")
    if op not in operations:
        raise ValueError(f"Device segmented reduction requires one of {operations}")
    arrays = dict(values=values, offsets=offsets, output=output, status=status, state=extent.state)
    if indices is not None:
        if op not in ("min", "max"):
            raise ValueError("Indices require min or max")
        arrays["indices"] = indices
    for name, array in arrays.items():
        records = ordinary and op == "sum" and name in ("values", "output")
        kinds = (ScalarNdarray, VectorNdarray, MatrixNdarray) if records else ScalarNdarray
        if not isinstance(array, kinds) or len(array.shape) != 1:
            kind = "scalar, vector or matrix" if records else "scalar"
            raise TypeError(f"Device segmented reduction {name} must be a one-dimensional {kind} ndarray")
        array._check_runtime()
        if name not in ("values", "output") and array.dtype != ti.i32:
            raise TypeError(f"Device segmented reduction {name} must have dtype i32")
    dtype = values.dtype
    if dtype not in (ti.i32, ti.u32, ti.i64, ti.u64, ti.f32, ti.f64) or output.dtype != dtype:
        raise TypeError("Values and output must share a 32- or 64-bit integer or floating dtype")
    if values.element_type != output.element_type:
        raise TypeError("Values and output must have matching element types")
    if op == "mean" and dtype not in (ti.f32, ti.f64):
        raise TypeError("Device segmented mean requires f32 or f64")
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
    # Specialize by schedule, never by a particular partition or active count.
    shape = values.element_type.shape()
    schedule = "serial"
    if shape or op in ("mean", "sum_sq"):
        if backend != "cpu" or groups > 4096 or capacity * prod(shape) > 32768:
            schedule = "parallel"
    elif backend == "cpu":
        # Thread dispatch costs more than a short scalar fold. Comparisons
        # amortize that cost earlier than addition.
        if groups >= 2048 and capacity >= (524288 if op == "sum" else 131072):
            schedule = "cpu_team"
    elif groups >= (128 if backend == "vulkan" else 512) or (groups >= 8 and capacity >= 4096):
        schedule = "parallel_offsets"
    return _reduce_kernel(values.element_type, op, indices is not None, schedule), arrays


@lru_cache(maxsize=128)
def _reduce_kernel(dtype, op, indexed, schedule):
    from taichi_forge.graph._operators._reduction_ops import indexed_combiner, partition_identity, reduction_combiner

    tensor = bool(dtype.shape())
    # The empty mean has no value, like an empty floating extremum.
    if tensor:
        initial = record_zero(dtype)
    else:
        identity = {"mean": "min", "sum_sq": "sum"}.get(op, op)
        initial = partition_identity(dtype, identity)
    extrema = op in ("min", "max")
    combine = indexed_combiner(dtype, op) if indexed else reduction_combiner(dtype, op if extrema else "sum")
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
                    value = values[i]
                    if ti.static(op == "sum_sq"):
                        value = value * value
                    if i == begin:
                        best = value
                    else:
                        best = combine(best, value)
            if ti.static(op == "mean"):
                if end > begin:
                    best = best / ti.cast(end - begin, dtype)
        return best, origin

    @ti.func
    def emit(values: ti.template(), offsets: ti.template(), output: ti.template(), indices: ti.template(), g, error):
        result, origin = fold(values, offsets, g, error)
        output[g] = result
        if ti.static(indexed):
            indices[g] = origin

    @ti.func
    def apply(values: ti.template(), offsets: ti.template(), output: ti.template(), status: ti.template(),
              state: ti.template(), indices: ti.template() = None):
        if ti.static(schedule == "serial"):
            for _ in range(1):
                count, error = check_partition(state, offsets, values.shape[0], output.shape[0])
                for g in range(output.shape[0]):
                    emit(values, offsets, output, indices, g, error)
                status[0] = error
        else:
            if ti.static(schedule == "parallel_offsets"):
                check_partition_parallel(state, offsets, values.shape[0], output.shape[0], status)
            else:
                for _ in range(1):
                    count, error = check_partition(state, offsets, values.shape[0], output.shape[0])
                    status[0] = error
            # The task boundary publishes one frame status before any payload read.
            if ti.static(schedule == "cpu_team"):
                ti.loop_config(parallelize=8)
            for g in range(output.shape[0]):
                emit(values, offsets, output, indices, g, status[0])

    # Keep separate signatures so an omitted index needs no dummy binding.
    if indexed:
        @ti.kernel
        def reduce(values: payload, offsets: vector, output: payload, status: vector, state: vector, indices: vector):
            apply(values, offsets, output, status, state, indices)
    else:
        @ti.kernel
        def reduce(values: payload, offsets: vector, output: payload, status: vector, state: vector):
            apply(values, offsets, output, status, state)

    return reduce


def device_segmented_reduce(values, offsets, output, status, *, extent, op="sum", indices=None):
    """Reduce one device-defined interval per output, reading values in input order.

    Supply disjoint 1D ndarrays and a DeviceExtent with the same positive
    capacity as values. Each frame needs nondecreasing i32 offsets from zero
    through the active count. The ordinary sum also accepts matching vector
    or matrix records and adds componentwise. Other operations use scalars.
    "mean" divides the ordered f32 or f64 sum by the segment length.
    "sum_sq" accumulates squares in the input dtype. Integer products and
    sums wrap at the input width. Min/max
    optionally write the first global input index to i32 indices, or -1 when
    empty or all NaN. Numbers precede NaNs and negative zero is below positive zero.

    status[0] is 0 on success, 1 for invalid length or upstream overflow, and
    2 for invalid offsets. On failure all groups receive the empty result
    (zero sum or sum_sq, NaN mean, NaN or integer identity for extrema, index -1). Only the
    producer may clear the upstream overflow flag when publishing a new frame.
    """
    kernel, arrays = prepare_reduce(values, offsets, output, status, extent, op, indices, ordinary=True)
    kernel(*arrays.values())
