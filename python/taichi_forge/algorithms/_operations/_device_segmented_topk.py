"""Stable selection from device-produced segment boundaries."""

from functools import lru_cache
from itertools import combinations

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError


def prepare_topk(scores, offsets, indices, output_offsets, output_extent, status, extent, k, largest):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device segmented top-k does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device segmented top-k requires CPU, CUDA or Vulkan")
    if not isinstance(extent, DeviceExtent) or not isinstance(output_extent, DeviceExtent):
        raise TypeError("Device segmented top-k requires separate input and output DeviceExtent objects")
    if type(k) is not int:
        raise TypeError("k must be a Python integer")
    if not 0 <= k <= 0x7FFFFFFF:
        raise ValueError("k must fit a nonnegative i32")
    if not isinstance(largest, bool):
        raise TypeError("largest must be a bool")
    arrays = dict(
        scores=scores,
        offsets=offsets,
        indices=indices,
        output_offsets=output_offsets,
        output_state=output_extent.state,
        status=status,
        input_state=extent.state,
    )
    for name, array in arrays.items():
        if not isinstance(array, ScalarNdarray) or len(array.shape) != 1:
            raise TypeError(f"Device segmented top-k {name} must be a one-dimensional scalar ndarray")
        array._check_runtime()
        if name == "scores":
            if array.dtype not in (ti.f32, ti.i32, ti.u32):
                raise TypeError("scores must have dtype f32, i32 or u32")
        elif array.dtype != ti.i32:
            raise TypeError(f"Device segmented top-k {name} must have dtype i32")
    n, m = extent.capacity, output_extent.capacity
    groups = int(offsets.shape[0]) - 1
    if n <= 0 or m <= 0 or scores.shape != (n,) or indices.shape != (m,):
        raise ValueError("scores and indices must each match their own positive extent capacity")
    if not 0 < groups < 0x7FFFFFFF or offsets.shape != output_offsets.shape:
        raise ValueError("Both offsets arrays must have the same length in [2, 2^31-1]")
    if status.shape != (1,):
        raise ValueError("Device segmented top-k status must have length one")
    for left, right in combinations(arrays, 2):
        if _same_ndarray_storage(arrays[left], arrays[right]):
            raise ValueError(f"Device segmented top-k {left} and {right} must not alias")
    return _topk_kernel(scores.dtype, n, m, groups, k, largest), arrays


@lru_cache(maxsize=128)
def _topk_kernel(dtype, n, m, groups, k, largest):
    from taichi_forge.graph._operators._reduction_ops import _extremum_order

    order = _extremum_order(dtype, "max" if largest else "min")
    vector = ti.types.ndarray(ti.i32, 1)

    @ti.kernel
    def select(
        scores: ti.types.ndarray(dtype, 1),
        offsets: vector,
        indices: vector,
        output_offsets: vector,
        output_state: vector,
        status: vector,
        input_state: vector,
    ):
        for writer in range(1):
            size = ti.device_extent_count(input_state)
            error = 0
            if size < 0 or size > n or ti.device_extent_overflowed(input_state):
                error = 1
            elif offsets[0] != 0 or offsets[groups] != size:
                error = 2
            else:
                for g in range(groups):
                    if offsets[g] < 0 or offsets[g] > offsets[g + 1] or offsets[g + 1] > size:
                        error = 2

            # Count actual winners before writing any indices. Never form groups*k.
            total = 0
            output_offsets[0] = 0
            if error == 0:
                for g in range(groups):
                    available = offsets[g + 1] - offsets[g]
                    if ti.static(dtype == ti.f32):
                        available = 0
                        for i in range(offsets[g], offsets[g + 1]):
                            missing, valid, better, equal = order(scores[i], scores[i])
                            if valid:
                                available += 1
                    take = ti.min(available, k)
                    if take > m - total:
                        error = 3
                        break
                    total += take
                    output_offsets[g + 1] = total

            if error == 0:
                # Use each checked output range as a bounded insertion list.
                # Visit increasing indices and move only strictly worse scores.
                for g in range(groups):
                    begin = output_offsets[g]
                    end = output_offsets[g + 1]
                    filled = begin
                    if begin < end:
                        for i in range(offsets[g], offsets[g + 1]):
                            score = scores[i]
                            missing, valid, better, equal = order(score, score)
                            if valid:
                                pos = filled
                                while pos > begin:
                                    prev = indices[pos - 1]
                                    missing, present, better, equal = order(scores[prev], score)
                                    if not better:
                                        break
                                    if pos < end:
                                        indices[pos] = prev
                                    pos -= 1
                                if pos < end:
                                    indices[pos] = i
                                if filled < end:
                                    filled += 1
            else:
                for g in range(groups + 1):
                    output_offsets[g] = 0
                total = 0
            for i in range(total, m):
                indices[i] = -1
            status[0] = error
            ti.device_extent_publish(output_state, m, total if error == 0 else -1)

    return select


def device_segmented_topk(scores, offsets, indices, output_offsets, output_extent, status, *, extent, k, largest=False):
    """Select up to k records per current device segment, smallest first by default.

    Use disjoint scalar ndarrays. Scores are f32, i32 or u32. Offsets are
    i32, from zero through the active input count. Set largest=True for
    descending order. Skip NaNs, order -0 below +0 and break ties by the
    smaller global input index. k is a fixed Python int in [0, 2^31-1].

    Publish packed i32 indices (-1 in the tail), new offsets including the
    endpoint and a separate record extent. The i32 status[0] is 0 for
    success, 1 for invalid input extent or upstream overflow, 2 for invalid
    boundaries and 3 for insufficient output space. Failure publishes
    zero records with overflow set, zero offsets and all indices set to -1.
    """
    kernel, arrays = prepare_topk(scores, offsets, indices, output_offsets, output_extent, status, extent, k, largest)
    kernel(*arrays.values())
