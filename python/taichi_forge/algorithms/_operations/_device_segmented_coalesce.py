"""Sum contributions to sparse IDs in first-occurrence order within each segment."""

from functools import lru_cache
from itertools import combinations

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError


def prepare_coalesce(
    ids,
    offsets,
    values,
    unique_ids,
    output_offsets,
    counts,
    sums,
    inverse,
    status,
    extent,
    output_extent,
):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device segmented coalesce does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device segmented coalesce requires CPU, CUDA or Vulkan")
    if not isinstance(extent, DeviceExtent) or not isinstance(output_extent, DeviceExtent):
        raise TypeError("extent and output_extent must each be a DeviceExtent")
    arrays = dict(
        ids=ids,
        offsets=offsets,
        values=values,
        unique_ids=unique_ids,
        output_offsets=output_offsets,
        counts=counts,
        sums=sums,
        inverse=inverse,
        status=status,
        input_state=extent.state,
        output_state=output_extent.state,
    )
    for name, array in arrays.items():
        if not isinstance(array, ScalarNdarray) or len(array.shape) != 1:
            raise TypeError(f"{name} must be a one-dimensional scalar ndarray")
        array._check_runtime()
        if name in ("values", "sums"):
            if array.dtype not in (ti.i32, ti.f32) or array.dtype != values.dtype:
                raise TypeError("values and sums must have the same dtype, i32 or f32")
        elif array.dtype != ti.i32:
            raise TypeError(f"{name} must have dtype i32")
    n, m = extent.capacity, output_extent.capacity
    groups = int(offsets.shape[0]) - 1
    if n <= 0 or any(a.shape != (n,) for a in (ids, values, inverse)):
        raise ValueError("ids, values and inverse must match the positive input capacity")
    if m <= 0 or any(a.shape != (m,) for a in (unique_ids, counts, sums)):
        raise ValueError("unique_ids, counts and sums must match the positive output capacity")
    if not 0 < groups < 0x7FFFFFFF or output_offsets.shape != offsets.shape:
        raise ValueError("Both offsets arrays must have the same length in [2, 2^31-1]")
    if status.shape != (1,):
        raise ValueError("status must have length one")
    for left, right in combinations(arrays, 2):
        if _same_ndarray_storage(arrays[left], arrays[right]):
            raise ValueError(f"Device segmented coalesce {left} and {right} must not alias")
    return _coalesce_kernel(values.dtype, n, m, groups), arrays


@lru_cache(maxsize=128)
def _coalesce_kernel(dtype, n, m, groups):
    vector = ti.types.ndarray(ti.i32, 1)
    payload = ti.types.ndarray(dtype, 1)

    @ti.func
    def nonfinite(value):
        return (ti.bit_cast(value, ti.i32) & 0x7F800000) == 0x7F800000

    @ti.kernel
    def coalesce(
        ids: vector,
        offsets: vector,
        values: payload,
        unique_ids: vector,
        output_offsets: vector,
        counts: vector,
        sums: payload,
        inverse: vector,
        status: vector,
        input_state: vector,
        output_state: vector,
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

            # The growing output slice is also the lookup table for this group.
            # A duplicate remains legal even after the final slot was filled.
            total = 0
            output_offsets[0] = 0
            if error == 0:
                for g in range(groups):
                    begin = total
                    for i in range(offsets[g], offsets[g + 1]):
                        key = ids[i]
                        slot = total
                        for j in range(begin, total):
                            if unique_ids[j] == key:
                                slot = j
                                break
                        if slot == total:
                            if total == m:
                                error = 3
                                break
                            unique_ids[slot] = key
                            counts[slot] = 0
                            sums[slot] = ti.cast(0, dtype)
                            total += 1
                        value = values[i]
                        if ti.static(dtype == ti.i32):
                            # Preserve element-width wrap without signed overflow.
                            bits = ti.bit_cast(sums[slot], ti.u32) + ti.bit_cast(value, ti.u32)
                            sums[slot] = ti.bit_cast(bits, ti.i32)
                        else:
                            acc = sums[slot] + value
                            if nonfinite(value) or nonfinite(acc):
                                error = 4
                                break
                            sums[slot] = acc
                        counts[slot] = counts[slot] + 1
                        inverse[i] = slot
                    if error != 0:
                        break
                    output_offsets[g + 1] = total

            # Publish a poisoned extent on error so even a consumer checking
            # only the extent can distinguish failure from a valid empty frame.
            if error != 0:
                total = 0
                size = 0
                for g in range(groups + 1):
                    output_offsets[g] = 0
            for j in range(total, m):
                unique_ids[j] = 0
                counts[j] = 0
                sums[j] = ti.cast(0, dtype)
            for i in range(size, n):
                inverse[i] = -1
            status[0] = error
            ti.device_extent_publish(output_state, m, -1 if error != 0 else total)

    return coalesce


def device_segmented_coalesce(
    ids,
    offsets,
    values,
    unique_ids,
    output_offsets,
    counts,
    sums,
    inverse,
    status,
    *,
    extent,
    output_extent,
):
    """Combine contributions by (group, i32 ID), in order of first occurrence.

    Use disjoint rank-one scalar ndarrays. Both offsets include the terminal
    count. IDs, counts, offsets, inverse and status are i32. Values and sums
    share a dtype. Integer sums wrap at 32 bits. Float sums accumulate in
    input order in f32, rejecting nonfinite inputs and partial sums.

    Each active inverse entry indexes the global output prefix. Its tail
    is -1. Unique ID, count and sum tails are zero. Check status[0] for
    success (0), invalid or overflowing input extent (1), invalid offsets
    (2), insufficient unique capacity (3) or nonfinite data (4). Failure
    clears all results, sets inverse to -1 and publishes zero with overflow.
    """
    kernel, arrays = prepare_coalesce(
        ids,
        offsets,
        values,
        unique_ids,
        output_offsets,
        counts,
        sums,
        inverse,
        status,
        extent,
        output_extent,
    )
    kernel(*arrays.values())
