"""Match unique record IDs between two device-resident segment lists."""

from functools import lru_cache
from itertools import combinations

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError


def prepare_match(
    previous_ids,
    previous_offsets,
    current_ids,
    current_offsets,
    current_to_previous,
    previous_to_current,
    status,
    previous_extent,
    current_extent,
):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device segmented match does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device segmented match requires CPU, CUDA or Vulkan")
    if not isinstance(previous_extent, DeviceExtent) or not isinstance(current_extent, DeviceExtent):
        raise TypeError("Both inputs require a DeviceExtent")
    arrays = dict(
        previous_ids=previous_ids,
        previous_offsets=previous_offsets,
        current_ids=current_ids,
        current_offsets=current_offsets,
        current_to_previous=current_to_previous,
        previous_to_current=previous_to_current,
        status=status,
        previous_state=previous_extent.state,
        current_state=current_extent.state,
    )
    for name, array in arrays.items():
        if not isinstance(array, ScalarNdarray) or len(array.shape) != 1 or array.dtype != ti.i32:
            raise TypeError(f"Device segmented match {name} must be a one-dimensional scalar i32 ndarray")
        array._check_runtime()
    p, c = previous_extent.capacity, current_extent.capacity
    groups = int(previous_offsets.shape[0]) - 1
    if p <= 0 or previous_ids.shape != (p,) or previous_to_current.shape != (p,):
        raise ValueError("previous_ids and previous_to_current must match the positive previous capacity")
    if c <= 0 or current_ids.shape != (c,) or current_to_previous.shape != (c,):
        raise ValueError("current_ids and current_to_previous must match the positive current capacity")
    if not 0 < groups < 0x7FFFFFFF or current_offsets.shape != previous_offsets.shape:
        raise ValueError("Both offsets arrays must have the same length in [2, 2^31-1]")
    if status.shape != (1,):
        raise ValueError("Device segmented match status must have length one")
    for left, right in combinations(arrays, 2):
        if _same_ndarray_storage(arrays[left], arrays[right]):
            raise ValueError(f"Device segmented match {left} and {right} must not alias")
    return _match_kernel(p, c, groups), arrays


@lru_cache(maxsize=128)
def _match_kernel(p, c, groups):
    vector = ti.types.ndarray(ti.i32, 1)

    @ti.func
    def invalid_extent(state: ti.template(), capacity: ti.template()):
        size = ti.device_extent_count(state)
        return size < 0 or size > capacity or ti.device_extent_overflowed(state)

    @ti.func
    def invalid_offsets(offsets: ti.template(), state: ti.template()):
        size = ti.device_extent_count(state)
        invalid = offsets[0] != 0 or offsets[groups] != size
        for g in range(groups):
            if offsets[g] < 0 or offsets[g] > offsets[g + 1] or offsets[g + 1] > size:
                invalid = True
        return invalid

    @ti.func
    def has_duplicate(ids: ti.template(), offsets: ti.template()):
        duplicate = False
        for g in range(groups):
            for i in range(offsets[g], offsets[g + 1]):
                for j in range(offsets[g], i):
                    if ids[i] == ids[j]:
                        duplicate = True
        return duplicate

    @ti.kernel
    def match(
        previous_ids: vector,
        previous_offsets: vector,
        current_ids: vector,
        current_offsets: vector,
        current_to_previous: vector,
        previous_to_current: vector,
        status: vector,
        previous_state: vector,
        current_state: vector,
    ):
        for writer in range(1):
            # Never use a device boundary as an address until both lists pass.
            error = 0
            if invalid_extent(previous_state, p) or invalid_extent(current_state, c):
                error = 1
            elif invalid_offsets(previous_offsets, previous_state) or invalid_offsets(current_offsets, current_state):
                error = 2
            elif has_duplicate(previous_ids, previous_offsets):
                error = 3
            elif has_duplicate(current_ids, current_offsets):
                error = 4

            # Only map entries use a sentinel. Every i32 bit pattern is a legal ID.
            for i in range(c):
                current_to_previous[i] = -1
            for j in range(p):
                previous_to_current[j] = -1
            if error == 0:
                for g in range(groups):
                    for i in range(current_offsets[g], current_offsets[g + 1]):
                        for j in range(previous_offsets[g], previous_offsets[g + 1]):
                            if current_ids[i] == previous_ids[j]:
                                current_to_previous[i] = j
                                previous_to_current[j] = i
                                break
            status[0] = error

    return match


def device_segmented_match(
    previous_ids,
    previous_offsets,
    current_ids,
    current_offsets,
    current_to_previous,
    previous_to_current,
    status,
    *,
    previous_extent,
    current_extent,
):
    """Match (group, stable i32 ID) in two unsorted lists with independent extents.

    Supply disjoint one-dimensional i32 ndarrays. Each offsets array includes
    its terminal count. Each map has the capacity of its source list and holds
    global zero-based indices into the other list. Misses and tails are -1.

    Check status[0] before using the maps. Zero means success, including
    empty or disjoint lists. Errors clear both maps to -1. Code 1 means
    invalid length or upstream overflow, 2 malformed offsets, 3 duplicate
    ID in a previous group, 4 duplicate ID in a current group.
    """
    kernel, arrays = prepare_match(
        previous_ids,
        previous_offsets,
        current_ids,
        current_offsets,
        current_to_previous,
        previous_to_current,
        status,
        previous_extent,
        current_extent,
    )
    kernel(*arrays.values())
