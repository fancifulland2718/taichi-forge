"""Stable index buckets shared by eager calls and retained Graph dispatches."""

from functools import lru_cache
from itertools import combinations

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.exception import TaichiRuntimeError


def prepare_buckets(keys, offsets, indices, output_extent, extent):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Stable bucket indices do not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Stable bucket indices require CPU, CUDA or Vulkan")
    arrays = dict(keys=keys, offsets=offsets, indices=indices)
    for name, array in arrays.items():
        if not isinstance(array, ScalarNdarray) or array.dtype != ti.i32 or len(array.shape) != 1:
            raise TypeError(f"Stable bucket {name} must be a one-dimensional scalar i32 ndarray")
        array._check_runtime()
    capacity = int(keys.shape[0])
    groups = int(offsets.shape[0]) - 1
    if not 0 < capacity <= 0x7FFFFFFF or indices.shape != keys.shape:
        raise ValueError("Stable bucket keys and indices must have the same positive i32 capacity")
    if not 0 < groups < 0x7FFFFFFF:
        raise ValueError("Stable bucket offsets length must be between 2 and 2^31 - 1")
    for name, owner in (("output_state", output_extent), ("input_state", extent)):
        if owner is None and name == "input_state":
            continue
        if not isinstance(owner, ti.DeviceExtent):
            raise TypeError(f"Stable bucket {name} requires a DeviceExtent")
        if owner.capacity != capacity:
            raise ValueError(f"Stable bucket {name} capacity must match keys")
        arrays[name] = owner.state
    for left, right in combinations(arrays, 2):
        if _same_ndarray_storage(arrays[left], arrays[right]):
            raise ValueError(f"Stable bucket {left} and {right} must not alias")
    return arrays


@lru_cache(maxsize=128)
def bucket_kernel(capacity, groups, bounded):
    @ti.func
    def build(keys: ti.template(), offsets: ti.template(), indices: ti.template(), output_state: ti.template(), count):
        for group in range(groups):
            offsets[group] = 0
        for i in range(count):
            key = keys[i]
            if 0 <= key < groups:
                offsets[key] = offsets[key] + 1

        # These inclusive ends double as cursors. Fill backwards so that
        # each final cursor is the group's start, even for empty groups.
        total = 0
        for group in range(groups):
            total += offsets[group]
            offsets[group] = total
        offsets[groups] = total
        for step in range(count):
            i = count - 1 - step
            key = keys[i]
            if 0 <= key < groups:
                slot = offsets[key] - 1
                indices[slot] = i
                offsets[key] = slot
        ti.device_extent_publish(output_state, capacity, total)

    @ti.kernel
    def full(
        keys: ti.types.ndarray(ti.i32, 1),
        offsets: ti.types.ndarray(ti.i32, 1),
        indices: ti.types.ndarray(ti.i32, 1),
        output_state: ti.types.ndarray(ti.i32, 1),
    ):
        if ti.static(ti.cfg.arch == ti.cpu):
            ti.loop_config(serialize=True)
        for _ in range(1):
            build(keys, offsets, indices, output_state, capacity)

    @ti.kernel
    def prefix(
        keys: ti.types.ndarray(ti.i32, 1),
        offsets: ti.types.ndarray(ti.i32, 1),
        indices: ti.types.ndarray(ti.i32, 1),
        output_state: ti.types.ndarray(ti.i32, 1),
        input_state: ti.types.ndarray(ti.i32, 1),
    ):
        if ti.static(ti.cfg.arch == ti.cpu):
            ti.loop_config(serialize=True)
        for _ in range(1):
            raw = ti.device_extent_count(input_state)
            # Also bound a malformed external AOT count. Dropping an illegal
            # key alone never signals overflow or modifies the input state.
            count = ti.max(0, ti.min(raw, capacity))
            build(keys, offsets, indices, output_state, count)
            if raw != count or ti.device_extent_overflowed(input_state):
                output_state[ti.DeviceExtent.overflow_index] = 1

    return prefix if bounded else full
