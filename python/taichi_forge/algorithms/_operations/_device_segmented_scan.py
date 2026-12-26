"""Scan mutable device partitions without publishing a host SegmentedLayout."""

from functools import lru_cache
from itertools import combinations

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError


def prepare_scan(values, offsets, output, totals, status, extent, inclusive, segment_capacity):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device segmented scan does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device segmented scan requires CPU, CUDA or Vulkan")
    if not isinstance(extent, DeviceExtent):
        raise TypeError("Device segmented scan requires a DeviceExtent")
    if not isinstance(inclusive, bool):
        raise TypeError("inclusive must be a bool")
    arrays = dict(values=values, offsets=offsets, output=output, totals=totals, status=status, state=extent.state)
    for name, array in arrays.items():
        if not isinstance(array, ScalarNdarray) or len(array.shape) != 1:
            raise TypeError(f"Device segmented scan {name} must be a one-dimensional scalar ndarray")
        array._check_runtime()
    if values.dtype not in (ti.i32, ti.u32) or output.dtype != values.dtype or totals.dtype != values.dtype:
        raise TypeError("Values, scan output and totals must all have the same i32 or u32 dtype")
    if offsets.dtype != ti.i32 or status.dtype != ti.i32:
        raise TypeError("Offsets and status must have dtype i32")
    capacity = extent.capacity
    groups = int(totals.shape[0])
    if capacity <= 0 or values.shape != (capacity,) or output.shape != values.shape:
        raise ValueError("Values, output and extent must have the same positive capacity")
    if not 0 < groups < 0x7FFFFFFF or offsets.shape != (groups + 1,):
        raise ValueError("Offsets must have one more entry than the nonempty totals array and fit i32")
    if status.shape != (1,):
        raise ValueError("Device segmented scan status must have length one")
    if segment_capacity is not None:
        if type(segment_capacity) is not int:
            raise TypeError("segment_capacity must be a Python integer")
        if not 0 <= segment_capacity <= 0x7FFFFFFF // groups:
            raise ValueError("segment_capacity must be nonnegative and the total address space must fit i32")
    for left, right in combinations(arrays, 2):
        if _same_ndarray_storage(arrays[left], arrays[right]):
            raise ValueError(f"Device segmented scan {left} and {right} must not alias")
    kernel = _scan_kernel(values.dtype, capacity, groups, inclusive, segment_capacity)
    return kernel, arrays


@lru_cache(maxsize=128)
def _scan_kernel(dtype, capacity, groups, inclusive, segment_capacity):
    unsigned = dtype == ti.u32
    scalar = ti.u32 if unsigned else ti.i32
    allocation = segment_capacity is not None
    limit = segment_capacity if allocation else (0xFFFFFFFF if unsigned else 0x7FFFFFFF)

    @ti.kernel
    def scan(
        values: ti.types.ndarray(dtype, 1),
        offsets: ti.types.ndarray(ti.i32, 1),
        output: ti.types.ndarray(dtype, 1),
        totals: ti.types.ndarray(dtype, 1),
        status: ti.types.ndarray(ti.i32, 1),
        state: ti.types.ndarray(ti.i32, 1),
    ):
        # Validate every range before using a single device offset as an address.
        for _ in range(1):
            count = ti.device_extent_count(state)
            error = 0
            if count < 0 or count > capacity or ti.device_extent_overflowed(state):
                error = 1
            elif offsets[0] != 0 or offsets[groups] != count:
                error = 2
            else:
                for g in range(groups):
                    if offsets[g] < 0 or offsets[g] > offsets[g + 1] or offsets[g + 1] > count:
                        error = 2
            if error == 0:
                for g in range(groups):
                    acc = scalar(0)
                    for i in range(offsets[g], offsets[g + 1]):
                        if error == 0:
                            value = values[i]
                            # Check the remaining headroom before adding. No wider
                            # integer or device atomic support is required.
                            if ti.static(allocation):
                                if value < scalar(0) or value > scalar(limit) - acc:
                                    error = 4
                            elif ti.static(unsigned):
                                if value > scalar(limit) - acc:
                                    error = 3
                            else:
                                if value > 0:
                                    if acc > scalar(limit) - value:
                                        error = 3
                                elif value < 0:
                                    if acc < (-2147483647 - 1) - value:
                                        error = 3
                            if error == 0:
                                if ti.static(not inclusive):
                                    output[i] = acc
                                acc += value
                                if ti.static(inclusive):
                                    output[i] = acc
                    totals[g] = acc
            # Do not expose any partial group after an error. The next
            # invocation validates fresh contents and publishes a fresh status.
            if error != 0:
                for g in range(groups):
                    totals[g] = scalar(0)
                count = 0
            for i in range(count, capacity):
                output[i] = scalar(0)
            status[0] = error

    return scan


def device_segmented_scan(values, offsets, output, totals, status, *, extent, inclusive=False, segment_capacity=None):
    """Compute checked i32 or u32 segment sums using the current device boundaries.

    Offsets start at zero and end at the active count. The output holds
    exclusive (or inclusive) prefixes, and totals holds one sum per group.
    All operands must use separate storage. Set segment_capacity for
    nonnegative record counts in fixed-size per-group storage.

    Read the one-element i32 status on device before using addresses.
    Codes are 0 for success, 1 for invalid count or upstream overflow,
    2 for malformed offsets, 3 for arithmetic overflow and 4 for invalid
    allocation counts. Failures clear both outputs. Padding is always zero.
    """
    kernel, arrays = prepare_scan(values, offsets, output, totals, status, extent, inclusive, segment_capacity)
    kernel(*arrays.values())
