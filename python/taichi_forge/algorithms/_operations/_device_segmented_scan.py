"""Scan mutable device partitions without publishing a host SegmentedLayout."""

from functools import lru_cache
from itertools import combinations

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError

from ._device_segments import check_partition, check_partition_parallel


def prepare_scan(values, offsets, output, totals, status, extent, inclusive, segment_capacity):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device segmented scan does not support automatic differentiation")
    arch = ti.cfg.arch
    if arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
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
    # Choose from fixed capacities only. Active ranges can change on replay.
    cpu = arch in (ti.x64, ti.arm64)
    parallel = not cpu and (groups >= 512 or (groups >= 8 and capacity >= 4096))
    kernel = _scan_kernel(values.dtype, capacity, groups, inclusive, segment_capacity, parallel, cpu)
    return kernel, arrays


@lru_cache(maxsize=128)
def _scan_kernel(dtype, capacity, groups, inclusive, segment_capacity, parallel, cpu):
    unsigned = dtype == ti.u32
    scalar = ti.u32 if unsigned else ti.i32
    allocation = segment_capacity is not None
    limit = segment_capacity if allocation else (0xFFFFFFFF if unsigned else 0x7FFFFFFF)

    @ti.func
    def scan_group(values: ti.template(), offsets: ti.template(), output: ti.template(), totals: ti.template(), g):
        acc = scalar(0)
        error = 0
        for i in range(offsets[g], offsets[g + 1]):
            value = values[i]
            # Check headroom before adding, including in exclusive mode.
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
            if error != 0:
                break
            if ti.static(not inclusive):
                output[i] = acc
            acc += value
            if ti.static(inclusive):
                output[i] = acc
        totals[g] = acc
        return error

    @ti.func
    def clear_padding(output: ti.template(), totals: ti.template(), count, error):
        start = count
        if error != 0:
            for g in range(groups):
                totals[g] = scalar(0)
            start = 0
        for i in range(start, capacity):
            output[i] = scalar(0)

    @ti.kernel
    def scan(
        values: ti.types.ndarray(dtype, 1),
        offsets: ti.types.ndarray(ti.i32, 1),
        output: ti.types.ndarray(dtype, 1),
        totals: ti.types.ndarray(dtype, 1),
        status: ti.types.ndarray(ti.i32, 1),
        state: ti.types.ndarray(ti.i32, 1),
    ):
        if ti.static(not parallel):
            if ti.static(cpu):
                ti.loop_config(serialize=True)
            for _ in range(1):
                count, error = check_partition(state, offsets, capacity, groups)
                if error == 0:
                    for g in range(groups):
                        error = scan_group(values, offsets, output, totals, g)
                        if error != 0:
                            break
                clear_padding(output, totals, count, error)
                status[0] = error
        else:
            check_partition_parallel(state, offsets, capacity, groups, status)

            # Freeze the validated range before any worker can report an
            # arithmetic error. Each mode has just one possible failure code.
            work = ti.select(status[0] == 0, groups, 0)
            for g in range(work):
                error = scan_group(values, offsets, output, totals, g)
                if error != 0:
                    ti.atomic_or(status[0], error)

            # Successful frames only clear padding. Failed frames must not
            # expose any partial prefix or total, even from other groups.
            failed = status[0] != 0
            start = ti.select(failed, 0, state[0])
            end = ti.select(failed, ti.static(max(groups, capacity)), capacity)
            for i in range(start, end):
                if i < capacity:
                    output[i] = scalar(0)
                if failed and i < groups:
                    totals[i] = scalar(0)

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
