"""Stable expansion from bounded item counts to a separate record extent."""

from functools import lru_cache
from itertools import combinations

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError


def prepare_expansion(counts, offsets, output_extent, status, extent, sources, ordinals):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Count expansion does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Count expansion requires CPU, CUDA or Vulkan")
    if not isinstance(extent, DeviceExtent) or not isinstance(output_extent, DeviceExtent):
        raise TypeError("Count expansion requires input and output DeviceExtent objects")
    if (sources is None) != (ordinals is None):
        raise ValueError("Supply both sources and ordinals or omit both")
    n, m = extent.capacity, output_extent.capacity
    if not 0 < n < 0x7FFFFFFF:
        raise ValueError("Input capacity must be positive and its offset array length must fit i32")
    arrays = dict(
        counts=counts, offsets=offsets, output_state=output_extent.state, status=status, input_state=extent.state
    )
    lengths = dict(counts=n, offsets=n + 1, output_state=2, status=1, input_state=2)
    if sources is not None:
        arrays.update(sources=sources, ordinals=ordinals)
        lengths.update(sources=m, ordinals=m)
    for name, array in arrays.items():
        if not isinstance(array, ScalarNdarray) or len(array.shape) != 1 or array.dtype != ti.i32:
            raise TypeError(f"Count expansion {name} must be a one-dimensional scalar i32 ndarray")
        array._check_runtime()
        if array.shape != (lengths[name],):
            raise ValueError(f"Count expansion {name} must have length {lengths[name]}")
    for left, right in combinations(arrays, 2):
        if _same_ndarray_storage(arrays[left], arrays[right]):
            raise ValueError(f"Count expansion {left} and {right} must not alias")
    return _expansion_kernel(n, m, sources is not None), arrays


@lru_cache(maxsize=128)
def _expansion_kernel(n, m, mapped):
    vector = ti.types.ndarray(ti.i32, 1)

    @ti.func
    def build(
        counts: ti.template(),
        offsets: ti.template(),
        output_state: ti.template(),
        status: ti.template(),
        input_state: ti.template(),
    ):
        size = ti.device_extent_count(input_state)
        error = 0
        total = 0
        if size < 0 or size > n or ti.device_extent_overflowed(input_state):
            error = 1
        else:
            for i in range(size):
                value = counts[i]
                if value < 0:
                    error = 2
                    break
                # total stays in [0, m]. Even INT_MAX is safe to test.
                if value > m - total:
                    error = 3
                    break
                total += value

        # Only publish ranges after validating the entire active prefix.
        # Publishing -1 gives the canonical failed extent [0, 1].
        if error != 0:
            size = 0
            total = -1
        ti.device_extent_publish(output_state, m, total)
        status[0] = error
        end = 0
        offsets[0] = 0
        for i in range(n):
            if i < size:
                end += counts[i]
            offsets[i + 1] = end

    if not mapped:

        @ti.kernel
        def ranges(counts: vector, offsets: vector, output_state: vector, status: vector, input_state: vector):
            for _ in range(1):
                build(counts, offsets, output_state, status, input_state)

        return ranges

    @ti.kernel
    def expand(
        counts: vector,
        offsets: vector,
        output_state: vector,
        status: vector,
        input_state: vector,
        sources: vector,
        ordinals: vector,
    ):
        for _ in range(1):
            build(counts, offsets, output_state, status, input_state)
            for i in range(n):
                begin = offsets[i]
                for j in range(begin, offsets[i + 1]):
                    sources[j] = i
                    ordinals[j] = j - begin
            for j in range(offsets[n], m):
                sources[j] = -1
                ordinals[j] = -1

    return expand


def expand_counts(counts, offsets, output_extent, status, *, extent, sources=None, ordinals=None):
    """Expand the current nonnegative i32 counts into contiguous record ranges.

    For input and output DeviceExtent capacities N and M, supply separate
    i32 arrays counts[N], offsets[N+1] and status[1]. Offsets start at zero
    and repeat the final total through the tail. Optional sources[M] and
    ordinals[M] give the input position and zero-based index within that
    item's range, with -1 in unused slots. Supply both or neither.

    Status is 0 on success, 1 on invalid input extent or upstream overflow,
    2 on negative demand, 3 on insufficient total capacity. Failure publishes
    zero records with overflow set, zero offsets and no valid reverse entries.
    """
    kernel, arrays = prepare_expansion(counts, offsets, output_extent, status, extent, sources, ordinals)
    kernel(*arrays.values())
