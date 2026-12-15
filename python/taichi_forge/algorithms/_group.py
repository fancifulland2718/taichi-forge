"""Cooperative primitives for full, uniform GPU workgroups."""

import taichi_forge as ti
from taichi_forge.lang import impl
from taichi_forge.lang.kernel_impl import func
from taichi_forge.types import template


@func
def warp_sum(value, dtype: template() = ti.f32, broadcast: template() = True):
    """Sum 32 CUDA lanes in a fixed tree. All lanes must participate.

    Supply explicit zeros for padding. With broadcast=False only lane 0
    has the sum. Integer intermediates must fit i32.
    """
    # In a portable capture the enclosing CUDA branch has a symbolic target.
    # Keep the CUDA intrinsics in that branch for target admission at prepare.
    if ti.static(not impl.inside_portable_capture()):
        ti.static_assert(impl.current_cfg().arch == ti.cuda)
    ti.static_assert(dtype == ti.f32 or dtype == ti.i32)
    result = ti.cast(value, dtype)
    mask = ti.u32(0xFFFFFFFF)
    for offset in ti.static((16, 8, 4, 2, 1)):
        if ti.static(dtype == ti.f32):
            result += ti.simt.warp.shfl_down_f32(mask, result, offset)
        else:
            result += ti.simt.warp.shfl_down_i32(mask, result, offset)
    if ti.static(broadcast):
        if ti.static(dtype == ti.f32):
            result = ti.simt.warp.shfl_sync_f32(mask, result, 0)
        else:
            result = ti.simt.warp.shfl_sync_i32(mask, result, 0)
    return result


@func
def workgroup_exclusive_sum(value, width: template()):
    """Return (exclusive prefix, total) in local lane order for i32 inputs.

    Launch full power-of-two blocks of exactly width lanes. All lanes must
    participate, including padded lanes (contribute zero). No i32 overflow.
    """
    ti.static_assert(width > 0 and (width & (width - 1)) == 0)
    lane = ti.simt.block.thread_idx()
    if ti.static(width == 128 and impl.current_cfg().arch == ti.cuda and not impl.inside_portable_capture()):
        # Four full warps. Only their totals cross a warp boundary.
        totals = ti.simt.block.SharedArray((4,), ti.i32)
        local = lane % 32
        prefix = ti.cast(value, ti.i32)
        for k in ti.static(range(5)):
            previous = ti.simt.warp.shfl_up_i32(ti.u32(0xFFFFFFFF), prefix, 1 << k)
            if local >= (1 << k):
                prefix += previous
        if local == 31:
            totals[lane // 32] = prefix
        ti.simt.block.sync()
        total = 0
        for part in ti.static(range(4)):
            total += totals[part]
            if part < lane // 32:
                prefix += totals[part]
        # A later tile must not reuse this storage until all lanes are done.
        ti.simt.block.sync()
        return prefix - value, total
    else:
        return _shared_exclusive_sum(value, lane, width)


@func
def _shared_exclusive_sum(value, lane, width: template()):
    scratch = ti.simt.block.SharedArray((width,), ti.i32)
    scratch[lane] = value
    ti.simt.block.sync()
    for k in ti.static(range(width.bit_length() - 1)):
        step = 1 << k
        prev = scratch[ti.max(0, lane - step)]
        ti.simt.block.sync()
        if lane >= step:
            scratch[lane] = scratch[lane] + prev
        ti.simt.block.sync()
    prefix = scratch[lane] - value
    total = scratch[width - 1]
    ti.simt.block.sync()
    return prefix, total
