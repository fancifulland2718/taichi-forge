"""Cooperative primitives for full, uniform GPU workgroups."""

import taichi_forge as ti
from taichi_forge.lang.kernel_impl import func
from taichi_forge.types import template


@func
def workgroup_exclusive_sum(value, width: template()):
    """Return (exclusive prefix, total) in local lane order for i32 inputs.

    Launch full power-of-two blocks of exactly width lanes. All lanes must
    participate, including padded lanes (contribute zero). No i32 overflow.
    """
    ti.static_assert(width > 0 and (width & (width - 1)) == 0)
    lane = ti.simt.block.thread_idx()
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
