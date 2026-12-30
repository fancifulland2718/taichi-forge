"""Uniform, fixed-size workgroup reductions for inlined Taichi functions."""

import taichi_forge as ti
from taichi_forge.lang import ops
from taichi_forge.lang.kernel_impl import func
from taichi_forge.types.annotations import template


@func
def _combine(a, b, op: template()):
    if ti.static(op == "sum"):
        return a + b
    elif ti.static(op == "min"):
        return ti.min(a, b)
    else:
        return ti.max(a, b)


@func
def _warp_tree(x, op: template(), broadcast: template()):
    # The same 16, 8, 4, 2, 1 tree as the shared-memory implementation.
    if ti.static(op == "sum"):
        return ti.algorithms.warp_sum(x, x.element_type(), broadcast)
    else:
        result = x
        for step in ti.static((16, 8, 4, 2, 1)):
            other = result
            if ti.static(x.element_type() == ti.f32):
                other = ti.simt.warp.shfl_down_f32(ti.u32(0xffffffff), result, step)
            else:
                other = ti.simt.warp.shfl_down_i32(ti.u32(0xffffffff), result, step)
            result = _combine(result, other, op)
        if ti.static(broadcast):
            if ti.static(x.element_type() == ti.f32):
                return ti.simt.warp.shfl_sync_f32(ti.u32(0xffffffff), result, 0)
            else:
                return ti.simt.warp.shfl_sync_i32(ti.u32(0xffffffff), result, 0)
        return result


@func
def _reduce(value, size: template(), op: template(), active):
    ti.static_assert(size > 0 and (size & (size - 1)) == 0, "block_dim must be a positive power of two")
    configured = ti.static(getattr(ti.lang.impl.get_runtime().current_kernel, "_outer_block_dim", None) or 0)
    ti.static_assert(not configured or configured == size, "Reduction size must match loop_config block_dim")
    ti.static_assert(value.element_type() in (ti.i32, ti.f32, ti.f64), "Expected i32, f32 or f64")
    ti.static_assert(not value.is_tensor() or len(value.get_shape()) == 1, "Expected a scalar or vector")
    ti.static_assert(not active.is_tensor(), "Expected a scalar lane mask")
    width = ti.static(value.n if value.is_tensor() else 1)
    identity = ti.cast(0, value.element_type())
    if ti.static(op == "min"):
        if ti.static(value.element_type() == ti.i32):
            identity = 2147483647
        else:
            identity = ti.cast(ti.math.inf, value.element_type())
    elif ti.static(op == "max"):
        if ti.static(value.element_type() == ti.i32):
            identity = -2147483648
        else:
            identity = ti.cast(-ti.math.inf, value.element_type())
    warp = ti.static(size >= 32 and value.element_type() != ti.f64
                     and not ti.lang.impl.inside_portable_capture() and ti.lang.impl.current_cfg().arch == ti.cuda)
    if ti.static(warp and size == 32 and configured == 32):
        # A single full warp can broadcast directly from lane zero.
        if ti.static(value.is_tensor()):
            return ti.Vector([_warp_tree(ti.select(active, value[j], identity), op, True)
                              for j in ti.static(range(width))])
        else:
            return _warp_tree(ti.select(active, value, identity), op, True)
    lane = ti.simt.block.thread_idx()
    scratch = ti.simt.block.SharedArray((width, size), value.element_type())
    if lane < size:
        for j in ti.static(range(width)):
            if ti.static(value.is_tensor()):
                scratch[j, lane] = ti.select(active, value[j], identity)
            else:
                scratch[j, lane] = ti.select(active, value, identity)
    ti.simt.block.sync()
    # Reduce the inter-warp strides first. Only a complete first CUDA
    # warp may finish the tree in registers. Keep portable IR generic.
    # On Vulkan f32 blocks every lane can read the last two
    # operands directly. The final reuse barrier still protects scratch.
    # This needs no subgroup size assumption or extra dispatch.
    pair = ti.static(size >= 2 and value.element_type() == ti.f32
                     and not ti.lang.impl.inside_portable_capture() and ti.lang.impl.current_cfg().arch == ti.vulkan)
    final_levels = ti.static(5 if warp else int(pair))
    for level in ti.static(range(size.bit_length() - 1 - final_levels)):
        stride = ti.static(size >> (level + 1))
        # A direct comparison keeps the active lane prefix visible to
        # CPU phase lowering without a short-circuit temporary.
        if ops.cmp_lt(lane, stride):
            for j in ti.static(range(width)):
                left = scratch[j, lane]
                right = scratch[j, lane + stride]
                scratch[j, lane] = _combine(left, right, op)
        ti.simt.block.sync()
    if ti.static(warp):
        if lane < 32:
            for j in ti.static(range(width)):
                total = _warp_tree(scratch[j, lane], op, False)
                if lane == 0:
                    scratch[j, 0] = total
        ti.simt.block.sync()
    # All lanes must finish reading before the next invocation reuses
    # scratch. Carry scalars across that barrier for CPU phase lowering.
    if ti.static(value.is_tensor()):
        if ti.static(pair):
            components = [_combine(scratch[j, 0], scratch[j, 1], op) for j in ti.static(range(width))]
            ti.simt.block.sync()
            return ti.Vector(components)
        else:
            components = [scratch[j, 0] for j in ti.static(range(width))]
            ti.simt.block.sync()
            return ti.Vector(components)
    else:
        result = scratch[0, 0]
        if ti.static(pair):
            result = _combine(result, scratch[0, 1], op)
        ti.simt.block.sync()
        return result


@func
def reduce_add(value, block_dim: template(), active=True):
    """Sum a scalar or vector across a full block and broadcast to every lane.

    Match the power-of-two loop_config(block_dim=...) and pad the range.
    All lanes must call uniformly. Inactive lanes contribute zero.
    Cast value before calling to select the accumulation precision.
    """
    return _reduce(value, block_dim, "sum", active)


@func
def reduce_min(value, block_dim: template(), active=True):
    """Like reduce_add, with componentwise minimum and +inf (INT_MAX for i32)."""
    return _reduce(value, block_dim, "min", active)


@func
def reduce_max(value, block_dim: template(), active=True):
    """Like reduce_add, with componentwise maximum and -inf (INT_MIN for i32)."""
    return _reduce(value, block_dim, "max", active)
