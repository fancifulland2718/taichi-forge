"""Uniform, fixed-size workgroup reductions for inlined Taichi functions."""

import taichi_forge as ti
from taichi_forge.lang.kernel_impl import func
from taichi_forge.types.annotations import template


@func
def _reduce(value, size: template(), op: template(), active):
    ti.static_assert(size > 0 and (size & (size - 1)) == 0, "block_dim must be a positive power of two")
    ti.static_assert(value.element_type() in (ti.i32, ti.f32, ti.f64), "Expected i32, f32 or f64")
    ti.static_assert(not value.is_tensor() or len(value.get_shape()) == 1, "Expected a scalar or vector")
    ti.static_assert(not active.is_tensor(), "Expected a scalar lane mask")
    width = ti.static(value.n if value.is_tensor() else 1)
    lane = ti.simt.block.thread_idx()
    scratch = ti.simt.block.SharedArray((width, size), value.element_type())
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
    if lane < size:
        for j in ti.static(range(width)):
            if ti.static(value.is_tensor()):
                scratch[j, lane] = ti.select(active, value[j], identity)
            else:
                scratch[j, lane] = ti.select(active, value, identity)
    ti.simt.block.sync()
    for level in ti.static(range(size.bit_length() - 1)):
        stride = ti.static(size >> (level + 1))
        if lane < stride:
            for j in ti.static(range(width)):
                left = scratch[j, lane]
                right = scratch[j, lane + stride]
                if ti.static(op == "sum"):
                    scratch[j, lane] = left + right
                elif ti.static(op == "min"):
                    scratch[j, lane] = ti.min(left, right)
                else:
                    scratch[j, lane] = ti.max(left, right)
        ti.simt.block.sync()
    # All lanes must finish reading before the next invocation reuses
    # scratch. Carry scalars across that barrier for CPU phase lowering.
    if ti.static(value.is_tensor()):
        components = [scratch[j, 0] for j in ti.static(range(width))]
        ti.simt.block.sync()
        return ti.Vector(components)
    else:
        result = scratch[0, 0]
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
