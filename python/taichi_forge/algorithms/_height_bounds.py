"""Conservative intervals over two r32f mip chains."""

import taichi_forge as ti
from taichi_forge.lang.kernel_impl import func
from taichi_forge.types import template

# Signed integer order (-0 precedes +0). The transform is its own inverse.
_NEG_INF = -2139095041
_POS_INF = 2139095040


@func
def _flip_negative(bits):
    # Keep the bit-cast operand 32 bits even with default_ip=ti.i64.
    word = ti.cast(bits, ti.i32)
    return word ^ ((word >> ti.i32(31)) & ti.i32(0x7FFFFFFF))


@func
def _height_key(value, minimum: template()):
    key = _flip_negative(ti.bit_cast(value, ti.i32))
    # Missing samples open both ends of the interval. Integer comparisons
    # also work under fast math and distinguish adjacent f32 values.
    if key <= _NEG_INF or key >= _POS_INF:
        if ti.static(minimum):
            key = ti.i32(_NEG_INF)
        else:
            key = ti.i32(_POS_INF)
    return key


@func
def _height_value(key):
    return ti.bit_cast(_flip_negative(key), ti.f32)


@func
def _cell(pixel, size, level):
    # Every odd axis folds its unpaired tail into the last output cell.
    return ti.cast(ti.min(pixel >> level, ti.max(1, size >> level) - 1), ti.i32)


@func
def height_bounds(lower: template(), upper: template(), shape, mip_levels, begin, end, level):
    """Fetch (low, high, valid) for the half-open base rectangle [begin, end).

    Pass the actual base shape and mip count of two matching min/max chains.
    Use i32 two-vectors for shape, begin and end and i32 for count and level.
    Each call visits every intersecting cell, including folded tails. A zero
    flag means unknown (invalid rectangle/level, missing or inverted bounds).
    """
    low, high = ti.i32(_POS_INF), ti.i32(_NEG_INF)
    if 0 <= level < mip_levels and level < 31 and 0 <= begin.x < end.x <= shape.x and 0 <= begin.y < end.y <= shape.y:
        x0 = _cell(begin.x, shape.x, level)
        y0 = _cell(begin.y, shape.y, level)
        x1 = _cell(end.x - 1, shape.x, level)
        y1 = _cell(end.y - 1, shape.y, level)
        lod = ti.cast(level, ti.i32)
        for x in range(x0, x1 + ti.i32(1)):
            for y in range(y0, y1 + ti.i32(1)):
                coord = ti.Vector([x, y])
                left, right = lower.fetch(coord, lod), upper.fetch(coord, lod)
                a = _height_key(left.x, True)
                b = _height_key(right.x, False)
                if ti.static(ti.cfg.arch == ti.cpu):
                    # A valid scalar texel has alpha one, even at height zero.
                    if left.w == 0 or right.w == 0:
                        a, b = ti.i32(_NEG_INF), ti.i32(_POS_INF)
                if a > b:
                    a, b = ti.i32(_NEG_INF), ti.i32(_POS_INF)
                low = ti.min(low, a)
                high = ti.max(high, b)
    valid = ti.cast(_NEG_INF < low <= high < _POS_INF, ti.i32)
    if valid == 0:
        low, high = ti.i32(_NEG_INF), ti.i32(_POS_INF)
    return _height_value(low), _height_value(high), valid
