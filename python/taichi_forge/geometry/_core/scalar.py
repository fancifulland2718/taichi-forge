"""Scalar f32 predicates shared by device geometry helpers."""

import taichi_forge as ti


@ti.func
def finite_f32(x):
    return (ti.bit_cast(x, ti.i32) & 0x7F800000) != 0x7F800000
