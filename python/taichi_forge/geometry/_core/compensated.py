"""Compensated f32 products shared by local queries and surface differentials."""

import taichi_forge as _ti


@_ti.func
def _split(x):
    # Retain twelve significant bits. Products of two high parts are exact.
    high = _ti.Vector([0.0, 0.0, 0.0])
    for k in _ti.static(range(3)):
        high[k] = _ti.bit_cast(_ti.bit_cast(x[k], _ti.i32) & -4096, _ti.f32)
    return high, x - high


@_ti.func
def _finish_f32(x):
    # Canonicalize -0 through the integer representation. This keeps
    # shader optimizers from reassociating the compensation into the
    # original products without discarding any nonzero result bits.
    bits = _ti.bit_cast(x, _ti.i32)
    return _ti.bit_cast(_ti.select(bits == -2147483648, 0, bits), _ti.f32)


@_ti.func
def _cross_parts(a, da, b, db):
    major = a.cross(b)
    minor = a.cross(db) + da.cross(b)
    # Finish cancellation of first-order terms before adding the much
    # smaller low-low product, even under shader reassociation.
    for k in _ti.static(range(3)):
        major[k] = _finish_f32(major[k])
        minor[k] = _finish_f32(minor[k])
    major += minor
    for k in _ti.static(range(3)):
        major[k] = _finish_f32(major[k])
    return major + da.cross(db)
