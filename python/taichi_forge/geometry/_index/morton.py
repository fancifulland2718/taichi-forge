"""Bit interleaving only. Quantization, axis order and tie breaks belong to the caller."""

import numpy as _np
import taichi_forge as _ti


@_ti.pyfunc
def _spread(x):
    x = x & 1023
    x = (x | (x << 16)) & 0x030000FF
    x = (x | (x << 8)) & 0x0300F00F
    x = (x | (x << 4)) & 0x030C30C3
    return (x | (x << 2)) & 0x09249249


@_ti.func
def morton30(coords):
    """Interleave the low ten bits of an integer XYZ vector into u32, X at bit 0."""
    x = _spread(_ti.cast(coords, _ti.i32))
    return _ti.cast(x[0] | (x[1] << 1) | (x[2] << 2), _ti.u32)


def morton30_numpy(coords):
    """Host counterpart of morton30 for (..., 3) integer arrays, returning (...) u32."""
    a = _np.asarray(coords)
    if a.ndim == 0 or a.shape[-1] != 3 or a.dtype.kind not in "iu":
        raise ValueError("expected integer triples")
    x = _spread(a.astype(_np.uint32, copy=False))
    return x[..., 0] | (x[..., 1] << 1) | (x[..., 2] << 2)
