"""Bit interleaving only. Quantization, axis order and tie breaks belong to the caller."""

import numpy as _np
import taichi_forge as _ti


def _spread(x):
    x = x & 1023
    x = (x | (x << 16)) & 0x030000FF
    x = (x | (x << 8)) & 0x0300F00F
    x = (x | (x << 4)) & 0x030C30C3
    return (x | (x << 2)) & 0x09249249


# A lazy geometry import can run inside kernel compilation. Keep the
# NumPy lookup table initializer in Python scope even on that first use.
_device_spread = _ti.func(_spread)


@_ti.func
def morton30(coords):
    """Interleave the low ten bits of an integer XYZ vector into u32, X at bit 0."""
    x = _device_spread(_ti.cast(coords, _ti.i32))
    return _ti.cast(x[0] | (x[1] << 1) | (x[2] << 2), _ti.u32)


# One u32 per possible 10-bit coordinate. Use the same interleaving
# definition as the device implementation.
_AXIS_BITS = _spread(_np.arange(1 << 10, dtype=_np.uint32))
_AXIS_BITS.flags.writeable = False


def _axis_bits(x):
    return _AXIS_BITS[x.astype(_np.uint32, copy=False) & 1023]


def morton30_numpy(coords):
    """Host counterpart of morton30 for (..., 3) integer arrays, returning (...) u32."""
    a = _np.asarray(coords)
    if a.ndim == 0 or a.shape[-1] != 3 or a.dtype.kind not in "iu":
        raise ValueError("expected integer triples")
    return _axis_bits(a[..., 0]) | (_axis_bits(a[..., 1]) << 1) | (_axis_bits(a[..., 2]) << 2)
