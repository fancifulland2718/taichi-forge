import numpy as _np

import taichi_forge as _ti


def _field(values):
    """Upload one dense scalar/vector table. Connectivity is always i32."""
    if _ti.lang.impl.inside_kernel():
        raise _ti.TaichiSyntaxError("Prepare the requested mesh table in Python scope before launching the kernel")
    array = _np.ascontiguousarray(values, dtype=_np.int32)
    if array.ndim == 1:
        result = _ti.field(_ti.i32, shape=len(array))
    else:
        result = _ti.Vector.field(array.shape[1], _ti.i32, shape=len(array))
    result.from_numpy(array)
    return result


def _vector_table(values):
    vector = isinstance(values, _ti.VectorNdarray) or (isinstance(values, _ti.MatrixField) and values.ndim == 1)
    if not vector or values.n != 3 or values.dtype != _ti.f32:
        raise TypeError("expected a Field or Ndarray of vec3f")
    values._check_runtime()
    if isinstance(values, _ti.Field) and any(values.snode.ptr.offset):
        raise ValueError("position Fields must be zero-based")


def _positions(values, count=None):
    if isinstance(values, (_ti.Field, _ti.Ndarray)):
        _vector_table(values)
        if len(values.shape) != 1:
            raise TypeError("expected a rank-one Field or Ndarray of vec3f")
        if values.shape[0] == 0 or (count is not None and values.shape[0] != count):
            raise ValueError("vertex count does not match topology")
        return values

    array = _np.asarray(values, dtype=_np.float32)
    if array.ndim != 2 or array.shape[1] != 3 or not len(array):
        raise ValueError("expected nonempty positions with shape (n, 3)")
    if count is not None and len(array) != count:
        raise ValueError("vertex count does not match topology")
    result = _ti.Vector.field(3, _ti.f32, shape=len(array))
    result.from_numpy(_np.ascontiguousarray(array))
    return result


def _bounded_f32(x):
    """Validate stored coordinates for algorithms restricted to zero or 2^-80 through 2^40."""
    a = _np.asarray(x)
    if a.dtype != _np.float32:
        raise TypeError("store the inputs explicitly as float32")
    # Bit tests remain valid on hosts that flush denormals to zero.
    b = a.view(_np.uint32) & 0x7FFFFFFF
    if not _np.all((b == 0) | ((b >= ((127 - 80) << 23)) & (b <= ((127 + 40) << 23)))):
        raise ValueError("outside supported coordinate range")
    return a


def _buffer(dtype, a):
    b = _ti.ndarray(dtype, shape=len(a))
    b.from_numpy(_np.ascontiguousarray(a))
    return b
