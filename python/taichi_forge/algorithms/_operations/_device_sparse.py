"""Shared storage and precision checks for bounded sparse array operations."""

from itertools import combinations

import taichi_forge as ti
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.exception import TaichiRuntimeError


def check_sparse_arrays(arrays, index_names, *, allow_integer=False):
    """Return the common payload type after checking all retained buffers."""
    values = arrays["values"]
    types = (ti.i32, ti.f32, ti.f64) if allow_integer else (ti.f32, ti.f64)
    if not isinstance(values, ScalarNdarray) or values.dtype not in types:
        choices = "i32, f32 or f64" if allow_integer else "f32 or f64"
        raise TypeError(f"values must be a one-dimensional scalar {choices} ndarray")
    dtype = values.dtype
    for name, array in arrays.items():
        expected = ti.i32 if name in index_names else dtype
        if not isinstance(array, ScalarNdarray) or len(array.shape) != 1:
            raise TypeError(f"{name} must be a one-dimensional scalar {expected} ndarray")
        if array.dtype != expected:
            hint = "" if name in index_names else " Use the same dtype as values."
            raise TypeError(f"{name} must be a one-dimensional scalar {expected} ndarray, got {array.dtype}.{hint}")
        array._check_runtime()
        if int(array.shape[0]) * (8 if expected == ti.f64 else 4) > 0x7FFFFFFF:
            raise ValueError(f"{name} exceeds the signed 32-bit byte range")
    for left, right in combinations(arrays, 2):
        if _same_ndarray_storage(arrays[left], arrays[right]):
            raise ValueError(f"{left} and {right} must not alias")
    if dtype == ti.f64 and ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not (caps.get("spirv_has_float64") and caps.get("spirv_has_int64")):
            raise TaichiRuntimeError("Vulkan f64 sparse arrays require shaderFloat64 and shaderInt64")
    return dtype


def sparse_float_checks(dtype):
    # Bit tests also work when floating-point optimizations assume finite inputs.
    if dtype == ti.f64:
        bits, exponent, magnitude = ti.i64, 0x7FF0000000000000, 0x7FFFFFFFFFFFFFFF
    else:
        bits, exponent, magnitude = ti.i32, 0x7F800000, 0x7FFFFFFF

    @ti.func
    def nonfinite(value):
        return (ti.bit_cast(value, bits) & bits(exponent)) == bits(exponent)

    @ti.func
    def flushed(value):
        return value == 0 and (ti.bit_cast(value, bits) & bits(magnitude)) != bits(0)

    return nonfinite, flushed
