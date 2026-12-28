"""Shared storage and precision checks for bounded sparse array operations."""

from itertools import combinations
import math

import taichi_forge as ti
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.exception import TaichiRuntimeError


def bind_array(arrays, name, buf, dtype, shape):
    if not isinstance(buf, ScalarNdarray) or buf.dtype != dtype:
        raise TypeError(f"{name} must be a {dtype} scalar ndarray")
    buf._check_runtime()
    if buf.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    for other, bound in arrays.items():
        if _same_ndarray_storage(buf, bound):
            raise ValueError(f"{name} and {other} must not alias")
    arrays[name] = buf


def record_id_type(ids):
    if not isinstance(ids, ScalarNdarray) or ids.dtype not in (ti.i32, ti.i64, ti.u64):
        raise TypeError("IDs must have dtype i32, i64 or u64")
    return ids.dtype


def check_record_arrays(arrays, columns, *, payloads=(), record_types=None):
    """Check typed columns and i32 metadata before retaining or launching a kernel."""
    for name, array in arrays.items():
        expected = columns.get(name, ti.i32)
        kind = record_types.get(name, ScalarNdarray) if record_types else ScalarNdarray
        if not isinstance(array, kind) or len(array.shape) != 1:
            if kind is ScalarNdarray:
                raise TypeError(f"{name} must be a one-dimensional scalar {expected} ndarray")
            raise TypeError(f"{name} must be a one-dimensional {kind.__name__} of dtype {expected}")
        if array.dtype != expected:
            hint = " Use the same dtype as values." if name in payloads else ""
            raise TypeError(f"{name} must be a one-dimensional ndarray of dtype {expected}, got {array.dtype}.{hint}")
        array._check_runtime()
        width = 8 if expected in (ti.f64, ti.i64, ti.u64) else 4
        components = 1 if kind is ScalarNdarray else math.prod(map(int, array.element_type.shape()))
        if int(array.shape[0]) * components * width > 0x7FFFFFFF:
            raise ValueError(f"{name} exceeds the signed 32-bit byte range")
    for left, right in combinations(arrays, 2):
        if _same_ndarray_storage(arrays[left], arrays[right]):
            raise ValueError(f"{left} and {right} must not alias")
    if ti.cfg.arch == ti.vulkan and any(t in (ti.i64, ti.u64, ti.f64) for t in columns.values()):
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if ti.f64 in columns.values() and not (caps.get("spirv_has_float64") and caps.get("spirv_has_int64")):
            raise TaichiRuntimeError("Vulkan f64 arrays require shaderFloat64 and shaderInt64")
        if not caps.get("spirv_has_int64"):
            raise TaichiRuntimeError("Vulkan 64-bit records require shaderInt64")


def check_sparse_arrays(arrays, index_names, *, allow_integer=False, id_names=()):
    """Return the common payload type after checking all retained buffers."""
    values = arrays["values"]
    types = (ti.i32, ti.f32, ti.f64) if allow_integer else (ti.f32, ti.f64)
    if not isinstance(values, ScalarNdarray) or values.dtype not in types:
        choices = "i32, f32 or f64" if allow_integer else "f32 or f64"
        raise TypeError(f"values must be a one-dimensional scalar {choices} ndarray")
    payloads = arrays.keys() - set(index_names) - set(id_names)
    columns = dict.fromkeys(payloads, values.dtype)
    if id_names:
        columns.update(dict.fromkeys(id_names, record_id_type(arrays[id_names[0]])))
    check_record_arrays(arrays, columns, payloads=payloads)
    return values.dtype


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
