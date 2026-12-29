"""Shared storage contract for dense device factorizations."""

from itertools import combinations
import math

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.exception import TaichiRuntimeError


def _layout(shape, width, rhs_shape=None):
    if len(shape) not in (2, 3) or shape[-1] != shape[-2]:
        raise ValueError("factor must have shape (N,N) or (P,N,N)")
    if rhs_shape is not None and rhs_shape != shape[:-1] and rhs_shape[:-1] != shape[:-1]:
        raise ValueError("rhs must have shape (N,), (N,R), (P,N) or (P,N,R) matching the factor")
    check_matrix_sizes(width, shape, rhs_shape)
    return shape[0] if len(shape) == 3 else 1


def check_matrix_sizes(width, *shapes):
    for dims in shapes:
        if dims is None:
            continue
        if min(dims) <= 0:
            raise ValueError("Dense matrix dimensions must be positive")
        if math.prod(map(int, dims)) * width > 0x7FFFFFFF:
            raise ValueError("Dense matrix array exceeds the signed 32-bit byte range")


def check_factor_storage(arrays, method, *, primary="factor"):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError(f"Device {method} does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError(f"Device {method} requires CPU, CUDA or Vulkan")
    factor = arrays[primary]
    if not isinstance(factor, ScalarNdarray) or factor.dtype not in (ti.f32, ti.f64):
        raise TypeError(f"{primary} must be an f32 or f64 scalar ndarray")
    dtype = factor.dtype
    for name, buf in arrays.items():
        expected = ti.i32 if name in ("factor_status", "status", "perm", "rank") else dtype
        if not isinstance(buf, ScalarNdarray) or buf.dtype != expected:
            raise TypeError(f"{name} must be a {expected} scalar ndarray")
        buf._check_runtime()
    for left, right in combinations(arrays, 2):
        if _same_ndarray_storage(arrays[left], arrays[right]):
            raise ValueError(f"{left} and {right} must not alias")
    if dtype == ti.f64 and ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not (caps.get("spirv_has_float64") and caps.get("spirv_has_int64")):
            raise TaichiRuntimeError(f"Vulkan f64 {method} requires shaderFloat64 and shaderInt64")
    return dtype


def check_factor_arrays(arrays, method):
    dtype = check_factor_storage(arrays, method)
    factor = arrays["factor"]
    rhs_shape = arrays["rhs"].shape if "rhs" in arrays else None
    count = _layout(factor.shape, 8 if dtype == ti.f64 else 4, rhs_shape)
    for name in ("factor_status", "status"):
        if name in arrays and arrays[name].shape != (count,):
            raise ValueError(f"{name} must have shape ({count},)")
    if "a" in arrays and arrays["a"].shape != factor.shape:
        raise ValueError("a and factor must have the same shape")
    if "out" in arrays and arrays["out"].shape != rhs_shape:
        raise ValueError("rhs and out must have the same shape")
    if "perm" in arrays and arrays["perm"].shape != factor.shape[:-1]:
        raise ValueError("perm must have shape (N,) or (P,N) matching the factor")
    return dtype, count, factor.shape[-1], len(factor.shape) == 3


def matrix_index(batched):
    @ti.func
    def at(p, i, j):
        if ti.static(batched):
            return ti.Vector([p, i, j])
        else:
            return ti.Vector([i, j])

    return at


def rhs_layout(dtype, batched, shape):
    """Use the original vector or matrix storage in the same substitution loop."""
    array = ti.types.ndarray(dtype, len(shape))
    if len(shape) == (3 if batched else 2):
        return array, shape[-1], matrix_index(batched)

    @ti.func
    def at(p, i, c):
        if ti.static(batched):
            return ti.Vector([p, i])
        else:
            return ti.Vector([i])

    return array, 1, at
