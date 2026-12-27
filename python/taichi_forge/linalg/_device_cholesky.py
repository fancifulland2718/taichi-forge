"""Device-resident lower Cholesky factors and multiple right-hand sides."""

from functools import lru_cache
from itertools import combinations
import math

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._operations._device_sparse import sparse_float_checks
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.exception import TaichiRuntimeError


def _layout(shape, width, rhs_shape=None):
    if len(shape) not in (2, 3) or shape[-1] != shape[-2]:
        raise ValueError("factor must have shape (N,N) or (P,N,N)")
    if rhs_shape is not None and rhs_shape[:-1] != shape[:-1]:
        raise ValueError("rhs must have shape (N,R) or (P,N,R) matching the factor")
    for dims in (shape,) if rhs_shape is None else (shape, rhs_shape):
        if min(dims) <= 0:
            raise ValueError("Cholesky dimensions must be positive")
        if math.prod(map(int, dims)) * width > 0x7FFFFFFF:
            raise ValueError("Cholesky array exceeds the signed 32-bit byte range")
    return shape[0] if len(shape) == 3 else 1


def _check(arrays):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device Cholesky does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device Cholesky requires CPU, CUDA or Vulkan")
    factor = arrays["factor"]
    if not isinstance(factor, ScalarNdarray) or factor.dtype not in (ti.f32, ti.f64):
        raise TypeError("factor must be an f32 or f64 scalar ndarray")
    dtype = factor.dtype
    for name, buf in arrays.items():
        expected = ti.i32 if name in ("factor_status", "status") else dtype
        if not isinstance(buf, ScalarNdarray) or buf.dtype != expected:
            raise TypeError(f"{name} must be a {expected} scalar ndarray")
        buf._check_runtime()
    for left, right in combinations(arrays, 2):
        if _same_ndarray_storage(arrays[left], arrays[right]):
            raise ValueError(f"{left} and {right} must not alias")
    if dtype == ti.f64 and ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not (caps.get("spirv_has_float64") and caps.get("spirv_has_int64")):
            raise TaichiRuntimeError("Vulkan f64 Cholesky requires shaderFloat64 and shaderInt64")
    rhs_shape = arrays["rhs"].shape if "rhs" in arrays else None
    count = _layout(factor.shape, 8 if dtype == ti.f64 else 4, rhs_shape)
    for name in ("factor_status", "status"):
        if name in arrays and arrays[name].shape != (count,):
            raise ValueError(f"{name} must have shape ({count},)")
    if "a" in arrays and arrays["a"].shape != factor.shape:
        raise ValueError("a and factor must have the same shape")
    if "out" in arrays and arrays["out"].shape != rhs_shape:
        raise ValueError("rhs and out must have the same shape")
    return dtype, count, factor.shape[-1], len(factor.shape) == 3


def prepare_cholesky_factor(a, factor, factor_status):
    arrays = dict(a=a, factor=factor, factor_status=factor_status)
    return _factor_kernel(*_check(arrays)), arrays


def prepare_cholesky_solve(factor, factor_status, rhs, out, status):
    arrays = dict(factor=factor, factor_status=factor_status, rhs=rhs, out=out, status=status)
    return _solve_kernel(*_check(arrays), rhs.shape[-1]), arrays


def _helpers(dtype, batched):
    nonfinite, _ = sparse_float_checks(dtype)
    bits = ti.i64 if dtype == ti.f64 else ti.i32
    normal = 0x0010000000000000 if dtype == ti.f64 else 0x00800000

    @ti.func
    def positive_normal(x):
        # Signed encoding also rejects negative values, signed zero and subnormals.
        return not nonfinite(x) and ti.bit_cast(x, bits) >= bits(normal)

    @ti.func
    def at(p, i, j):
        if ti.static(batched):
            return ti.Vector([p, i, j])
        else:
            return ti.Vector([i, j])

    return at, nonfinite, positive_normal


@lru_cache(maxsize=128)
def _factor_kernel(dtype, count, n, batched):
    matrix = ti.types.ndarray(dtype, 3 if batched else 2)
    state = ti.types.ndarray(ti.i32, 1)
    at, nonfinite, positive_normal = _helpers(dtype, batched)

    @ti.kernel
    def decompose(a: matrix, factor: matrix, factor_status: state):
        # A worker owns the entire system. No cross-workgroup pivot barrier.
        for p in range(count):
            code = 0
            for i in range(n):
                for j in range(i + 1):
                    if code == 0:
                        v = a[at(p, i, j)]
                        for k in range(j):
                            v = v - factor[at(p, i, k)] * factor[at(p, j, k)]
                        if nonfinite(v):
                            code = -1
                        elif i == j:
                            if positive_normal(v):
                                v = ti.sqrt(v)
                                if not positive_normal(v):
                                    code = -1
                            else:
                                code = i + 1
                        else:
                            # Earlier diagonal entries passed both checks.
                            v = v / factor[at(p, j, j)]
                            if nonfinite(v):
                                code = -1
                        factor[at(p, i, j)] = v
            for i in range(n):
                for j in range(n):
                    if code != 0 or j > i:
                        factor[at(p, i, j)] = dtype(0.0)
            factor_status[p] = code

    return decompose


@lru_cache(maxsize=128)
def _solve_kernel(dtype, count, n, batched, columns):
    matrix = ti.types.ndarray(dtype, 3 if batched else 2)
    state = ti.types.ndarray(ti.i32, 1)
    at, nonfinite, positive_normal = _helpers(dtype, batched)

    @ti.kernel
    def solve(factor: matrix, factor_status: state, rhs: matrix, out: matrix, status: state):
        for p in range(count):
            code = 0
            if factor_status[p] != 0:
                code = -2
            else:
                # A supplied factor with a stale success flag must still be safe to divide by.
                for i in range(n):
                    for j in range(i + 1):
                        v = factor[at(p, i, j)]
                        if nonfinite(v) or (i == j and not positive_normal(v)):
                            code = -2
            for c in range(columns):
                # Store the forward solution in out, then overwrite it in reverse order.
                for step in range(2 * n):
                    if code == 0:
                        i = step
                        x = dtype(0.0)
                        if step < n:
                            x = rhs[at(p, i, c)]
                            for k in range(i):
                                x = x - factor[at(p, i, k)] * out[at(p, k, c)]
                        else:
                            i = 2 * n - step - 1
                            x = out[at(p, i, c)]
                            for k in range(i + 1, n):
                                x = x - factor[at(p, k, i)] * out[at(p, k, c)]
                        x = x / factor[at(p, i, i)]
                        if nonfinite(x):
                            code = -1
                        out[at(p, i, c)] = x
            if code != 0:
                for i in range(n):
                    for c in range(columns):
                        out[at(p, i, c)] = dtype(0.0)
            status[p] = code

    return solve


def device_cholesky_factor(a, factor, factor_status):
    """Write L for A = L @ L.T from the lower triangle of A on the current device.

    Use distinct compact scalar arrays. A and L have shape (N,N) or (P,N,N)
    and dtype f32 or f64. The i32 status has length P (one for a single
    system). Zero means success, a positive code is the one-based first
    nonpositive or subnormal pivot, -1 means nonfinite arithmetic.
    A failed system gets a zero factor. No regularization is applied.
    """
    kernel, arrays = prepare_cholesky_factor(a, factor, factor_status)
    kernel(*arrays.values())


def device_cholesky_solve(factor, factor_status, rhs, out, status):
    """Solve A X = B using a completed device_cholesky_factor result.

    Supply (N,R) or (P,N,R) RHS and output of the factor dtype, R >= 1.
    Keep all arrays separate and alive until completion. Preserve the factor
    and factor_status together for new RHS values. Refactor after changing A.
    A separate i32 status per system reports 0 for success, -2 for a failed
    or invalid factor, -1 for nonfinite RHS or solve arithmetic. Failure
    clears every column of that system. No host synchronization is required.
    """
    kernel, arrays = prepare_cholesky_solve(factor, factor_status, rhs, out, status)
    kernel(*arrays.values())
