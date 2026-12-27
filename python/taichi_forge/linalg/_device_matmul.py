"""Compact, device-resident real matrix products with an optional batch axis."""

from functools import lru_cache
import math
from numbers import Real
import struct

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.exception import TaichiRuntimeError


def _coefficient(name, value, dtype):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    try:
        rounded = float(value)
        if dtype == ti.f32:
            rounded = struct.unpack("f", struct.pack("f", rounded))[0]
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds {dtype} range") from exc
    # Never turn a nonzero beta into an overwrite, including on FTZ devices.
    minimum = 2**-126 if dtype == ti.f32 else 2**-1022
    if not math.isfinite(rounded) or (value != 0 and abs(rounded) < minimum):
        raise ValueError(f"{name} must be zero or round to a finite normal {dtype}")
    return rounded


def _layout(a, b, out, dtype, transpose_a, transpose_b):
    width = 4 if dtype == ti.f32 else 8
    for shape in (a, b, out):
        if len(shape) not in (2, 3) or min(shape) <= 0:
            raise ValueError("device_matmul requires positive 2D or 3D arrays")
        if math.prod(map(int, shape)) * width > 0x7FFFFFFF:
            raise ValueError("device_matmul exceeds the signed 32-bit byte range")
    # A 2D input is reused. A 3D input always specifies the exact batch.
    if a[:-2] and b[:-2] and a[0] != b[0]:
        raise ValueError("device_matmul batch sizes must match")
    batch = a[:-2] or b[:-2]
    m, k = a[-2:][::-1] if transpose_a else a[-2:]
    inner, n = b[-2:][::-1] if transpose_b else b[-2:]
    if inner != k:
        raise ValueError("device_matmul inner dimensions must match after transposition")
    if out != (*batch, m, n):
        raise ValueError(f"device_matmul output shape must be {(*batch, m, n)}")
    return m, n, k


def prepare_device_matmul(a, b, out, transpose_a, transpose_b, alpha, beta):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("device_matmul does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("device_matmul requires CPU, CUDA or Vulkan")
    if not isinstance(transpose_a, bool) or not isinstance(transpose_b, bool):
        raise TypeError("device_matmul transpose flags must be bool")
    arrays = dict(a=a, b=b, out=out)
    for name, buf in arrays.items():
        if not isinstance(buf, ScalarNdarray) or buf.dtype not in (ti.f32, ti.f64):
            raise TypeError(f"{name} must be an f32 or f64 scalar ndarray")
        buf._check_runtime()
        if buf.dtype != a.dtype:
            raise TypeError("all device_matmul arrays must have the same dtype")
    if _same_ndarray_storage(a, out) or _same_ndarray_storage(b, out):
        raise ValueError("device_matmul output must not alias either input")
    dtype = a.dtype
    if dtype == ti.f64 and ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not (caps.get("spirv_has_float64") and caps.get("spirv_has_int64")):
            raise TaichiRuntimeError("Vulkan f64 device_matmul requires shaderFloat64 and shaderInt64")
    alpha = _coefficient("alpha", alpha, dtype)
    beta = _coefficient("beta", beta, dtype)
    dims = _layout(a.shape, b.shape, out.shape, dtype, transpose_a, transpose_b)
    kernel = _product_kernel(
        dtype, dims, a.shape, b.shape, transpose_a, transpose_b, alpha.hex(), beta.hex(),
    )
    return kernel, arrays, alpha, beta


@lru_cache(maxsize=128)
def _product_kernel(dtype, dims, a_shape, b_shape, transpose_a, transpose_b, alpha_hex, beta_hex):
    m, n, k = dims
    alpha, beta = float.fromhex(alpha_hex), float.fromhex(beta_hex)
    batch = a_shape[:-2] or b_shape[:-2]
    count = (batch[0] if batch else 1) * m * n
    left = ti.types.ndarray(dtype, len(a_shape))
    right = ti.types.ndarray(dtype, len(b_shape))
    result = ti.types.ndarray(dtype, 3 if batch else 2)

    @ti.func
    def read(x: ti.template(), p, i, j, batched: ti.template(), transposed: ti.template()):
        if ti.static(transposed):
            i, j = j, i
        if ti.static(batched):
            return x[p, i, j]
        else:
            return x[i, j]

    @ti.kernel
    def multiply(a: left, b: right, out: result):
        # One lane owns a complete dot product and the only store to its cell.
        for flat in range(count):
            p, i, j = flat // (m * n), (flat // n) % m, flat % n
            dot = dtype(0.0)
            for q in range(k):
                x = read(a, p, i, q, ti.static(len(a_shape) == 3), ti.static(transpose_a))
                y = read(b, p, q, j, ti.static(len(b_shape) == 3), ti.static(transpose_b))
                dot = dot + x * y
            value = dtype(alpha) * dot
            if ti.static(beta != 0.0):
                value = value + dtype(beta) * read(out, p, i, j, ti.static(len(batch) == 1), False)
            if ti.static(len(batch) == 1):
                out[p, i, j] = value
            else:
                out[i, j] = value

    return multiply


def device_matmul(a, b, out, *, transpose_a=False, transpose_b=False, alpha=1.0, beta=0.0):
    """Compute out = alpha * op(a) @ op(b) + beta * out on CPU, CUDA or Vulkan.

    Use compact scalar ndarrays of one dtype (f32 or f64). Transpose flags
    affect the final two dimensions only. For (M,K) and (K,N) after these
    choices, supply (M,N) output. If either input has a leading batch axis,
    use the same batch on the output and on any other 3D input. A 2D input
    is shared. The inputs may coincide. The output must be separate.

    Coefficients are fixed at preparation and round to the array dtype.
    Use zero or finite normal coefficients and finite data with representable
    intermediates. Each dot product accumulates in that dtype. A zero beta
    ignores the old output entirely. Keep arrays alive through completion
    and sequence submissions that use the same output.
    """
    kernel, arrays, _, _ = prepare_device_matmul(a, b, out, transpose_a, transpose_b, alpha, beta)
    kernel(*arrays.values())
