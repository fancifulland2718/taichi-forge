"""Portable radix-2 FFTs over disjoint compact scalar arrays."""

from functools import lru_cache
from itertools import combinations
import math
from numbers import Real
import struct

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.exception import TaichiRuntimeError


def prepare_device_fft(src, dst, workspace, transform, direction, output_scale):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("device_fft does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("device_fft requires CPU, CUDA or Vulkan")
    if not isinstance(transform, str) or transform not in ("c2c", "r2c", "c2r"):
        raise ValueError("transform must be 'c2c', 'r2c' or 'c2r'")
    natural = "inverse" if transform == "c2r" else "forward"
    if direction is None:
        direction = natural
    if not isinstance(direction, str) or direction not in ("forward", "inverse"):
        raise ValueError("direction must be 'forward' or 'inverse'")
    if transform != "c2c" and direction != natural:
        raise ValueError(f"{transform} requires direction={natural!r}")
    if isinstance(output_scale, bool) or not isinstance(output_scale, Real):
        raise TypeError("output_scale must be a real number")
    try:
        scale = struct.unpack("f", struct.pack("f", float(output_scale)))[0]
    except OverflowError as exc:
        raise ValueError("output_scale exceeds f32 range") from exc
    if not math.isfinite(scale) or (output_scale != 0 and abs(scale) < 2**-126):
        raise ValueError("output_scale must be zero or round to a finite normal f32")

    arrays = dict(src=src, dst=dst, workspace=workspace)
    for name, buf in arrays.items():
        if not isinstance(buf, ScalarNdarray) or buf.dtype != ti.f32:
            raise TypeError(f"{name} must be an f32 scalar ndarray")
        buf._check_runtime()
    for a, b in combinations(arrays, 2):
        if _same_ndarray_storage(arrays[a], arrays[b]):
            raise ValueError(f"{a} and {b} must not alias")

    shape = workspace.shape
    if len(shape) not in (2, 3) or shape[-1] != 2:
        raise ValueError("workspace shape must be (N, 2) or (B, N, 2)")
    batch, n = math.prod(shape[:-2]), shape[-2]
    if batch < 1 or n < 2 or n & (n - 1):
        raise ValueError("device_fft needs a positive batch and a power of two N >= 2")
    if batch * n * 8 > 0x7FFFFFFF:
        raise ValueError("workspace exceeds the portable signed 32-bit byte range")
    real = shape[:-1]
    spectrum = (*shape[:-2], n // 2 + 1, 2)
    expected = {"c2c": (shape, shape), "r2c": (real, spectrum), "c2r": (spectrum, real)}[transform]
    if (src.shape, dst.shape) != expected:
        raise ValueError(f"{transform} expects source and destination shapes {expected}")
    return _fft_kernel(shape, transform, direction, scale), arrays, direction, scale


@lru_cache(maxsize=128)
def _fft_kernel(shape, transform, direction, scale):
    batch, n = math.prod(shape[:-2]), shape[-2]
    levels = n.bit_length() - 1
    batched = len(shape) == 3
    real_input, real_output = transform == "r2c", transform == "c2r"
    stored = n // 2 + 1 if real_input else n
    sign = -1.0 if direction == "forward" else 1.0
    rank = len(shape)
    src_type = ti.types.ndarray(ti.f32, rank - int(real_input))
    dst_type = ti.types.ndarray(ti.f32, rank - int(real_output))
    scratch_type = ti.types.ndarray(ti.f32, rank)

    @ti.func
    def read_pair(a: ti.template(), b, j):
        if ti.static(batched):
            return a[b, j, 0], a[b, j, 1]
        else:
            return a[j, 0], a[j, 1]

    @ti.func
    def write_pair(a: ti.template(), b, j, re, im):
        if ti.static(batched):
            a[b, j, 0], a[b, j, 1] = re, im
        else:
            a[j, 0], a[j, 1] = re, im

    @ti.kernel
    def fft(src: src_type, dst: dst_type, workspace: scratch_type):
        # Bit-reversed copy. Reconstruct negative frequencies only in scratch.
        for flat in range(batch * n):
            b, j = flat // n, flat % n
            rev = 0
            for bit in ti.static(range(levels)):
                rev = (rev << 1) | ((j >> bit) & 1)
            re, im = ti.f32(0.0), ti.f32(0.0)
            if ti.static(real_input):
                if ti.static(batched):
                    re = src[b, j]
                else:
                    re = src[j]
            elif ti.static(real_output):
                re, im = read_pair(src, b, ti.min(j, n - j))
                if j > n // 2:
                    im = -im
            else:
                re, im = read_pair(src, b, j)
            write_pair(workspace, b, rev, re, im)

        # Each stage is a separate parallel range. Every butterfly owns two
        # disjoint locations, with device-wide ordering between stages.
        for stage in ti.static(range(levels)):
            for flat in range(batch * (n // 2)):
                half = ti.static(1 << stage)
                b, lane = flat // (n // 2), flat % (n // 2)
                k = lane % half
                left = (lane // half) * (2 * half) + k
                ar, ai = read_pair(workspace, b, left)
                br, bi = read_pair(workspace, b, left + half)
                angle = ti.f32(sign * math.pi / half) * ti.cast(k, ti.f32)
                c, s = ti.cos(angle), ti.sin(angle)
                if 2 * k == half:
                    # The quarter turn is exact even in f32.
                    c, s = ti.f32(0.0), ti.f32(sign)
                tr, tj = br * c - bi * s, br * s + bi * c
                write_pair(workspace, b, left, ar + tr, ai + tj)
                write_pair(workspace, b, left + half, ar - tr, ai - tj)

        for flat in range(batch * stored):
            b, j = flat // stored, flat % stored
            re, im = read_pair(workspace, b, j)
            if ti.static(real_output):
                # Self-conjugate bins must be real. Accept both signs of
                # zero, reject even a subnormal imaginary part on FTZ devices.
                _, dc = read_pair(src, b, 0)
                _, ny = read_pair(src, b, n // 2)
                value = re * ti.f32(scale)
                if ((ti.bit_cast(dc, ti.i32) | ti.bit_cast(ny, ti.i32)) & 0x7FFFFFFF) != 0:
                    value = ti.bit_cast(ti.i32(0x7FC00000), ti.f32)
                if ti.static(batched):
                    dst[b, j] = value
                else:
                    dst[j] = value
            else:
                if ti.static(real_input):
                    if j == 0 or j == n // 2:
                        im = ti.f32(0.0)
                write_pair(dst, b, j, re * ti.f32(scale), im * ti.f32(scale))

    return fft


def device_fft(src, dst, workspace, *, transform="c2c", direction=None, output_scale=1.0):
    """Run an out-of-place 1D radix-2 FFT on CPU, CUDA or Vulkan.

    Use disjoint f32 scalar ndarrays. Workspace and full complex signals
    have shape (N, 2) or (B, N, 2) for N a power of two >= 2. The trailing
    pair is (real, imaginary). Real signals omit the pair axis. Half-spectra
    replace N with N // 2 + 1. Inputs remain unchanged.

    C2C defaults to forward. R2C is forward, C2R inverse. Use lowercase
    transform and direction names. Forward uses a negative exponent.
    Both directions are unnormalized. Pass output_scale=1/N once for a
    round trip. C2R requires a Hermitian half-spectrum. A nonzero imaginary
    DC or Nyquist component produces NaNs for that batch member.

    Keep all arrays live through completion. Reuse workspace only in order.
    """
    kernel, arrays, _, _ = prepare_device_fft(src, dst, workspace, transform, direction, output_scale)
    kernel(*arrays.values())
