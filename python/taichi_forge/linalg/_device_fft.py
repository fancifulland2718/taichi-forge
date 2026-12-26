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


def prepare_device_fft(src, dst, workspace, transform, direction, output_scale, spatial_rank):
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
    if type(spatial_rank) is not int or spatial_rank not in (1, 2, 3):
        raise ValueError("spatial_rank must be 1, 2 or 3")
    if len(shape) not in (spatial_rank + 1, spatial_rank + 2) or shape[-1] != 2:
        raise ValueError("workspace needs the spatial axes, a trailing pair and at most one batch axis")
    spatial = shape[-spatial_rank - 1 : -1]
    batch = math.prod(shape[: -spatial_rank - 1])
    if batch < 1 or any(n < 2 or n & (n - 1) for n in spatial):
        raise ValueError("device_fft needs a positive batch and a power of two >= 2 on each spatial axis")
    if math.prod(shape) * 4 > 0x7FFFFFFF:
        raise ValueError("workspace exceeds the portable signed 32-bit byte range")
    real = shape[:-1]
    spectrum = (*shape[:-2], shape[-2] // 2 + 1, 2)
    expected = {"c2c": (shape, shape), "r2c": (real, spectrum), "c2r": (spectrum, real)}[transform]
    if (src.shape, dst.shape) != expected:
        raise ValueError(f"{transform} expects source and destination shapes {expected}")
    return _fft_kernel(shape, spatial_rank, transform, direction, scale), arrays, direction, scale


@lru_cache(maxsize=128)
def _fft_kernel(shape, spatial_rank, transform, direction, scale):
    # Linear indices enumerate all signals. Each butterfly stays inside one
    # axis of one signal. The optional leading batch never has a stage.
    axes = shape[-spatial_rank - 1 : -1]
    points, n = math.prod(axes), axes[-1]
    total = math.prod(shape[:-1])
    batch, rows = total // points, points // n
    levels = tuple(size.bit_length() - 1 for size in axes)
    strides = tuple(math.prod(axes[i + 1 :]) for i in range(spatial_rank))
    stages = tuple((strides[i], 1 << level) for i in reversed(range(spatial_rank)) for level in range(levels[i]))
    real_input, real_output = transform == "r2c", transform == "c2r"
    stored = n // 2 + 1 if real_input else n
    sign = -1.0 if direction == "forward" else 1.0
    rank = len(shape)
    src_type = ti.types.ndarray(ti.f32, rank - int(real_input))
    dst_type = ti.types.ndarray(ti.f32, rank - int(real_output))
    scratch_type = ti.types.ndarray(ti.f32, rank)

    @ti.func
    def index(row, j):
        # The row prefix has identical extents in full and compact storage.
        coord = ti.Vector.zero(ti.i32, rank - 1)
        coord[rank - 2] = j
        for d in ti.static(range(rank - 2)):
            axis = ti.static(rank - 3 - d)
            coord[axis] = row % shape[axis]
            row = row // shape[axis]
        return coord

    @ti.func
    def mirror(row):
        partner = row
        for d in ti.static(range(spatial_rank - 1)):
            step = ti.static(strides[d] // n)
            k = (row // step) % axes[d]
            partner += (((axes[d] - k) % axes[d]) - k) * step
        return partner

    @ti.func
    def read_pair(a: ti.template(), row, j):
        p = index(row, j)
        return a[p, 0], a[p, 1]

    @ti.func
    def write_pair(a: ti.template(), row, j, re, im):
        p = index(row, j)
        a[p, 0], a[p, 1] = re, im

    @ti.func
    def mismatch(a, b):
        bound = ti.f32(1e-5) * ti.max(ti.f32(1.0), ti.max(ti.abs(a), ti.abs(b)))
        return ti.abs(a - b) > bound

    @ti.func
    def invalid_boundary(src: ti.template(), row, j):
        other = mirror(row)
        re, im = read_pair(src, row, j)
        peer_re, peer_im = read_pair(src, other, j)
        bad = (ti.bit_cast(re, ti.i32) & 0x7FFFFFFF) >= 0x7F800000 or (
            ti.bit_cast(im, ti.i32) & 0x7FFFFFFF
        ) >= 0x7F800000
        if row == other:
            # Both signs of zero are valid. Do not flush subnormals to zero.
            bad = bad or (ti.bit_cast(im, ti.i32) & 0x7FFFFFFF) != 0
        else:
            bad = bad or mismatch(re, peer_re) or mismatch(im, -peer_im)
        return bad

    @ti.kernel
    def fft(src: src_type, dst: dst_type, workspace: scratch_type):
        # Reverse bits within each axis independently, without moving batches.
        for flat in range(total):
            row, j = flat // n, flat % n
            target = flat
            for d in ti.static(range(spatial_rank)):
                k = (flat // strides[d]) % axes[d]
                rev = 0
                for bit in ti.static(range(levels[d])):
                    rev = (rev << 1) | ((k >> bit) & 1)
                target += (rev - k) * strides[d]
            re, im = ti.f32(0.0), ti.f32(0.0)
            if ti.static(real_input):
                re = src[index(row, j)]
            elif ti.static(real_output):
                if j > n // 2:
                    re, im = read_pair(src, mirror(row), n - j)
                    im = -im
                else:
                    re, im = read_pair(src, row, j)
            else:
                re, im = read_pair(src, row, j)
            write_pair(workspace, target // n, target % n, re, im)

        # Every stage has its own ordered range of disjoint butterflies.
        for stage in ti.static(range(len(stages))):
            for flat in range(total // 2):
                stride = ti.static(stages[stage][0])
                half = ti.static(stages[stage][1])
                delta = ti.static(stride * half)
                k = (flat // stride) % half
                left = (flat // delta) * (2 * delta) + flat % delta
                right = left + delta
                ar, ai = read_pair(workspace, left // n, left % n)
                br, bi = read_pair(workspace, right // n, right % n)
                angle = ti.f32(sign * math.pi / half) * ti.cast(k, ti.f32)
                c, s = ti.cos(angle), ti.sin(angle)
                if 2 * k == half:
                    c, s = ti.f32(0.0), ti.f32(sign)
                tr, tj = br * c - bi * s, br * s + bi * c
                write_pair(workspace, left // n, left % n, ar + tr, ai + tj)
                write_pair(workspace, right // n, right % n, ar - tr, ai - tj)

        for flat in range((total // n) * stored):
            row, j = flat // stored, flat % stored
            re, im = read_pair(workspace, row, j)
            if ti.static(real_output):
                dst[index(row, j)] = re * ti.f32(scale)
            else:
                if ti.static(real_input):
                    if j == 0 or j == n // 2:
                        # Emit both members from one representative, keeping
                        # exact symmetry even when roundoff differs by bin.
                        other = mirror(row)
                        if row == other:
                            im = ti.f32(0.0)
                        elif row > other:
                            re, im = read_pair(workspace, other, j)
                            im = -im
                write_pair(dst, row, j, re * ti.f32(scale), im * ti.f32(scale))

        if ti.static(real_output):
            # Validate the two stored boundary planes once per signal, after
            # all stores. No extra flag buffer or host decision is needed.
            for b in range(batch):
                bad = False
                for outer in range(rows):
                    row = b * rows + outer
                    if invalid_boundary(src, row, 0) or invalid_boundary(src, row, n // 2):
                        bad = True
                if bad:
                    for point in range(points):
                        dst[index(b * rows + point // n, point % n)] = ti.bit_cast(ti.i32(0x7FC00000), ti.f32)

    return fft


def device_fft(src, dst, workspace, *, transform="c2c", direction=None, output_scale=1.0, spatial_rank=1):
    """Run an out-of-place 1D, 2D or 3D radix-2 FFT on CPU, CUDA or Vulkan.

    Use disjoint f32 scalar ndarrays. Workspace and full complex signals
    have spatial_rank spatial axes followed by a (real, imaginary) pair.
    Each spatial extent is a power of two >= 2. An optional leading batch
    is independent. The default spatial_rank=1 preserves batched 1D calls.
    Real signals omit the pair axis. Half-spectra replace only the last
    spatial extent N with N // 2 + 1. Inputs remain unchanged.

    C2C defaults to forward. R2C is forward, C2R inverse. Use lowercase
    transform and direction names. Forward uses a negative exponent.
    Both directions are unnormalized. Scale by the reciprocal spatial
    volume once for a round trip. Use finite inputs. C2R requires conjugate
    pairs on the two stored boundary planes. Self-conjugate bins must be
    real. Other pairs allow 1e-5 times max(1, both magnitudes) per component.
    Invalid boundary data produces NaNs for that batch member.

    Keep all arrays live through completion. Reuse workspace only in order.
    """
    kernel, arrays, _, _ = prepare_device_fft(src, dst, workspace, transform, direction, output_scale, spatial_rank)
    kernel(*arrays.values())
