"""Portable mixed-radix FFTs over disjoint compact scalar arrays."""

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


def _radices(size):
    """Return the stage order for one spatial axis."""
    if size < 2:
        raise ValueError("device_fft spatial extents must be at least 2")
    factors = []
    for radix in (2, 3, 5, 7):
        while size % radix == 0:
            factors.append(radix)
            size //= radix
    if size != 1:
        raise ValueError("device_fft spatial extents only support prime factors 2, 3, 5 and 7")
    return tuple(factors)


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
    if batch < 1:
        raise ValueError("device_fft requires a positive batch")
    factors = tuple(_radices(size) for size in spatial)
    if math.prod(shape) * 4 > 0x7FFFFFFF:
        raise ValueError("workspace exceeds the portable signed 32-bit byte range")
    real = shape[:-1]
    spectrum = (*shape[:-2], shape[-2] // 2 + 1, 2)
    expected = {"c2c": (shape, shape), "r2c": (real, spectrum), "c2r": (spectrum, real)}[transform]
    if (src.shape, dst.shape) != expected:
        raise ValueError(f"{transform} expects source and destination shapes {expected}")
    return _fft_kernel(shape, factors, transform, direction, scale), arrays, direction, scale


@lru_cache(maxsize=128)
def _fft_kernel(shape, factors, transform, direction, scale):
    # Linear indices enumerate all signals. Each butterfly stays inside one
    # axis of one signal. The optional leading batch never has a stage.
    spatial_rank = len(factors)
    axes = shape[-spatial_rank - 1 : -1]
    points, n = math.prod(axes), axes[-1]
    total = math.prod(shape[:-1])
    batch, rows = total // points, points // n
    digit_bases = tuple(axis[::-1] for axis in factors)
    strides = tuple(math.prod(axes[i + 1 :]) for i in range(spatial_rank))
    stages = tuple(
        (strides[d], math.prod(factors[d][:i]), radix)
        for d in reversed(range(spatial_rank))
        for i, radix in enumerate(factors[d])
    )
    has_nyquist = n % 2 == 0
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

    @ti.func
    def odd_butterfly(work: ti.template(), left, k, delta: ti.template(), span: ti.template(), radix: ti.template()):
        # Bounded radix (3, 5 or 7). Read every lane before reusing its
        # storage. The stage twiddle depends on k, the small roots do not.
        xr = ti.Vector.zero(ti.f32, radix)
        xi = ti.Vector.zero(ti.f32, radix)
        for q in ti.static(range(radix)):
            point = left + q * delta
            re, im = read_pair(work, point // n, point % n)
            if ti.static(q > 0 and span > 1):
                angle = ti.f32(sign * 2 * math.pi * q / (span * radix)) * ti.cast(k, ti.f32)
                c, s = ti.cos(angle), ti.sin(angle)
                re, im = re * c - im * s, re * s + im * c
            xr[q], xi[q] = re, im

        dc_re, dc_im = xr[0], xi[0]
        for q in ti.static(range(1, radix)):
            dc_re += xr[q]
            dc_im += xi[q]
        write_pair(work, left // n, left % n, dc_re, dc_im)

        # Pair q with radix-q. Opposite outputs share the cosine terms
        # and have opposite sine terms, even for complex-valued inputs.
        for p in ti.static(range(1, (radix + 1) // 2)):
            cr, ci = xr[0], xi[0]
            sr, si = ti.f32(0.0), ti.f32(0.0)
            for q in ti.static(range(1, (radix + 1) // 2)):
                angle = ti.static(sign * 2 * math.pi * ((p * q) % radix) / radix)
                c = ti.f32(ti.static(math.cos(angle)))
                s = ti.f32(ti.static(math.sin(angle)))
                cr += c * (xr[q] + xr[radix - q])
                ci += c * (xi[q] + xi[radix - q])
                sr -= s * (xi[q] - xi[radix - q])
                si += s * (xr[q] - xr[radix - q])
            lo, hi = left + p * delta, left + (radix - p) * delta
            write_pair(work, lo // n, lo % n, cr + sr, ci + si)
            write_pair(work, hi // n, hi % n, cr - sr, ci - si)

    @ti.kernel
    def fft(src: src_type, dst: dst_type, workspace: scratch_type):
        # Reverse digits within each axis. Consume the stage bases in
        # reverse order so the first butterfly combines strided inputs.
        for flat in range(total):
            row, j = flat // n, flat % n
            target = flat
            for d in ti.static(range(spatial_rank)):
                k = (flat // strides[d]) % axes[d]
                rev, remaining = 0, k
                for digit in ti.static(range(len(digit_bases[d]))):
                    base = ti.static(digit_bases[d][digit])
                    rev = rev * base + remaining % base
                    remaining = remaining // base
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
            for flat in range(total // stages[stage][2]):
                stride = ti.static(stages[stage][0])
                span = ti.static(stages[stage][1])
                radix = ti.static(stages[stage][2])
                delta = ti.static(stride * span)
                k = (flat // stride) % span
                left = (flat // delta) * (radix * delta) + flat % delta
                if ti.static(radix == 2):
                    right = left + delta
                    ar, ai = read_pair(workspace, left // n, left % n)
                    br, bi = read_pair(workspace, right // n, right % n)
                    angle = ti.f32(sign * math.pi / span) * ti.cast(k, ti.f32)
                    c, s = ti.cos(angle), ti.sin(angle)
                    if 2 * k == span:
                        c, s = ti.f32(0.0), ti.f32(sign)
                    tr, tj = br * c - bi * s, br * s + bi * c
                    write_pair(workspace, left // n, left % n, ar + tr, ai + tj)
                    write_pair(workspace, right // n, right % n, ar - tr, ai - tj)
                else:
                    odd_butterfly(workspace, left, k, delta, span, radix)

        for flat in range((total // n) * stored):
            row, j = flat // stored, flat % stored
            re, im = read_pair(workspace, row, j)
            if ti.static(real_output):
                dst[index(row, j)] = re * ti.f32(scale)
            else:
                if ti.static(real_input):
                    if j == 0 or (ti.static(has_nyquist) and j == n // 2):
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
            # Validate the stored boundary planes once per signal, after
            # all stores. No extra flag buffer or host decision is needed.
            for b in range(batch):
                bad = False
                for outer in range(rows):
                    row = b * rows + outer
                    if invalid_boundary(src, row, 0):
                        bad = True
                    if ti.static(has_nyquist):
                        if invalid_boundary(src, row, n // 2):
                            bad = True
                if bad:
                    for point in range(points):
                        dst[index(b * rows + point // n, point % n)] = ti.bit_cast(ti.i32(0x7FC00000), ti.f32)

    return fft


def device_fft(src, dst, workspace, *, transform="c2c", direction=None, output_scale=1.0, spatial_rank=1):
    """Run an out-of-place 1D, 2D or 3D mixed-radix FFT on CPU, CUDA or Vulkan.

    Use disjoint f32 scalar ndarrays. Workspace and full complex signals
    have spatial_rank spatial axes followed by a (real, imaginary) pair.
    Spatial extents must be >= 2 with prime factors drawn from 2, 3, 5, 7.
    An optional leading batch is independent. The default spatial_rank=1 preserves batched 1D calls.
    Real signals omit the pair axis. Half-spectra replace only the last
    spatial extent N with N // 2 + 1. Inputs remain unchanged.

    C2C defaults to forward. R2C is forward, C2R inverse. Use lowercase
    transform and direction names. Forward uses a negative exponent.
    Both directions are unnormalized. Scale by the reciprocal spatial
    volume once for a round trip. Use finite inputs. C2R requires conjugate
    pairs at zero and, only for even N, N/2 on the last axis. The last
    stored bin for odd N may be complex. Self-conjugate bins must be
    real. Other pairs allow 1e-5 times max(1, both magnitudes) per component.
    Invalid boundary data produces NaNs for that batch member.

    Keep all arrays live through completion. Reuse workspace only in order.
    """
    kernel, arrays, _, _ = prepare_device_fft(src, dst, workspace, transform, direction, output_scale, spatial_rank)
    kernel(*arrays.values())
