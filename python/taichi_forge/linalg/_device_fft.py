"""Portable mixed-radix and Bluestein FFTs over disjoint compact scalar arrays."""

from functools import lru_cache
from itertools import combinations
import math
from numbers import Integral, Real
import struct

import taichi_forge as ti
from taichi_forge._lib import core as _ti_core
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.linalg._device_fft_bluestein import make_bluestein


def _radices(size):
    """Return the stage order for one spatial axis."""
    if size < 2:
        raise ValueError("device_fft spatial extents must be at least 2")
    factors = []
    for radix in (2, 3, 5, 7):
        while size % radix == 0:
            factors.append(radix)
            size //= radix
    # A remaining factor sends the whole axis through a chirp convolution.
    return tuple(factors) if size == 1 else ()


def _fft_rank(spatial_rank, axes):
    if axes is not None and (not isinstance(axes, (tuple, list)) or not 1 <= len(axes) <= 3):
        raise ValueError("axes must be a tuple or list of one to three logical axes")
    # Distinguish omission from an explicit 1 that conflicts with a longer selection.
    if spatial_rank is ...:
        return 1 if axes is None else len(axes)
    if type(spatial_rank) is not int or spatial_rank not in (1, 2, 3):
        raise ValueError("spatial_rank must be 1, 2 or 3")
    if axes is not None and spatial_rank != len(axes):
        raise ValueError("spatial_rank must match the number of axes")
    return spatial_rank


def _layout(shape, spatial_rank, dtype, axes):
    rank = _fft_rank(spatial_rank, axes)
    if dtype not in (ti.f32, ti.f64):
        raise TypeError("device_fft requires f32 or f64")
    if not isinstance(shape, (tuple, list)) or not 2 <= len(shape) <= _ti_core.get_max_num_indices():
        raise ValueError("workspace rank is outside the supported ndarray range")
    if any(isinstance(d, bool) or not isinstance(d, Integral) or d < 1 for d in shape) or shape[-1] != 2:
        raise ValueError("workspace requires positive integer dimensions and a trailing pair")
    shape = tuple(map(int, shape))
    ndim = len(shape) - 1
    if axes is None:
        if ndim not in (rank, rank + 1):
            raise ValueError("workspace needs the spatial axes, a trailing pair and at most one batch axis")
        selected = tuple(range(ndim - rank, ndim))
    else:
        if any(isinstance(a, bool) or not isinstance(a, Integral) or not -ndim <= a < ndim for a in axes):
            raise ValueError("axes must be integer indices into the logical shape without the complex pair")
        selected = tuple(int(a) % ndim for a in axes)
        if len(set(selected)) != rank:
            raise ValueError("axes must be distinct")
    sizes = tuple(shape[a] for a in selected)
    if min(sizes) < 2:
        raise ValueError("device_fft spatial extents must be at least 2")
    total = math.prod(shape[:-1])
    pair_bytes = 8 if dtype == ti.f32 else 16
    if total * pair_bytes > 0x7FFFFFFF:
        raise ValueError("workspace exceeds the portable signed 32-bit byte range")
    factors = tuple(_radices(n) for n in sizes)
    # Python integers until every internal index and byte offset is bounded.
    pairs = max(((total // n + 1) * _padded(n) for n, stages in zip(sizes, factors) if not stages), default=0)
    if pairs * pair_bytes > 0x7FFFFFFF:
        raise ValueError("auxiliary workspace exceeds the portable signed 32-bit byte range")
    return selected, factors, (pairs, 2) if pairs else None


def _padded(n):
    return 1 << (2 * n - 2).bit_length()


def device_fft_aux_shape(workspace_shape, *, spatial_rank=..., dtype=ti.f32, axes=None):
    """Return the exact auxiliary ndarray shape, or None for mixed-radix-only transforms.

    Pass the full complex workspace shape, including the trailing pair and
    all independent dimensions. Supply the actual dtype for the byte-range
    check. Axis numbering and defaults are the same as in device_fft.
    """
    return _layout(workspace_shape, spatial_rank, dtype, axes)[2]


def prepare_device_fft(
    src, dst, workspace, transform, direction, output_scale, spatial_rank, auxiliary=None, axes=None,
):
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

    arrays = dict(src=src, dst=dst, workspace=workspace)
    if auxiliary is not None:
        arrays["auxiliary"] = auxiliary
    for name, buf in arrays.items():
        if not isinstance(buf, ScalarNdarray) or buf.dtype not in (ti.f32, ti.f64):
            raise TypeError(f"{name} must be an f32 or f64 scalar ndarray")
        buf._check_runtime()
        if buf.dtype != src.dtype:
            raise TypeError("all device_fft arrays must have the same dtype (f32 or f64)")
    dtype = src.dtype
    if dtype == ti.f64 and ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not (caps.get("spirv_has_float64") and caps.get("spirv_has_int64")):
            raise TaichiRuntimeError("Vulkan f64 device_fft requires shaderFloat64 and shaderInt64")

    try:
        scale = float(output_scale)
        if dtype == ti.f32:
            scale = struct.unpack("f", struct.pack("f", scale))[0]
    except OverflowError as exc:
        raise ValueError(f"output_scale exceeds {dtype} range") from exc
    minimum = 2**-126 if dtype == ti.f32 else 2**-1022
    if not math.isfinite(scale) or (output_scale != 0 and abs(scale) < minimum):
        raise ValueError(f"output_scale must be zero or round to a finite normal {dtype}")

    for a, b in combinations(arrays, 2):
        if _same_ndarray_storage(arrays[a], arrays[b]):
            raise ValueError(f"{a} and {b} must not alias")

    shape = workspace.shape
    selected, factors, required = _layout(shape, spatial_rank, dtype, axes)
    if required is None:
        if auxiliary is not None:
            raise ValueError("mixed-radix workspace needs no auxiliary array")
    elif auxiliary is None or auxiliary.shape != required:
        raise ValueError(f"auxiliary workspace must have shape {required} for these spatial axes")
    real = shape[:-1]
    last = selected[-1]
    spectrum = (*shape[:last], shape[last] // 2 + 1, *shape[last + 1 :])
    expected = {"c2c": (shape, shape), "r2c": (real, spectrum), "c2r": (spectrum, real)}[transform]
    if (src.shape, dst.shape) != expected:
        raise ValueError(f"{transform} expects source and destination shapes {expected}")
    kernel = _fft_kernel(shape, selected, factors, transform, direction, dtype, scale.hex())
    return kernel, arrays, direction, scale, selected


@lru_cache(maxsize=128)
def _fft_kernel(shape, selected, factors, transform, direction, dtype, scale_hex):
    scale = float.fromhex(scale_hex)
    tolerance = 1e-5 if dtype == ti.f32 else 1e-12
    # Exact IEEE masks distinguish signed zero from subnormal endpoint data.
    if dtype == ti.f64:
        bits, mask, infinity, nan = ti.i64, 0x7FFFFFFFFFFFFFFF, 0x7FF0000000000000, 0x7FF8000000000000
    else:
        bits, mask, infinity, nan = ti.i32, 0x7FFFFFFF, 0x7F800000, 0x7FC00000

    # Enumerate independent coordinates first, then the requested axes in
    # order. Only index() maps this logical traversal to physical storage.
    spatial_rank = len(selected)
    order = tuple(i for i in range(len(shape) - 1) if i not in selected) + selected
    axes = tuple(shape[i] for i in selected)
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
    convolutions = tuple(
        (axes[d], strides[d], total // axes[d], _padded(axes[d]), _padded(axes[d]).bit_length() - 1)
        for d in reversed(range(spatial_rank)) if not factors[d]
    )
    has_nyquist = n % 2 == 0
    real_input, real_output = transform == "r2c", transform == "c2r"
    stored = n // 2 + 1 if real_input else n
    sign = -1.0 if direction == "forward" else 1.0
    rank = len(shape)
    src_type = ti.types.ndarray(dtype, rank - int(real_input))
    dst_type = ti.types.ndarray(dtype, rank - int(real_output))
    scratch_type = ti.types.ndarray(dtype, rank)

    @ti.func
    def index(row, j):
        # j is the only coordinate whose extent can change for a half-spectrum.
        coord = ti.Vector.zero(ti.i32, rank - 1)
        coord[order[-1]] = j
        for d in ti.static(range(rank - 2)):
            axis = ti.static(order[rank - 3 - d])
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
        bound = dtype(tolerance) * ti.max(dtype(1.0), ti.max(ti.abs(a), ti.abs(b)))
        return ti.abs(a - b) > bound

    @ti.func
    def invalid_boundary(src: ti.template(), row, j):
        other = mirror(row)
        re, im = read_pair(src, row, j)
        peer_re, peer_im = read_pair(src, other, j)
        re_bits = ti.bit_cast(re, bits) & bits(mask)
        im_bits = ti.bit_cast(im, bits) & bits(mask)
        bad = re_bits >= bits(infinity) or im_bits >= bits(infinity)
        if row == other:
            # Both signs of zero are valid. Do not flush subnormals to zero.
            bad = bad or im_bits != bits(0)
        else:
            bad = bad or mismatch(re, peer_re) or mismatch(im, -peer_im)
        return bad

    @ti.func
    def odd_butterfly(work: ti.template(), left, k, delta: ti.template(), span: ti.template(), radix: ti.template()):
        # Bounded radix (3, 5 or 7). Read every lane before reusing its
        # storage. The stage twiddle depends on k, the small roots do not.
        xr = ti.Vector.zero(dtype, radix)
        xi = ti.Vector.zero(dtype, radix)
        for q in ti.static(range(radix)):
            point = left + q * delta
            re, im = read_pair(work, point // n, point % n)
            if ti.static(q > 0 and span > 1):
                angle = dtype(ti.static(sign * 2 * math.pi * q / (span * radix))) * ti.cast(k, dtype)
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
            sr, si = dtype(0.0), dtype(0.0)
            for q in ti.static(range(1, (radix + 1) // 2)):
                angle = ti.static(sign * 2 * math.pi * ((p * q) % radix) / radix)
                c = dtype(ti.static(math.cos(angle)))
                s = dtype(ti.static(math.sin(angle)))
                cr += c * (xr[q] + xr[radix - q])
                ci += c * (xi[q] + xi[radix - q])
                sr -= s * (xi[q] - xi[radix - q])
                si += s * (xr[q] - xr[radix - q])
            lo, hi = left + p * delta, left + (radix - p) * delta
            write_pair(work, lo // n, lo % n, cr + sr, ci + si)
            write_pair(work, hi // n, hi % n, cr - sr, ci - si)

    transform_axis = make_bluestein(dtype, sign, n, read_pair, write_pair)

    @ti.func
    def execute(src: ti.template(), dst: ti.template(), workspace: ti.template(), auxiliary: ti.template()):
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
                if ti.static(len(digit_bases[d]) != 0):
                    target += (rev - k) * strides[d]
            re, im = dtype(0.0), dtype(0.0)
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
                    angle = dtype(ti.static(sign * math.pi / span)) * ti.cast(k, dtype)
                    c, s = ti.cos(angle), ti.sin(angle)
                    if 2 * k == span:
                        c, s = dtype(0.0), dtype(sign)
                    tr, tj = br * c - bi * s, br * s + bi * c
                    write_pair(workspace, left // n, left % n, ar + tr, ai + tj)
                    write_pair(workspace, right // n, right % n, ar - tr, ai - tj)
                else:
                    odd_butterfly(workspace, left, k, delta, span, radix)

        # These axes were left in natural order by the initial permutation.
        for d in ti.static(range(len(convolutions))):
            transform_axis(
                workspace, auxiliary, ti.static(convolutions[d][0]), ti.static(convolutions[d][1]),
                ti.static(convolutions[d][2]), ti.static(convolutions[d][3]), ti.static(convolutions[d][4]),
            )

        for flat in range((total // n) * stored):
            row, j = flat // stored, flat % stored
            re, im = read_pair(workspace, row, j)
            if ti.static(real_output):
                dst[index(row, j)] = re * dtype(scale)
            else:
                if ti.static(real_input):
                    if j == 0 or (ti.static(has_nyquist) and j == n // 2):
                        # Emit both members from one representative, keeping
                        # exact symmetry even when roundoff differs by bin.
                        other = mirror(row)
                        if row == other:
                            im = dtype(0.0)
                        elif row > other:
                            re, im = read_pair(workspace, other, j)
                            im = -im
                write_pair(dst, row, j, re * dtype(scale), im * dtype(scale))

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
                        dst[index(b * rows + point // n, point % n)] = ti.bit_cast(bits(nan), dtype)

    if convolutions:
        aux_type = ti.types.ndarray(dtype, 2)

        @ti.kernel
        def general(src: src_type, dst: dst_type, workspace: scratch_type, auxiliary: aux_type):
            execute(src, dst, workspace, auxiliary)

        return general

    @ti.kernel
    def fft(src: src_type, dst: dst_type, workspace: scratch_type):
        execute(src, dst, workspace, workspace)

    return fft


def device_fft(
    src, dst, workspace, *, transform="c2c", direction=None, output_scale=1.0, spatial_rank=..., auxiliary=None, axes=None,
):
    """Run an out-of-place 1D, 2D or 3D FFT on CPU, CUDA or Vulkan.

    Use disjoint scalar ndarrays of one dtype (f32 or f64). On Vulkan,
    f64 arrays require shaderFloat64 and shaderInt64. Use fast_math=False
    for double precision checks. Workspace and full complex signals
    use the full logical shape followed by a (real, imaginary) pair.
    Real signals omit the pair. Select one to three distinct logical axes
    by zero-based index (negative indices count from the last logical axis).
    All other coordinates are independent. Only axes[-1] is shortened to
    N // 2 + 1 for a half-spectrum. The workspace gives the original N.
    With axes omitted, spatial_rank defaults to 1 and selects trailing
    dimensions with at most one leading batch. With axes supplied, an
    explicit spatial_rank must equal len(axes). Selected extents must be
    >= 2. For factors beyond 2, 3, 5, 7 pass a disjoint auxiliary array
    sized by device_fft_aux_shape with the same options. Inputs are read-only.

    C2C defaults to forward. R2C is forward, C2R inverse. Use lowercase
    transform and direction names. Forward uses a negative exponent.
    Both directions are unnormalized. Scale by the reciprocal spatial
    volume of the selected axes once for a round trip. Use finite inputs.
    C2R requires conjugate pairs on the zero and (only for even N) N/2
    planes of the last selected axis. Pair only over the other selected
    axes, keeping all independent coordinates fixed. The last
    stored bin for odd N may be complex. Self-conjugate bins must be
    real. Other pairs allow 1e-5 (f32) or 1e-12 (f64) times the larger
    of one and the two component magnitudes, separately for real and imaginary.
    Invalid boundary data produces NaNs for that independent signal.

    Keep all arrays live through completion. Reuse workspace only in order.
    """
    kernel, arrays, _, _, _ = prepare_device_fft(
        src, dst, workspace, transform, direction, output_scale, spatial_rank, auxiliary, axes
    )
    kernel(*arrays.values())
