"""Local interpolation queries over caller-owned, zero-based scalar f32 grids."""

import taichi_forge as ti

from .._core.capabilities import has_f64 as _has_f64
from .._core.scalar import finite_f32 as _finite


@ti.func
def grid_stencil(p, first, spacing, shape, side: ti.template() = None):
    """Locate a clamped XYZ stencil. first is the position of sample [0,0,0].

    For a grid with lower cell corner o and steps h, set first to
    o + 0.5 * h for cell centers. For faces normal to axis a, keep
    first[a] = o[a] and add one to the sample count along a. Use the
    stored f32 first and spacing for both sample generation and lookup.

    Pass vec3f positions and positive steps and an ivec3 shape. Each axis
    needs at least two distinct, representable samples. covered refers to
    the closed sample hull. valid also permits finite points outside it.
    An interior fraction that rounds to a knot invalidates the stencil.
    Physical derivatives use the declared axis steps. At interior knots use
    the preceding cell on axes where the optional side vector is negative.
    """
    base = ti.math.ivec3(0)
    fraction = ti.math.vec3(0)
    outside = ti.math.ivec3(0)
    valid = True
    for a in ti.static(range(3)):
        n, h, x, lo = shape[a], spacing[a], p[a], first[a]
        # Nonnegative node offsets round to f32 before adding the origin.
        # Contraction can otherwise move the last stored sample by one ULP.
        hi = lo + ti.max(0.0, ti.cast(n - 1, ti.f32) * h)
        ok = (
            2 <= n <= 16777216
            and h > 0.0
            and lo + h > lo
            and hi - h < hi
            and hi > lo
            and _finite(x)
            and _finite(lo)
            and _finite(hi)
            and _finite(h)
            and _finite(hi - lo)
        )
        if ok:
            outside[a] = ti.cast(x < lo or x > hi, ti.i32)
            if x >= hi:
                base[a], fraction[a] = n - 2, 1.0
            elif x > lo:
                u = (x - lo) / h
                if _finite(u):
                    # Recover exact samples before choosing the right-hand cell.
                    j = ti.round(u)
                    knot = lo + ti.max(0.0, j * h)
                    cell = ti.cast(j, ti.i32) - ti.cast(x < knot, ti.i32)
                    base[a] = ti.math.clamp(cell, 0, n - 2)
                    # The global quotient can round to an integer even when
                    # x differs from the node. Recover the local offset using
                    # the stored endpoints, preserving true zero weights.
                    left = lo + ti.max(0.0, ti.cast(base[a], ti.f32) * h)
                    right = lo + ti.max(0.0, ti.cast(base[a] + 1, ti.f32) * h)
                    ok = left <= x < right
                    if ok and x > left:
                        f = (x - left) / (right - left)
                        if x - left > right - x:
                            f = 1.0 - (right - x) / (right - left)
                        ok = 0.0 < f < 1.0
                        if ok:
                            fraction[a] = f
                else:
                    ok = False
        valid = valid and ok
    if ti.static(side is not None):
        for a in ti.static(range(3)):
            if valid and side[a] < 0 and base[a] > 0 and fraction[a] == 0.0:
                base[a] -= 1
                fraction[a] = 1.0
    return ti.Struct(
        base=base,
        fraction=fraction,
        spacing=spacing,
        shape=shape,
        outside=outside,
        valid=valid,
        covered=valid and outside.max() == 0,
    )


@ti.func
def _corner_factors(fraction, offset):
    return ti.select(offset == 0, 1.0 - fraction, fraction)


@ti.func
def grid_corner(base, fraction, shape, offset):
    """Return (index, weight) for one XYZ trilinear corner of a clamped grid.

    Supply an in-bounds integer base, local fractions in [0, 1], positive
    node counts and a binary offset. The final node extends constantly.
    Callers control outer support and may weight several attributes or
    filter discrete owners in the same traversal. No field reads.
    """
    factors = _corner_factors(fraction, offset)
    return ti.min(base + offset, shape - 1), factors[0] * factors[1] * factors[2]


@ti.func
def sample_grid(
    values: ti.template(),
    stencil,
    mask: ti.template() = None,
    extend: ti.template() = False,
    fill=0.0,
    gradient: ti.template() = False,
):
    """Sample an f32 Field or Ndarray. A nonzero integer mask marks usable nodes.

    Rejected samples return fill and valid=False. extend=True uses a constant
    continuation per axis. Request gradient=True for physical derivatives
    and per-component gradient_valid. Interior knots use the positive side,
    the last knot the negative side. Invalid derivative payloads are zero.
    """
    good = stencil.covered
    if ti.static(extend):
        good = stencil.valid
    for a in ti.static(range(3)):
        good = good and stencil.shape[a] == values.shape[a]
        if ti.static(mask is not None):
            good = good and stencil.shape[a] == mask.shape[a]
    value = 0.0
    grad = ti.math.vec3(0)
    usable = ti.math.ivec3(ti.cast(good, ti.i32))
    if good:
        corners = ti.Vector.zero(ti.f32, 8) if ti.static(gradient) else 0
        for i, j, k in ti.static(ti.ndrange(2, 2, 2)):
            offset = ti.math.ivec3(i, j, k)
            idx = stencil.base + offset
            factors = _corner_factors(stencil.fraction, offset)
            v = values[idx]
            known = _finite(v)
            if ti.static(mask is not None):
                known = known and mask[idx] != 0
            # Never multiply a missing value by zero. A derivative can
            # depend on a different set of corners than the value.
            if not known:
                v = 0.0
                if factors.min() > 0.0:
                    good = False
            value += factors[0] * factors[1] * factors[2] * v
            if ti.static(gradient):
                # Lexicographic traversal has already loaded the low end
                # of every edge ending at this corner. Subtract before
                # interpolating so a common offset cannot swamp the slope.
                slot = ti.static(4 * i + 2 * j + k)
                corners[slot] = v
                for a in ti.static(range(3)):
                    b, c = factors[(a + 1) % 3], factors[(a + 2) % 3]
                    if stencil.outside[a] == 0:
                        if not known and b > 0.0 and c > 0.0:
                            usable[a] = 0
                        if ti.static((i, j, k)[a]):
                            grad[a] += b * c * (v - corners[slot - (4 >> a)])
    good = good and _finite(value)
    value = ti.select(good, value, fill)
    if ti.static(gradient):
        for a in ti.static(range(3)):
            if usable[a] != 0:
                grad[a] /= stencil.spacing[a]
                if not _finite(grad[a]):
                    usable[a] = 0
            if usable[a] == 0:
                grad[a] = 0.0
        return ti.Struct(value=value, valid=good, gradient=grad, gradient_valid=usable)
    else:
        return ti.Struct(value=value, valid=good)


@ti.func
def _lattice_delta(x, lo, offset):
    # Subtract the lattice offset from the larger term first. At a half
    # step near zero, forming x - lo first can lose x (or a tiny lo).
    small_x = ti.abs(x) < ti.abs(lo)
    large = ti.select(small_x, -lo, x)
    small = ti.select(small_x, x, -lo)
    # Preserve the remaining term on exact cancellation even on shaders
    # that reassociate additions.
    return ti.select(large == offset, small, (large - offset) + small)


@ti.func
def quadratic_stencil(p, first, spacing, shape):
    """Locate the 3x3x3 quadratic B-spline on an unclamped XYZ lattice.

    Use the same f32 coordinates and ivec3 sample counts as grid_stencil.
    The lattice extends beyond storage, with base = floor(u - 0.5) for
    u = (p - first) / spacing. Use native f64 for this localization to
    distinguish nearby f32 points across a half step. The separable weights
    and physical derivatives are f32. Supply distinct, representable
    samples with positive spacing and finite, positive reciprocals.

    Check valid before use. Counts must be in [1, 2**24] and |u| < 2**24.
    Outside points are allowed. complete means all 27 candidates are in
    storage, including zero-weight endpoints. No grid reads or boundary
    policy.
    """
    ti.static_assert(_has_f64(), "quadratic stencil localization requires native f64")
    base = ti.math.ivec3(0)
    weights = ti.Matrix.zero(ti.f32, 3, 3)
    derivatives = ti.Matrix.zero(ti.f32, 3, 3)
    valid = True
    for a in ti.static(range(3)):
        x, lo, h, n = p[a], first[a], spacing[a], shape[a]
        ok = 1 <= n <= 16777216 and _finite(x) and _finite(lo) and _finite(h) and h > 0.0
        if ok:
            hi = lo + ti.max(0.0, ti.cast(n - 1, ti.f32) * h)
            inv = 1.0 / h
            pos, origin, step = ti.f64(x), ti.f64(lo), ti.f64(h)
            u = (pos - origin) / step
            ok = _finite(hi) and _finite(inv) and inv > 0.0 and ti.abs(u) < 16777216
            if n > 1:
                ok = ok and lo + h > lo and hi - h < hi and hi > lo
            if ok:
                # Half-integer offsets times an f32 step fit exactly in f64.
                # Decide ownership before rounding either outer distance.
                cell = ti.floor(u)
                gap = _lattice_delta(pos, origin, (cell + 0.5) * step) / step
                upper = gap >= 0.0
                center = cell + ti.f64(upper)
                base[a] = ti.i32(center) - 1
                left = ti.f32(ti.select(upper, 1.0 - gap, -gap))
                right = ti.f32(ti.select(upper, gap, 1.0 + gap))
                d = ti.f32(_lattice_delta(pos, origin, center * step) / step)
                weights[a, 0] = 0.5 * left * left
                weights[a, 1] = 0.75 - d * d
                weights[a, 2] = 0.5 * right * right
                derivatives[a, 0] = -left * inv
                derivatives[a, 1] = -2.0 * d * inv
                derivatives[a, 2] = right * inv
        valid = valid and ok
    return ti.Struct(
        base=base,
        shape=shape,
        weights=weights,
        derivatives=derivatives,
        valid=valid,
        complete=valid and base.min() >= 0 and (base + 2 < shape).all(),
    )


@ti.func
def quadratic_node(stencil, offset):
    """Return one candidate for an ivec3 offset in {0, 1, 2} cubed.

    Check stencil.valid first. Read storage only if in_bounds, applying
    any additional caller mask there. For ghost samples use the signed
    index and original coefficients even when in_bounds is false.
    gradient is d(weight)/d(p) in inverse world units.
    """
    index = stencil.base + offset
    inside = stencil.valid and index.min() >= 0 and (index < stencil.shape).all()
    w = ti.math.vec3(0)
    dw = ti.math.vec3(0)
    for a in ti.static(range(3)):
        w[a] = stencil.weights[a, offset[a]]
        dw[a] = stencil.derivatives[a, offset[a]]
    return ti.Struct(index=index, in_bounds=inside, weight=w.x * w.y * w.z, gradient=dw * w.yzx * w.zxy)
