"""Finite rays through a borrowed scalar f32 grid."""

import numpy as np

import taichi_forge as ti

from taichi_forge.lang.field import ScalarField

from .._core.capabilities import has_f64
from .._core.compensated import _finish_f32
from .grid import _finite, grid_stencil

MISS, ENTER, EXIT, TOUCH, LEVEL, ENDPOINT = range(6)
UNCERTAIN, INVALID, EXHAUSTED = -1, -2, -3


@ti.func
def _value(c, u):
    return ((c[3] * u + c[2]) * u + c[1]) * u + c[0]


@ti.func
def _cuts(c, real: ti.template()):
    # Monotone intervals including a possible stationary contact.
    a, b, d = 3 * c[3], 2 * c[2], c[1]
    lo, hi = real(1.0), real(1.0)
    if a == 0.0:
        if b != 0.0:
            lo = -d / b
    else:
        delta = b * b - 4 * a * d
        if delta >= 0.0:
            q = -0.5 * (b + ti.select(b >= 0.0, ti.sqrt(delta), -ti.sqrt(delta)))
            if q != 0.0:
                lo, hi = q / a, d / q
            else:
                lo = -b / (2 * a)
    if not (0.0 < lo < 1.0):
        lo = real(1.0)
    if not (0.0 < hi < 1.0):
        hi = real(1.0)
    return ti.Vector([real(0.0), ti.min(lo, hi), ti.max(lo, hi), real(1.0)])


@ti.func
def _stationary_sample(v, x, peak, scale, level):
    # Horner evaluation can erase a small face contribution at a saddle.
    # Re-read the restriction from its eight cached corners. The leading
    # integer digits sum exactly so opposite faces cancel before the tails.
    unit = ti.bit_cast(ti.bit_cast(peak, ti.i32) & -8388608, ti.f32) * 2.0 ** -19
    # A small level can disappear even before the corner multiplication.
    # Subtract it once from the interpolant. Keep centering the corners
    # individually when the whole field has a large common offset.
    center = ti.select(ti.abs(level * scale) > peak, level, ti.f32(0.0))
    coarse, fine = 0, ti.f32(0.0)
    for k in ti.static(range(8)):
        offset = ti.math.ivec3(k // 4, k // 2 % 2, k % 2)
        w = ti.select(offset == 1, x, 1.0 - x)
        weight = w[0] * w[1] * w[2]
        term = ((v[k] - center) * scale) * weight
        digit = ti.cast(ti.round(term / unit), ti.i32)
        coarse += digit
        fine += _finish_f32(term - ti.cast(digit, ti.f32) * unit)
    return _finish_f32(ti.cast(coarse, ti.f32) * unit + fine) - (level - center) * scale


@ti.func
def _ambiguous_zero(v, x, level):
    # An exact knot on a level face is safe. A weighted sum of off-level
    # samples can round to zero even when the ray misses the surface.
    active = False
    for k in ti.static(range(8)):
        opposite = ti.math.vec3(1 - k // 4, 1 - k // 2 % 2, 1 - k % 2)
        active = active or (v[k] != level and (x != opposite).all())
    return active


@ti.func
def _bisect(c, a, b, fa, steps: ti.template()):
    left, right = a, b
    for _ in range(steps):
        m = (left + right) * 0.5
        f = _value(c, m)
        if f == 0.0:
            left, right = m, m
        elif (fa > 0.0) == (f > 0.0):
            left = m
        else:
            right = m
    return (left + right) * 0.5


@ti.func
def _emit(h, t, end, cell, after, ordinal):
    if h.count == ordinal:
        h.t, h.end, h.cell, h.after = t, end, cell, after
        h.kind = TOUCH
        if end > t:
            h.kind = LEVEL
        elif h.before == 0 or after == 0:
            h.kind = ENDPOINT
        elif h.before != after:
            h.kind = ti.select(after > 0, ENTER, EXIT)
    h.count += 1
    return h


@ti.data_oriented
class GridRays:
    """Ordered events on a borrowed, zero-based scalar f32 Field.

    Extend the final sample per axis with upper. Repeat the same closed
    interval with increasing ordinal. Negative kinds block continuation.
    """

    MISS, ENTER, EXIT, TOUCH, LEVEL, ENDPOINT = MISS, ENTER, EXIT, TOUCH, LEVEL, ENDPOINT
    UNCERTAIN, INVALID, EXHAUSTED = UNCERTAIN, INVALID, EXHAUSTED

    def __init__(
        self,
        values,
        first,
        spacing,
        level=0.0,
        *,
        upper=None,
        inside_high=True,
        mask=None,
        precision="f64",
    ):
        if precision not in ("f32", "f64"):
            raise ValueError("expected f32 or f64 grid ray precision")
        self.real = ti.f32 if precision == "f32" else ti.f64
        self.band = 2.0**-17 if precision == "f32" else 2.0**-40
        self.steps = 24 if precision == "f32" else 42
        if precision == "f64" and not has_f64():
            raise RuntimeError("grid ray isolation requires native f64")
        for field in (values, mask) if mask is not None else (values,):
            if not isinstance(field, ScalarField):
                raise TypeError("expected a scalar Field")
            field._check_runtime()
            if any(field.snode.ptr.offset):
                raise ValueError("grid and mask must be zero-based")
        shape = values.shape
        if (
            len(shape) != 3
            or min(shape) < 2
            or max(shape) > 2**24
            or values.dtype != ti.f32
        ):
            raise ValueError("expected an XYZ scalar f32 grid")
        if mask is not None and (mask.shape != shape or mask.dtype != ti.i32):
            raise ValueError("expected a matching i32 mask")
        first = np.broadcast_to(np.asarray(first, "f"), 3)
        spacing = np.broadcast_to(np.asarray(spacing, "f"), 3)
        last = first + spacing * (np.array(shape, "f") - 1)
        upper = last if upper is None else np.broadcast_to(np.asarray(upper, "f"), 3)
        if (
            not np.isfinite([*first, *spacing, *upper, np.float32(level)]).all()
            or (upper < last).any()
        ):
            raise ValueError("invalid grid bounds")
        for n, x, h in zip(shape, first, spacing):
            if not (np.diff(x + np.arange(n, dtype="f") * h) > 0.0).all():
                raise ValueError("expected distinct increasing f32 knots")
        self.x, self.mask = values, mask
        self.first, self.step, self.upper = map(ti.math.vec3, (first, spacing, upper))
        self.shape = ti.math.ivec3(shape)
        self.cells = ti.math.ivec3(np.array(shape) - 1 + (upper > last))
        self.level = float(np.float32(level))
        self.sign = 1 if inside_high else -1

    @ti.func
    def _bounds(self, cell):
        left = self.first + ti.max(0.0, ti.cast(cell, ti.f32) * self.step)
        right = self.first + ti.max(0.0, ti.cast(cell + 1, ti.f32) * self.step)
        right = ti.select(cell == self.shape - 1, self.upper, right)
        return ti.cast(left, self.real), ti.cast(right, self.real)

    @ti.func
    def _local(self, o, d, t, left, right):
        f = (o + t * d - left) / (right - left)
        for k in ti.static(range(3)):
            if d[k] != 0.0:
                if t == (left[k] - o[k]) / d[k]:
                    f[k] = self.real(0.0)
                if t == (right[k] - o[k]) / d[k]:
                    f[k] = self.real(1.0)
        return f

    @ti.func
    def _read(self, i):
        idx = ti.min(i, self.shape - 1)
        x = self.x[idx]
        ok = _finite(x)
        if ti.static(self.mask is not None):
            ok = ok and self.mask[idx] != 0
        return ti.select(ok, ti.cast(x, self.real), self.real(self.level)), ok

    @ti.func
    def _segment(self, h, cell, f, g, start, stop, ordinal):
        # Restrict the eight basis products to u in [0,1].
        low, high = False, False
        bad = False
        v = ti.Vector.zero(self.real, 8)
        for k in ti.static(range(8)):
            corner = ti.math.ivec3(k // 4, k // 2 % 2, k % 2)
            v[k], valid = self._read(cell + corner)
            if not valid:
                # A missing corner off a parallel face cannot affect the
                # restriction but may invalidate its transverse derivative.
                bad = bad or not ((f == g) & (f == ti.cast(1 - corner, self.real))).any()
            value = (v[k] - self.real(self.level)) * self.sign
            low = low or value <= 0.0
            high = high or value >= 0.0
        if bad:
            h.kind = INVALID
        elif low and high:
            h.tested += 1
            peak = ti.abs(v - self.real(self.level)).max()
            scale = self.real(1.0)
            if ti.static(self.real == ti.f32):
                # Roots and crossing signs are homogeneous. The derivative
                # discriminant squares the coefficients, so move extreme
                # corners together by a power of two before expansion.
                if peak > 2.0 ** 40 or 0.0 < peak < 2.0 ** -40:
                    exponent = ti.bit_cast(peak, ti.i32) >> 23
                    scale = ti.bit_cast(ti.max(1, ti.min(253, 254 - exponent)) << 23, ti.f32)
                    peak *= scale
            scale *= self.sign
            c = ti.Vector.zero(self.real, 4)
            last = self.real(0.0)
            for k in ti.static(range(8)):
                offset = ti.math.ivec3(k // 4, k // 2 % 2, k % 2)
                x = ti.select(offset == 1, f, 1.0 - f)
                y = ti.select(offset == 1, g, 1.0 - g)
                z = y - x
                a = x[0] * x[1]
                b = x[0] * z[1] + z[0] * x[1]
                e = z[0] * z[1]
                value = (v[k] - self.real(self.level)) * scale
                c += value * ti.Vector(
                    [a * x[2], a * z[2] + b * x[2], b * z[2] + e * x[2], e * z[2]]
                )
                last += value * y[0] * y[1] * y[2]
            # Screening band for ill-conditioned signs, not a root tolerance.
            eps = peak * self.real(self.band)
            uncertain = False
            if ti.static(self.real == ti.f32):
                if c[0] == 0.0:
                    uncertain = _ambiguous_zero(v, f, ti.f32(self.level))
                if last == 0.0:
                    uncertain = uncertain or _ambiguous_zero(v, g, ti.f32(self.level))
            if uncertain:
                h.kind = UNCERTAIN
            elif ti.abs(c).max() == 0.0:
                if not h.pending:
                    h.begin, h.owner, h.pending = start, cell, 1
            else:
                cuts = _cuts(c, self.real)
                for k in range(3):
                    u, w = cuts[k], cuts[k + 1]
                    if h.kind == MISS and w > u:
                        a = _value(c, u)
                        b = ti.select(w == 1.0, last, _value(c, w))
                        left = start + u * (stop - start)
                        right = ti.select(w == 1.0, stop, start + w * (stop - start))
                        left_uncertain = 0.0 < ti.abs(a) <= eps
                        right_uncertain = 0.0 < ti.abs(b) <= eps
                        shift = self.real(0.0)
                        poly = c
                        if ti.static(self.real == ti.f32):
                            at_left = u > 0.0 and ti.abs(a) <= eps
                            at_right = w < 1.0 and ti.abs(b) <= eps
                            if at_left and at_right:
                                left_uncertain = True
                            elif at_left or at_right:
                                shift = ti.select(at_left, u, w)
                                value = _stationary_sample(v, f + (g - f) * shift, peak, scale, ti.f32(self.level))
                                # Around a stationary point the first derivative
                                # vanishes. Isolate nearby roots without falling
                                # back into Horner's rounded zero plateau.
                                poly = ti.Vector([value, 0.0, c[2] + 3 * c[3] * shift, c[3]])
                                if at_left:
                                    a, left_uncertain = value, False
                                else:
                                    b, right_uncertain = value, False
                        if left_uncertain or right_uncertain:
                            h.kind = UNCERTAIN
                        elif a == 0.0 and b == 0.0:
                            h.kind = UNCERTAIN
                        else:
                            sa = ti.select(a > 0.0, 1, -1)
                            sb = ti.select(b > 0.0, 1, -1)
                            if a == 0.0:
                                if not h.pending:
                                    h.begin, h.owner = left, cell
                                h = _emit(h, h.begin, left, h.owner, sb, ordinal)
                                h.pending = 0
                            elif h.pending:
                                h.kind = UNCERTAIN
                            elif b != 0.0 and sa != sb:
                                s = shift + _bisect(poly, u - shift, w - shift, a, self.steps)
                                t = start + s * (stop - start)
                                h.before = sa
                                h = _emit(h, t, t, cell, sb, ordinal)
                            if h.kind == MISS:
                                if b == 0.0:
                                    h.begin, h.owner, h.pending = right, cell, 1
                                    h.before = sa
                                else:
                                    h.before = sb
        else:
            if h.pending:
                h.kind = UNCERTAIN
            h.before = ti.select(high, 1, -1)
        return h

    @ti.func
    def event(self, origin, direction, t_min, t_max, ordinal=0, budget=4096):
        """Zero-based ordered event, replaying the same closed interval.

        Negative kind blocks later events. before/after use +1 for strict
        interior, -1 for exterior and 0 for a side outside the interval.
        """
        o, d = ti.cast(origin, self.real), ti.cast(direction, self.real)
        start, finish = ti.cast(t_min, self.real), ti.cast(t_max, self.real)
        zero = ti.Vector.zero(self.real, 3)
        h = ti.Struct(
            kind=MISS,
            t=self.real(ti.math.inf),
            end=self.real(ti.math.inf),
            cell=ti.math.ivec3(-1),
            local=zero,
            gradient=zero,
            gradient_valid=0,
            before=0,
            after=0,
            visited=0,
            tested=0,
            count=0,
            pending=0,
            begin=self.real(0.0),
            owner=ti.math.ivec3(-1),
        )
        if not (
            (ti.abs(o) < ti.math.inf).all()
            and (ti.abs(d) < ti.math.inf).all()
            and -ti.math.inf < start <= finish < ti.math.inf
            and ti.abs(d).max() > 0.0
            and ordinal >= 0
        ):
            h.kind = INVALID
        entry = ti.Vector.zero(self.real, 3) - self.real(ti.math.inf)
        leave = ti.Vector.zero(self.real, 3) + self.real(ti.math.inf)
        inside = True
        for k in ti.static(range(3)):
            l, r = ti.cast(self.first[k], self.real), ti.cast(self.upper[k], self.real)
            if d[k] == 0.0:
                inside = inside and l <= o[k] <= r
            else:
                p, q = (l - o[k]) / d[k], (r - o[k]) / d[k]
                entry[k] = ti.min(p, q)
                start = ti.max(start, entry[k])
                leave[k] = ti.max(p, q)
                finish = ti.min(finish, leave[k])
        if h.kind == MISS and inside and start <= finish:
            st = grid_stencil(
                ti.cast(o + start * d, ti.f32), self.first, self.step, self.shape
            )
            cell = st.base
            lower, upper = self._bounds(cell)
            for k in ti.static(range(3)):
                x = o[k] + start * d[k]
                if d[k] != 0.0:
                    if start == (lower[k] - o[k]) / d[k]:
                        x = lower[k]
                    if start == (upper[k] - o[k]) / d[k]:
                        x = upper[k]
                if x < lower[k] or (x == lower[k] and d[k] < 0.0):
                    cell[k] -= 1
                elif x > upper[k] or (x == upper[k] and d[k] >= 0.0):
                    cell[k] += 1
            cell = ti.min(ti.max(cell, 0), self.cells - 1)
            lower, upper = self._bounds(cell)
            f = self._local(o, d, start, lower, upper)
            for k in ti.static(range(3)):
                if entry[k] == start:
                    f[k] = ti.cast(d[k] < 0.0, self.real)
            done = False
            while not done and h.kind == MISS:
                if h.visited >= budget:
                    h.kind = EXHAUSTED
                    break
                h.visited += 1
                left, right = self._bounds(cell)
                times = ti.Vector.zero(self.real, 3) + self.real(ti.math.inf)
                for k in ti.static(range(3)):
                    if d[k] != 0.0:
                        times[k] = (
                            ti.select(d[k] > 0.0, right[k], left[k]) - o[k]
                        ) / d[k]
                        if (d[k] > 0.0 and cell[k] == self.cells[k] - 1) or (
                            d[k] < 0.0 and cell[k] == 0
                        ):
                            times[k] = leave[k]
                stop = ti.min(finish, times.min())
                g = self._local(o, d, stop, left, right)
                # Keep exact ownership from DDA comparisons. Reconstructing
                # a crossing from o+t*d can move a knot by several ulps.
                for k in ti.static(range(3)):
                    if times[k] == stop:
                        g[k] = ti.cast(d[k] > 0.0, self.real)
                if (
                    stop < start
                    or f.min() < 0.0
                    or g.min() < 0.0
                    or f.max() > 1.0
                    or g.max() > 1.0
                ):
                    h.kind = UNCERTAIN
                    break
                h = self._segment(h, cell, f, g, start, stop, ordinal)
                if stop == finish:
                    done = True
                    if h.kind == MISS and h.pending:
                        h = _emit(h, h.begin, stop, h.owner, 0, ordinal)
                else:
                    f = g
                    for k in ti.static(range(3)):
                        if times[k] == stop:
                            f[k] = ti.cast(d[k] < 0.0, self.real)
                            cell[k] += ti.select(d[k] > 0.0, 1, -1)
                    start = stop
                    if h.kind == MISS and (
                        (cell < 0).any() or (cell >= self.cells).any()
                    ):
                        h.kind = UNCERTAIN
        if h.kind > 0:
            left, right = self._bounds(h.cell)
            h.local = ti.min(1.0, ti.max(0.0, self._local(o, d, h.t, left, right)))
            good = True
            for k in ti.static(range(8)):
                offset = ti.math.ivec3(k // 4, k // 2 % 2, k % 2)
                v, ok = self._read(h.cell + offset)
                f = ti.select(offset == 1, h.local, 1.0 - h.local)
                for i in ti.static(range(3)):
                    weight = f[(i + 1) % 3] * f[(i + 2) % 3]
                    if weight > 0.0 and not ok:
                        good = False
                    h.gradient[i] += weight * (2 * offset[i] - 1) * (v - self.real(self.level))
            h.gradient /= right - left
            # Squaring a representable slope can underflow to zero.
            h.gradient_valid = ti.cast(
                good and (ti.abs(h.gradient) < ti.math.inf).all() and (h.gradient != 0.0).any(),
                ti.i32,
            )
        # Keep DDA and pending-event state private to the traversal.
        return ti.Struct(
            kind=h.kind, t=h.t, end=h.end, cell=h.cell, local=h.local,
            gradient=h.gradient, gradient_valid=h.gradient_valid,
            before=h.before, after=h.after, visited=h.visited, tested=h.tested, count=h.count,
        )
