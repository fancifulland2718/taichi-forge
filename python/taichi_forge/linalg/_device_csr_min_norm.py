"""Zero-start CGLS on dynamic weighted rectangular CSR slots."""

from dataclasses import dataclass
from functools import lru_cache
import struct

import taichi_forge as ti
from taichi_forge.linalg._device_csr_batch import _layout
from taichi_forge.linalg._device_csr_batch_least_squares import _fit_validation
from taichi_forge.linalg._device_csr_krylov import _arithmetic
from taichi_forge.linalg._device_csr_solve import _tolerance


@dataclass(frozen=True)
class MinNormOptions:
    rows: int
    cols: int
    capacity: int
    dtype: object
    slots: int
    rtol: float
    chained: bool


def prepare_min_norm(
    row_offsets, column_indices, values, b, weights, x, scratch, metrics, limit, status, iterations,
    *, shapes, states, rtol, upstream_status,
):
    arrays = dict(
        row_offsets=row_offsets, column_indices=column_indices, values=values, b=b, weights=weights, x=x,
        scratch=scratch, metrics=metrics, limit=limit, status=status, iterations=iterations,
        shapes=shapes, states=states,
    )
    ports = tuple(arrays) + ("upstream_status" if upstream_status is not None else "states",)
    layout = _layout(arrays, upstream_status)
    _, cols, _, dtype, slots = layout
    if scratch.shape != (3 * cols * slots,):
        raise ValueError("scratch must have three elements per column of capacity")
    if metrics.shape != (2 * slots,):
        raise ValueError("metrics must have two elements per slot")
    if rtol is None:
        rtol = 1e-12 if dtype == ti.f64 else 1e-5
    tol = _tolerance(rtol, "rtol", dtype)
    if tol >= 1:
        raise ValueError("rtol must be below one in the working precision")
    opts = MinNormOptions(*layout, tol, upstream_status is not None)
    return _solver(opts), ports, arrays, opts


@lru_cache(maxsize=128)
def _solver(options):
    rows, cols, capacity, dtype = options.rows, options.cols, options.capacity, options.dtype
    arithmetic = _arithmetic(dtype, rows, capacity)
    validate = _fit_validation(options, arithmetic)
    _, _, product, add, ratio, _, accumulate, _, _ = arithmetic
    index = ti.types.ndarray(ti.i32, 1)
    vector = ti.types.ndarray(dtype, 1)
    double = dtype == ti.f64
    bits = ti.i64 if double else ti.i32
    tol_bits = struct.unpack("q" if double else "i", struct.pack("d" if double else "f", options.rtol))[0]
    exponent = 0x7FF0000000000000 if double else 0x7F800000
    ceiling = 0x7FC0000000000000 if double else 0x7E000000

    @ti.func
    def power(value):
        # Normalize each active input by a power of two with a normal reciprocal.
        scale = dtype(1.0)
        if value > 0:
            raw = ti.bit_cast(value, bits) & bits(exponent)
            scale = ti.min(ti.bit_cast(raw, dtype), ti.bit_cast(bits(ceiling), dtype))
        return scale

    @ti.func
    def scales(offsets: ti.template(), values: ti.template(), b: ti.template(), w: ti.template(), slot, m):
        amax, bmax, wmax = dtype(0.0), dtype(0.0), dtype(0.0)
        for i in range(m):
            k = slot * rows + i
            if w[k] > 0:
                bmax = ti.max(bmax, ti.abs(b[k]))
                wmax = ti.max(wmax, w[k])
                r = slot * (rows + 1) + i
                for j in range(offsets[r], offsets[r + 1]):
                    amax = ti.max(amax, ti.abs(values[slot * capacity + j]))
        return power(amax), power(bmax), power(wmax)

    @ti.func
    def compensated(total, correction, term):
        # Neumaier accumulation for rows and transpose reductions.
        result, bad = add(total, term)
        lost = dtype(0.0)
        if result == total:
            lost = term
        elif result == term:
            lost = total
        elif ti.abs(total) >= ti.abs(term):
            lost = (total - result) + term
        else:
            lost = (term - result) + total
        extra, failed = add(correction, lost)
        return result, extra, bad or failed

    @ti.func
    def row(offsets: ti.template(), columns: ti.template(), values: ti.template(), v: ti.template(),
            start, slot, i, sa, sv):
        r = slot * (rows + 1) + i
        total, correction = dtype(0.0), dtype(0.0)
        bad = False
        for j in range(offsets[r], offsets[r + 1]):
            at = slot * capacity + j
            a, failed = ratio(values[at], sa)
            value, lost = ratio(v[start + columns[at]], sv)
            term, broken = product(a, value)
            total, correction, error = compensated(total, correction, term)
            bad = bad or failed or lost or broken or error
        result, failed = add(total, correction)
        return result, bad or failed

    @ti.func
    def evaluate(offsets: ti.template(), columns: ti.template(), values: ti.template(), b: ti.template(),
                 w: ti.template(), x: ti.template(), work: ti.template(), slot, m, n, sa, sb, sw, sx):
        # y = x / sx, A = J / sa. Recompute the actual stored iterate's
        # residual and A.T (W / sw) (A y - b / sb), including empty rows.
        g = 3 * slot * cols
        for j in range(n):
            work[g + j] = dtype(0.0)
            work[g + 2 * cols + j] = dtype(0.0)
        rss = dtype(0.0)
        bad = False
        for i in range(m):
            k = slot * rows + i
            if w[k] > 0:
                ax, failed = row(offsets, columns, values, x, slot * cols, slot, i, sa, sx)
                rhs, lost = ratio(b[k], sb)
                weight, broken = ratio(w[k], sw)
                residual, error = add(ax, -rhs)
                bad = bad or failed or lost or broken or error
                wr, failed = product(weight, residual)
                rss, lost = accumulate(rss, wr, residual)
                bad = bad or failed or lost
                r = slot * (rows + 1) + i
                for j in range(offsets[r], offsets[r + 1]):
                    at = slot * capacity + j
                    dst = g + columns[at]
                    extra = dst + 2 * cols
                    a, failed = ratio(values[at], sa)
                    term, lost = product(a, wr)
                    value, correction, error = compensated(work[dst], work[extra], term)
                    work[dst], work[extra] = value, correction
                    bad = bad or failed or lost or error
        maximum = dtype(0.0)
        for j in range(n):
            value, failed = add(work[g + j], work[g + 2 * cols + j])
            work[g + j] = value
            maximum = ti.max(maximum, ti.abs(value))
            bad = bad or failed
        size, lost = product(ti.sqrt(rss), ti.sqrt(sw))
        norm, failed = product(size, sb)
        return maximum, norm, bad or lost or failed

    @ti.func
    def advance(offsets: ti.template(), columns: ti.template(), values: ti.template(), w: ti.template(),
                x: ti.template(), work: ti.template(), slot, m, n, sa, sw, sx, steps, previous):
        g = 3 * slot * cols
        p = g + cols
        squared = dtype(0.0)
        bad = False
        for j in range(n):
            v = work[g + j]
            squared, failed = accumulate(squared, v, v)
            bad = bad or failed
        beta = dtype(0.0)
        if steps > 0:
            beta, failed = ratio(squared, previous)
            bad = bad or failed
        for j in range(n):
            value, failed = accumulate(-work[g + j], beta, work[p + j])
            work[p + j] = value
            bad = bad or failed
        denom = dtype(0.0)
        for i in range(m):
            weight = w[slot * rows + i]
            if weight > 0:
                ap, failed = row(offsets, columns, values, work, p, slot, i, sa, dtype(1.0))
                weight_scaled, lost = ratio(weight, sw)
                weighted, broken = product(weight_scaled, ap)
                denom, error = accumulate(denom, weighted, ap)
                bad = bad or failed or lost or broken or error
        alpha, failed = ratio(squared, denom)
        bad = bad or failed or alpha <= 0
        changed = False
        if not bad:
            for j in range(n):
                k = slot * cols + j
                update, lost = product(alpha, work[p + j])
                value, failed = accumulate(x[k], sx, update)
                if value != x[k]:
                    changed = True
                x[k] = value
                bad = bad or lost or failed
        return squared, bad, changed

    @ti.kernel
    def solve(offsets: index, columns: index, values: vector, b: vector, weights: vector,
              x: vector, scratch: vector, metrics: vector, limit: index, status: index,
              iterations: index, shapes: index, states: index, upstream: index):
        for slot in range(options.slots):
            m, n = shapes[2 * slot], shapes[2 * slot + 1]
            prior = 0
            if ti.static(options.chained):
                prior = upstream[slot]
            code = validate(offsets, columns, values, b, weights, limit, states, prior, slot, m, n)
            for j in range(cols):
                x[slot * cols + j] = dtype(0.0)
                scratch[(3 * slot + 1) * cols + j] = dtype(0.0)
            steps = 0
            norm, relative = dtype(0.0), dtype(0.0)
            if code == 0:
                sa, sb, sw = scales(offsets, values, b, weights, slot, m)
                sx, failed = ratio(sb, sa)
                if failed:
                    code = 3
                initial, previous = dtype(0.0), dtype(0.0)
                while code == 0:
                    maximum, norm, bad = evaluate(
                        offsets, columns, values, b, weights, x, scratch, slot, m, n, sa, sb, sw, sx,
                    )
                    if steps == 0:
                        initial = maximum
                    if initial > 0:
                        relative, failed = ratio(maximum, initial)
                        bad = bad or failed
                    if bad:
                        code = 3
                        break
                    if maximum == 0 or relative <= ti.bit_cast(bits(tol_bits), dtype):
                        break
                    if steps >= limit[slot]:
                        code = 1
                        break
                    previous, failed, changed = advance(
                        offsets, columns, values, weights, x, scratch, slot, m, n, sa, sw, sx, steps, previous,
                    )
                    if failed or not changed:
                        code = 3
                        break
                    steps += 1
            if code != 0:
                for j in range(cols):
                    x[slot * cols + j] = dtype(0.0)
            metrics[2 * slot] = norm if code <= 1 else dtype(0.0)
            metrics[2 * slot + 1] = relative if code <= 1 else dtype(0.0)
            status[slot] = code
            iterations[slot] = steps

    return solve


def device_csr_min_norm(
    row_offsets, column_indices, values, b, weights, x, scratch, metrics, limit, status, iterations,
    *, shapes, states, rtol=None, upstream_status=None,
):
    """Minimize ||sqrt(W) (Jx-b)|| without damping, from zero in the row space.

    Use one or more equal-capacity slots with local CSR indices. Supply flat
    disjoint arrays, i32 shapes (m,n) and states (count,overflow) per slot.
    Floating inputs, output and workspace use one f32 or f64 precision.
    Per slot provide three column slices of scratch and two metrics: weighted
    residual norm and infinity gradient norm relative to the initial one.
    Only status 0 publishes x. Status 1 clears x but retains last checked
    metrics on budget exhaustion. Other codes clear x and metrics: 2 invalid,
    3 numerical failure or stagnation, 4 capacity, 5 upstream, 6 disabled.
    rtol defaults to 1e-5 (f32) or 1e-12 (f64). Use for resolved problems:
    small relative gradient alone cannot certify numerical rank.
    """
    kernel, ports, arrays, _ = prepare_min_norm(
        row_offsets, column_indices, values, b, weights, x, scratch, metrics, limit, status, iterations,
        shapes=shapes, states=states, rtol=rtol, upstream_status=upstream_status,
    )
    kernel(*(arrays[name] for name in ports))
