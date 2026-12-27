"""Independent weighted least squares over bounded rectangular CSR slots."""

from dataclasses import dataclass
from functools import lru_cache

import taichi_forge as ti
from taichi_forge.linalg._device_csr_batch import _layout
from taichi_forge.linalg._device_csr_krylov import _arithmetic, _batch_index_check
from taichi_forge.linalg._device_csr_solve import _tolerance


@dataclass(frozen=True)
class BatchLeastSquaresOptions:
    rows: int
    cols: int
    capacity: int
    dtype: object
    slots: int
    mu: float
    atol: float
    chained: bool


def prepare_batch_least_squares(
    row_offsets, column_indices, values, b, weights, x, gradient, direction, limit, status, iterations,
    *, shapes, states, mu, atol, upstream_status,
):
    arrays = dict(
        row_offsets=row_offsets, column_indices=column_indices, values=values, b=b, weights=weights, x=x,
        gradient=gradient, direction=direction, limit=limit, status=status, iterations=iterations,
        shapes=shapes, states=states,
    )
    ports = tuple(arrays) + ("upstream_status" if upstream_status is not None else "states",)
    options = BatchLeastSquaresOptions(*_fit_parameters(arrays, upstream_status, mu, atol))
    return _solver(options), ports, arrays, options


def _fit_parameters(arrays, upstream_status, mu, atol):
    rows, cols, capacity, dtype, slots = _layout(arrays, upstream_status)
    mu = _tolerance(mu, "mu", dtype)
    atol = _tolerance(atol, "atol", dtype)
    if mu <= 0 or atol <= 0:
        raise ValueError("mu and atol must round to positive normal values")
    return rows, cols, capacity, dtype, slots, mu, atol, upstream_status is not None


def _fit_validation(options, arithmetic):
    rows, cols, capacity = options.rows, options.cols, options.capacity
    nonfinite, invalid = arithmetic[:2]
    check = _batch_index_check(rows, capacity, cols)

    @ti.func
    def validate(
        offsets: ti.template(), columns: ti.template(), values: ti.template(), b: ti.template(),
        weights: ti.template(), limit: ti.template(), states: ti.template(), prior, slot, m, n,
    ):
        code = check(offsets, columns, states, prior, slot, m, n)
        if code == 0:
            if limit[slot] < 0:
                code = 2
            for j in range(states[2 * slot]):
                value = values[slot * capacity + j]
                if nonfinite(value):
                    code = 2
                elif invalid(value) and code == 0:
                    code = 3
            for i in range(m):
                k = slot * rows + i
                w = weights[k]
                if nonfinite(w) or nonfinite(b[k]) or w < 0:
                    code = 2
                elif (invalid(w) or invalid(b[k])) and code == 0:
                    code = 3
        return code

    return validate


def _fit_operations(options):
    """Validate a local CSR problem and rebuild the half-objective gradient from stored values."""
    rows, cols, capacity, dtype = options.rows, options.cols, options.capacity, options.dtype
    arithmetic = _arithmetic(dtype, rows, capacity)
    _, _, product, add, _, _, accumulate, row, _ = arithmetic
    validate = _fit_validation(options, arithmetic)

    @ti.func
    def evaluate(
        offsets: ti.template(), columns: ti.template(), values: ti.template(), b: ti.template(),
        weights: ti.template(), x: ti.template(), gradient: ti.template(), slot, m, n,
    ):
        # Rebuild the gradient from the stored x. Each worker owns its
        # complete column slice, including all transpose contributions.
        start = slot * cols
        bad = False
        for j in range(n):
            g, lost = product(dtype(options.mu), x[start + j])
            gradient[start + j] = g
            bad = bad or lost
        for i in range(m):
            r = slot * (rows + 1) + i
            k = slot * rows + i
            if weights[k] > 0 and offsets[r] < offsets[r + 1]:
                projected, failed = row(offsets, columns, values, x, i, slot, start)
                residual, lost = add(projected, -b[k])
                weighted, broken = product(weights[k], residual)
                bad = bad or failed or lost or broken
                for j in range(offsets[r], offsets[r + 1]):
                    at = slot * capacity + j
                    dst = start + columns[at]
                    g, error = accumulate(gradient[dst], values[at], weighted)
                    gradient[dst] = g
                    bad = bad or error
        maximum = dtype(0.0)
        for j in range(n):
            maximum = ti.max(maximum, ti.abs(gradient[start + j]))
        return maximum, bad

    return validate, evaluate, arithmetic


@lru_cache(maxsize=128)
def _solver(options):
    rows, cols, capacity, dtype = options.rows, options.cols, options.capacity, options.dtype
    index = ti.types.ndarray(ti.i32, 1)
    vector = ti.types.ndarray(dtype, 1)
    validate, evaluate, arithmetic = _fit_operations(options)
    _, _, product, _, ratio, _, accumulate, row, _ = arithmetic

    @ti.func
    def advance(
        offsets: ti.template(), columns: ti.template(), values: ti.template(), weights: ti.template(),
        x: ti.template(), gradient: ti.template(), p: ti.template(), slot, m, n, steps, previous,
    ):
        start = slot * cols
        squared = dtype(0.0)
        bad = False
        for j in range(n):
            g = gradient[start + j]
            squared, lost = accumulate(squared, g, g)
            bad = bad or lost
        bad = bad or squared <= 0
        beta = dtype(0.0)
        if steps > 0 and not bad:
            beta, failed = ratio(squared, previous)
            bad = bad or failed

        # p^T (J^T W J + mu I) p = sum(w_i * (Jp)_i^2) + mu * sum(p_j^2).
        denom = dtype(0.0)
        if not bad:
            for j in range(n):
                k = start + j
                value, failed = accumulate(-gradient[k], beta, p[k])
                p[k] = value
                damped, lost = product(dtype(options.mu), value)
                denom, broken = accumulate(denom, damped, value)
                bad = bad or failed or lost or broken
            for i in range(m):
                w = weights[slot * rows + i]
                if w > 0:
                    projected, failed = row(offsets, columns, values, p, i, slot, start)
                    weighted, lost = product(w, projected)
                    denom, broken = accumulate(denom, weighted, projected)
                    bad = bad or failed or lost or broken
        bad = bad or denom <= 0
        changed = False
        if not bad:
            alpha, failed = ratio(squared, denom)
            bad = failed or alpha <= 0
            if not bad:
                for j in range(n):
                    k = start + j
                    value, lost = accumulate(x[k], alpha, p[k])
                    if value != x[k]:
                        changed = True
                    x[k] = value
                    bad = bad or lost
        return squared, bad, changed

    @ti.kernel
    def solve(
        offsets: index, columns: index, values: vector, b: vector, weights: vector,
        x: vector, gradient: vector, p: vector, limit: index, status: index, iterations: index,
        shapes: index, states: index, upstream: index,
    ):
        for slot in range(options.slots):
            m = shapes[2 * slot]
            n = shapes[2 * slot + 1]
            start = slot * cols
            prior = 0
            if ti.static(options.chained):
                prior = upstream[slot]
            code = validate(offsets, columns, values, b, weights, limit, states, prior, slot, m, n)

            for j in range(cols):
                x[start + j] = dtype(0.0)
                gradient[start + j] = dtype(0.0)
                p[start + j] = dtype(0.0)
            steps = 0
            previous = dtype(0.0)
            while code == 0:
                maximum, bad = evaluate(offsets, columns, values, b, weights, x, gradient, slot, m, n)
                if bad:
                    code = 3
                    break
                if maximum <= dtype(options.atol):
                    break
                if steps >= limit[slot]:
                    code = 1
                    break
                previous, failed, changed = advance(
                    offsets, columns, values, weights, x, gradient, p, slot, m, n, steps, previous,
                )
                if failed:
                    code = 3
                    break
                steps += 1
                if not changed:
                    code = 3
            if code >= 2:
                for j in range(cols):
                    x[start + j] = dtype(0.0)
                    gradient[start + j] = dtype(0.0)
            status[slot] = code
            iterations[slot] = steps

    return solve


def device_csr_batch_least_squares(
    row_offsets, column_indices, values, b, weights, x, gradient, direction, limit, status, iterations,
    *, shapes, states, mu, atol=1e-5, upstream_status=None,
):
    """Minimize sum(weights * (Jx - b)^2) + mu * ||x||^2 per slot from zero.

    Use disjoint flat scalar ndarrays. Each slot owns i32 shapes (rows, cols),
    states (count, overflow), local CSR indices and one i32 each for limit,
    status, iterations and optional upstream_status. Use the same f32 or f64
    throughout the floating arrays. Supply b and nonnegative weights per row,
    x, gradient and direction scratch per column, positive normal mu and atol.
    A (0, 0) shape disables a slot. Other dimensions must be positive.

    Status 0 requires max(abs(J^T W (Jx-b) + mu*x)) <= atol at the stored x.
    Status 1 retains the checked x and gradient on budget exhaustion. Codes
    2 (bad input), 3 (numerical failure), 4 (count/overflow), 5 (upstream)
    and 6 (disabled) clear both. Tails are zero. Only consume status 0.
    """
    kernel, ports, arrays, _ = prepare_batch_least_squares(
        row_offsets, column_indices, values, b, weights, x, gradient, direction, limit, status, iterations,
        shapes=shapes, states=states, mu=mu, atol=atol, upstream_status=upstream_status,
    )
    kernel(*(arrays[name] for name in ports))
