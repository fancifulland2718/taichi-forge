"""Box-constrained weighted fits over independent bounded CSR slots."""

from dataclasses import dataclass
from functools import lru_cache

import taichi_forge as ti
from taichi_forge.linalg._device_csr_batch_least_squares import (
    BatchLeastSquaresOptions, _fit_operations, _fit_parameters,
)
from taichi_forge.linalg._device_csr_box_least_squares import _box_optimality


@dataclass(frozen=True)
class BatchBoxOptions(BatchLeastSquaresOptions):
    warm: bool


def prepare_batch_box_least_squares(
    row_offsets, column_indices, values, b, weights, lower, upper, x, gradient, scale,
    limit, status, iterations, error, *, shapes, states, mu, atol=1e-5, initial=None, upstream_status=None,
):
    arrays = dict(
        row_offsets=row_offsets, column_indices=column_indices, values=values, b=b, weights=weights,
        lower=lower, upper=upper, x=x, gradient=gradient, scale=scale, limit=limit, status=status,
        iterations=iterations, error=error, shapes=shapes, states=states,
    )
    ports = tuple(arrays) + (
        "initial" if initial is not None else "lower",
        "upstream_status" if upstream_status is not None else "states",
    )
    if initial is not None:
        arrays["initial"] = initial
    options = BatchBoxOptions(*_fit_parameters(arrays, upstream_status, mu, atol), initial is not None)
    return _solver(options), ports, arrays, options


@lru_cache(maxsize=128)
def _solver(options):
    rows, cols, capacity, dtype = options.rows, options.cols, options.capacity, options.dtype
    index = ti.types.ndarray(ti.i32, 1)
    vector = ti.types.ndarray(dtype, 1)
    validate, evaluate, arithmetic = _fit_operations(options)
    nonfinite, invalid, product, add, ratio, _, accumulate, _, _ = arithmetic
    optimality = _box_optimality(dtype, nonfinite)

    @ti.func
    def diagonal(
        offsets: ti.template(), columns: ti.template(), values: ti.template(), weights: ti.template(),
        scale: ti.template(), slot, m, n,
    ):
        # The same diagonal upper bound as in the single-system solver:
        # mu + sum_i w_i |J_ij| sum_k |J_ik|, allowing repeated indices.
        bad = False
        base = slot * cols
        for j in range(n):
            scale[base + j] = dtype(options.mu)
        for i in range(m):
            r = slot * (rows + 1) + i
            w = weights[slot * rows + i]
            if w > 0:
                total = dtype(0.0)
                for k in range(offsets[r], offsets[r + 1]):
                    total, failed = add(total, ti.abs(values[slot * capacity + k]))
                    bad = bad or failed
                for k in range(offsets[r], offsets[r + 1]):
                    at = slot * capacity + k
                    j = base + columns[at]
                    weighted, lost = product(w, ti.abs(values[at]))
                    updated, failed = accumulate(scale[j], weighted, total)
                    scale[j] = updated
                    bad = bad or lost or failed or updated <= 0
        return bad

    @ti.kernel
    def solve(
        offsets: index, columns: index, values: vector, b: vector, weights: vector,
        lower: vector, upper: vector, x: vector, gradient: vector, scale: vector,
        limit: index, status: index, iterations: index, error: vector, shapes: index, states: index,
        initial: vector, upstream: index,
    ):
        for slot in range(options.slots):
            m, n = shapes[2 * slot], shapes[2 * slot + 1]
            start = slot * cols
            prior = 0
            if ti.static(options.chained):
                prior = upstream[slot]
            code = validate(offsets, columns, values, b, weights, limit, states, prior, slot, m, n)
            for j in range(cols):
                x[start + j] = dtype(0.0)
                gradient[start + j] = dtype(0.0)
            if code == 0:
                for j in range(n):
                    k = start + j
                    lo, hi = lower[k], upper[k]
                    seed = dtype(0.0)
                    if ti.static(options.warm):
                        seed = initial[k]
                    if nonfinite(lo) or nonfinite(hi) or lo > hi or nonfinite(seed):
                        code = 2
                    elif invalid(lo) or invalid(hi) or invalid(seed):
                        if code == 0:
                            code = 3
                    else:
                        if states[2 * slot] == 0:
                            seed = dtype(0.0)
                        x[k] = ti.min(hi, ti.max(lo, seed))

            steps = 0
            while code == 0:
                _, bad = evaluate(offsets, columns, values, b, weights, x, gradient, slot, m, n)
                feasible, maximum = optimality(x, gradient, lower, upper, start, n)
                if bad or not feasible:
                    code = 3
                    break
                error[slot] = maximum
                if maximum <= dtype(options.atol):
                    break
                if steps >= limit[slot]:
                    code = 1
                    break
                if steps == 0:
                    if diagonal(offsets, columns, values, weights, scale, slot, m, n):
                        code = 3
                        break
                moved = False
                for j in range(n):
                    k = start + j
                    lo, hi, g = lower[k], upper[k], gradient[k]
                    # Components already optimal at a bound need no division.
                    if (g > 0 and x[k] > lo) or (g < 0 and x[k] < hi):
                        delta, lost = ratio(g, scale[k])
                        trial, failed = add(x[k], -delta)
                        if lost or failed:
                            code = 3
                        else:
                            updated = ti.min(hi, ti.max(lo, trial))
                            if updated != x[k]:
                                moved = True
                            x[k] = updated
                steps += 1
                if not moved:
                    code = 3

            if code >= 2:
                for j in range(cols):
                    x[start + j] = dtype(0.0)
                    gradient[start + j] = dtype(0.0)
                error[slot] = dtype(-1.0)
            status[slot] = code
            iterations[slot] = steps

    return solve


def device_csr_batch_box_least_squares(
    row_offsets, column_indices, values, b, weights, lower, upper, x, gradient, scale,
    limit, status, iterations, error, *, shapes, states, mu, atol=1e-5, initial=None, upstream_status=None,
):
    """Minimize sum(weights * (Jx-b)^2) + mu * ||x||^2 with lower <= x <= upper per slot.

    Use device_csr_batch_least_squares storage with per-column lower, upper,
    scale scratch and optional initial, plus one floating error per slot.
    Use disjoint flat ndarrays. Bounds must be finite. Equal bounds lock
    a column. Project initial or zero onto the box before testing. Empty
    CSR slots always use the projection of zero. Shape (0, 0) is disabled.

    gradient holds J^T W (Jx-b) + mu*x at the stored x. error is the max
    absolute gradient after removing locked and optimal bound components.
    Status 0 requires feasibility and error <= atol. Code 1 retains the last
    checked candidate at the step limit. Codes 2 (input), 3 (arithmetic or
    stagnation), 4 (count), 5 (upstream) and 6 (disabled) set error to -1
    and clear x and gradient. Both output vectors always have zero tails.
    """
    kernel, ports, arrays, _ = prepare_batch_box_least_squares(
        row_offsets, column_indices, values, b, weights, lower, upper, x, gradient, scale,
        limit, status, iterations, error, shapes=shapes, states=states, mu=mu, atol=atol,
        initial=initial, upstream_status=upstream_status,
    )
    kernel(*(arrays[name] for name in ports))
