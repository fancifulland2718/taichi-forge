"""Weighted damped least squares with mutable per-column box constraints."""

from functools import lru_cache

import taichi_forge as ti
from taichi_forge.linalg._device_csr_least_squares import _least_squares_arrays, _least_squares_ops


def prepare_box_least_squares(
    row_offsets,
    column_indices,
    values,
    b,
    weights,
    lower,
    upper,
    x,
    gradient,
    scale,
    limit,
    status,
    iterations,
    error,
    *,
    extent,
    mu,
    atol=1e-5,
    initial=None,
):
    extra = dict(lower=lower, upper=upper, error=error)
    if initial is not None:
        extra["initial"] = initial
    arrays, mu, atol = _least_squares_arrays(
        row_offsets,
        column_indices,
        values,
        b,
        weights,
        x,
        gradient,
        scale,
        limit,
        status,
        iterations,
        extent=extent,
        mu=mu,
        atol=atol,
        scratch_name="scale",
        extra=extra,
    )
    if lower.shape != x.shape or upper.shape != x.shape or (initial is not None and initial.shape != x.shape):
        raise ValueError("lower, upper and optional initial require one element per column")
    if error.shape != (1,):
        raise ValueError("error must have length one")
    kernel = _box_solver(int(b.shape[0]), int(x.shape[0]), extent.capacity, values.dtype, mu, atol, initial is not None)
    return kernel, arrays, mu, atol


def _box_optimality(dtype, nonfinite):
    @ti.func
    def optimality(
        x: ti.template(), gradient: ti.template(), lower: ti.template(), upper: ti.template(), start, n,
    ):
        feasible = True
        maximum = dtype(0.0)
        for i in range(n):
            j = start + i
            if nonfinite(x[j]) or x[j] < lower[j] or x[j] > upper[j]:
                feasible = False
            # Check the gradient itself. A rounded projection step can be
            # stationary while the free gradient is still large.
            component = gradient[j]
            if lower[j] == upper[j]:
                component = dtype(0.0)
            elif x[j] == lower[j]:
                component = ti.min(component, dtype(0.0))
            elif x[j] == upper[j]:
                component = ti.max(component, dtype(0.0))
            maximum = ti.max(maximum, ti.abs(component))
        return feasible, maximum

    return optimality


@lru_cache(maxsize=128)
def _box_solver(rows, cols, capacity, dtype, mu, atol, warm):
    index = ti.types.ndarray(ti.i32, 1)
    vector = ti.types.ndarray(dtype, 1)
    validate, evaluate, _, nonfinite, flushed = _least_squares_ops(rows, cols, capacity, dtype, mu)
    optimality = _box_optimality(dtype, nonfinite)

    @ti.func
    def diagonal(
        offsets: ti.template(),
        columns: ti.template(),
        values: ti.template(),
        weights: ti.template(),
        scale: ti.template(),
    ):
        # Cauchy-Schwarz bounds (J_i p)^2 by
        # sum_k |a_ik| * sum_k |a_ik| p_k^2, even with duplicate entries.
        # This positive diagonal majorizes the Hessian of the half objective.
        for j in range(cols):
            scale[j] = dtype(mu)
        for r in range(rows):
            if weights[r] > 0:
                total = dtype(0.0)
                for i in range(offsets[r], offsets[r + 1]):
                    total += ti.abs(values[i])
                for i in range(offsets[r], offsets[r + 1]):
                    j = columns[i]
                    scale[j] = scale[j] + weights[r] * ti.abs(values[i]) * total
        bad = False
        for j in range(cols):
            if nonfinite(scale[j]) or scale[j] <= 0:
                bad = True
        return bad

    @ti.func
    def solve(
        offsets: ti.template(),
        columns: ti.template(),
        values: ti.template(),
        b: ti.template(),
        weights: ti.template(),
        x: ti.template(),
        gradient: ti.template(),
        scale: ti.template(),
        limit: ti.template(),
        status: ti.template(),
        iterations: ti.template(),
        state: ti.template(),
        lower: ti.template(),
        upper: ti.template(),
        error: ti.template(),
        initial: ti.template(),
    ):
        code = validate(offsets, columns, values, b, weights, limit, state)
        steps = 0
        if code == 0:
            for j in range(cols):
                lo, hi = lower[j], upper[j]
                seed = dtype(0.0)
                if ti.static(warm):
                    seed = initial[j]
                if nonfinite(lo) or nonfinite(hi) or lo > hi or nonfinite(seed):
                    code = 2
                elif flushed(lo) or flushed(hi) or flushed(seed):
                    code = 3
                else:
                    if ti.device_extent_count(state) == 0:
                        seed = dtype(0.0)
                    x[j] = ti.min(hi, ti.max(lo, seed))

        # Test the projected seed first, including when the budget is zero.
        while code == 0:
            bad, unused = evaluate(offsets, columns, values, b, weights, x, gradient)
            feasible, maximum = optimality(x, gradient, lower, upper, 0, cols)
            if bad or not feasible:
                code = 3
                break
            error[0] = maximum
            if maximum <= dtype(atol):
                break
            if steps >= limit[0]:
                code = 1
                break
            if steps == 0:
                if diagonal(offsets, columns, values, weights, scale):
                    code = 3
                    break
            moved = False
            for j in range(cols):
                if lower[j] != upper[j]:
                    trial = x[j] - gradient[j] / scale[j]
                    if nonfinite(trial):
                        code = 3
                    else:
                        updated = ti.min(upper[j], ti.max(lower[j], trial))
                        if updated != x[j]:
                            moved = True
                        x[j] = updated
            if not moved:
                code = 3
            steps += 1

        if code >= 2:
            for j in range(cols):
                x[j] = dtype(0.0)
                gradient[j] = dtype(0.0)
            error[0] = dtype(-1.0)
        status[0] = code
        iterations[0] = steps

    if warm:

        @ti.kernel
        def seeded(
            offsets: index,
            columns: index,
            values: vector,
            b: vector,
            weights: vector,
            x: vector,
            gradient: vector,
            scale: vector,
            limit: index,
            status: index,
            iterations: index,
            state: index,
            lower: vector,
            upper: vector,
            error: vector,
            initial: vector,
        ):
            for writer in range(1):
                solve(
                    offsets,
                    columns,
                    values,
                    b,
                    weights,
                    x,
                    gradient,
                    scale,
                    limit,
                    status,
                    iterations,
                    state,
                    lower,
                    upper,
                    error,
                    initial,
                )

        return seeded

    @ti.kernel
    def cold(
        offsets: index,
        columns: index,
        values: vector,
        b: vector,
        weights: vector,
        x: vector,
        gradient: vector,
        scale: vector,
        limit: index,
        status: index,
        iterations: index,
        state: index,
        lower: vector,
        upper: vector,
        error: vector,
    ):
        for writer in range(1):
            solve(
                offsets,
                columns,
                values,
                b,
                weights,
                x,
                gradient,
                scale,
                limit,
                status,
                iterations,
                state,
                lower,
                upper,
                error,
                x,
            )

    return cold


def device_csr_box_least_squares(
    row_offsets,
    column_indices,
    values,
    b,
    weights,
    lower,
    upper,
    x,
    gradient,
    scale,
    limit,
    status,
    iterations,
    error,
    *,
    extent,
    mu,
    atol=1e-5,
    initial=None,
):
    """Solve device_csr_least_squares subject to lower <= x <= upper.

    Use one dtype (f32 or f64) for the matrix values and all floating arrays.
    Finite bounds, x, gradient, scale scratch and optional initial each
    have one element per column. Equal bounds lock a channel. Start at the
    projection of initial or zero. An empty matrix uses the projection of
    zero directly. All arrays must be disjoint.

    error has one element of the same dtype. It reports the infinity norm
    of the gradient violating the box optimality conditions. Status 0 requires
    feasibility and error <= atol. Status 1 retains the last checked candidate
    at the iteration limit. Invalid input (2), numerical failure (3) or an
    invalid or overflowing extent (4) clear x and gradient and set error to
    -1. Save x for a future warm start only on success.
    """
    kernel, arrays, _, _ = prepare_box_least_squares(
        row_offsets,
        column_indices,
        values,
        b,
        weights,
        lower,
        upper,
        x,
        gradient,
        scale,
        limit,
        status,
        iterations,
        error,
        extent=extent,
        mu=mu,
        atol=atol,
        initial=initial,
    )
    kernel(*arrays.values())
