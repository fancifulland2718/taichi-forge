"""Projected coordinate minimization for sparse SPD quadratics on the device."""

from dataclasses import dataclass
from functools import lru_cache

import taichi_forge as ti
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.linalg._device_csr_batch import _layout
from taichi_forge.linalg._device_csr_box_least_squares import _box_optimality
from taichi_forge.linalg._device_csr_krylov import _arithmetic, _batch_index_check
from taichi_forge.linalg._device_csr_solve import _tolerance


@dataclass(frozen=True)
class BoxQPOptions:
    order: int
    capacity: int
    dtype: object
    slots: int
    single: bool
    atol: float
    warm: bool
    chained: bool


def prepare_box_qp(
    row_offsets, column_indices, values, b, lower, upper, x, gradient, limit, status, iterations, error,
    *, extent=None, orders=None, states=None, atol=1e-5, initial=None, upstream_status=None,
):
    single = extent is not None
    if single:
        if not isinstance(extent, DeviceExtent):
            raise TypeError("extent must be a DeviceExtent")
        if orders is not None or states is not None:
            raise ValueError("Pass either extent or orders and states")
        states = extent.state
    elif orders is None or states is None:
        raise ValueError("Pass extent for one system or both orders and states for a batch")
    arrays = dict(
        row_offsets=row_offsets, column_indices=column_indices, values=values, b=b, lower=lower, upper=upper,
        x=x, gradient=gradient, limit=limit, status=status, iterations=iterations, error=error, states=states,
    )
    # Unused read-only arguments share an existing input. No hidden workspace.
    ports = tuple(arrays) + (
        "states" if single else "orders",
        "initial" if initial is not None else "b",
        "upstream_status" if upstream_status is not None else "states",
    )
    if not single:
        arrays["orders"] = orders
    if initial is not None:
        arrays["initial"] = initial
    order, _, capacity, dtype, slots = _layout(arrays, upstream_status, single=single)
    if single and capacity != extent.capacity:
        raise ValueError("values and column_indices must match the extent capacity")
    options = BoxQPOptions(
        order, capacity, dtype, slots, single, _tolerance(atol, "atol", dtype),
        initial is not None, upstream_status is not None,
    )
    return _solver(options), ports, arrays, options


@lru_cache(maxsize=128)
def _solver(options):
    order, capacity, dtype = options.order, options.capacity, options.dtype
    index = ti.types.ndarray(ti.i32, 1)
    vector = ti.types.ndarray(dtype, 1)
    check = _batch_index_check(order, capacity, order)
    nonfinite, invalid, _, add, ratio, _, accumulate, row, _ = _arithmetic(dtype, order, capacity)
    optimality = _box_optimality(dtype, nonfinite)
    # Test the exact infinity encodings, including under finite-math optimizations.
    bits = ti.i64 if dtype == ti.f64 else ti.i32
    neg_inf = -0x10000000000000 if dtype == ti.f64 else -0x800000
    pos_inf = 0x7FF0000000000000 if dtype == ti.f64 else 0x7F800000

    @ti.func
    def start_point(
        offsets: ti.template(), columns: ti.template(), values: ti.template(), b: ti.template(),
        lower: ti.template(), upper: ti.template(), initial: ti.template(), x: ti.template(), slot, n,
    ):
        code = 0
        for i in range(n):
            j = slot * order + i
            lo, hi = lower[j], upper[j]
            seed = dtype(0.0)
            if ti.static(options.warm):
                seed = initial[j]
            left = ti.bit_cast(lo, bits) != bits(neg_inf)
            right = ti.bit_cast(hi, bits) != bits(pos_inf)
            if nonfinite(seed) or nonfinite(b[j]) or (left and nonfinite(lo)) or (right and nonfinite(hi)) or lo > hi:
                code = 2
                break
            if invalid(seed) or invalid(b[j]) or (left and invalid(lo)) or (right and invalid(hi)):
                code = 3
                break
            x[j] = ti.min(hi, ti.max(lo, seed))
            # Check every active row before accepting even an exact or locked seed.
            r = slot * (order + 1) + i
            diagonal = dtype(0.0)
            for k in range(offsets[r], offsets[r + 1]):
                at = slot * capacity + k
                v = values[at]
                if nonfinite(v):
                    code = 2
                    break
                if invalid(v):
                    code = 3
                    break
                if columns[at] == i:
                    diagonal, failed = add(diagonal, v)
                    if failed:
                        code = 3
                        break
            if code != 0:
                break
            if diagonal <= 0:
                code = 2
                break
        return code

    @ti.func
    def sweep(
        offsets: ti.template(), columns: ti.template(), values: ti.template(), b: ti.template(),
        lower: ti.template(), upper: ti.template(), x: ti.template(), slot, n,
    ):
        start = slot * order
        moved, bad = False, False
        for i in range(n):
            j = start + i
            if lower[j] != upper[j]:
                # Use the newest x in every row. A variable at a bound may
                # move back into the interior on any subsequent sweep.
                r = slot * (order + 1) + i
                diagonal, rhs = dtype(0.0), b[j]
                for k in range(offsets[r], offsets[r + 1]):
                    at = slot * capacity + k
                    col = columns[at]
                    if col == i:
                        diagonal, lost = add(diagonal, values[at])
                        bad = bad or lost
                    else:
                        rhs, lost = accumulate(rhs, -values[at], x[start + col])
                        bad = bad or lost
                trial, failed = ratio(rhs, diagonal)
                if bad or failed:
                    bad = True
                    break
                value = ti.min(upper[j], ti.max(lower[j], trial))
                moved = moved or value != x[j]
                x[j] = value
        return moved, bad

    @ti.kernel
    def solve(
        offsets: index, columns: index, values: vector, b: vector, lower: vector, upper: vector,
        x: vector, gradient: vector, limit: index, status: index, iterations: index, error: vector,
        states: index, orders: index, initial: vector, upstream: index,
    ):
        for slot in range(options.slots):
            n = order if ti.static(options.single) else orders[slot]
            start = slot * order
            prior = 0
            if ti.static(options.chained):
                prior = upstream[slot]
            code = check(offsets, columns, states, prior, slot, n, n)
            if code == 0:
                if limit[slot] < 0:
                    code = 2
                else:
                    code = start_point(offsets, columns, values, b, lower, upper, initial, x, slot, n)
            steps = 0
            while code == 0:
                # Only the gradient recomputed at the stored, feasible iterate
                # can certify success, including at a zero budget.
                for i in range(n):
                    hx, failed = row(offsets, columns, values, x, i, slot, start)
                    g, lost = add(hx, -b[start + i])
                    gradient[start + i] = g
                    if failed or lost:
                        code = 3
                if code != 0:
                    break
                feasible, maximum = optimality(x, gradient, lower, upper, start, n)
                if not feasible:
                    code = 3
                    break
                error[slot] = maximum
                if maximum <= dtype(options.atol):
                    break
                if steps >= limit[slot]:
                    code = 1
                    break
                moved, failed = sweep(offsets, columns, values, b, lower, upper, x, slot, n)
                if failed:
                    code = 3
                    break
                steps += 1
                if not moved:
                    code = 3
            for i in range(order):
                if code >= 2 or i >= n:
                    x[start + i] = dtype(0.0)
                    gradient[start + i] = dtype(0.0)
            if code >= 2:
                error[slot] = dtype(-1.0)
            status[slot] = code
            iterations[slot] = steps

    return solve


def device_csr_box_qp(
    row_offsets, column_indices, values, b, lower, upper, x, gradient, limit, status, iterations, error,
    *, extent=None, orders=None, states=None, atol=1e-5, initial=None, upstream_status=None,
):
    """Minimize 0.5*x.T@H@x - b.T@x subject to lower <= x <= upper.

    Supply a fully stored real SPD CSR matrix. Repeated entries add. A
    positive summed diagonal is checked, symmetry and definiteness are
    caller guarantees. Use extent for a fixed order or orders and states
    as in device_csr_batch_solve for variable active prefixes per slot.

    Use disjoint rank-one scalar ndarrays. Per slot supply N+1 row offsets,
    C column indices and values, N entries each for b, lower, upper, x,
    gradient and optional initial, and one limit, status, iterations, error
    and optional upstream_status. Indices, counts and statuses use i32.
    Use one floating type (f32 or f64) including error. Use -inf for an
    absent lower bound, +inf for an absent upper, equal finite bounds
    for a lock. Project initial or zero before testing. No scratch array.

    Count completed cyclic coordinate sweeps. gradient stores Hx-b at the
    stored x. error is the largest absolute gradient violation after removing
    optimal bound components and locks. Only feasible error <= atol gives
    status 0. Code 1 retains the last checked candidate at the sweep limit.
    Codes 2 (invalid input), 3 (arithmetic or stagnation), 4 (count overflow),
    5 (upstream) and 6 (disabled) clear x and gradient and set error to -1.
    Unused vector tails are zero. Pass status to the matching CSR matvec.
    """
    kernel, ports, arrays, _ = prepare_box_qp(
        row_offsets, column_indices, values, b, lower, upper, x, gradient, limit, status, iterations, error,
        extent=extent, orders=orders, states=states, atol=atol, initial=initial, upstream_status=upstream_status,
    )
    kernel(*(arrays[name] for name in ports))
