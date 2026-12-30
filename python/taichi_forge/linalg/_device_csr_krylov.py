"""Krylov iterations within one bounded CSR system per device worker."""

from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._operations._device_sparse import sparse_float_checks
from taichi_forge.linalg._device_csr_block_preconditioner import block_actions
from taichi_forge.linalg._device_csr_gmres import gmres_iteration
from taichi_forge.linalg._device_csr_matvec import _csr_index_check
from taichi_forge.linalg._device_csr_minres import minres_iteration


def _batch_index_check(rows, capacity, cols):
    """All offsets and column numbers are local. Only read a validated prefix."""

    @ti.func
    def check(
        offsets: ti.template(), columns: ti.template(), state: ti.template(),
        upstream: ti.i32, slot: ti.i32, m: ti.i32, n: ti.i32,
    ):
        code = 0
        rb = slot * (rows + 1)
        eb = slot * capacity
        if m == 0 and n == 0:
            code = 6
        elif upstream != 0:
            code = 5
        elif m <= 0 or m > rows or n <= 0 or n > cols:
            code = 2
        else:
            count = state[2 * slot]
            if count < 0 or count > capacity or state[2 * slot + 1] != 0:
                code = 4
            elif offsets[rb] != 0 or offsets[rb + m] != count:
                code = 2
            else:
                for i in range(m):
                    lo = offsets[rb + i]
                    hi = offsets[rb + i + 1]
                    if lo < 0 or hi < lo or hi > count:
                        code = 2
                if code == 0:
                    for j in range(count):
                        if columns[eb + j] < 0 or columns[eb + j] >= n:
                            code = 2
        return code

    return check


def _column_index(order, width, batched):
    # Krylov vectors are addressed logically as lane*N+i. Map only dense
    # operands to (s,i,c) or (i,c). Scratch always stays contiguous per lane.
    @ti.func
    def at(a: ti.template(), index):
        if ti.static(width == 0):
            return index
        elif ti.static(len(a.shape) == 1):
            return index
        elif ti.static(batched):
            return ti.Vector([index // (order * width), index % order, (index // order) % width])
        else:
            return ti.Vector([index % order, index // order])

    return at


def _checked_arithmetic(dtype, at, invalid):
    """Checked scalar operations and scaled norm for device Krylov solvers."""
    @ti.func
    def product(a, b):
        p = a * b
        return p, invalid(p) or (p == 0 and a != 0 and b != 0)

    @ti.func
    def add(a, b):
        c = a + b
        return c, invalid(c) or (c == 0 and a != -b)

    @ti.func
    def ratio(a, b):
        q = dtype(0.0)
        bad = invalid(b) or b == 0
        if not bad:
            q = a / b
            bad = invalid(q) or (a != 0 and q == 0)
        return q, bad

    @ti.func
    def norm(v: ti.template(), start, n):
        # Rescale before squaring. A nonzero vector must never acquire a
        # zero norm by squaring small entries in the storage precision.
        scale = dtype(0.0)
        bad = False
        for j in range(n):
            bad = bad or invalid(v[at(v, start + j)])
            scale = ti.max(scale, ti.abs(v[at(v, start + j)]))
        result = dtype(0.0)
        if scale > 0 and not bad:
            total = dtype(0.0)
            correction = dtype(0.0)
            for j in range(n):
                # The first pass checked the inputs and the divisor. A lost
                # or subnormal ratio also produces a zero or subnormal square.
                value = v[at(v, start + j)]
                z = value / scale
                squared = z * z
                bad = bad or invalid(squared) or (value != 0 and squared == 0)
                # Recover the low part of each sum in storage order. Sums of
                # squares and their increments are nonnegative. The two abs
                # keep fast math from reassociating away the rounding error.
                updated = ti.abs(total + squared)
                absorbed = ti.abs(updated - ti.max(total, squared))
                correction += ti.min(total, squared) - absorbed
                total = updated
            result = scale * ti.sqrt(total + correction)
            bad = bad or invalid(result) or result <= 0
        return result, bad

    @ti.func
    def accumulate(acc, a, b):
        p, lost = product(a, b)
        value, failed = add(acc, p)
        return value, lost or failed

    return product, add, ratio, norm, accumulate


def _arithmetic(dtype, order, capacity, width=0, batched=False):
    at = _column_index(order, width, batched)
    lanes = width or 1
    nonfinite, _ = sparse_float_checks(dtype)
    bits = ti.i64 if dtype == ti.f64 else ti.i32
    mask = 0x7FFFFFFFFFFFFFFF if dtype == ti.f64 else 0x7FFFFFFF
    normal = 0x0010000000000000 if dtype == ti.f64 else 0x00800000

    @ti.func
    def invalid(a):
        # Reject subnormal operands consistently, including on FTZ devices.
        magnitude = ti.bit_cast(a, bits) & bits(mask)
        return nonfinite(a) or (magnitude != bits(0) and magnitude < bits(normal))

    product, add, ratio, norm, accumulate = _checked_arithmetic(dtype, at, invalid)

    @ti.func
    def row(
        offsets: ti.template(), columns: ti.template(), values: ti.template(),
        v: ti.template(), i: ti.i32, slot: ti.i32, start: ti.i32,
    ):
        acc = dtype(0.0)
        bad = False
        r = (slot // lanes) * (order + 1) + i
        eb = (slot // lanes) * capacity
        for j in range(offsets[r], offsets[r + 1]):
            acc, failed = accumulate(acc, values[eb + j], v[at(v, start + columns[eb + j])])
            bad = bad or failed
        return acc, bad

    @ti.func
    def evaluate(
        offsets: ti.template(), columns: ti.template(), values: ti.template(),
        b: ti.template(), x: ti.template(), residual: ti.template(), slot, n,
    ):
        start = slot * order
        bad = False
        for i in range(n):
            ax, failed = row(offsets, columns, values, x, i, slot, start)
            r, lost = add(b[at(b, start + i)], -ax)
            residual[at(residual, start + i)] = r
            bad = bad or failed or lost
        size, failed = norm(residual, start, n)
        return size, bad or failed

    return nonfinite, invalid, product, add, ratio, norm, accumulate, row, evaluate


@lru_cache(maxsize=128)
def solve_kernel(options):
    # In the vector recurrences 'slot' is the independent solve index.
    # Only CSR data, orders, states and assembly status are shared.
    width = options.rhs_columns
    lanes = width or 1
    order, capacity, dtype = options.order, options.capacity, options.dtype
    batched = options.slots > 0
    bicg = options.method == "bicgstab"
    jacobi = options.preconditioner == "jacobi"
    scaled = options.preconditioner == "inverse_diagonal"
    index_error = _csr_index_check(order, order, capacity)
    check_slot = _batch_index_check(order, capacity, order)
    at = _column_index(order, width, batched)
    arithmetic = _arithmetic(dtype, order, capacity, width, batched)
    nonfinite, invalid, product, add, ratio, norm, accumulate, row, evaluate = arithmetic
    blocked = options.block_width > 0
    check_blocks, triangular, inverse = block_actions(options.block_width or 1, order, arithmetic)
    subspace = None
    if options.method == "minres":
        subspace = minres_iteration(dtype, order, arithmetic, scaled, blocked, triangular)
    elif options.method == "gmres":
        subspace = gmres_iteration(options, arithmetic, inverse, at)
    index = ti.types.ndarray(ti.i32, 1)
    vector = ti.types.ndarray(dtype, 1)

    @ti.func
    def setup(
        offsets: ti.template(), columns: ti.template(), values: ti.template(), b: ti.template(),
        x: ti.template(), w: ti.template(), limit: ti.template(), state: ti.template(),
        initial: ti.template(), upstream: ti.template(), slot, n, p: ti.template(), block_status: ti.template(),
    ):
        start = slot * order
        work = 4 * start
        matrix_slot = slot // lanes
        eb = matrix_slot * capacity
        rb = matrix_slot * (order + 1)
        prior = 0
        if ti.static(options.chained):
            prior = upstream[matrix_slot]
        code = 0
        count = 0
        if ti.static(batched):
            code = check_slot(offsets, columns, state, prior, matrix_slot, n, n)
            count = state[2 * matrix_slot]
        else:
            error = index_error(offsets, columns, state, prior)
            if error == 5:
                code = 5
            elif error == 1:
                code = 4
            elif error != 0:
                code = 2
            count = ti.device_extent_count(state)
        if ti.static(blocked):
            # Check active factor states before accepting even an exact seed.
            if code == 0:
                code = check_blocks(p, block_status, slot, n)
        if code == 0 and limit[slot] < 0:
            code = 2
        if code == 0:
            for j in range(count):
                if nonfinite(values[eb + j]):
                    code = 2
                elif invalid(values[eb + j]) and code == 0:
                    code = 3
            for i in range(n):
                seed = dtype(0.0)
                if ti.static(options.warm):
                    seed = initial[at(initial, start + i)]
                x[at(x, start + i)] = seed
                if nonfinite(b[at(b, start + i)]) or nonfinite(seed):
                    code = 2
                elif (invalid(b[at(b, start + i)]) or invalid(seed)) and code == 0:
                    code = 3
        if ti.static(jacobi):
            if code == 0:
                for i in range(n):
                    diagonal = dtype(0.0)
                    for j in range(offsets[rb + i], offsets[rb + i + 1]):
                        if columns[eb + j] == i:
                            diagonal, failed = add(diagonal, values[eb + j])
                            if failed:
                                code = 3
                    if diagonal <= 0:
                        code = 3
                    w[work + 2 * n + i] = diagonal
        tol = dtype(options.atol)
        if ti.static(options.rtol > 0):
            if code == 0:
                size, bad = norm(b, start, n)
                relative, lost = product(dtype(options.rtol), size)
                if bad or lost:
                    code = 3
                tol = ti.max(tol, relative)
        return code, tol

    # w holds p, A*p, the diagonal or fixed BiCGSTAB shadow, and the
    # previous iterate. No row is read until the complete prefix passes.
    @ti.func
    def direction(r: ti.template(), w: ti.template(), blocks: ti.template(), steps, previous, alpha, omega, start, n):
        work = 4 * start
        rho = dtype(0.0)
        bad = False
        if ti.static(blocked):
            bad = inverse(blocks, r, w, start, work + n, start // order, n)
        for i in range(n):
            z = r[at(r, start + i)]
            if ti.static(blocked):
                z = w[work + n + i]
            if ti.static(jacobi):
                z, lost = ratio(r[at(r, start + i)], w[work + 2 * n + i])
                bad = bad or lost
            if ti.static(bicg):
                if steps == 0:
                    w[work + 2 * n + i] = r[at(r, start + i)]
                z = w[work + 2 * n + i]
            else:
                w[work + n + i] = z
            rho, failed = accumulate(rho, r[at(r, start + i)], z)
            bad = bad or failed
        bad = bad or rho == 0
        if ti.static(not bicg):
            bad = bad or rho < 0
        beta = dtype(0.0)
        if steps > 0 and not bad:
            beta, failed = ratio(rho, previous)
            bad = failed
            if ti.static(bicg):
                factor, lost = ratio(alpha, omega)
                beta, failed = product(beta, factor)
                bad = bad or lost or failed
        for i in range(n):
            p = r[at(r, start + i)]
            if ti.static(not bicg):
                p = w[work + n + i]
            if steps > 0:
                old = w[work + i]
                if ti.static(bicg):
                    old, lost = accumulate(old, -omega, w[work + n + i])
                    bad = bad or lost
                p, failed = accumulate(p, beta, old)
                bad = bad or failed
            w[work + i] = p
        return rho, bad

    @ti.func
    def project(
        offsets: ti.template(), columns: ti.template(), values: ti.template(),
        w: ti.template(), rho, slot, n,
    ):
        work = 4 * slot * order
        denom = dtype(0.0)
        bad = False
        for i in range(n):
            v, failed = row(offsets, columns, values, w, i, slot, work)
            w[work + n + i] = v
            left = w[work + i]
            if ti.static(bicg):
                left = w[work + 2 * n + i]
            denom, lost = accumulate(denom, left, v)
            bad = bad or failed or lost
        if ti.static(not bicg):
            bad = bad or denom <= 0
        alpha, failed = ratio(rho, denom)
        return alpha, bad or failed

    @ti.func
    def stabilize(
        offsets: ti.template(), columns: ti.template(), values: ti.template(),
        s: ti.template(), x: ti.template(), slot, n,
    ):
        start = slot * order
        # t = A*s is consumed row by row. Keep the direction and A*p for beta.
        ts = dtype(0.0)
        tt = dtype(0.0)
        bad = False
        for i in range(n):
            t, failed = row(offsets, columns, values, s, i, slot, start)
            ts, lost_s = accumulate(ts, t, s[start + i])
            tt, lost_t = accumulate(tt, t, t)
            bad = bad or failed or lost_s or lost_t
        omega, failed = ratio(ts, tt)
        bad = bad or failed or omega == 0
        if not bad:
            for i in range(n):
                value, lost = accumulate(x[at(x, start + i)], omega, s[start + i])
                x[at(x, start + i)] = value
                bad = bad or lost
        return omega, bad

    @ti.func
    def publish(x: ti.template(), residual: ti.template(), status: ti.template(), iterations: ti.template(),
                slot, n, steps, code):
        start = slot * order
        # Never leave a previous component live after a successful shrink.
        for i in range(order):
            if code >= 2 or i >= n:
                x[at(x, start + i)] = dtype(0.0)
                residual[at(residual, start + i)] = dtype(0.0)
        status[slot] = code
        iterations[slot] = steps

    @ti.func
    def iterate(
        offsets: ti.template(), columns: ti.template(), values: ti.template(), b: ti.template(),
        x: ti.template(), residual: ti.template(), w: ti.template(), limit: ti.template(),
        status: ti.template(), iterations: ti.template(), state: ti.template(), initial: ti.template(),
        upstream: ti.template(), slot, n, p: ti.template(), block_status: ti.template(),
    ):
        start = slot * order
        work = 4 * start
        code, tol = setup(offsets, columns, values, b, x, w, limit, state, initial, upstream, slot, n, p, block_status)
        steps = 0
        previous = dtype(0.0)
        alpha = dtype(0.0)
        omega = dtype(0.0)
        while code == 0:
            size, bad = evaluate(offsets, columns, values, b, x, residual, slot, n)
            if bad:
                code = 3
                break
            if size <= tol:
                break
            if steps >= limit[slot]:
                code = 1
                break

            rho, bad_direction = direction(residual, w, p, steps, previous, alpha, omega, start, n)
            if bad_direction:
                code = 3
                break
            alpha, failed = project(offsets, columns, values, w, rho, slot, n)
            if failed:
                code = 3
                break
            for i in range(n):
                w[work + 3 * n + i] = x[at(x, start + i)]
                value, lost = accumulate(x[at(x, start + i)], alpha, w[work + i])
                x[at(x, start + i)] = value
                if lost:
                    code = 3
            if code != 0:
                break

            if ti.static(bicg):
                # The alpha update can solve the system. Check the stored
                # intermediate before attempting omega with a zero divisor.
                middle, invalid_s = evaluate(offsets, columns, values, b, x, residual, slot, n)
                if invalid_s:
                    code = 3
                    break
                if middle <= tol:
                    steps += 1
                    break
                omega, broken = stabilize(offsets, columns, values, residual, x, slot, n)
                if broken:
                    code = 3
                    break
            previous = rho
            steps += 1
            changed = False
            for i in range(n):
                if x[at(x, start + i)] != w[work + 3 * n + i]:
                    changed = True
            if not changed:
                code = 3
        publish(x, residual, status, iterations, slot, n, steps, code)

    @ti.func
    def iterate_subspace(
        offsets: ti.template(), columns: ti.template(), values: ti.template(), b: ti.template(),
        x: ti.template(), residual: ti.template(), w: ti.template(), limit: ti.template(),
        status: ti.template(), iterations: ti.template(), state: ti.template(), initial: ti.template(),
        upstream: ti.template(), slot, n, p: ti.template(), block_status: ti.template(),
    ):
        code, tol = setup(offsets, columns, values, b, x, w, limit, state, initial, upstream, slot, n, p, block_status)
        steps = 0
        if ti.static(scaled):
            # Check before accepting even an exact seed. Ignore inactive tails.
            if code == 0:
                for i in range(n):
                    value = p[slot * order + i]
                    if invalid(value) or value <= 0:
                        code = 2
        if code == 0:
            steps, code = subspace(offsets, columns, values, b, x, residual, w, limit[slot], tol, slot, n, p)
            # Only remap an actual recurrence breakdown. setup returns 6 for
            # a disabled batch slot before the iteration has run.
            if ti.static(batched):
                if code == 6:
                    code = 7
        publish(x, residual, status, iterations, slot, n, steps, code)

    # Keep the original signatures and binding lists for existing plans.
    run = iterate_subspace if subspace is not None else iterate
    if width:
        dense = ti.types.ndarray(dtype, 3 if batched else 2)
        count = (options.slots or 1) * width

        @ti.kernel
        def solve_columns(
            offsets: index, columns: index, values: vector, b: dense, x: dense, residual: dense,
            w: vector, limit: index, status: index, iterations: index, state: index, initial: dense,
            upstream: index, orders: index,
        ):
            for lane in range(count):
                n = order
                if ti.static(batched):
                    n = orders[lane // width]
                run(
                    offsets, columns, values, b, x, residual, w, limit, status, iterations,
                    state, initial, upstream, lane, n, b, state,
                )

        return solve_columns

    if blocked:
        matrix = ti.types.ndarray(dtype, 3)

        @ti.kernel
        def blocked_single(
            offsets: index, columns: index, values: vector, b: vector, x: vector, residual: vector,
            w: vector, limit: index, status: index, iterations: index, state: index, initial: vector,
            upstream: index, p: matrix, block_status: index,
        ):
            for slot in range(1):
                run(
                    offsets, columns, values, b, x, residual, w, limit, status, iterations,
                    state, initial, upstream, slot, order, p, block_status,
                )

        @ti.kernel
        def blocked_batch(
            offsets: index, columns: index, values: vector, b: vector, x: vector, residual: vector,
            w: vector, limit: index, status: index, iterations: index, state: index, initial: vector,
            upstream: index, orders: index, p: matrix, block_status: index,
        ):
            for slot in range(options.slots):
                run(
                    offsets, columns, values, b, x, residual, w, limit, status, iterations,
                    state, initial, upstream, slot, orders[slot], p, block_status,
                )

        return blocked_batch if batched else blocked_single

    if scaled:
        @ti.kernel
        def scaled_single(
            offsets: index, columns: index, values: vector, b: vector, x: vector, residual: vector,
            w: vector, limit: index, status: index, iterations: index, state: index, initial: vector,
            upstream: index, p: vector,
        ):
            for slot in range(1):
                iterate_subspace(
                    offsets, columns, values, b, x, residual, w, limit, status, iterations,
                    state, initial, upstream, slot, order, p, state,
                )

        @ti.kernel
        def scaled_batch(
            offsets: index, columns: index, values: vector, b: vector, x: vector, residual: vector,
            w: vector, limit: index, status: index, iterations: index, state: index, initial: vector,
            upstream: index, orders: index, p: vector,
        ):
            for slot in range(options.slots):
                iterate_subspace(
                    offsets, columns, values, b, x, residual, w, limit, status, iterations,
                    state, initial, upstream, slot, orders[slot], p, state,
                )

        return scaled_batch if batched else scaled_single

    @ti.kernel
    def solve(
        offsets: index, columns: index, values: vector, b: vector, x: vector, residual: vector,
        w: vector, limit: index, status: index, iterations: index, state: index, initial: vector, upstream: index,
    ):
        for slot in range(1):
            run(
                offsets, columns, values, b, x, residual, w, limit, status, iterations,
                state, initial, upstream, slot, order, b, state,
            )

    @ti.kernel
    def solve_batch(
        offsets: index, columns: index, values: vector, b: vector, x: vector, residual: vector,
        w: vector, limit: index, status: index, iterations: index, state: index, initial: vector, upstream: index,
        orders: index,
    ):
        for slot in range(options.slots):
            run(
                offsets, columns, values, b, x, residual, w, limit, status, iterations,
                state, initial, upstream, slot, orders[slot], b, state,
            )

    return solve_batch if batched else solve
