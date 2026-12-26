"""Sequential device Krylov iterations for bounded, fully stored CSR systems."""

from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._operations._device_sparse import sparse_float_checks
from taichi_forge.linalg._device_csr_matvec import _csr_index_check


def _arithmetic(dtype, n):
    nonfinite, _ = sparse_float_checks(dtype)
    bits = ti.i64 if dtype == ti.f64 else ti.i32
    mask = 0x7FFFFFFFFFFFFFFF if dtype == ti.f64 else 0x7FFFFFFF
    normal = 0x0010000000000000 if dtype == ti.f64 else 0x00800000

    @ti.func
    def invalid(a):
        # Reject subnormal operands consistently, including on FTZ devices.
        magnitude = ti.bit_cast(a, bits) & bits(mask)
        return nonfinite(a) or (magnitude != bits(0) and magnitude < bits(normal))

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
    def norm(v: ti.template()):
        # Rescale before squaring. A nonzero vector must never acquire a
        # zero norm by squaring small entries in the storage precision.
        scale = dtype(0.0)
        bad = False
        for j in range(n):
            bad = bad or invalid(v[j])
            scale = ti.max(scale, ti.abs(v[j]))
        result = dtype(0.0)
        if scale > 0 and not bad:
            total = dtype(0.0)
            for j in range(n):
                z, failed = ratio(v[j], scale)
                squared, lost = product(z, z)
                total += squared
                bad = bad or failed or lost
            result = scale * ti.sqrt(total)
            bad = bad or invalid(result) or result <= 0
        return result, bad

    @ti.func
    def accumulate(acc, a, b):
        p, lost = product(a, b)
        value, failed = add(acc, p)
        return value, lost or failed

    @ti.func
    def row(
        offsets: ti.template(), columns: ti.template(), values: ti.template(),
        v: ti.template(), i: ti.i32,
    ):
        acc = dtype(0.0)
        bad = False
        for j in range(offsets[i], offsets[i + 1]):
            acc, failed = accumulate(acc, values[j], v[columns[j]])
            bad = bad or failed
        return acc, bad

    @ti.func
    def evaluate(
        offsets: ti.template(), columns: ti.template(), values: ti.template(),
        b: ti.template(), x: ti.template(), residual: ti.template(),
    ):
        bad = False
        for i in range(n):
            ax, failed = row(offsets, columns, values, x, i)
            r, lost = add(b[i], -ax)
            residual[i] = r
            bad = bad or failed or lost
        size, failed = norm(residual)
        return size, bad or failed

    return nonfinite, invalid, product, add, ratio, norm, accumulate, row, evaluate


@lru_cache(maxsize=128)
def solve_kernel(options):
    n, dtype = options.order, options.dtype
    bicg = options.method == "bicgstab"
    jacobi = options.preconditioner == "jacobi"
    index_error = _csr_index_check(n, n, options.capacity)
    nonfinite, invalid, product, add, ratio, norm, accumulate, row, evaluate = _arithmetic(dtype, n)
    index = ti.types.ndarray(ti.i32, 1)
    vector = ti.types.ndarray(dtype, 1)

    @ti.func
    def setup(
        offsets: ti.template(), columns: ti.template(), values: ti.template(), b: ti.template(),
        x: ti.template(), w: ti.template(), limit: ti.template(), state: ti.template(),
        initial: ti.template(), upstream: ti.template(),
    ):
        prior = 0
        if ti.static(options.chained):
            prior = upstream[0]
        error = index_error(offsets, columns, state, prior)
        code = 0
        if error == 5:
            code = 5
        elif error == 1:
            code = 4
        elif error != 0 or limit[0] < 0:
            code = 2
        else:
            for j in range(ti.device_extent_count(state)):
                if nonfinite(values[j]):
                    code = 2
                elif invalid(values[j]) and code == 0:
                    code = 3
            for i in range(n):
                seed = dtype(0.0)
                if ti.static(options.warm):
                    seed = initial[i]
                x[i] = seed
                if nonfinite(b[i]) or nonfinite(seed):
                    code = 2
                elif (invalid(b[i]) or invalid(seed)) and code == 0:
                    code = 3
        if ti.static(jacobi):
            if code == 0:
                for i in range(n):
                    diagonal = dtype(0.0)
                    for j in range(offsets[i], offsets[i + 1]):
                        if columns[j] == i:
                            diagonal, failed = add(diagonal, values[j])
                            if failed:
                                code = 3
                    if diagonal <= 0:
                        code = 3
                    w[2 * n + i] = diagonal
        tol = dtype(options.atol)
        if ti.static(options.rtol > 0):
            if code == 0:
                size, bad = norm(b)
                relative, lost = product(dtype(options.rtol), size)
                if bad or lost:
                    code = 3
                tol = ti.max(tol, relative)
        return code, tol

    # w holds p, A*p, the diagonal or fixed BiCGSTAB shadow, and the
    # previous iterate. No row is read until the complete prefix passes.
    @ti.func
    def direction(r: ti.template(), w: ti.template(), steps, previous, alpha, omega):
        rho = dtype(0.0)
        bad = False
        for i in range(n):
            z = r[i]
            if ti.static(jacobi):
                z, lost = ratio(r[i], w[2 * n + i])
                bad = bad or lost
            if ti.static(bicg):
                if steps == 0:
                    w[2 * n + i] = r[i]
                z = w[2 * n + i]
            else:
                w[n + i] = z
            rho, failed = accumulate(rho, r[i], z)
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
            p = r[i]
            if ti.static(not bicg):
                p = w[n + i]
            if steps > 0:
                old = w[i]
                if ti.static(bicg):
                    old, lost = accumulate(old, -omega, w[n + i])
                    bad = bad or lost
                p, failed = accumulate(p, beta, old)
                bad = bad or failed
            w[i] = p
        return rho, bad

    @ti.func
    def project(offsets: ti.template(), columns: ti.template(), values: ti.template(), w: ti.template(), rho):
        denom = dtype(0.0)
        bad = False
        for i in range(n):
            v, failed = row(offsets, columns, values, w, i)
            w[n + i] = v
            left = w[i]
            if ti.static(bicg):
                left = w[2 * n + i]
            denom, lost = accumulate(denom, left, v)
            bad = bad or failed or lost
        if ti.static(not bicg):
            bad = bad or denom <= 0
        alpha, failed = ratio(rho, denom)
        return alpha, bad or failed

    @ti.func
    def stabilize(
        offsets: ti.template(), columns: ti.template(), values: ti.template(),
        s: ti.template(), x: ti.template(),
    ):
        # t = A*s is consumed row by row. Keep the direction and A*p for beta.
        ts = dtype(0.0)
        tt = dtype(0.0)
        bad = False
        for i in range(n):
            t, failed = row(offsets, columns, values, s, i)
            ts, lost_s = accumulate(ts, t, s[i])
            tt, lost_t = accumulate(tt, t, t)
            bad = bad or failed or lost_s or lost_t
        omega, failed = ratio(ts, tt)
        bad = bad or failed or omega == 0
        if not bad:
            for i in range(n):
                value, lost = accumulate(x[i], omega, s[i])
                x[i] = value
                bad = bad or lost
        return omega, bad

    @ti.kernel
    def solve(
        offsets: index, columns: index, values: vector, b: vector, x: vector, residual: vector,
        w: vector, limit: index, status: index, iterations: index, state: index, initial: vector, upstream: index,
    ):
        for writer in range(1):
            code, tol = setup(offsets, columns, values, b, x, w, limit, state, initial, upstream)
            steps = 0
            previous = dtype(0.0)
            alpha = dtype(0.0)
            omega = dtype(0.0)
            while code == 0:
                size, bad = evaluate(offsets, columns, values, b, x, residual)
                if bad:
                    code = 3
                    break
                if size <= tol:
                    break
                if steps >= limit[0]:
                    code = 1
                    break

                rho, bad_direction = direction(residual, w, steps, previous, alpha, omega)
                if bad_direction:
                    code = 3
                    break
                alpha, failed = project(offsets, columns, values, w, rho)
                if failed:
                    code = 3
                    break
                for i in range(n):
                    w[3 * n + i] = x[i]
                    value, lost = accumulate(x[i], alpha, w[i])
                    x[i] = value
                    if lost:
                        code = 3
                if code != 0:
                    break

                if ti.static(bicg):
                    # The alpha update can solve the system. Check the stored
                    # intermediate before attempting omega with a zero divisor.
                    middle, invalid_s = evaluate(offsets, columns, values, b, x, residual)
                    if invalid_s:
                        code = 3
                        break
                    if middle <= tol:
                        steps += 1
                        break
                    omega, broken = stabilize(offsets, columns, values, residual, x)
                    if broken:
                        code = 3
                        break
                previous = rho
                steps += 1
                changed = False
                for i in range(n):
                    if x[i] != w[3 * n + i]:
                        changed = True
                if not changed:
                    code = 3

            if code >= 2:
                for i in range(n):
                    x[i] = dtype(0.0)
                    residual[i] = dtype(0.0)
            status[0] = code
            iterations[0] = steps

    return solve
