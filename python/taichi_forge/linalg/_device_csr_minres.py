"""Unpreconditioned MINRES for a single real symmetric device CSR system."""

import taichi_forge as ti


def minres_iteration(dtype, n, arithmetic):
    _, _, product, add, ratio, norm, accumulate, row, evaluate = arithmetic

    @ti.func
    def rotation(a, b):
        # b is a nonnegative Lanczos norm. Scale before squaring.
        scale = ti.max(ti.abs(a), b)
        c, s, gamma = dtype(0.0), dtype(0.0), dtype(0.0)
        code = 0
        if scale == 0:
            code = 6
        else:
            small, bad = ratio(ti.min(ti.abs(a), b), scale)
            sq, lost = product(small, small)
            gamma, failed = product(scale, ti.sqrt(dtype(1.0) + sq))
            c, bad_c = ratio(a, gamma)
            s, bad_s = ratio(b, gamma)
            if bad or lost or failed or bad_c or bad_s:
                code = 3
        return c, s, gamma, code

    @ti.func
    def lanczos(offsets: ti.template(), columns: ti.template(), values: ti.template(),
                w: ti.template(), beta):
        # Normalize only after the true residual and budget checks. The second
        # vector can be overwritten one component at a time after its last use.
        bad = False
        for i in range(n):
            v, failed = ratio(w[i], beta)
            w[i] = v
            bad = bad or failed
        alpha = dtype(0.0)
        for i in range(n):
            av, failed = row(offsets, columns, values, w, i, 0, 0)
            y, lost = accumulate(av, -beta, w[n + i])
            w[n + i] = y
            alpha, overflow = accumulate(alpha, w[i], y)
            bad = bad or failed or lost or overflow
        for i in range(n):
            y, failed = accumulate(w[n + i], -alpha, w[i])
            w[n + i] = y
            bad = bad or failed
        next_beta, failed = norm(w, n, n)
        return alpha, next_beta, bad or failed

    @ti.func
    def update(w: ti.template(), x: ti.template(), eps, delta, gamma, phi):
        bad = False
        for i in range(n):
            # The other two vectors are the two preceding solution directions.
            z, lost = accumulate(w[i], -eps, w[2 * n + i])
            y, failed = accumulate(z, -delta, w[3 * n + i])
            d, bad_d = ratio(y, gamma)
            value, bad_x = accumulate(x[i], phi, d)
            bad = bad or lost or failed or bad_d or bad_x
            x[i] = value
            w[2 * n + i] = w[3 * n + i]
            w[3 * n + i] = d
            current = w[i]
            w[i] = w[n + i]
            w[n + i] = current
        return bad

    @ti.func
    def run(offsets: ti.template(), columns: ti.template(), values: ti.template(),
            b: ti.template(), x: ti.template(), residual: ti.template(), w: ti.template(), limit, tol):
        steps, code = 0, 0
        beta = dtype(0.0)
        c, s = dtype(-1.0), dtype(0.0)
        dbar, eps, tail = dtype(0.0), dtype(0.0), dtype(0.0)
        while code == 0:
            size, bad = evaluate(offsets, columns, values, b, x, residual, 0, n)
            if bad:
                code = 3
                break
            if size <= tol:
                break
            if steps >= limit:
                code = 1
                break
            if steps == 0:
                beta = size
                tail = size
                for i in range(n):
                    w[i] = residual[i]
                    w[n + i] = dtype(0.0)
                    w[2 * n + i] = dtype(0.0)
                    w[3 * n + i] = dtype(0.0)
            elif beta == 0 or tail == 0:
                code = 6
                break

            alpha, next_beta, failed = lanczos(offsets, columns, values, w, beta)
            if failed:
                code = 3
                break
            # Apply the previous reflection to the new tridiagonal column.
            cd, err1 = product(c, dbar)
            sd, err2 = product(s, dbar)
            delta, err3 = accumulate(cd, s, alpha)
            diagonal, err4 = accumulate(sd, -c, alpha)
            next_eps, err5 = product(s, next_beta)
            dbar, err6 = product(-c, next_beta)
            if err1 or err2 or err3 or err4 or err5 or err6:
                code = 3
                break
            c, s, gamma, code = rotation(diagonal, next_beta)
            if code != 0:
                break
            phi, err1 = product(c, tail)
            tail, err2 = product(s, tail)
            if err1 or err2:
                code = 3
                break
            # A zero phi is a legitimate step. Keep the direction and continue.
            if update(w, x, eps, delta, gamma, phi):
                code = 3
                break
            eps = next_eps
            beta = next_beta
            steps += 1
        return steps, code

    return run
