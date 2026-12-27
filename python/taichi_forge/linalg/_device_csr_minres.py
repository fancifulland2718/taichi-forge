"""Symmetrically scaled or identity MINRES for real symmetric device CSR slots."""

import taichi_forge as ti


def minres_iteration(dtype, order, arithmetic, scaled, blocked, triangular):
    stride = 5 if blocked else 4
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
                w: ti.template(), p: ti.template(), scratch: ti.template(), beta, slot, n, work):
        # Normalize only after the true residual and budget checks. The second
        # vector can be overwritten one component at a time after its last use.
        bad = False
        for i in range(n):
            v, failed = ratio(w[work + i], beta)
            w[work + i] = v
            bad = bad or failed
        # Reuse the checked residual until the next original-system test.
        start = slot * order
        if ti.static(blocked):
            # Apply L^-1 K L^-T. K needs all of the right solve at once.
            lost = triangular(p, w, scratch, work, start, slot, n, True)
            bad = bad or lost
            for i in range(n):
                kv, error = row(offsets, columns, values, scratch, i, slot, start)
                w[work + 4 * order + i] = kv
                bad = bad or error
            lost = triangular(p, w, w, work + 4 * order, work + 4 * order, slot, n, False)
            bad = bad or lost
        elif ti.static(scaled):
            for i in range(n):
                v, lost = product(ti.sqrt(p[start + i]), w[work + i])
                scratch[start + i] = v
                bad = bad or lost
        alpha = dtype(0.0)
        for i in range(n):
            av, failed = dtype(0.0), False
            if ti.static(blocked):
                av = w[work + 4 * order + i]
            elif ti.static(scaled):
                kv, error = row(offsets, columns, values, scratch, i, slot, start)
                av, failed = product(ti.sqrt(p[start + i]), kv)
                bad = bad or error
            else:
                av, failed = row(offsets, columns, values, w, i, slot, work)
            y, lost = accumulate(av, -beta, w[work + n + i])
            w[work + n + i] = y
            alpha, overflow = accumulate(alpha, w[work + i], y)
            bad = bad or failed or lost or overflow
        for i in range(n):
            y, failed = accumulate(w[work + n + i], -alpha, w[work + i])
            w[work + n + i] = y
            bad = bad or failed
        next_beta, failed = norm(w, work + n, n)
        return alpha, next_beta, bad or failed

    @ti.func
    def update(w: ti.template(), x: ti.template(), p: ti.template(), eps, delta, gamma, phi, start, n, work):
        bad = False
        for i in range(n):
            # The other two vectors are the two preceding solution directions.
            z, lost = accumulate(w[work + i], -eps, w[work + 2 * n + i])
            y, failed = accumulate(z, -delta, w[work + 3 * n + i])
            d, bad_d = ratio(y, gamma)
            # Keep both recurrence directions in the symmetric coordinates.
            direction = d
            if ti.static(scaled):
                direction, lost_scale = product(ti.sqrt(p[start + i]), d)
                bad = bad or lost_scale
            bad = bad or lost or failed or bad_d
            if ti.static(not blocked):
                value, bad_x = accumulate(x[start + i], phi, direction)
                bad = bad or bad_x
                x[start + i] = value
            w[work + 2 * n + i] = w[work + 3 * n + i]
            w[work + 3 * n + i] = d
            current = w[work + i]
            w[work + i] = w[work + n + i]
            w[work + n + i] = current
        if ti.static(blocked):
            # Only transform the increment. The seed and stored x stay in original coordinates.
            lost = triangular(p, w, w, work + 3 * n, work + 4 * order, start // order, n, True)
            bad = bad or lost
            for i in range(n):
                value, bad_x = accumulate(x[start + i], phi, w[work + 4 * order + i])
                x[start + i] = value
                bad = bad or bad_x
        return bad

    @ti.func
    def run(offsets: ti.template(), columns: ti.template(), values: ti.template(),
            b: ti.template(), x: ti.template(), residual: ti.template(), w: ti.template(), limit, tol, slot, n,
            p: ti.template()):
        start = slot * order
        work = stride * start
        steps, code = 0, 0
        beta = dtype(0.0)
        c, s = dtype(-1.0), dtype(0.0)
        dbar, eps, tail = dtype(0.0), dtype(0.0), dtype(0.0)
        while code == 0:
            size, bad = evaluate(offsets, columns, values, b, x, residual, slot, n)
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
                for i in range(n):
                    v = residual[start + i]
                    if ti.static(scaled):
                        v, lost = product(ti.sqrt(p[start + i]), v)
                        bad = bad or lost
                    w[work + i] = v
                    w[work + n + i] = dtype(0.0)
                    w[work + 2 * n + i] = dtype(0.0)
                    w[work + 3 * n + i] = dtype(0.0)
                if ti.static(blocked):
                    bad = triangular(p, w, w, work, work, slot, n, False)
                if ti.static(scaled or blocked):
                    beta, failed = norm(w, work, n)
                    if bad or failed or beta == 0:
                        code = 3
                        break
                tail = beta
            elif beta == 0 or tail == 0:
                code = 6
                break

            alpha, next_beta, failed = lanczos(offsets, columns, values, w, p, residual, beta, slot, n, work)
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
            if update(w, x, p, eps, delta, gamma, phi, start, n, work):
                code = 3
                break
            eps = next_eps
            beta = next_beta
            steps += 1
        return steps, code

    return run
