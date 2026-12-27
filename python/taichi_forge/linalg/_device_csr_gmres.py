"""Restarted GMRES for bounded device CSR systems, one worker per slot."""

import taichi_forge as ti


def workspace_size(order, restart):
    if not restart:
        return 4 * order
    r = min(order, restart)
    # r+1 Arnoldi vectors, cycle seed, triangular factor (column-major),
    # cosines, sines, solution coefficients and rotated RHS.
    return (r + 2) * order + r * r + 4 * r + 1


def gmres_iteration(options, arithmetic, inverse, at):
    lanes = options.rhs_columns or 1
    blocked = options.block_width > 0
    dtype, order, capacity = options.dtype, options.order, options.capacity
    scaled = options.preconditioner == "inverse_diagonal"
    width = min(order, options.restart)
    stride = workspace_size(order, width)
    _, invalid, product, add, ratio, norm, accumulate, row, _ = arithmetic

    @ti.func
    def apply(offsets: ti.template(), columns: ti.template(), values: ti.template(),
              src: ti.template(), dst: ti.template(), first, target, slot, n):
        # Source and destination may be distinct slices of the same basis.
        bad = False
        if ti.static(options.transpose):
            for i in range(n):
                dst[at(dst, target + i)] = dtype(0.0)
            for i in range(n):
                r = (slot // lanes) * (order + 1) + i
                for k in range(offsets[r], offsets[r + 1]):
                    e = (slot // lanes) * capacity + k
                    j = target + columns[e]
                    value, lost = accumulate(dst[at(dst, j)], values[e], src[at(src, first + i)])
                    dst[at(dst, j)] = value
                    bad = bad or lost
        else:
            for i in range(n):
                value, lost = row(offsets, columns, values, src, i, slot, first)
                dst[at(dst, target + i)] = value
                bad = bad or lost
        return bad

    @ti.func
    def orthogonalize(w: ti.template(), base, col, j, n):
        # Two passes of modified Gram-Schmidt. The new basis vector also
        # serves as the temporary product. No full transpose is required.
        target = base + (j + 1) * order
        bad = False
        for k in range(j + 1):
            w[col + k] = dtype(0.0)
        for sweep in range(2):
            for k in range(j + 1):
                first = base + k * order
                dot = dtype(0.0)
                for i in range(n):
                    dot += w[target + i] * w[first + i]
                value, lost = add(w[col + k], dot)
                w[col + k] = value
                bad = bad or invalid(dot) or lost
                for i in range(n):
                    v = w[target + i] - dot * w[first + i]
                    w[target + i] = v
                    bad = bad or invalid(v)
        length, failed = norm(w, target, n)
        return length, bad or failed

    @ti.func
    def rotate(w: ti.template(), col, cs, sn, g, j, length):
        # Eliminate the subdiagonal without squaring unscaled inputs.
        code = 0
        for i in range(j):
            a, b = w[col + i], w[col + i + 1]
            u = w[cs + i] * a + w[sn + i] * b
            v = w[cs + i] * b - w[sn + i] * a
            if invalid(u) or invalid(v):
                code = 3
            w[col + i], w[col + i + 1] = u, v
        diagonal = w[col + j]
        scale = ti.max(ti.abs(diagonal), length)
        if code == 0:
            if scale == 0:
                code = 6
            else:
                a, b = diagonal / scale, length / scale
                gamma = scale * ti.sqrt(a * a + b * b)
                c, bad_c = ratio(diagonal, gamma)
                s, bad_s = ratio(length, gamma)
                u, lost_u = product(c, w[g + j])
                v, lost_v = product(-s, w[g + j])
                if invalid(gamma) or bad_c or bad_s or lost_u or lost_v:
                    code = 3
                w[col + j] = gamma
                w[cs + j], w[sn + j] = c, s
                w[g + j], w[g + j + 1] = u, v
        return code

    @ti.func
    def candidate(w: ti.template(), x: ti.template(), p: ti.template(), base, seed, upper, y, g, start, j, n):
        # Solve the current triangular problem, preserving g for the next
        # rotation. Rebuild from the cycle seed, not the last trial iterate.
        bad = False
        for k in range(j + 1):
            i = j - k
            rhs = w[g + i]
            for l in range(i + 1, j + 1):
                rhs, lost = accumulate(rhs, -w[upper + l * width + i], w[y + l])
                bad = bad or lost
            v, failed = ratio(rhs, w[upper + i * width + i])
            w[y + i] = v
            bad = bad or failed
        changed = False
        for i in range(n):
            value = dtype(0.0) if ti.static(blocked) else w[seed + i]
            for k in range(j + 1):
                v = w[base + k * order + i]
                if ti.static(scaled):
                    v, failed = product(p[start + i], v)
                    bad = bad or failed
                value, lost = accumulate(value, w[y + k], v)
                bad = bad or lost
            x[at(x, start + i)] = value
            if ti.static(not blocked):
                changed = changed or value != w[seed + i]
        if ti.static(blocked):
            # x temporarily holds V y. Apply P once to the whole increment.
            lost = inverse(p, x, x, start, start, start // order, n)
            bad = bad or lost
            for i in range(n):
                value, failed = add(w[seed + i], x[at(x, start + i)])
                x[at(x, start + i)] = value
                changed = changed or value != w[seed + i]
                bad = bad or failed
        return bad, changed

    @ti.func
    def run(offsets: ti.template(), columns: ti.template(), values: ti.template(),
            b: ti.template(), x: ti.template(), residual: ti.template(), w: ti.template(), limit, tol, slot, n,
            p: ti.template()):
        start = slot * order
        base = slot * stride
        seed = base + (width + 1) * order
        upper = seed + order
        cs = upper + width * width
        sn = cs + width
        y = sn + width
        g = y + width
        cycle = ti.min(n, width)
        steps, code, j = 0, 0, 0
        length = dtype(0.0)
        changed = False
        while code == 0:
            # This is the only convergence test. It also checks the seed
            # before a zero budget and the last iterate of a partial cycle.
            bad = apply(offsets, columns, values, x, residual, start, start, slot, n)
            for i in range(n):
                v, lost = add(b[at(b, start + i)], -residual[at(residual, start + i)])
                residual[at(residual, start + i)] = v
                bad = bad or lost
            beta, failed = norm(residual, start, n)
            if bad or failed:
                code = 3
                break
            if beta <= tol:
                break
            if steps >= limit:
                code = 1
                break
            if j > 0 and (length == 0 or (j == cycle and not changed)):
                code = 6
                break
            if j == cycle:
                j = 0
            first = base + j * order
            for i in range(n):
                if j == 0:
                    w[seed + i] = x[at(x, start + i)]
                    w[first + i] = residual[at(residual, start + i)]
                v, lost = ratio(w[first + i], beta if j == 0 else length)
                w[first + i] = v
                bad = bad or lost
            if j == 0:
                w[g] = beta
            if bad:
                code = 3
                break
            if ti.static(blocked):
                bad = inverse(p, w, residual, first, start, slot, n)
                failed = apply(offsets, columns, values, residual, w, start, first + order, slot, n)
            elif ti.static(scaled):
                # Right preconditioning in both directions. Reuse residual
                # for P v only after checking the original equation.
                for i in range(n):
                    v, lost = product(p[start + i], w[first + i])
                    residual[at(residual, start + i)] = v
                    bad = bad or lost
                failed = apply(offsets, columns, values, residual, w, start, first + order, slot, n)
            else:
                failed = apply(offsets, columns, values, w, w, first, first + order, slot, n)
            if bad or failed:
                code = 3
                break
            col = upper + j * width
            length, failed = orthogonalize(w, base, col, j, n)
            if failed:
                code = 3
                break
            code = rotate(w, col, cs, sn, g, j, length)
            if code != 0:
                break
            # A zero update inside an unfinished cycle is legitimate.
            bad, changed = candidate(w, x, p, base, seed, upper, y, g, start, j, n)
            if bad:
                code = 3
                break
            steps += 1
            j += 1
        return steps, code

    return run
