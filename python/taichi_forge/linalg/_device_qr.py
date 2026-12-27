"""Compact Householder QR, orthogonal transforms and full-column-rank least squares."""

from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._operations._device_sparse import sparse_float_checks
from taichi_forge.linalg._device_dense_factor import check_factor_storage, check_matrix_sizes, matrix_index


def _check(arrays):
    dtype = check_factor_storage(arrays, "QR")
    shape = arrays["factor"].shape
    if len(shape) not in (2, 3) or shape[-2] < shape[-1]:
        raise ValueError("factor must have shape (M,N) or (P,M,N) with M >= N")
    m, n = shape[-2:]
    batch = shape[:-2]
    if arrays["tau"].shape != (*batch, n):
        raise ValueError("tau must have one coefficient per column and system")
    for name in ("factor_status", "status"):
        if name in arrays and arrays[name].shape != (batch or (1,)):
            raise ValueError(f"{name} must have one element per system")
    if "a" in arrays and arrays["a"].shape != shape:
        raise ValueError("a and factor must have the same shape")
    if "rhs" in arrays:
        rhs = arrays["rhs"].shape
        if rhs[:-1] != (*batch, m):
            raise ValueError("rhs must have shape (M,R) or (P,M,R) matching the factor")
        rows = m
        if "workspace" in arrays:
            if arrays["workspace"].shape != rhs:
                raise ValueError("workspace must have the same shape as rhs")
            rows = n
        if arrays["out"].shape != (*batch, rows, rhs[-1]):
            raise ValueError("out must match the operation's row count, batch and RHS columns")
    check_matrix_sizes(8 if dtype == ti.f64 else 4, *(buf.shape for buf in arrays.values()))
    return dtype, batch[0] if batch else 1, m, n, bool(batch)


def prepare_qr_factor(a, factor, tau, factor_status):
    arrays = dict(a=a, factor=factor, tau=tau, factor_status=factor_status)
    return _factor_kernel(*_check(arrays)), arrays


def prepare_qr_apply(factor, tau, factor_status, rhs, out, status, transpose):
    if not isinstance(transpose, bool):
        raise TypeError("transpose must be bool")
    arrays = dict(factor=factor, tau=tau, factor_status=factor_status, rhs=rhs, out=out, status=status)
    return _use_kernel(*_check(arrays), rhs.shape[-1], transpose, False), arrays


def prepare_qr_solve(factor, tau, factor_status, rhs, out, workspace, status):
    arrays = dict(factor=factor, tau=tau, factor_status=factor_status, rhs=rhs, out=out, workspace=workspace,
                  status=status)
    return _use_kernel(*_check(arrays), rhs.shape[-1], True, True), arrays


def _helpers(dtype, m, batched):
    at = matrix_index(batched)
    nonfinite, flushed = sparse_float_checks(dtype)
    bits = ti.i64 if dtype == ti.f64 else ti.i32
    normal = 0x0010000000000000 if dtype == ti.f64 else 0x00800000
    eps = 2.0 ** (-52 if dtype == ti.f64 else -23)
    cutoff = min(0.5, m * eps)
    # A GPU can flush the reciprocal of a large normal denominator to zero.
    # Bound scales at 2**125 / 2**1021. Scaled magnitudes stay below eight.
    ceiling = 0x7FC0000000000000 if dtype == ti.f64 else 0x7E000000

    @ti.func
    def bounded(scale):
        return ti.min(scale, ti.bit_cast(bits(ceiling), dtype))

    @ti.func
    def divide(x, d):
        if ti.abs(d) > ti.bit_cast(bits(ceiling), dtype):
            d = d * dtype(0.125)
            x = x * dtype(0.125)
        return x / d

    @ti.func
    def pos(p, k):
        if ti.static(batched):
            return ti.Vector([p, k])
        else:
            return ti.Vector([k])

    @ti.func
    def invalid(x):
        return nonfinite(x) or flushed(x)

    @ti.func
    def diagonal_code(f: ti.template(), p, k):
        # Compare to the scale of this R column, including the projections.
        d = ti.abs(f[at(p, k, k)])
        scale = d
        for i in range(k):
            scale = ti.max(scale, ti.abs(f[at(p, i, k)]))
        code = 0
        if invalid(d):
            code = -1
        elif d == 0:
            code = k + 1
        elif ti.bit_cast(d, bits) < bits(normal):
            code = -1
        elif d <= dtype(cutoff) * scale:
            code = k + 1
        return code

    @ti.func
    def reflect(f: ti.template(), t, dst: ti.template(), p, k, j):
        # H = I - t v v.T, v[k] = 1. Scale the target before forming t v.T x.
        bad = False
        if t != 0:
            scale = dtype(0.0)
            for i in range(k, m):
                scale = ti.max(scale, ti.abs(dst[at(p, i, j)]))
            scale = bounded(scale)
            if scale != 0:
                head = dst[at(p, k, j)] / scale
                dot = head
                for i in range(k + 1, m):
                    dot += f[at(p, i, k)] * (dst[at(p, i, j)] / scale)
                delta = t * dot
                value = (head - delta) * scale
                bad = invalid(value)
                dst[at(p, k, j)] = value
                for i in range(k + 1, m):
                    value = (dst[at(p, i, j)] / scale - f[at(p, i, k)] * delta) * scale
                    bad = bad or invalid(value)
                    dst[at(p, i, j)] = value
        return bad

    return at, pos, invalid, diagonal_code, reflect, bounded, divide


@lru_cache(maxsize=128)
def _factor_kernel(dtype, count, m, n, batched):
    matrix = ti.types.ndarray(dtype, 3 if batched else 2)
    coefficients = ti.types.ndarray(dtype, 2 if batched else 1)
    state = ti.types.ndarray(ti.i32, 1)
    at, pos, invalid, diagonal_code, reflect, bounded, _ = _helpers(dtype, m, batched)

    @ti.func
    def generate(f: ti.template(), p, k):
        alpha = f[at(p, k, k)]
        tail = dtype(0.0)
        for i in range(k + 1, m):
            tail = ti.max(tail, ti.abs(f[at(p, i, k)]))
        t = dtype(0.0)
        bad = False
        if tail != 0:
            scale = bounded(ti.max(ti.abs(alpha), tail))
            head = alpha / scale
            square = head * head
            for i in range(k + 1, m):
                z = f[at(p, i, k)] / scale
                square += z * z
            # Opposite signs avoid cancellation. Form the difference in scaled units.
            beta = ti.sqrt(square)
            if alpha >= 0:
                beta = -beta
            t = dtype(1.0) - head / beta
            bad = invalid(t)
            for i in range(k + 1, m):
                v = (f[at(p, i, k)] / scale) / (head - beta)
                bad = bad or invalid(v)
                f[at(p, i, k)] = v
            f[at(p, k, k)] = scale * beta
        return t, bad

    @ti.kernel
    def factorize(a: matrix, factor: matrix, tau: coefficients, factor_status: state):
        for p in range(count):
            code = 0
            for i in range(m):
                for j in range(n):
                    v = a[at(p, i, j)]
                    if invalid(v):
                        code = -1
                    factor[at(p, i, j)] = v
            for k in range(n):
                if code != 0:
                    break
                t, bad = generate(factor, p, k)
                tau[pos(p, k)] = t
                code = diagonal_code(factor, p, k)
                if bad:
                    code = -1
                if code != 0:
                    break
                for j in range(k + 1, n):
                    if reflect(factor, t, factor, p, k, j):
                        code = -1
                        break
            if code != 0:
                for j in range(n):
                    tau[pos(p, j)] = dtype(0.0)
                    for i in range(m):
                        factor[at(p, i, j)] = dtype(0.0)
            factor_status[p] = code

    return factorize


@lru_cache(maxsize=128)
def _use_kernel(dtype, count, m, n, batched, columns, transpose, solve):
    matrix = ti.types.ndarray(dtype, 3 if batched else 2)
    coefficients = ti.types.ndarray(dtype, 2 if batched else 1)
    state = ti.types.ndarray(ti.i32, 1)
    at, pos, invalid, diagonal_code, reflect, _, divide = _helpers(dtype, m, batched)
    tolerance = min(0.25, 16 * m * 2.0 ** (-52 if dtype == ti.f64 else -23))

    @ti.func
    def usable(f: ti.template(), tau: ti.template(), p):
        ok = True
        for k in range(n):
            t = tau[pos(p, k)]
            if invalid(t) or diagonal_code(f, p, k) != 0:
                ok = False
            norm2 = dtype(1.0)
            for i in range(m):
                v = f[at(p, i, k)]
                if invalid(v):
                    ok = False
                if i > k:
                    if ti.abs(v) > 1 or (t == 0 and v != 0):
                        ok = False
                    norm2 += v * v
            if t != 0 and (t < 1 or t > 2 or ti.abs(t * norm2 - dtype(2.0)) > dtype(tolerance)):
                ok = False
        return ok

    @ti.func
    def clear(x: ti.template(), p, rows):
        for i in range(rows):
            for j in range(columns):
                x[at(p, i, j)] = dtype(0.0)

    @ti.func
    def transform(f: ti.template(), tau: ti.template(), prior, rhs: ti.template(), dst: ti.template(), p):
        code = 0
        if prior != 0:
            code = -2
        elif not usable(f, tau, p):
            code = -2
        else:
            for i in range(m):
                for j in range(columns):
                    v = rhs[at(p, i, j)]
                    if invalid(v):
                        code = -1
                    dst[at(p, i, j)] = v
            for step in range(n):
                if code != 0:
                    break
                # Left application of Q.T starts with H_0, Q starts with H_(n-1).
                k = step
                if ti.static(not transpose):
                    k = n - 1 - step
                for j in range(columns):
                    if reflect(f, tau[pos(p, k)], dst, p, k, j):
                        code = -1
                        break
        return code

    if not solve:
        @ti.kernel
        def apply_q(factor: matrix, tau: coefficients, factor_status: state, rhs: matrix, out: matrix, status: state):
            for p in range(count):
                code = transform(factor, tau, factor_status[p], rhs, out, p)
                if code != 0:
                    clear(out, p, m)
                status[p] = code

        return apply_q

    @ti.kernel
    def least_squares(factor: matrix, tau: coefficients, factor_status: state, rhs: matrix,
                      out: matrix, workspace: matrix, status: state):
        for p in range(count):
            code = transform(factor, tau, factor_status[p], rhs, workspace, p)
            for step in range(n):
                if code != 0:
                    break
                i = n - 1 - step
                for c in range(columns):
                    x = workspace[at(p, i, c)]
                    for j in range(i + 1, n):
                        x = x - factor[at(p, i, j)] * out[at(p, j, c)]
                    x = divide(x, factor[at(p, i, i)])
                    if invalid(x):
                        code = -1
                        break
                    out[at(p, i, c)] = x
            if code != 0:
                clear(out, p, n)
                clear(workspace, p, m)
            status[p] = code

    return least_squares


def device_qr_factor(a, factor, tau, factor_status):
    """Factor a full-column-rank real matrix A = Q [R; 0], preserving A.

    Use separate compact scalar ndarrays of one floating dtype (f32 or f64).
    A and factor are (M,N) or (P,M,N), M >= N. The upper triangle stores R.
    Reflector k has implicit leading one at row k, tail below the diagonal,
    and coefficient tau[k] in (N,) or (P,N). Q = H_0 ... H_(N-1).
    The i32 status per system is zero, a one-based deficient column or -1
    for a numerical error. Failure clears the factor and tau for that system.
    """
    kernel, arrays = prepare_qr_factor(a, factor, tau, factor_status)
    kernel(*arrays.values())


def device_qr_apply(factor, tau, factor_status, rhs, out, status, *, transpose=False):
    """Apply Q (or Q.T with transpose=True) on the left to M-row columns.

    Use matching disjoint (M,R) or (P,M,R) arrays for rhs and out. The i32
    status per system is 0 for success, -2 for unusable factors and -1 for
    numerical failure. A failed system gets zeros in every output column.
    """
    kernel, arrays = prepare_qr_apply(factor, tau, factor_status, rhs, out, status, transpose)
    kernel(*arrays.values())


def device_qr_solve(factor, tau, factor_status, rhs, out, workspace, status):
    """Minimize ||A X - B||_F using read-only device QR factors, without damping.

    Supply (M,R) or (P,M,R) RHS and workspace, (N,R) or (P,N,R) output.
    Check the i32 status per system as for device_qr_apply. Failure clears
    output and workspace. Keep ports disjoint and alive until completion.
    Keep the factor, tau and factor_status together. Refactor if A changes.
    """
    kernel, arrays = prepare_qr_solve(factor, tau, factor_status, rhs, out, workspace, status)
    kernel(*arrays.values())
