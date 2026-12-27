"""Thin real SVD by one-sided Jacobi and minimum-norm solves on resident arrays."""

from functools import lru_cache
import math
from numbers import Real
import struct

import taichi_forge as ti
from taichi_forge.algorithms._operations._device_sparse import sparse_float_checks
from taichi_forge.linalg._device_dense_factor import check_factor_storage, check_matrix_sizes, matrix_index


def _layout(arrays):
    dtype = check_factor_storage(arrays, "SVD", primary="u")
    u, v = arrays["u"], arrays["v"]
    if len(u.shape) not in (2, 3) or len(v.shape) != len(u.shape):
        raise ValueError("u and v must have two dimensions or a common batch dimension")
    m, n = u.shape[-2], v.shape[-2]
    k = min(m, n)
    batch = u.shape[:-2]
    if u.shape[-1] != k or v.shape != (*batch, n, k) or arrays["s"].shape != (*batch, k):
        raise ValueError("Expected matching thin factors u (M,K), s (K,) and v (N,K), K=min(M,N)")
    for name in ("factor_status", "rank", "status"):
        if name in arrays and arrays[name].shape != (batch or (1,)):
            raise ValueError(f"{name} must have one element per system")
    if "a" in arrays and arrays["a"].shape != (*batch, m, n):
        raise ValueError("a must match the factor dimensions")
    if "rhs" in arrays:
        rhs = arrays["rhs"].shape
        if rhs[:-1] != (*batch, m):
            raise ValueError("rhs must have M rows and match the factor batch")
        if arrays["out"].shape != (*batch, n, rhs[-1]):
            raise ValueError("out must have N rows and match the RHS columns and batch")
    for buf in arrays.values():
        check_matrix_sizes(8 if buf.dtype == ti.f64 else 4, buf.shape)
    return dtype, batch[0] if batch else 1, m, n, bool(batch)


def prepare_svd_factor(a, u, s, v, factor_status, max_sweeps):
    if type(max_sweeps) is not int or not 1 <= max_sweeps <= 0x7FFFFFFF:
        raise ValueError("max_sweeps must be a positive signed 32-bit integer")
    arrays = dict(a=a, u=u, s=s, v=v, factor_status=factor_status)
    return _factor_kernel(*_layout(arrays), max_sweeps), arrays


def _epsilon(dtype):
    return 2.0 ** (-52 if dtype == ti.f64 else -23)


def _cutoff(dtype, length, rcond):
    if rcond is None:
        rcond = min(1.0, length * _epsilon(dtype))
    if isinstance(rcond, bool) or not isinstance(rcond, Real) or not 0 <= rcond <= 1:
        raise ValueError("rcond must be a finite real number in [0, 1]")
    if rcond != 0 and rcond < 2.0 ** (-1022 if dtype == ti.f64 else -126):
        raise ValueError("Nonzero rcond must be normal in the factor dtype")
    # Preserve f64 cutoffs even if the program default float type is f32.
    fp, integer = ("d", "q") if dtype == ti.f64 else ("f", "i")
    return struct.unpack(integer, struct.pack(fp, float(rcond) if rcond else 0.0))[0]


def prepare_svd_solve(u, s, v, factor_status, rhs, out, rank, status, rcond):
    arrays = dict(u=u, s=s, v=v, factor_status=factor_status, rhs=rhs, out=out, rank=rank, status=status)
    layout = _layout(arrays)
    cutoff = _cutoff(layout[0], max(layout[2:4]), rcond)
    return _solve_kernel(*layout, rhs.shape[-1], cutoff), arrays, cutoff


def _helpers(dtype, batched):
    at = matrix_index(batched)
    nonfinite, flushed = sparse_float_checks(dtype)
    bits = ti.i64 if dtype == ti.f64 else ti.i32
    normal = 0x0010000000000000 if dtype == ti.f64 else 0x00800000
    ceiling = 0x7FC0000000000000 if dtype == ti.f64 else 0x7E000000

    @ti.func
    def pos(p, j):
        if ti.static(batched):
            return ti.Vector([p, j])
        else:
            return ti.Vector([j])

    @ti.func
    def invalid(x):
        return nonfinite(x) or flushed(x)

    @ti.func
    def bad_size(x):
        return invalid(x) or x < 0 or (x != 0 and ti.bit_cast(x, bits) < bits(normal))

    @ti.func
    def scale_for(x):
        return ti.min(x, ti.bit_cast(bits(ceiling), dtype))

    @ti.func
    def divide(x, d):
        # Keep reciprocals of extreme normal divisors in the normal range.
        if d > ti.bit_cast(bits(ceiling), dtype):
            d *= dtype(0.125)
            x *= dtype(0.125)
        return x / d

    @ti.func
    def orthogonal(q: ti.template(), p, rows, k, s: ti.template(), tol):
        ok = True
        for j in range(k):
            for i in range(j + 1):
                dot = dtype(0.0)
                for r in range(rows):
                    dot += q[at(p, r, i)] * q[at(p, r, j)]
                target = dtype(i == j and s[pos(p, j)] > 0)
                if invalid(dot) or ti.abs(dot - target) > tol:
                    ok = False
            for r in range(rows):
                x = q[at(p, r, j)]
                if invalid(x) or (s[pos(p, j)] == 0 and x != 0):
                    ok = False
        return ok

    return at, pos, invalid, bad_size, scale_for, divide, orthogonal


@lru_cache(maxsize=128)
def _factor_kernel(dtype, count, m, n, batched, max_sweeps):
    matrix = ti.types.ndarray(dtype, 3 if batched else 2)
    spectrum = ti.types.ndarray(dtype, 2 if batched else 1)
    state = ti.types.ndarray(ti.i32, 1)
    at, pos, invalid, bad_size, scale_for, divide, orthogonal = _helpers(dtype, batched)
    rows, k = max(m, n), min(m, n)
    ceiling = 0x7FC0000000000000 if dtype == ti.f64 else 0x7E000000
    bits = ti.i64 if dtype == ti.f64 else ti.i32
    eps = _epsilon(dtype)
    tolerance = min(0.001, 2 * rows * eps)

    @ti.func
    def norm(x: ti.template(), p, j):
        scale = dtype(0.0)
        for r in range(rows):
            scale = ti.max(scale, ti.abs(x[at(p, r, j)]))
        scale = scale_for(scale)
        value = dtype(0.0)
        if scale != 0:
            for r in range(rows):
                z = x[at(p, r, j)] / scale
                value += z * z
            # At the scale ceiling a scaled norm of eight already exceeds
            # the dtype. Detect that boundary before a rounded square root.
            if scale == ti.bit_cast(bits(ceiling), dtype) and value >= 64:
                value = dtype(-1.0)
            else:
                value = scale * ti.sqrt(value)
        return value

    @ti.func
    def rotate(q: ti.template(), p, i, j, length, t, c):
        bad = False
        for r in range(length):
            a, b = q[at(p, r, i)], q[at(p, r, j)]
            # Subtract before multiplying by c so identical columns cancel exactly.
            expand = dtype(1.0)
            mag = ti.max(ti.abs(a), ti.abs(b))
            if mag > scale_for(mag):
                a, b, expand = a * dtype(0.125), b * dtype(0.125), dtype(8.0)
            left, right = ((a - t * b) * c) * expand, ((b + t * a) * c) * expand
            bad = bad or invalid(left) or invalid(right)
            q[at(p, r, i)], q[at(p, r, j)] = left, right
        return bad

    @ti.func
    def normalized(value, length):
        # A component of a unit column is in [-1, 1]. Enforce that bound
        # before multiplying so fast math cannot move both divisions
        # outside the dot product and overflow the unscaled products.
        return ti.max(dtype(-1.0), ti.min(dtype(1.0), divide(value, length)))

    @ti.func
    def sweep(x: ti.template(), y: ti.template(), p):
        code = 0
        changed = False
        for i in range(k):
            for j in range(i + 1, k):
                alpha, beta = norm(x, p, i), norm(x, p, j)
                if bad_size(alpha) or bad_size(beta):
                    code = -1
                    break
                if alpha != 0 and beta != 0:
                    corr = dtype(0.0)
                    for r in range(rows):
                        corr += normalized(x[at(p, r, i)], alpha) * normalized(x[at(p, r, j)], beta)
                    if invalid(corr):
                        code = -1
                        break
                    if ti.abs(corr) > dtype(tolerance):
                        # Work with a ratio and normalized correlation. No squared column norms.
                        ratio = divide(ti.min(alpha, beta), ti.max(alpha, beta))
                        delta = (dtype(1.0) - ratio) * (dtype(1.0) + ratio)
                        cross = dtype(2.0) * ratio * corr
                        t = cross / (delta + ti.sqrt(delta * delta + cross * cross))
                        if alpha == beta:
                            t = dtype(1.0) if corr > 0 else dtype(-1.0)
                        elif alpha > beta:
                            t = -t
                        if invalid(t) or t == 0:
                            code = -1
                            break
                        c = dtype(1.0) / ti.sqrt(dtype(1.0) + t * t)
                        bad_x = rotate(x, p, i, j, rows, t, c)
                        bad_y = rotate(y, p, i, j, k, t, c)
                        if bad_x or bad_y:
                            code = -1
                            break
                        # An exact dependency can leave a collinear rounding residue.
                        # Only deflate cancellation relative to the smaller input of
                        # this rotation, never a small independent column by size.
                        small = i if alpha <= beta else j
                        residual = norm(x, p, small)
                        if invalid(residual) or residual < 0:
                            code = -1
                            break
                        if residual <= dtype(eps) * ti.min(alpha, beta):
                            for r in range(rows):
                                x[at(p, r, small)] = dtype(0.0)
                        changed = True
            if code != 0:
                break
        return code, changed

    @ti.func
    def finish(x: ti.template(), y: ti.template(), s: ti.template(), p):
        code = 0
        for j in range(k):
            sigma = norm(x, p, j)
            s[pos(p, j)] = sigma
            if bad_size(sigma):
                code = -1
                break
            if sigma > 0:
                for r in range(rows):
                    x[at(p, r, j)] = divide(x[at(p, r, j)], sigma)
            else:
                for r in range(k):
                    y[at(p, r, j)] = dtype(0.0)
        if code == 0:
            for i in range(k):
                best = i
                for j in range(i + 1, k):
                    if s[pos(p, j)] > s[pos(p, best)]:
                        best = j
                if best != i:
                    a, b = pos(p, i), pos(p, best)
                    s[a], s[b] = s[b], s[a]
                    for r in range(rows):
                        x[at(p, r, i)], x[at(p, r, best)] = x[at(p, r, best)], x[at(p, r, i)]
                    for r in range(k):
                        y[at(p, r, i)], y[at(p, r, best)] = y[at(p, r, best)], y[at(p, r, i)]
            if not orthogonal(x, p, rows, k, s, dtype(tolerance * 4)):
                code = 1
            if not orthogonal(y, p, k, k, s, dtype(tolerance * 8)):
                code = 1
        return code

    @ti.func
    def decompose(a: ti.template(), x: ti.template(), s: ti.template(), y: ti.template(), p):
        # x starts as A or A.T with the longer dimension first. y accumulates rotations.
        code = 0
        for r in range(rows):
            for j in range(k):
                value = a[at(p, r, j)] if ti.static(m >= n) else a[at(p, j, r)]
                if invalid(value):
                    code = -1
                x[at(p, r, j)] = value
        for i in range(k):
            for j in range(k):
                y[at(p, i, j)] = dtype(i == j)
        if code == 0:
            for step in range(max_sweeps):
                result, changed = sweep(x, y, p)
                code = result
                if code != 0 or not changed:
                    break
        if code == 0:
            code = finish(x, y, s, p)
        return code

    @ti.kernel
    def factorize(a: matrix, u: matrix, s: spectrum, v: matrix, factor_status: state):
        for p in range(count):
            code = 0
            if ti.static(m >= n):
                code = decompose(a, u, s, v, p)
            else:
                code = decompose(a, v, s, u, p)
            if code != 0:
                for j in range(k):
                    s[pos(p, j)] = dtype(0.0)
                    for r in range(m):
                        u[at(p, r, j)] = dtype(0.0)
                    for r in range(n):
                        v[at(p, r, j)] = dtype(0.0)
            factor_status[p] = code

    return factorize


@lru_cache(maxsize=128)
def _solve_kernel(dtype, count, m, n, batched, columns, cutoff):
    matrix = ti.types.ndarray(dtype, 3 if batched else 2)
    spectrum = ti.types.ndarray(dtype, 2 if batched else 1)
    state = ti.types.ndarray(ti.i32, 1)
    at, pos, invalid, bad_size, scale_for, divide, orthogonal = _helpers(dtype, batched)
    k = min(m, n)
    tolerance = min(0.008, 16 * max(m, n) * _epsilon(dtype))
    bits = ti.i64 if dtype == ti.f64 else ti.i32

    @ti.func
    def retained(u: ti.template(), s: ti.template(), v: ti.template(), p):
        ok = True
        rank = 0
        largest = s[pos(p, 0)]
        previous = largest
        threshold = ti.bit_cast(bits(cutoff), dtype) * largest
        for j in range(k):
            sigma = s[pos(p, j)]
            if bad_size(sigma) or sigma > previous:
                ok = False
            if sigma > threshold:
                rank += 1
            previous = sigma
        if not orthogonal(u, p, m, k, s, dtype(tolerance)):
            ok = False
        if not orthogonal(v, p, n, k, s, dtype(tolerance)):
            ok = False
        return ok, rank

    @ti.func
    def project(u: ti.template(), s: ti.template(), v: ti.template(), b: ti.template(), x: ti.template(), p, r):
        bad = False
        for col in range(columns):
            for i in range(m):
                bad = bad or invalid(b[at(p, i, col)])
            for j in range(r):
                # A large entry outside this direction's support must not
                # erase a small independent component of the same RHS.
                scale = dtype(0.0)
                for i in range(m):
                    if u[at(p, i, j)] != 0:
                        scale = ti.max(scale, ti.abs(b[at(p, i, col)]))
                scale = scale_for(scale)
                if scale > 0 and not bad:
                    dot = dtype(0.0)
                    for i in range(m):
                        if u[at(p, i, j)] != 0:
                            dot += u[at(p, i, j)] * (b[at(p, i, col)] / scale)
                    sigma = s[pos(p, j)]
                    # Combine opposing scales first, including a small projection on a large RHS.
                    weight = dtype(0.0)
                    if (ti.abs(dot) <= 1 and scale >= 1) or (ti.abs(dot) >= 1 and scale <= 1):
                        weight = divide(dot * scale, sigma)
                    else:
                        weight = dot * divide(scale, sigma)
                    bad = bad or invalid(weight)
                    for i in range(n):
                        value = x[at(p, i, col)] + weight * v[at(p, i, j)]
                        bad = bad or invalid(value)
                        x[at(p, i, col)] = value
        return bad

    @ti.func
    def clear(x: ti.template(), p):
        for i in range(n):
            for j in range(columns):
                x[at(p, i, j)] = dtype(0.0)

    @ti.kernel
    def solve(u: matrix, s: spectrum, v: matrix, factor_status: state, rhs: matrix, out: matrix,
              rank: state, status: state):
        for p in range(count):
            clear(out, p)
            code = -2
            rank[p] = -1
            if factor_status[p] == 0:
                ok, r = retained(u, s, v, p)
                if ok:
                    code = 0
                    if project(u, s, v, rhs, out, p, r):
                        code = -1
                        clear(out, p)
                    else:
                        rank[p] = r
            status[p] = code

    return solve


def device_svd_factor(a, u, s, v, factor_status, *, max_sweeps=32):
    """Compute thin A = U diag(s) V.T by one-sided Jacobi, preserving A.

    For A (M,N) and K=min(M,N), supply U (M,K), s (K,), V (N,K), with
    an optional common batch prefix. Positive singular values have unit
    directions in descending order. Both columns are zero for a zero value.
    Each i32 status is 0 on success, 1 if orthogonality is not reached,
    or -1 on numerical failure. Failure clears that system's factors.
    """
    kernel, arrays = prepare_svd_factor(a, u, s, v, factor_status, max_sweeps)
    kernel(*arrays.values())


def device_svd_solve(u, s, v, factor_status, rhs, out, rank, status, *, rcond=None):
    """Solve minimum-norm least squares using read-only thin SVD factors.

    Retain s[j] > rcond*s[0], defaulting to max(M,N) times machine epsilon.
    Truncating positive values solves the truncated model. Supply rhs (M,R)
    and out (N,R), with the same optional batch prefix as the factors.
    Per system, i32 status is 0 on success, -1 for numerical failure or -2
    for unusable factors. Failure zeros out and sets the i32 rank to -1.
    Keep separate compact scalar arrays alive until completion.
    """
    kernel, arrays, _ = prepare_svd_solve(u, s, v, factor_status, rhs, out, rank, status, rcond)
    kernel(*arrays.values())
