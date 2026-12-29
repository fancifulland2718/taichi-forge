"""Partial row pivoting and reusable normal / transposed dense device solves."""

from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._operations._device_sparse import sparse_float_checks
from taichi_forge.linalg._device_dense_factor import check_factor_arrays, matrix_index, rhs_layout


def prepare_lu_factor(a, factor, perm, factor_status):
    arrays = dict(a=a, factor=factor, perm=perm, factor_status=factor_status)
    return _factor_kernel(*check_factor_arrays(arrays, "LU")), arrays


def prepare_lu_solve(factor, perm, factor_status, rhs, out, status, transpose):
    if not isinstance(transpose, bool):
        raise TypeError("transpose must be bool")
    arrays = dict(factor=factor, perm=perm, factor_status=factor_status, rhs=rhs, out=out, status=status)
    return _solve_kernel(*check_factor_arrays(arrays, "LU"), rhs.shape, transpose), arrays


def _helpers(dtype, batched):
    nonfinite, flushed = sparse_float_checks(dtype)
    bits = ti.i64 if dtype == ti.f64 else ti.i32
    normal = 0x0010000000000000 if dtype == ti.f64 else 0x00800000

    @ti.func
    def pos(p, i):
        if ti.static(batched):
            return ti.Vector([p, i])
        else:
            return ti.Vector([i])

    @ti.func
    def invalid(x):
        return nonfinite(x) or flushed(x)

    @ti.func
    def divisor(x):
        return not nonfinite(x) and ti.bit_cast(ti.abs(x), bits) >= bits(normal)

    return matrix_index(batched), pos, invalid, divisor


@lru_cache(maxsize=128)
def _factor_kernel(dtype, count, n, batched):
    matrix = ti.types.ndarray(dtype, 3 if batched else 2)
    permutation = ti.types.ndarray(ti.i32, 2 if batched else 1)
    state = ti.types.ndarray(ti.i32, 1)
    at, pos, invalid, divisor = _helpers(dtype, batched)

    @ti.kernel
    def decompose(a: matrix, factor: matrix, perm: permutation, factor_status: state):
        # One worker per system. All elimination and row exchanges are local to it.
        for p in range(count):
            code = 0
            for i in range(n):
                perm[pos(p, i)] = i
                for j in range(n):
                    v = a[at(p, i, j)]
                    if invalid(v):
                        code = -1
                    factor[at(p, i, j)] = v
            for k in range(n):
                if code != 0:
                    break
                pivot = k
                largest = ti.abs(factor[at(p, k, k)])
                for i in range(k + 1, n):
                    size = ti.abs(factor[at(p, i, k)])
                    if size > largest:
                        pivot = i
                        largest = size
                if largest == 0:
                    code = k + 1
                    break
                if not divisor(largest):
                    code = -1
                    break
                if pivot != k:
                    # Include the columns of L already computed.
                    saved = perm[pos(p, k)]
                    perm[pos(p, k)] = perm[pos(p, pivot)]
                    perm[pos(p, pivot)] = saved
                    for j in range(n):
                        old = factor[at(p, k, j)]
                        factor[at(p, k, j)] = factor[at(p, pivot, j)]
                        factor[at(p, pivot, j)] = old
                for i in range(k + 1, n):
                    multiplier = factor[at(p, i, k)] / factor[at(p, k, k)]
                    if invalid(multiplier):
                        code = -1
                        break
                    factor[at(p, i, k)] = multiplier
                    for j in range(k + 1, n):
                        v = factor[at(p, i, j)] - multiplier * factor[at(p, k, j)]
                        if invalid(v):
                            code = -1
                        factor[at(p, i, j)] = v
            if code != 0:
                for i in range(n):
                    perm[pos(p, i)] = -1
                    for j in range(n):
                        factor[at(p, i, j)] = dtype(0.0)
            factor_status[p] = code

    return decompose


@lru_cache(maxsize=128)
def _solve_kernel(dtype, count, n, batched, rhs_shape, transpose):
    matrix = ti.types.ndarray(dtype, 3 if batched else 2)
    permutation = ti.types.ndarray(ti.i32, 2 if batched else 1)
    rhs_type, columns, rhs_at = rhs_layout(dtype, batched, rhs_shape)
    state = ti.types.ndarray(ti.i32, 1)
    at, pos, invalid, divisor = _helpers(dtype, batched)

    @ti.func
    def row(perm: ti.template(), p, i):
        # For U.T L.T P x = b, keep both intermediates in their final P.T slots.
        if ti.static(transpose):
            return perm[pos(p, i)]
        else:
            return i

    @ti.func
    def entry(factor: ti.template(), p, i, j):
        if ti.static(transpose):
            return factor[at(p, j, i)]
        else:
            return factor[at(p, i, j)]

    @ti.kernel
    def solve(factor: matrix, perm: permutation, factor_status: state, rhs: rhs_type, out: rhs_type, status: state):
        for p in range(count):
            code = 0
            if factor_status[p] != 0:
                code = -2
            else:
                # Validate the entire permutation before using any indirect index.
                for i in range(n):
                    index = perm[pos(p, i)]
                    if index < 0 or index >= n:
                        code = -2
                    for j in range(i):
                        if index == perm[pos(p, j)]:
                            code = -2
                    for j in range(n):
                        v = factor[at(p, i, j)]
                        if invalid(v) or (i == j and not divisor(v)):
                            code = -2
            for c in range(columns):
                if code != 0:
                    break
                for i in range(n):
                    source = i
                    if ti.static(not transpose):
                        source = perm[pos(p, i)]
                    x = rhs[rhs_at(p, source, c)]
                    if invalid(x):
                        code = -1
                        break
                    for j in range(i):
                        x = x - entry(factor, p, i, j) * out[rhs_at(p, row(perm, p, j), c)]
                    if ti.static(transpose):
                        x = x / factor[at(p, i, i)]
                    if invalid(x):
                        code = -1
                        break
                    out[rhs_at(p, row(perm, p, i), c)] = x
                if code != 0:
                    break
                for step in range(n):
                    i = n - 1 - step
                    dest = row(perm, p, i)
                    x = out[rhs_at(p, dest, c)]
                    for j in range(i + 1, n):
                        x = x - entry(factor, p, i, j) * out[rhs_at(p, row(perm, p, j), c)]
                    if ti.static(not transpose):
                        x = x / factor[at(p, i, i)]
                    if invalid(x):
                        code = -1
                        break
                    out[rhs_at(p, dest, c)] = x
            if code != 0:
                for i in range(n):
                    for c in range(columns):
                        out[rhs_at(p, i, c)] = dtype(0.0)
            status[p] = code

    return solve


def device_lu_factor(a, factor, perm, factor_status):
    """Factor P A = L U with partial row pivoting. Preserve A.

    Supply distinct compact f32 or f64 scalar ndarrays of shape (N,N) or
    (P,N,N) for a and factor. L has an implicit unit diagonal, U occupies
    the upper triangle. The i32 perm of shape (N,) or (P,N) maps each row
    to its zero-based original row. Ties favor the first remaining row.
    Each i32 factor_status (one per system) is 0 on success, the one-based
    zero pivot step, or -1 for numerical failure including a subnormal pivot.
    Failure zeros the factor and sets the permutation to -1.
    """
    kernel, arrays = prepare_lu_factor(a, factor, perm, factor_status)
    kernel(*arrays.values())


def device_lu_solve(factor, perm, factor_status, rhs, out, status, *, transpose=False):
    """Solve A X = B or A.T X = B using the same read-only device LU result.

    Supply matching rhs and out of the factor dtype. Use (N,) or (P,N) for
    one vector per system, or (N,R) or (P,N,R) for R >= 1 columns.
    Keep all ports disjoint and alive until completion. Refactor if A changes.
    Each i32 status is 0 on success, -2 for unusable factors or permutation,
    -1 for invalid RHS or arithmetic failure. Failure clears all output columns
    for that system. The caller owns the correspondence between P, L, U and A.
    """
    kernel, arrays = prepare_lu_solve(factor, perm, factor_status, rhs, out, status, transpose)
    kernel(*arrays.values())
