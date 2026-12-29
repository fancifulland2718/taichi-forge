"""Device-resident lower Cholesky factors and multiple right-hand sides."""

from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._operations._device_sparse import sparse_float_checks
from taichi_forge.linalg._device_dense_factor import check_factor_arrays, matrix_index, rhs_layout


def prepare_cholesky_factor(a, factor, factor_status):
    arrays = dict(a=a, factor=factor, factor_status=factor_status)
    return _factor_kernel(*check_factor_arrays(arrays, "Cholesky")), arrays


def prepare_cholesky_solve(factor, factor_status, rhs, out, status):
    arrays = dict(factor=factor, factor_status=factor_status, rhs=rhs, out=out, status=status)
    return _solve_kernel(*check_factor_arrays(arrays, "Cholesky"), rhs.shape), arrays


def _helpers(dtype, batched):
    nonfinite, _ = sparse_float_checks(dtype)
    bits = ti.i64 if dtype == ti.f64 else ti.i32
    normal = 0x0010000000000000 if dtype == ti.f64 else 0x00800000

    @ti.func
    def positive_normal(x):
        # Signed encoding also rejects negative values, signed zero and subnormals.
        return not nonfinite(x) and ti.bit_cast(x, bits) >= bits(normal)

    return matrix_index(batched), nonfinite, positive_normal


@lru_cache(maxsize=128)
def _factor_kernel(dtype, count, n, batched):
    matrix = ti.types.ndarray(dtype, 3 if batched else 2)
    state = ti.types.ndarray(ti.i32, 1)
    at, nonfinite, positive_normal = _helpers(dtype, batched)

    @ti.kernel
    def decompose(a: matrix, factor: matrix, factor_status: state):
        # A worker owns the entire system. No cross-workgroup pivot barrier.
        for p in range(count):
            code = 0
            for i in range(n):
                for j in range(i + 1):
                    if code == 0:
                        v = a[at(p, i, j)]
                        for k in range(j):
                            v = v - factor[at(p, i, k)] * factor[at(p, j, k)]
                        if nonfinite(v):
                            code = -1
                        elif i == j:
                            if positive_normal(v):
                                v = ti.sqrt(v)
                                if not positive_normal(v):
                                    code = -1
                            else:
                                code = i + 1
                        else:
                            # Earlier diagonal entries passed both checks.
                            v = v / factor[at(p, j, j)]
                            if nonfinite(v):
                                code = -1
                        factor[at(p, i, j)] = v
            for i in range(n):
                for j in range(n):
                    if code != 0 or j > i:
                        factor[at(p, i, j)] = dtype(0.0)
            factor_status[p] = code

    return decompose


@lru_cache(maxsize=128)
def _solve_kernel(dtype, count, n, batched, rhs_shape):
    matrix = ti.types.ndarray(dtype, 3 if batched else 2)
    rhs_type, columns, rhs_at = rhs_layout(dtype, batched, rhs_shape)
    state = ti.types.ndarray(ti.i32, 1)
    at, nonfinite, positive_normal = _helpers(dtype, batched)

    @ti.kernel
    def solve(factor: matrix, factor_status: state, rhs: rhs_type, out: rhs_type, status: state):
        for p in range(count):
            code = 0
            if factor_status[p] != 0:
                code = -2
            else:
                # A supplied factor with a stale success flag must still be safe to divide by.
                for i in range(n):
                    for j in range(i + 1):
                        v = factor[at(p, i, j)]
                        if nonfinite(v) or (i == j and not positive_normal(v)):
                            code = -2
            for c in range(columns):
                # Store the forward solution in out, then overwrite it in reverse order.
                for step in range(2 * n):
                    if code == 0:
                        i = step
                        x = dtype(0.0)
                        if step < n:
                            x = rhs[rhs_at(p, i, c)]
                            for k in range(i):
                                x = x - factor[at(p, i, k)] * out[rhs_at(p, k, c)]
                        else:
                            i = 2 * n - step - 1
                            x = out[rhs_at(p, i, c)]
                            for k in range(i + 1, n):
                                x = x - factor[at(p, k, i)] * out[rhs_at(p, k, c)]
                        x = x / factor[at(p, i, i)]
                        if nonfinite(x):
                            code = -1
                        out[rhs_at(p, i, c)] = x
            if code != 0:
                for i in range(n):
                    for c in range(columns):
                        out[rhs_at(p, i, c)] = dtype(0.0)
            status[p] = code

    return solve


def device_cholesky_factor(a, factor, factor_status):
    """Write L for A = L @ L.T from the lower triangle of A on the current device.

    Use distinct compact scalar arrays. A and L have shape (N,N) or (P,N,N)
    and dtype f32 or f64. The i32 status has length P (one for a single
    system). Zero means success, a positive code is the one-based first
    nonpositive or subnormal pivot, -1 means nonfinite arithmetic.
    A failed system gets a zero factor. No regularization is applied.
    """
    kernel, arrays = prepare_cholesky_factor(a, factor, factor_status)
    kernel(*arrays.values())


def device_cholesky_solve(factor, factor_status, rhs, out, status):
    """Solve A X = B using a completed device_cholesky_factor result.

    Supply matching rhs and out of the factor dtype. Use (N,) or (P,N) for
    one vector per system, or (N,R) or (P,N,R) for R >= 1 columns.
    Keep all arrays separate and alive until completion. Preserve the factor
    and factor_status together for new RHS values. Refactor after changing A.
    A separate i32 status per system reports 0 for success, -2 for a failed
    or invalid factor, -1 for nonfinite RHS or solve arithmetic. Failure
    clears every column of that system. No host synchronization is required.
    """
    kernel, arrays = prepare_cholesky_solve(factor, factor_status, rhs, out, status)
    kernel(*arrays.values())
