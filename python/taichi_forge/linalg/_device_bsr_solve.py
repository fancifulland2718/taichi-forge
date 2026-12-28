"""Conjugate gradients on a device-resident BSR prefix with small dense blocks."""

from dataclasses import dataclass
from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._operations._device_sparse import check_record_arrays, sparse_float_checks
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.lang.matrix import MatrixNdarray, VectorNdarray
from taichi_forge.linalg._device_coo_to_csr import invalid_sparse_value
from taichi_forge.linalg._device_csr_krylov import _checked_arithmetic, _column_index
from taichi_forge.linalg._device_csr_matvec import _csr_index_check
from taichi_forge.linalg._device_csr_solve import _tolerance


@dataclass(frozen=True)
class _Options:
    rows: int
    capacity: int
    width: int
    dtype: object
    preconditioner: str | None
    atol: float
    rtol: float
    warm: bool
    chained: bool


def prepare_bsr_solve(
    row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
    *, extent, preconditioner, initial, upstream_status, atol, rtol,
):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device BSR solve does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device BSR solve requires CPU, CUDA or Vulkan")
    if not isinstance(extent, DeviceExtent):
        raise TypeError("extent must be a DeviceExtent")
    if preconditioner is not None and (not isinstance(preconditioner, str) or preconditioner != "block_jacobi"):
        raise ValueError("preconditioner must be None or 'block_jacobi'")
    if not isinstance(values, MatrixNdarray) or values.dtype not in (ti.f32, ti.f64):
        raise TypeError("values must contain f32 or f64 matrix records")
    arrays = dict(
        row_offsets=row_offsets, column_indices=column_indices, values=values, b=b, x=x,
        residual=residual, workspace=workspace, limit=limit, status=status, iterations=iterations, state=extent.state,
    )
    ports = tuple(arrays)
    if initial is not None:
        arrays["initial"] = initial
    if upstream_status is not None:
        arrays["upstream_status"] = upstream_status
    dtype, d = values.dtype, values.n
    vectors = ("b", "x", "residual") if initial is None else ("b", "x", "residual", "initial")
    kinds = dict.fromkeys(vectors, VectorNdarray)
    kinds["values"] = MatrixNdarray
    payloads = dict.fromkeys((*kinds, "workspace"), dtype)
    check_record_arrays(arrays, payloads, payloads=payloads, record_types=kinds)
    rows, capacity = int(b.shape[0]), extent.capacity
    if d not in (2, 3) or values.m != d:
        raise ValueError("BSR solve requires 2x2 or 3x3 blocks")
    if rows <= 0 or row_offsets.shape != (rows + 1,):
        raise ValueError("row_offsets must have one more entry than the positive block row count")
    if capacity <= 0 or values.shape != (capacity,) or column_indices.shape != (capacity,):
        raise ValueError("values and column_indices must match the positive block capacity")
    for name in vectors:
        if arrays[name].shape != (rows,) or arrays[name].n != d:
            raise ValueError(f"{name} must have one vector of width {d} per block row")
    for name in ("limit", "status", "iterations", "upstream_status"):
        if name in arrays and arrays[name].shape != (1,):
            raise ValueError(f"{name} must have length one")
    size = rows * (2*d + (d*(d+1)//2 if preconditioner else 0))
    if size * (4 if dtype == ti.f32 else 8) > 0x7FFFFFFF or workspace.shape != (size,):
        raise ValueError(f"workspace must have length {size} and fit the signed i32 byte range")
    options = _Options(
        rows, capacity, d, dtype, preconditioner, _tolerance(atol, "atol", dtype),
        _tolerance(rtol, "rtol", dtype), initial is not None, upstream_status is not None,
    )
    ports += ("initial" if options.warm else "b", "upstream_status" if options.chained else "state")
    return _solve_kernel(options), ports, arrays, options


@lru_cache(maxsize=128)
def _solve_kernel(options):
    rows, d, dtype = options.rows, options.width, options.dtype
    n = rows * d
    jacobi = options.preconditioner == "block_jacobi"
    check = _csr_index_check(rows, rows, options.capacity)
    nonfinite, _ = sparse_float_checks(dtype)
    invalid = invalid_sparse_value(dtype)
    product, add, ratio, norm, accumulate = _checked_arithmetic(dtype, _column_index(n, 0, False), invalid)
    index = ti.types.ndarray(ti.i32, 1)
    blocks = ti.types.ndarray(ti.types.matrix(d, d, dtype), 1)
    vectors = ti.types.ndarray(ti.types.vector(d, dtype), 1)
    scratch = ti.types.ndarray(dtype, 1)

    # w holds p, a temporary vector (b, r or z), then packed lower triangles.
    @ti.func
    def entry(row, i, j):
        return 2*n + row*(d*(d+1)//2) + i*(i+1)//2 + j

    @ti.func
    def factor(values: ti.template(), w: ti.template(), row, diag):
        code = 0
        for i in range(d):
            for j in range(i + 1):
                v = values[diag][i, j]
                if v != values[diag][j, i]:
                    code = 2
                for k in range(j):
                    v, bad = accumulate(v, -w[entry(row, i, k)], w[entry(row, j, k)])
                    if bad:
                        code = 3
                if code == 0:
                    if i == j:
                        if v <= 0:
                            code = 2
                        else:
                            root = ti.sqrt(v)
                            if invalid(root) or root <= 0:
                                code = 3
                            w[entry(row, i, i)] = root
                    else:
                        q, failed = ratio(v, w[entry(row, j, j)])
                        if failed:
                            code = 3
                        w[entry(row, i, j)] = q
                if code != 0:
                    break
            if code != 0:
                break
        return code

    @ti.func
    def setup(
        offsets: ti.template(), columns: ti.template(), values: ti.template(), b: ti.template(),
        x: ti.template(), w: ti.template(), state: ti.template(), seed: ti.template(), prior, budget,
    ):
        error = check(offsets, columns, state, prior)
        code = 0
        if error == 5:
            code = 5
        elif error == 1:
            code = 4
        elif error != 0 or budget < 0:
            code = 2
        if code == 0:
            for row in range(rows):
                prev = -1
                diag = -1
                for k in range(offsets[row], offsets[row + 1]):
                    if columns[k] <= prev:
                        code = 2
                    prev = columns[k]
                    if prev == row:
                        diag = k
                    for i, j in ti.ndrange(d, d):
                        v = values[k][i, j]
                        if nonfinite(v):
                            code = 2
                        elif invalid(v) and code == 0:
                            code = 3
                if diag < 0:
                    code = 2
                if ti.static(jacobi):
                    if code == 0:
                        code = factor(values, w, row, diag)
                if code != 0:
                    break
        if code == 0:
            for k in range(n):
                i, j = k // d, k % d
                v = dtype(0.0)
                if ti.static(options.warm):
                    v = seed[i][j]
                rhs = b[i][j]
                if nonfinite(v) or nonfinite(rhs):
                    code = 2
                elif (invalid(v) or invalid(rhs)) and code == 0:
                    code = 3
                x[i][j] = v
                w[n+k] = rhs
        tol = dtype(options.atol)
        if ti.static(options.rtol > 0):
            if code == 0:
                length, failed = norm(w, n, n)
                relative, lost = product(dtype(options.rtol), length)
                if failed or lost:
                    code = 3
                tol = ti.max(tol, relative)
        return code, tol

    @ti.func
    def apply(
        offsets: ti.template(), columns: ti.template(), values: ti.template(), v: ti.template(),
        k, direction: ti.template(),
    ):
        row, i = k // d, k % d
        result = dtype(0.0)
        bad = False
        for a in range(offsets[row], offsets[row + 1]):
            col = columns[a]
            dot = dtype(0.0)
            for j in range(d):
                value = dtype(0.0)
                if ti.static(direction):
                    value = v[col*d + j]
                else:
                    value = v[col][j]
                dot, lost = accumulate(dot, values[a][i, j], value)
                bad = bad or lost
            result, failed = add(result, dot)
            bad = bad or failed
        return result, bad

    @ti.func
    def triangular(w: ti.template(), transpose: ti.template()):
        bad = False
        for row in range(rows):
            start = n + row*d
            for step in range(d):
                i = d - 1 - step if ti.static(transpose) else step
                v = w[start+i]
                for t in range(step):
                    j = d - 1 - t if ti.static(transpose) else t
                    pos = entry(row, j, i) if ti.static(transpose) else entry(row, i, j)
                    v, lost = accumulate(v, -w[pos], w[start+j])
                    bad = bad or lost
                q, failed = ratio(v, w[entry(row, i, i)])
                w[start+i] = q
                bad = bad or failed
        return bad

    @ti.func
    def advance(
        offsets: ti.template(), columns: ti.template(), values: ti.template(), x: ti.template(),
        residual: ti.template(), w: ti.template(), steps, previous,
    ):
        bad = False
        if ti.static(jacobi):
            bad = triangular(w, False)
            if not bad:
                bad = triangular(w, True)
        rho = dtype(0.0)
        for k in range(n):
            rho, lost = accumulate(rho, residual[k // d][k % d], w[n+k])
            bad = bad or lost
        bad = bad or rho <= 0
        if not bad:
            if steps == 0:
                for k in range(n):
                    w[k] = w[n+k]
            else:
                beta, bad = ratio(rho, previous)
                for k in range(n):
                    p, lost = accumulate(w[n+k], beta, w[k])
                    w[k] = p
                    bad = bad or lost
        if not bad:
            curvature = dtype(0.0)
            for k in range(n):
                ap, failed = apply(offsets, columns, values, w, k, True)
                curvature, lost = accumulate(curvature, w[k], ap)
                bad = bad or failed or lost
            bad = bad or curvature <= 0
            if not bad:
                alpha, bad = ratio(rho, curvature)
                changed = False
                for k in range(n):
                    i, j = k // d, k % d
                    old = x[i][j]
                    value, lost = accumulate(old, alpha, w[k])
                    changed = changed or value != old
                    x[i][j] = value
                    bad = bad or lost
                bad = bad or not changed
        return rho, bad

    @ti.kernel
    def solve(
        offsets: index, columns: index, values: blocks, b: vectors, x: vectors, residual: vectors,
        w: scratch, limit: index, status: index, iterations: index, state: index, seed: vectors, upstream: index,
    ):
        for _ in range(1):
            prior = 0
            if ti.static(options.chained):
                prior = upstream[0]
            budget = limit[0]
            code, tol = setup(offsets, columns, values, b, x, w, state, seed, prior, budget)
            steps = 0
            previous = dtype(0.0)
            while code == 0:
                # Publish and test the true residual of the stored iterate,
                # including the initial guess and the last budgeted update.
                bad = False
                for k in range(n):
                    i, j = k // d, k % d
                    ax, failed = apply(offsets, columns, values, x, k, False)
                    r, lost = add(b[i][j], -ax)
                    residual[i][j] = r
                    w[n+k] = r
                    bad = bad or failed or lost
                size, failed = norm(w, n, n)
                if bad or failed:
                    code = 3
                    break
                if size <= tol:
                    break
                if steps >= budget:
                    code = 1
                    break
                previous, broken = advance(offsets, columns, values, x, residual, w, steps, previous)
                if broken:
                    code = 3
                    break
                steps += 1
            if code >= 2:
                for row in range(rows):
                    x[row] = ti.Vector.zero(dtype, d)
                    residual[row] = ti.Vector.zero(dtype, d)
            status[0] = code
            iterations[0] = steps

    return solve


def device_bsr_solve(
    row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
    *, extent, preconditioner=None, initial=None, upstream_status=None, atol=1e-5, rtol=0.0,
):
    """Run CG on a fully stored SPD BSR prefix with sorted unique block columns.

    Use R rows of d-vectors, d=2 or 3, with one diagonal block per row.
    The scalar scratch length is 2*R*d plus R*d*(d+1)//2 for 'block_jacobi'.
    This option factors the current symmetric diagonal blocks at every solve,
    even with an exact initial guess. The caller guarantees global SPD.
    Status 0 meets the true residual tolerance, 1 retains the last iterate
    and true residual at the limit. Codes 2 (input or diagonal), 3 (breakdown),
    4 (extent) and 5 (upstream) clear x and residual. Pass status downstream.
    Keep all disjoint arrays alive and the input records fixed until completion.
    """
    kernel, ports, arrays, _ = prepare_bsr_solve(
        row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
        extent=extent, preconditioner=preconditioner, initial=initial, upstream_status=upstream_status,
        atol=atol, rtol=rtol,
    )
    kernel(*(arrays[name] for name in ports))
