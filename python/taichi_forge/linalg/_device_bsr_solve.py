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
    slots: int
    constrained: bool


def prepare_bsr_solve(
    row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
    *, extent, preconditioner, initial, upstream_status, atol, rtol, active=None,
    fixed=None, prescribed=None, reaction=None,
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
    if active is not None:
        arrays["active"] = active
    dtype, d = values.dtype, values.n
    vectors = ("b", "x", "residual") if initial is None else ("b", "x", "residual", "initial")
    constrained = fixed is not None
    if constrained:
        arrays.update(fixed=fixed, prescribed=prescribed, reaction=reaction)
        vectors += ("fixed", "prescribed", "reaction")
    kinds = dict.fromkeys(vectors, VectorNdarray)
    kinds["values"] = MatrixNdarray
    payloads = dict.fromkeys((*kinds, "workspace"), dtype)
    if constrained:
        payloads["fixed"] = ti.i32
    check_record_arrays(arrays, payloads, payloads=payloads.keys() - {"fixed"}, record_types=kinds)
    slots = int(active.shape[0]) if active is not None else 1
    rows, capacity = int(row_offsets.shape[0]) - 1, extent.capacity
    if slots <= 0:
        raise ValueError("active must have positive length")
    if d not in (2, 3) or values.m != d:
        raise ValueError("BSR solve requires 2x2 or 3x3 blocks")
    if rows <= 0:
        raise ValueError("row_offsets must have one more entry than the positive block row count")
    if capacity <= 0 or values.shape != (slots * capacity,) or column_indices.shape != (capacity,):
        raise ValueError("values must match the block capacity per slot and column_indices the shared capacity")
    for name in vectors:
        if arrays[name].shape != (slots * rows,) or arrays[name].n != d:
            raise ValueError(f"{name} must have one vector of width {d} per block row in each slot")
    for name in ("limit", "status", "iterations", "upstream_status"):
        if name in arrays and arrays[name].shape != (slots,):
            raise ValueError(f"{name} must have one entry per slot")
    size = slots * _stride(rows, d, preconditioner)
    if size * (4 if dtype == ti.f32 else 8) > 0x7FFFFFFF or workspace.shape != (size,):
        raise ValueError(f"workspace must have length {size} and fit the signed i32 byte range")
    options = _Options(
        rows, capacity, d, dtype, preconditioner, _tolerance(atol, "atol", dtype),
        _tolerance(rtol, "rtol", dtype), initial is not None, upstream_status is not None,
        slots if active is not None else 0, constrained,
    )
    ports += ("initial" if options.warm else "b", "upstream_status" if options.chained else "state")
    if active is not None:
        ports += ("active",)
    if constrained:
        ports += ("fixed", "prescribed", "reaction")
    return _solve_kernel(options), ports, arrays, options


def _stride(rows, d, preconditioner):
    return rows * (2*d + (d*(d+1)//2 if preconditioner else 0))


def _block_product(d, dtype, invalid, add, accumulate, *, validate):
    @ti.func
    def apply(
        offsets: ti.template(), columns: ti.template(), values: ti.template(), v: ti.template(),
        k, matrix_base, vector_base, direction: ti.template(),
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
                    value = v[vector_base + col*d + j]
                else:
                    value = v[vector_base + col][j]
                coefficient = values[matrix_base + a][i, j]
                if ti.static(validate):
                    bad = bad or invalid(coefficient) or invalid(value)
                dot, lost = accumulate(dot, coefficient, value)
                bad = bad or lost
            result, failed = add(result, dot)
            bad = bad or failed
        return result, bad

    return apply


@lru_cache(maxsize=128)
def _solve_kernel(options):
    rows, d, dtype = options.rows, options.width, options.dtype
    capacity, slots = options.capacity, options.slots
    n = rows * d
    constrained = options.constrained
    jacobi = options.preconditioner == "block_jacobi"
    check = _csr_index_check(rows, rows, options.capacity)
    nonfinite, _ = sparse_float_checks(dtype)
    invalid = invalid_sparse_value(dtype)
    product, add, ratio, norm, accumulate = _checked_arithmetic(dtype, _column_index(n, 0, False), invalid)
    apply = _block_product(d, dtype, invalid, add, accumulate, validate=False)
    stride = _stride(rows, d, options.preconditioner)
    index = ti.types.ndarray(ti.i32, 1)
    blocks = ti.types.ndarray(ti.types.matrix(d, d, dtype), 1)
    vectors = ti.types.ndarray(ti.types.vector(d, dtype), 1)
    scratch = ti.types.ndarray(dtype, 1)

    # Each slot of w holds p, a temporary vector (b, r or z) and optional
    # packed lower triangles. Matrix and vector offsets count records.
    @ti.func
    def entry(base, row, i, j):
        return base + 2*n + row*(d*(d+1)//2) + i*(i+1)//2 + j

    @ti.func
    def factor(values: ti.template(), w: ti.template(), fixed: ti.template(), base, vb, row, diag):
        code = 0
        for i in range(d):
            for j in range(i + 1):
                v = values[diag][i, j]
                if v != values[diag][j, i]:
                    code = 2
                if ti.static(constrained):
                    # Factor the free principal submatrix. Identity on the
                    # complementary coordinates keeps the packed stride fixed.
                    if fixed[vb+row][i] or fixed[vb+row][j]:
                        v = ti.cast(i == j, dtype)
                for k in range(j):
                    v, bad = accumulate(v, -w[entry(base, row, i, k)], w[entry(base, row, j, k)])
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
                            w[entry(base, row, i, i)] = root
                    else:
                        q, failed = ratio(v, w[entry(base, row, j, j)])
                        if failed:
                            code = 3
                        w[entry(base, row, i, j)] = q
                if code != 0:
                    break
            if code != 0:
                break
        return code

    @ti.func
    def setup(
        offsets: ti.template(), columns: ti.template(), values: ti.template(), b: ti.template(),
        x: ti.template(), w: ti.template(), state: ti.template(), seed: ti.template(),
        fixed: ti.template(), prescribed: ti.template(), prior, budget, base, vb, mb,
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
                        v = values[mb + k][i, j]
                        if nonfinite(v):
                            code = 2
                        elif invalid(v) and code == 0:
                            code = 3
                if diag < 0:
                    code = 2
                if ti.static(jacobi):
                    if code == 0:
                        code = factor(values, w, fixed, base, vb, row, mb + diag)
                if code != 0:
                    break
        if code == 0:
            for k in range(n):
                i, j = k // d, k % d
                v = dtype(0.0)
                if ti.static(constrained):
                    flag = fixed[vb+i][j]
                    if flag == 1:
                        v = prescribed[vb+i][j]
                    elif flag == 0:
                        if ti.static(options.warm):
                            v = seed[vb+i][j]
                    else:
                        code = 2
                    if ti.static(options.rtol > 0):
                        w[base+k] = v if flag == 1 else dtype(0.0)
                elif ti.static(options.warm):
                    v = seed[vb+i][j]
                rhs = b[vb+i][j]
                if nonfinite(v) or nonfinite(rhs):
                    code = 2
                elif (invalid(v) or invalid(rhs)) and code == 0:
                    code = 3
                x[vb+i][j] = v
                w[base+n+k] = rhs
        tol = dtype(options.atol)
        if ti.static(options.rtol > 0):
            if code == 0:
                if ti.static(constrained):
                    # Before p is needed, its storage holds g extended by
                    # zero on F. Scale the test by b_F - A_FC g, not by b.
                    for k in range(n):
                        i, j = k // d, k % d
                        if fixed[vb+i][j]:
                            w[base+n+k] = dtype(0.0)
                        else:
                            ag, bad = apply(offsets, columns, values, w, k, mb, base, True)
                            h, lost = add(b[vb+i][j], -ag)
                            if bad or lost:
                                code = 3
                            w[base+n+k] = h
                length, failed = norm(w, base+n, n)
                relative, lost = product(dtype(options.rtol), length)
                if failed or lost:
                    code = 3
                tol = ti.max(tol, relative)
        return code, tol

    @ti.func
    def triangular(w: ti.template(), base, transpose: ti.template()):
        bad = False
        for row in range(rows):
            start = base + n + row*d
            for step in range(d):
                i = d - 1 - step if ti.static(transpose) else step
                v = w[start+i]
                for t in range(step):
                    j = d - 1 - t if ti.static(transpose) else t
                    pos = entry(base, row, j, i) if ti.static(transpose) else entry(base, row, i, j)
                    v, lost = accumulate(v, -w[pos], w[start+j])
                    bad = bad or lost
                q, failed = ratio(v, w[entry(base, row, i, i)])
                w[start+i] = q
                bad = bad or failed
        return bad

    @ti.func
    def advance(
        offsets: ti.template(), columns: ti.template(), values: ti.template(), x: ti.template(),
        residual: ti.template(), w: ti.template(), fixed: ti.template(), steps, previous, base, vb, mb,
    ):
        bad = False
        if ti.static(jacobi):
            bad = triangular(w, base, False)
            if not bad:
                bad = triangular(w, base, True)
        rho = dtype(0.0)
        for k in range(n):
            rho, lost = accumulate(rho, residual[vb + k // d][k % d], w[base+n+k])
            bad = bad or lost
        bad = bad or rho <= 0
        if not bad:
            if steps == 0:
                for k in range(n):
                    w[base+k] = w[base+n+k]
            else:
                beta, bad = ratio(rho, previous)
                for k in range(n):
                    p, lost = accumulate(w[base+n+k], beta, w[base+k])
                    w[base+k] = p
                    bad = bad or lost
        if not bad:
            curvature = dtype(0.0)
            for k in range(n):
                if ti.static(constrained):
                    if fixed[vb + k // d][k % d]:
                        continue
                ap, failed = apply(offsets, columns, values, w, k, mb, base, True)
                curvature, lost = accumulate(curvature, w[base+k], ap)
                bad = bad or failed or lost
            bad = bad or curvature <= 0
            if not bad:
                alpha, bad = ratio(rho, curvature)
                changed = False
                for k in range(n):
                    i, j = k // d, k % d
                    if ti.static(constrained):
                        if fixed[vb+i][j]:
                            continue
                    old = x[vb+i][j]
                    value, lost = accumulate(old, alpha, w[base+k])
                    changed = changed or value != old
                    x[vb+i][j] = value
                    bad = bad or lost
                bad = bad or not changed
        return rho, bad

    @ti.func
    def solve_one(
        offsets: ti.template(), columns: ti.template(), values: ti.template(), b: ti.template(),
        x: ti.template(), residual: ti.template(), w: ti.template(), limit: ti.template(),
        status: ti.template(), iterations: ti.template(), state: ti.template(), seed: ti.template(),
        upstream: ti.template(), fixed: ti.template(), prescribed: ti.template(), reaction: ti.template(),
        slot, enabled,
    ):
        prior = 0
        if ti.static(options.chained):
            prior = upstream[slot]
        budget = limit[slot]
        base, vb, mb = slot * stride, slot * rows, slot * capacity
        code = 6
        tol = dtype(0.0)
        if enabled == 1:
            code, tol = setup(offsets, columns, values, b, x, w, state, seed, fixed, prescribed,
                              prior, budget, base, vb, mb)
        elif enabled != 0:
            code = 2
        steps = 0
        previous = dtype(0.0)
        while code == 0:
            # Publish and test the true residual of the stored iterate,
            # including the initial guess and the last budgeted update.
            bad = False
            for k in range(n):
                i, j = k // d, k % d
                ax, failed = apply(offsets, columns, values, x, k, mb, vb, False)
                r, lost = add(b[vb+i][j], -ax)
                if ti.static(constrained):
                    # The stored iterate already has x_C=g. Use the original
                    # equations for both the reaction and the stopping test.
                    reaction[vb+i][j] = dtype(0.0)
                    if fixed[vb+i][j]:
                        reaction[vb+i][j] = -r
                        r = dtype(0.0)
                residual[vb+i][j] = r
                w[base+n+k] = r
                bad = bad or failed or lost
            size, failed = norm(w, base+n, n)
            if bad or failed:
                code = 3
                break
            if size <= tol:
                break
            if steps >= budget:
                code = 1
                break
            previous, broken = advance(offsets, columns, values, x, residual, w, fixed,
                                       steps, previous, base, vb, mb)
            if broken:
                code = 3
                break
            steps += 1
        if code >= 2:
            for row in range(rows):
                x[vb+row] = ti.Vector.zero(dtype, d)
                residual[vb+row] = ti.Vector.zero(dtype, d)
                if ti.static(constrained):
                    reaction[vb+row] = ti.Vector.zero(dtype, d)
        status[slot] = code
        iterations[slot] = steps

    if constrained:
        masks = ti.types.ndarray(ti.types.vector(d, ti.i32), 1)

        @ti.kernel
        def dirichlet(
            offsets: index, columns: index, values: blocks, b: vectors, x: vectors, residual: vectors,
            w: scratch, limit: index, status: index, iterations: index, state: index, seed: vectors,
            upstream: index, active: index, fixed: masks, prescribed: vectors, reaction: vectors,
        ):
            for slot in range(slots):
                solve_one(offsets, columns, values, b, x, residual, w, limit, status, iterations, state,
                          seed, upstream, fixed, prescribed, reaction, slot, active[slot])

        return dirichlet

    if options.slots:
        @ti.kernel
        def batch(
            offsets: index, columns: index, values: blocks, b: vectors, x: vectors, residual: vectors,
            w: scratch, limit: index, status: index, iterations: index, state: index, seed: vectors,
            upstream: index, active: index,
        ):
            for slot in range(slots):
                solve_one(offsets, columns, values, b, x, residual, w, limit, status, iterations, state, seed, upstream,
                          None, None, None, slot, active[slot])

        return batch

    @ti.kernel
    def solve(
        offsets: index, columns: index, values: blocks, b: vectors, x: vectors, residual: vectors,
        w: scratch, limit: index, status: index, iterations: index, state: index, seed: vectors, upstream: index,
    ):
        for _ in range(1):
            solve_one(offsets, columns, values, b, x, residual, w, limit, status, iterations, state, seed, upstream,
                      None, None, None, 0, 1)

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
