"""Symmetric eigensystems, Cholesky metric reduction and modal projections."""

from functools import lru_cache
import math
from numbers import Real
import struct

import taichi_forge as ti
from taichi_forge.algorithms._operations._device_sparse import sparse_float_checks
from taichi_forge.linalg._device_dense_factor import check_factor_storage, check_matrix_sizes, matrix_index


def _layout(arrays):
    dtype = check_factor_storage(arrays, "symmetric eigenproblem", primary="vectors")
    shape = arrays["vectors"].shape
    if len(shape) not in (2, 3) or shape[-1] != shape[-2]:
        raise ValueError("vectors must have shape (N,N) or (P,N,N)")
    batch, n = shape[:-2], shape[-1]
    for name in ("a", "factor", "dual"):
        if name in arrays and arrays[name].shape != shape:
            raise ValueError(f"{name} must match the square basis and batch")
    if arrays["values"].shape != (*batch, n):
        raise ValueError("values must have one eigenvalue per column and system")
    for name in ("status", "factor_status"):
        if name in arrays and arrays[name].shape != (batch or (1,)):
            raise ValueError(f"{name} must have one element per system")
    if "rhs" in arrays:
        rhs = arrays["rhs"].shape
        if rhs[:-1] != (*batch, n) or arrays["out"].shape != rhs:
            raise ValueError("rhs and out must have matching (N,R) or (P,N,R) shapes")
    for buf in arrays.values():
        check_matrix_sizes(8 if buf.dtype == ti.f64 else 4, buf.shape)
    return dtype, batch[0] if batch else 1, n, bool(batch)


def prepare_eigh(a, values, vectors, dual, status, metric_factor, metric_status, max_sweeps):
    if (metric_factor is None) != (metric_status is None):
        raise ValueError("Supply metric_factor and metric_status together")
    if type(max_sweeps) is not int or not 1 <= max_sweeps <= 0x7FFFFFFF:
        raise ValueError("max_sweeps must be a positive signed 32-bit integer")
    arrays = dict(a=a)
    weighted = metric_factor is not None
    if weighted:
        arrays.update(factor=metric_factor, factor_status=metric_status)
    arrays.update(values=values, vectors=vectors, dual=dual, status=status)
    return _eigh_kernel(*_layout(arrays), weighted, max_sweeps), arrays


def _interval(dtype, lower, upper):
    # Store endpoints in the actual working precision, independent of default_fp.
    fp, integer, minimum = ("d", "q", 2.0**-1022) if dtype == ti.f64 else ("f", "i", 2.0**-126)

    def endpoint(value):
        if value is None:
            return None, None
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("Spectral bounds must be real numbers or None")
        try:
            raw = struct.pack(fp, float(value) if value else 0.0)
        except OverflowError as exc:
            raise ValueError("Spectral bound exceeds the working precision") from exc
        rounded = struct.unpack(fp, raw)[0]
        if not math.isfinite(rounded) or (value != 0 and abs(rounded) < minimum):
            raise ValueError("Spectral bounds must be finite and either zero or normal")
        return rounded, struct.unpack(integer, raw)[0]

    lo, left = endpoint(lower)
    hi, right = endpoint(upper)
    if lo is not None and hi is not None and lo >= hi:
        raise ValueError("lower must be smaller than upper in the working precision")
    return left, right


def prepare_modal_project(values, vectors, dual, eig_status, rhs, out, status, lower, upper):
    arrays = dict(values=values, vectors=vectors, dual=dual, factor_status=eig_status, rhs=rhs, out=out, status=status)
    layout = _layout(arrays)
    bounds = _interval(layout[0], lower, upper)
    return _projection_kernel(*layout, rhs.shape[-1], *bounds), arrays, bounds


def _helpers(dtype, batched):
    nonfinite, flushed = sparse_float_checks(dtype)
    bits = ti.i64 if dtype == ti.f64 else ti.i32
    ceiling = 0x7FC0000000000000 if dtype == ti.f64 else 0x7E000000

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
    def bound(scale):
        # Avoid a subnormal reciprocal. Scaled magnitudes remain below eight.
        return ti.min(scale, ti.bit_cast(bits(ceiling), dtype))

    @ti.func
    def scaled(x, scale):
        # Enforce the bound before products, also under fast math.
        return ti.min(dtype(8.0), ti.max(dtype(-8.0), x / scale))

    return matrix_index(batched), pos, invalid, bound, scaled


def _tolerance(dtype, n):
    return min(0.01, 64 * n * 2.0 ** (-52 if dtype == ti.f64 else -23))


@lru_cache(maxsize=128)
def _eigh_kernel(dtype, count, n, batched, weighted, max_sweeps):
    matrix = ti.types.ndarray(dtype, 3 if batched else 2)
    spectrum = ti.types.ndarray(dtype, 2 if batched else 1)
    state = ti.types.ndarray(ti.i32, 1)
    at, pos, invalid, bound, scaled = _helpers(dtype, batched)
    bits = ti.i64 if dtype == ti.f64 else ti.i32
    normal = 0x0010000000000000 if dtype == ti.f64 else 0x00800000
    eps = 2.0 ** (-52 if dtype == ti.f64 else -23)
    tolerance = _tolerance(dtype, n)

    @ti.func
    def usable(f: ti.template(), p):
        ok = True
        for i in range(n):
            for j in range(i + 1):
                v = f[at(p, i, j)]
                if invalid(v) or (i == j and ti.bit_cast(v, bits) < bits(normal)):
                    ok = False
        return ok

    @ti.func
    def reduce_metric(a: ti.template(), f: ti.template(), w: ti.template(), p):
        # First solve L T = K, then C L.T = T. The second pass needs only
        # the lower triangle and can mirror it over completed rows of T.
        code = 0
        for i in range(n):
            for j in range(n):
                value = a[at(p, ti.max(i, j), ti.min(i, j))]
                if invalid(value):
                    code = -1
                if ti.static(weighted):
                    for r in range(i):
                        value -= f[at(p, i, r)] * w[at(p, r, j)]
                    value /= f[at(p, i, i)]
                    if invalid(value):
                        code = -1
                w[at(p, i, j)] = value
        if ti.static(weighted):
            for i in range(n):
                for j in range(i + 1):
                    value = w[at(p, i, j)]
                    for r in range(j):
                        value -= w[at(p, i, r)] * f[at(p, j, r)]
                    value /= f[at(p, j, j)]
                    if invalid(value):
                        code = -1
                    w[at(p, i, j)] = value
                    w[at(p, j, i)] = value
        return code

    @ti.func
    def rotate(w: ti.template(), q: ti.template(), p, i, j):
        a, b, d = w[at(p, i, i)], w[at(p, i, j)], w[at(p, j, j)]
        scale = bound(ti.max(ti.abs(b), ti.max(ti.abs(a), ti.abs(d))))
        delta = scaled(d, scale) - scaled(a, scale)
        cross = dtype(2.0) * scaled(b, scale)
        # Small root of the Jacobi rotation equation. Include equal diagonals.
        t = dtype(1.0)
        if delta != 0:
            t = cross / (ti.abs(delta) + ti.sqrt(delta * delta + cross * cross))
            if delta < 0:
                t = -t
        c = dtype(1.0) / ti.sqrt(dtype(1.0) + t * t)
        s = t * c
        left, right = a - t * b, d + t * b
        bad = invalid(left) or invalid(right) or invalid(c) or invalid(s) or t == 0
        w[at(p, i, i)], w[at(p, j, j)] = left, right
        w[at(p, i, j)], w[at(p, j, i)] = dtype(0.0), dtype(0.0)
        for r in range(n):
            if r != i and r != j:
                x, y = w[at(p, r, i)], w[at(p, r, j)]
                u, v = c * x - s * y, s * x + c * y
                bad = bad or invalid(u) or invalid(v)
                w[at(p, r, i)], w[at(p, i, r)] = u, u
                w[at(p, r, j)], w[at(p, j, r)] = v, v
            x, y = q[at(p, r, i)], q[at(p, r, j)]
            q[at(p, r, i)], q[at(p, r, j)] = c * x - s * y, s * x + c * y
        return bad

    @ti.func
    def jacobi(w: ti.template(), q: ti.template(), p):
        scale = dtype(0.0)
        for i in range(n):
            for j in range(n):
                q[at(p, i, j)] = dtype(i == j)
                scale = ti.max(scale, ti.abs(w[at(p, i, j)]))
        threshold = dtype(2 * eps) * scale
        code = 0
        for sweep in range(max_sweeps):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    if ti.abs(w[at(p, i, j)]) > threshold:
                        if rotate(w, q, p, i, j):
                            code = -1
                            break
                        changed = True
                if code != 0:
                    break
            if code != 0 or not changed:
                break
        if code == 0:
            for i in range(n):
                for j in range(i):
                    if ti.abs(w[at(p, i, j)]) > threshold:
                        code = 1
        return code

    @ti.func
    def finish(w: ti.template(), q: ti.template(), f: ti.template(), values: ti.template(), p):
        code = 0
        for i in range(n):
            values[pos(p, i)] = w[at(p, i, i)]
        for i in range(n):
            best = i
            for j in range(i + 1, n):
                if values[pos(p, j)] < values[pos(p, best)]:
                    best = j
            if best != i:
                a, b = pos(p, i), pos(p, best)
                values[a], values[b] = values[b], values[a]
                for r in range(n):
                    q[at(p, r, i)], q[at(p, r, best)] = q[at(p, r, best)], q[at(p, r, i)]
        # For C Y = Y diag(values), return Q = L^-T Y and D = M Q = L Y.
        # D replaces the scratch matrix before Q overwrites Y.
        for i in range(n):
            for j in range(n):
                v = q[at(p, i, j)]
                if ti.static(weighted):
                    v = dtype(0.0)
                    for r in range(i + 1):
                        v += f[at(p, i, r)] * q[at(p, r, j)]
                w[at(p, i, j)] = v
                if invalid(v):
                    code = -1
        if ti.static(weighted):
            for step in range(n):
                i = n - 1 - step
                for j in range(n):
                    v = q[at(p, i, j)]
                    for r in range(i + 1, n):
                        v -= f[at(p, r, i)] * q[at(p, r, j)]
                    v /= f[at(p, i, i)]
                    if invalid(v):
                        code = -1
                    q[at(p, i, j)] = v
        for i in range(n):
            for j in range(n):
                dot = dtype(0.0)
                for r in range(n):
                    dot += q[at(p, r, i)] * w[at(p, r, j)]
                if invalid(dot) or ti.abs(dot - dtype(i == j)) > dtype(tolerance):
                    code = -1
        return code

    @ti.func
    def decompose(a: ti.template(), f: ti.template(), prior, values: ti.template(),
                  q: ti.template(), w: ti.template(), p):
        code = 0
        if ti.static(weighted):
            if prior != 0 or not usable(f, p):
                code = -2
        if code == 0:
            code = reduce_metric(a, f, w, p)
        if code == 0:
            code = jacobi(w, q, p)
        if code == 0:
            code = finish(w, q, f, values, p)
        if code != 0:
            for i in range(n):
                values[pos(p, i)] = dtype(0.0)
                for j in range(n):
                    q[at(p, i, j)] = dtype(0.0)
                    w[at(p, i, j)] = dtype(0.0)
        return code

    if weighted:
        @ti.kernel
        def generalized(a: matrix, factor: matrix, factor_status: state, values: spectrum, vectors: matrix,
                        dual: matrix, status: state):
            for p in range(count):
                status[p] = decompose(a, factor, factor_status[p], values, vectors, dual, p)

        return generalized

    @ti.kernel
    def standard(a: matrix, values: spectrum, vectors: matrix, dual: matrix, status: state):
        for p in range(count):
            status[p] = decompose(a, a, 0, values, vectors, dual, p)

    return standard


@lru_cache(maxsize=128)
def _projection_kernel(dtype, count, n, batched, columns, lower, upper):
    matrix = ti.types.ndarray(dtype, 3 if batched else 2)
    spectrum = ti.types.ndarray(dtype, 2 if batched else 1)
    state = ti.types.ndarray(ti.i32, 1)
    at, pos, invalid, bound, scaled = _helpers(dtype, batched)
    bits = ti.i64 if dtype == ti.f64 else ti.i32
    tolerance = _tolerance(dtype, n)
    has_lower, has_upper = lower is not None, upper is not None

    @ti.func
    def selected(value):
        keep = True
        if ti.static(has_lower):
            keep = value >= ti.bit_cast(bits(lower), dtype)
        if ti.static(has_upper):
            keep = keep and value < ti.bit_cast(bits(upper), dtype)
        return keep

    @ti.func
    def usable(values: ti.template(), vectors: ti.template(), dual: ti.template(), p):
        ok = True
        previous = values[pos(p, 0)]
        for j in range(n):
            value = values[pos(p, j)]
            if invalid(value) or value < previous:
                ok = False
            previous = value
            dot = dtype(0.0)
            for i in range(n):
                x, y = vectors[at(p, i, j)], dual[at(p, i, j)]
                if invalid(x) or invalid(y):
                    ok = False
                dot += x * y
            if invalid(dot) or ti.abs(dot - dtype(1.0)) > dtype(tolerance):
                ok = False
        return ok

    @ti.func
    def clear(out: ti.template(), p):
        for i in range(n):
            for j in range(columns):
                out[at(p, i, j)] = dtype(0.0)

    @ti.kernel
    def project(values: spectrum, vectors: matrix, dual: matrix, factor_status: state,
                rhs: matrix, out: matrix, status: state):
        for p in range(count):
            code = 0
            clear(out, p)
            if factor_status[p] != 0 or not usable(values, vectors, dual, p):
                code = -2
            else:
                for j in range(columns):
                    for i in range(n):
                        if invalid(rhs[at(p, i, j)]):
                            code = -1
                    for k in range(n):
                        if code == 0 and selected(values[pos(p, k)]):
                            scale = dtype(0.0)
                            for i in range(n):
                                if dual[at(p, i, k)] != 0:
                                    scale = ti.max(scale, ti.abs(rhs[at(p, i, j)]))
                            scale = bound(scale)
                            if scale > 0:
                                dot = dtype(0.0)
                                for i in range(n):
                                    if dual[at(p, i, k)] != 0:
                                        dot += dual[at(p, i, k)] * scaled(rhs[at(p, i, j)], scale)
                                for i in range(n):
                                    delta = (vectors[at(p, i, k)] * dot) * scale
                                    value = out[at(p, i, j)] + delta
                                    if invalid(value):
                                        code = -1
                                    out[at(p, i, j)] = value
                if code != 0:
                    clear(out, p)
            status[p] = code

    return project


def device_eigh(a, values, vectors, dual, status, *, metric_factor=None, metric_status=None, max_sweeps=32):
    """Compute the full symmetric eigensystem from the lower triangle of A.

    Optionally supply L and its status from device_cholesky_factor(M, ...).
    Return ascending signed values, columns Q with A Q = M Q diag(values),
    and dual columns M Q. Without a metric, M is the identity. Use disjoint
    compact f32 or f64 matrices (N,N), values (N,) and a common optional
    batch prefix. The i32 status per system is 0 for success, 1 for no
    convergence, -1 for numerical failure or -2 for an unusable metric.
    Failure clears that system's values and both bases.
    """
    kernel, arrays = prepare_eigh(a, values, vectors, dual, status, metric_factor, metric_status, max_sweeps)
    kernel(*arrays.values())


def device_modal_project(values, vectors, dual, eig_status, rhs, out, status, *, lower=None, upper=None):
    """Apply Q_selected (M Q_selected).T to columns of rhs without refactoring.

    Select the interval [lower, upper), omitting either bound with None.
    Supply matching (N,R) input and output with the basis batch prefix.
    Keep the four read-only device_eigh outputs together. The i32 status
    per system is 0 for success, -1 for numerical failure or -2 for unusable
    modes. Failure clears that system's output. Keep arrays alive in flight.
    """
    kernel, arrays, _ = prepare_modal_project(values, vectors, dual, eig_status, rhs, out, status, lower, upper)
    kernel(*arrays.values())
