"""Small weighted graphs with floating and anchored components. All control and scratch stay on the device."""

from dataclasses import dataclass
from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._operations._device_csr_components import _forest
from taichi_forge.algorithms._operations._device_sparse import check_sparse_arrays
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.linalg._device_csr_krylov import _arithmetic
from taichi_forge.linalg._device_csr_solve import _tolerance
from taichi_forge.linalg._device_laplacian_boundary import BOUNDARY_PORTS, boundary_actions


@dataclass(frozen=True)
class _Options:
    n: int
    capacity: int
    dtype: object
    project: bool
    chained: bool
    atol: float
    rtol: float
    flux: bool
    mixed: bool


def prepare_laplacian(
    src, dst, weights, b, x, removed, residual, labels, forest, workspace, limit, status, info,
    extent, project, upstream_status, atol, rtol, flux, balance, boundary=None,
):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device Laplacian solve does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device Laplacian solve requires CPU, CUDA or Vulkan")
    if not isinstance(extent, DeviceExtent) or not isinstance(project, bool):
        raise TypeError("Supply a DeviceExtent and a bool project option")
    arrays = dict(
        src=src, dst=dst, values=weights, b=b, x=x, removed=removed, residual=residual, labels=labels,
        forest=forest, workspace=workspace, limit=limit, status=status, info=info, state=extent.state,
    )
    if upstream_status is not None:
        arrays["upstream_status"] = upstream_status
    ports = tuple(arrays) if upstream_status is not None else (*arrays, "state")
    if boundary is not None:
        if not isinstance(boundary, tuple) or len(boundary) != len(BOUNDARY_PORTS):
            raise TypeError("boundary must be a tuple of fixed, prescribed, conductance, external, exchange, reaction")
        arrays.update(zip(BOUNDARY_PORTS, boundary))
        ports += BOUNDARY_PORTS
    if (flux is None) != (balance is None):
        raise ValueError("Supply both flux and balance or neither")
    if flux is not None:
        arrays.update(flux=flux, balance=balance)
    dtype = check_sparse_arrays(
        arrays, ("src", "dst", "labels", "forest", "limit", "status", "info", "state", "upstream_status", "fixed"),
    )
    n, capacity = int(b.shape[0]), extent.capacity
    if min(n, capacity) <= 0 or 10 * n * (8 if dtype == ti.f64 else 4) > 0x7FFFFFFF:
        raise ValueError("Require positive capacities and workspace within the signed 32-bit byte range")
    for key, size in (
        ("src", capacity), ("dst", capacity), ("values", capacity), ("x", n), ("removed", n),
        ("residual", n), ("labels", n), ("forest", n), ("workspace", 10*n), ("limit", 1),
        ("status", 1), ("info", 2), ("state", 2), ("upstream_status", 1), ("flux", capacity), ("balance", n),
        *((key, n) for key in BOUNDARY_PORTS),
    ):
        if key in arrays and arrays[key].shape != (size,):
            raise ValueError(f"{key} must have length {size}")
    options = _Options(
        n, capacity, dtype, project, upstream_status is not None,
        _tolerance(atol, "atol", dtype), _tolerance(rtol, "rtol", dtype), flux is not None, boundary is not None,
    )
    dispatches = [(_kernel(options), ports)]
    if options.flux:
        outputs = ("src", "dst", "values", "state", "x", "status", "flux", "balance")
        dispatches.append((_flux_kernel(dtype, n, capacity), outputs))
    return tuple(dispatches), arrays, options


@lru_cache(maxsize=128)
def _kernel(options):
    n, capacity, dtype = options.n, options.capacity, options.dtype
    root, join = _forest()
    arithmetic = _arithmetic(dtype, n, capacity)
    nonfinite, invalid, product, add, ratio, _, accumulate, _, _ = arithmetic
    index = ti.types.ndarray(ti.i32, 1)
    vector = ti.types.ndarray(dtype, 1)
    # Five vertex vectors, then five reductions indexed by minimum vertex.
    rhs, y, r, p, ap, rho, tmp, tol, total, peak = (k*n for k in range(10))
    validate, boundary_row, conserve = boundary_actions(options, arithmetic, rhs, tmp, peak, total)
    mean_tol = 32 * (2.0**-23 if dtype == ti.f32 else 2.0**-52)

    @ti.func
    def prepare(
        src: ti.template(), dst: ti.template(), weights: ti.template(), count,
        b: ti.template(), removed: ti.template(), labels: ti.template(), sizes: ti.template(), w: ti.template(),
        fixed: ti.template(), prescribed: ti.template(), conductance: ti.template(), external: ti.template(),
    ):
        code = 0
        culprit = -1
        if ti.static(options.mixed):
            code = validate(fixed, prescribed, conductance, external)
        for i in range(n):
            sizes[i] = -1
            labels[i] = -1
            if nonfinite(b[i]):
                code = 2
            elif invalid(b[i]) and code == 0:
                code = 3
        for e in range(count):
            u, v, a = src[e], dst[e], weights[e]
            if u < 0 or u >= n or v < 0 or v >= n or nonfinite(a) or a < 0:
                code = 2
            elif invalid(a):
                if code == 0:
                    code = 3
            elif a > 0 and u != v:
                join(sizes, u, v)
        if code == 0:
            for i in range(n):
                g = root(sizes, i)
                if labels[g] < 0:
                    labels[g] = i
                labels[i] = labels[g]
            for i in range(n):
                sizes[i] = 0
                w[total+i] = dtype(0.0)
                w[peak+i] = dtype(0.0)
            for i in range(n):
                g = labels[i]
                sizes[g] += 1
            if ti.static(options.mixed):
                # A negative size marks a physical anchor. Zero is unused.
                for i in range(n):
                    if fixed[i] != 0 or conductance[i] > 0:
                        sizes[labels[i]] = -1
            for i in range(n):
                g = labels[i]
                if sizes[g] > 0:
                    w[total+g], bad = add(w[total+g], b[i])
                    if bad:
                        code = 3
            if ti.static(options.project):
                for g in range(n):
                    if sizes[g] <= 0:
                        continue
                    w[total+g], bad = ratio(w[total+g], ti.cast(sizes[g], dtype))
                    if bad:
                        code = 3
            for i in range(n):
                g = labels[i]
                removed[i] = w[total+g] if ti.static(options.project) else dtype(0.0)
                v, bad = add(b[i], -removed[i])
                if bad:
                    code = 3
                w[rhs+i] = v
                w[peak+g] = ti.max(w[peak+g], ti.abs(v))
                # Only a floating group pins its minimum vertex numerically.
                w[y+i] = dtype(0.0)
                w[r+i] = v if i != g else dtype(0.0)
                if ti.static(options.mixed):
                    if sizes[g] < 0:
                        # The initial full-row check supplies the free RHS.
                        w[r+i] = dtype(0.0)
                        if fixed[i] != 0:
                            w[y+i] = prescribed[i]
                w[p+i] = dtype(0.0)
                w[rho+i] = dtype(0.0)
            for g in range(n):
                if sizes[g] > 0:
                    w[tol+g], bad = accumulate(dtype(options.atol), dtype(options.rtol), w[peak+g])
                    if bad:
                        code = 3
                    if ti.static(not options.project):
                        if ti.abs(w[total+g]) > w[tol+g] and culprit < 0:
                            culprit = g
            if code == 0 and culprit >= 0:
                code = 6
        return code, culprit

    @ti.func
    def apply(
        src: ti.template(), dst: ti.template(), weights: ti.template(), count,
        v: ti.template(), start: ti.template(), w: ti.template(),
    ):
        bad = False
        for i in range(n):
            w[ap+i] = dtype(0.0)
        for e in range(count):
            u, j, a = src[e], dst[e], weights[e]
            if a > 0 and u != j:
                diff, lost = add(v[start+u], -v[start+j])
                q, failed = product(a, diff)
                w[ap+u], left = add(w[ap+u], q)
                w[ap+j], right = add(w[ap+j], -q)
                bad = bad or lost or failed or left or right
        return bad

    @ti.func
    def check(
        src: ti.template(), dst: ti.template(), weights: ti.template(), count, labels: ti.template(),
        sizes: ti.template(), w: ti.template(), x: ti.template(), residual: ti.template(), first,
        fixed: ti.template(), prescribed: ti.template(), conductance: ti.template(), external: ti.template(),
        exchange: ti.template(), reaction: ti.template(),
    ):
        # Check the rounded, gauge-shifted output. In particular, do not
        # accept the reduced recurrence residual as evidence for the pin.
        bad = False
        for i in range(n):
            w[total+i] = dtype(0.0)
            w[peak+i] = dtype(0.0)
            w[tmp+i] = dtype(0.0)
        for i in range(n):
            g = labels[i]
            if sizes[g] > 0:
                w[total+g], lost = add(w[total+g], w[y+i])
                bad = bad or lost
        for i in range(n):
            g = labels[i]
            if sizes[g] > 0:
                shift, lost = ratio(w[total+g], ti.cast(sizes[g], dtype))
                x[i], failed = add(w[y+i], -shift)
                bad = bad or lost or failed
            else:
                x[i] = w[y+i]
        bad_flux = apply(src, dst, weights, count, x, 0, w)
        bad = bad or bad_flux
        for i in range(n):
            g = labels[i]
            if ti.static(options.mixed):
                residual[i], exchange[i], reaction[i], lost = boundary_row(
                    fixed[i], prescribed[i], conductance[i], external[i], x[i], w[ap+i], w[rhs+i],
                )
                bad = bad or lost
                if first and sizes[g] < 0 and fixed[i] == 0:
                    w[r+i] = residual[i]
                    w[peak+g] = ti.max(w[peak+g], ti.abs(residual[i]), ti.abs(w[rhs+i]))
            else:
                residual[i], lost = add(w[rhs+i], -w[ap+i])
                bad = bad or lost
            if sizes[g] > 0:
                w[tmp+g], failed = add(w[tmp+g], x[i])
                w[peak+g] = ti.max(w[peak+g], ti.abs(x[i]))
                bad = bad or failed
        if ti.static(options.mixed):
            if first:
                for g in range(n):
                    if sizes[g] < 0:
                        w[tol+g], lost = accumulate(dtype(options.atol), dtype(options.rtol), w[peak+g])
                        bad = bad or lost
        for i in range(n):
            w[total+i] = dtype(0.0)
        pending = False
        for i in range(n):
            g = labels[i]
            if ti.abs(residual[i]) > w[tol+g]:
                pending = True
                w[total+g] = dtype(1.0)
        for g in range(n):
            if sizes[g] > 0:
                mean, lost = ratio(w[tmp+g], ti.cast(sizes[g], dtype))
                bound, failed = product(dtype(mean_tol), w[peak+g])
                bad = bad or lost or failed or ti.abs(mean) > bound
        return pending, bad

    @ti.func
    def step(
        src: ti.template(), dst: ti.template(), weights: ti.template(), count,
        labels: ti.template(), w: ti.template(), first,
        sizes: ti.template(), fixed: ti.template(), conductance: ti.template(),
    ):
        # Independent reduced CG recurrences. A converged group has zero
        # direction and never participates in another group's dot products.
        bad = False
        for i in range(n):
            w[tmp+i] = dtype(0.0)
        for i in range(n):
            g = labels[i]
            if w[total+g] != 0:
                w[tmp+g], lost = accumulate(w[tmp+g], w[r+i], w[r+i])
                bad = bad or lost
        for g in range(n):
            if w[total+g] != 0:
                new_rho = w[tmp+g]
                beta = dtype(0.0)
                if not first:
                    beta, lost = ratio(new_rho, w[rho+g])
                    bad = bad or lost
                bad = bad or new_rho <= 0
                w[rho+g] = new_rho
                w[tmp+g] = beta
        for i in range(n):
            g = labels[i]
            if w[total+g] != 0:
                w[p+i], lost = accumulate(w[r+i], w[tmp+g], w[p+i])
                bad = bad or lost
            else:
                w[p+i] = dtype(0.0)
        bad_flux = apply(src, dst, weights, count, w, p, w)
        bad = bad or bad_flux
        if ti.static(options.mixed):
            for i in range(n):
                w[ap+i], lost = accumulate(w[ap+i], conductance[i], w[p+i])
                bad = bad or lost
        for i in range(n):
            w[tmp+i] = dtype(0.0)
        for i in range(n):
            g = labels[i]
            w[tmp+g], lost = accumulate(w[tmp+g], w[p+i], w[ap+i])
            bad = bad or lost
        for g in range(n):
            if w[total+g] != 0:
                denominator = w[tmp+g]
                w[tmp+g], lost = ratio(w[rho+g], denominator)
                bad = bad or lost or denominator <= 0
        for i in range(n):
            g = labels[i]
            free = i != g
            if ti.static(options.mixed):
                if sizes[g] < 0:
                    free = fixed[i] == 0
            if free and w[total+g] != 0:
                w[y+i], lost = accumulate(w[y+i], w[tmp+g], w[p+i])
                w[r+i], failed = accumulate(w[r+i], -w[tmp+g], w[ap+i])
                bad = bad or lost or failed
        return bad

    @ti.func
    def solve_one(
        src: ti.template(), dst: ti.template(), weights: ti.template(), b: ti.template(), x: ti.template(),
        removed: ti.template(), residual: ti.template(), labels: ti.template(), sizes: ti.template(), w: ti.template(),
        limit: ti.template(), status: ti.template(), info: ti.template(), state: ti.template(), upstream: ti.template(),
        fixed: ti.template(), prescribed: ti.template(), conductance: ti.template(), external: ti.template(),
        exchange: ti.template(), reaction: ti.template(),
    ):
        code = 0
        steps = 0
        culprit = -1
        count = state[0]
        if ti.static(options.chained):
            if upstream[0] != 0:
                code = 5
        if code == 0:
            if count < 0 or count > capacity or state[1] != 0:
                code = 4
            elif limit[0] < 0:
                code = 2
            else:
                code, culprit = prepare(
                    src, dst, weights, count, b, removed, labels, sizes, w,
                    fixed, prescribed, conductance, external,
                )
        while code == 0:
            pending, bad = check(
                src, dst, weights, count, labels, sizes, w, x, residual, steps == 0,
                fixed, prescribed, conductance, external, exchange, reaction,
            )
            if bad:
                code = 3
            elif not pending:
                if ti.static(options.mixed):
                    if conserve(labels, w, exchange, reaction):
                        code = 3
                break
            elif steps == limit[0]:
                code = 1
            else:
                failed = step(src, dst, weights, count, labels, w, steps == 0, sizes, fixed, conductance)
                if failed:
                    code = 3
                steps += 1
        if code != 0:
            for i in range(n):
                x[i] = dtype(0.0)
                removed[i] = dtype(0.0)
                residual[i] = dtype(0.0)
                labels[i] = -1
                if ti.static(options.mixed):
                    exchange[i] = dtype(0.0)
                    reaction[i] = dtype(0.0)
        info[0] = steps
        info[1] = culprit if code == 6 else -1
        status[0] = code

    @ti.kernel
    def solve(
        src: index, dst: index, weights: vector, b: vector, x: vector, removed: vector,
        residual: vector, labels: index, sizes: index, w: vector, limit: index, status: index,
        info: index, state: index, upstream: index,
    ):
        # Unused template arguments disappear at specialization. Preserve
        # the original kernel's arguments and binding layout.
        for _ in range(1):
            solve_one(
                src, dst, weights, b, x, removed, residual, labels, sizes, w, limit, status, info, state, upstream,
                labels, b, b, b, x, x,
            )

    @ti.kernel
    def solve_mixed(
        src: index, dst: index, weights: vector, b: vector, x: vector, removed: vector,
        residual: vector, labels: index, sizes: index, w: vector, limit: index, status: index,
        info: index, state: index, upstream: index,
        fixed: index, prescribed: vector, conductance: vector, external: vector, exchange: vector, reaction: vector,
    ):
        for _ in range(1):
            solve_one(
                src, dst, weights, b, x, removed, residual, labels, sizes, w, limit, status, info, state, upstream,
                fixed, prescribed, conductance, external, exchange, reaction,
            )

    return solve_mixed if options.mixed else solve


@lru_cache(maxsize=128)
def _flux_kernel(dtype, n, capacity):
    index = ti.types.ndarray(ti.i32, 1)
    vector = ti.types.ndarray(dtype, 1)

    @ti.kernel
    def consume(
        src: index, dst: index, weights: vector, state: index, x: vector, status: index,
        flux: vector, balance: vector,
    ):
        for _ in range(1):
            for i in range(n):
                balance[i] = dtype(0.0)
            for e in range(capacity):
                flux[e] = dtype(0.0)
            if status[0] == 0:
                for e in range(state[0]):
                    u, v = src[e], dst[e]
                    if u != v and weights[e] > 0:
                        q = weights[e] * (x[u] - x[v])
                        flux[e] = q
                        balance[u] = balance[u] + q
                        balance[v] = balance[v] - q

    return consume


def device_laplacian_solve(
    src, dst, weights, b, x, removed, residual, labels, forest, workspace, limit, status, info,
    *, extent, project=False, upstream_status=None, atol=0.0, rtol=1e-5, flux=None, balance=None, boundary=None,
):
    """Solve a weighted edge list with optional prescribed potentials and exchange.

    Use disjoint live 1D ndarrays. The DeviceExtent counts active records
    in src, dst and weights. Each contributes once in both endpoint rows.
    Nonnegative weights only. Zero weights and loops transmit no flux.
    Supply N entries for b, x, removed, residual, labels and forest, and
    10*N for workspace. Use i32 for endpoints, labels, forest, limit[1],
    status[1], info[2] and optional upstream_status[1], otherwise one common
    f32 or native f64. Scratch forest and workspace have no output contract.

    Optional boundary=(fixed, prescribed, conductance, external, exchange,
    reaction) contains six additional length-N arrays. fixed is an i32
    0/1 mask. Set x=prescribed at those vertices. All other arrays use the
    common float type. Return outward exchange=conductance*(x-external)
    and injection reaction=Lx+exchange-b on fixed vertices only. Components
    with any fixed potential or positive conductance keep their original
    loads and absolute potentials. Check each free row against b-removed
    and check total supply against total exchange within each group.

    Only floating components use the zero-mean gauge and the following rule.
    By default require abs(sum(b)) <= atol + rtol*max(abs(b)) per component.
    project=True explicitly subtracts the component mean instead. On success
    labels give minimum vertex IDs, removed gives the per-vertex correction
    (zero by default), residual = (b - removed) - Lx satisfies the same
    infinity bound scaled by b - removed, including the numerical pins.

    Optionally supply flux[capacity] and balance[N] together. A second
    device dispatch consumes successful x and writes oriented edge flux
    and net outward vertex flux. Failure and inactive slots give zeros.

    status[0]: 0 success, 1 step budget exhausted, 2 invalid input, 3 arithmetic
    or gauge failure, 4 invalid extent, 5 upstream failure, 6 incompatible.
    info holds attempted steps and the first incompatible label (-1 otherwise).
    Gate downstream use on success. Failure clears x, removed and residual
    and any boundary outputs, and invalidates labels. Keep inputs stable until execution completes.
    """
    dispatches, arrays, _ = prepare_laplacian(
        src, dst, weights, b, x, removed, residual, labels, forest, workspace, limit, status, info,
        extent, project, upstream_status, atol, rtol, flux, balance, boundary,
    )
    for kernel, ports in dispatches:
        kernel(*(arrays[k] for k in ports))
