"""Equal-capacity slots with independently variable square CSR prefixes."""

from dataclasses import dataclass
from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._operations._device_sparse import check_sparse_arrays
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.linalg._device_csr_krylov import _arithmetic, _batch_index_check, solve_kernel
from taichi_forge.linalg._device_csr_solve import SolveOptions, _check_method, _tolerance


@dataclass(frozen=True)
class ProductOptions:
    order: int
    capacity: int
    dtype: object
    slots: int
    chained: bool


def _layout(arrays, upstream_status):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device CSR batches do not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device CSR batches require CPU, CUDA or Vulkan")
    if upstream_status is not None:
        arrays["upstream_status"] = upstream_status
    dtype = check_sparse_arrays(
        arrays, ("row_offsets", "column_indices", "orders", "states", "limit", "status", "iterations", "upstream_status")
    )
    slots = int(arrays["orders"].shape[0])
    vectors = int(arrays["x"].shape[0])
    entries = int(arrays["values"].shape[0])
    if min(slots, vectors, entries) <= 0 or vectors % slots or entries % slots:
        raise ValueError("x and values must have positive lengths divisible by the positive length of orders")
    # Python integers here. check_sparse_arrays also bounds every complete
    # allocation (including workspace) in bytes before any i32 device math.
    sizes = dict(
        row_offsets=vectors + slots, column_indices=entries, states=2 * slots, b=vectors, residual=vectors,
        initial=vectors, out=vectors, workspace=4 * vectors, limit=slots, status=slots, iterations=slots,
        upstream_status=slots,
    )
    for name, size in sizes.items():
        if name in arrays and arrays[name].shape != (size,):
            raise ValueError(f"{name} must have length {size} for this batch")
    return vectors // slots, entries // slots, dtype, slots


def prepare_batch_solve(
    row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
    *, orders, states, method, preconditioner, initial, upstream_status, atol, rtol,
):
    _check_method(method, preconditioner)
    arrays = dict(
        row_offsets=row_offsets, column_indices=column_indices, values=values, b=b, x=x,
        residual=residual, workspace=workspace, limit=limit, status=status, iterations=iterations, states=states,
    )
    ports = tuple(arrays)
    arrays["orders"] = orders
    if initial is not None:
        arrays["initial"] = initial
    order, capacity, dtype, slots = _layout(arrays, upstream_status)
    options = SolveOptions(
        order, capacity, dtype, method, preconditioner, _tolerance(atol, "atol", dtype),
        _tolerance(rtol, "rtol", dtype), initial is not None, upstream_status is not None, slots,
    )
    ports += ("initial" if options.warm else "b", "upstream_status" if options.chained else "states", "orders")
    return solve_kernel(options), ports, arrays, options


@lru_cache(maxsize=128)
def _matvec_kernel(options):
    order, capacity, dtype = options.order, options.capacity, options.dtype
    index = ti.types.ndarray(ti.i32, 1)
    vector = ti.types.ndarray(dtype, 1)
    check = _batch_index_check(order, capacity)
    nonfinite, invalid, _, _, _, _, _, row, _ = _arithmetic(dtype, order, capacity)

    @ti.kernel
    def multiply(
        offsets: index, columns: index, values: vector, x: vector, out: vector,
        status: index, orders: index, states: index, upstream: index,
    ):
        for slot in range(options.slots):
            n = orders[slot]
            start = slot * order
            prior = 0
            if ti.static(options.chained):
                prior = upstream[slot]
            code = check(offsets, columns, states, prior, slot, n)
            if code == 0:
                for j in range(states[2 * slot]):
                    value = values[slot * capacity + j]
                    if nonfinite(value):
                        code = 2
                    elif invalid(value) and code == 0:
                        code = 3
                for i in range(n):
                    if nonfinite(x[start + i]):
                        code = 2
                    elif invalid(x[start + i]) and code == 0:
                        code = 3
            if code == 0:
                for i in range(n):
                    ax, bad = row(offsets, columns, values, x, i, slot, start)
                    if bad:
                        code = 3
                    out[start + i] = ax
            for i in range(order):
                if code != 0 or i >= n:
                    out[start + i] = dtype(0.0)
            status[slot] = code

    return multiply


def prepare_batch_matvec(row_offsets, column_indices, values, x, out, status, *, orders, states, upstream_status):
    arrays = dict(
        row_offsets=row_offsets, column_indices=column_indices, values=values, x=x,
        out=out, status=status, orders=orders, states=states,
    )
    ports = tuple(arrays) + ("upstream_status" if upstream_status is not None else "states",)
    options = ProductOptions(*_layout(arrays, upstream_status), upstream_status is not None)
    return _matvec_kernel(options), ports, arrays, options


def device_csr_batch_solve(
    row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
    *, orders, states, method="cg", preconditioner=None, initial=None, upstream_status=None, atol=1e-5, rtol=0.0,
):
    """Solve each independent, fully stored square CSR system in one device kernel.

    Each of S slots owns N+1 local offsets, M local columns and values,
    N elements per vector and 4*N scratch elements. S = len(orders),
    N = len(x)//S, M = len(values)//S. Supply disjoint flat scalar ndarrays.
    Use i32 for indices, orders, interleaved states (count, overflow),
    limit, status, iterations and optional upstream_status (one per slot
    except states). All floating arrays must share f32 or f64.

    Use CG or Jacobi CG for SPD systems and unpreconditioned BiCGSTAB
    for general systems. Each slot follows device_csr_solve, including
    the true residual test and status codes. Order zero disables a slot
    (code 6). Output vectors have zero tails. Only the first orders[s]
    seed elements are used. Reset or remap initial on identity change.
    """
    kernel, ports, arrays, _ = prepare_batch_solve(
        row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
        orders=orders, states=states, method=method, preconditioner=preconditioner, initial=initial,
        upstream_status=upstream_status, atol=atol, rtol=rtol,
    )
    kernel(*(arrays[name] for name in ports))


def device_csr_batch_matvec(row_offsets, column_indices, values, x, out, status, *, orders, states, upstream_status=None):
    """Compute A*x per slot with the layout and checks of device_csr_batch_solve.

    Pass the solver status as upstream_status to select converged slots.
    An active slot with nonzero upstream status returns 5. Only status 0
    produces a product. Inactive elements and failed slots are zeroed.
    """
    kernel, ports, arrays, _ = prepare_batch_matvec(
        row_offsets, column_indices, values, x, out, status,
        orders=orders, states=states, upstream_status=upstream_status,
    )
    kernel(*(arrays[name] for name in ports))
