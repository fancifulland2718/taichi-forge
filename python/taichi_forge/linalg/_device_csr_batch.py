"""Equal-capacity slots with independently variable CSR prefixes."""

from dataclasses import dataclass
from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._operations._device_sparse import check_sparse_arrays
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.linalg._device_csr_block_preconditioner import bind_blocks
from taichi_forge.linalg._device_csr_gmres import workspace_size
from taichi_forge.linalg._device_csr_krylov import _arithmetic, _batch_index_check, solve_kernel
from taichi_forge.linalg._device_csr_solve import SolveOptions, _check_method, _tolerance


@dataclass(frozen=True)
class ProductOptions:
    order: int
    capacity: int
    dtype: object
    slots: int
    chained: bool
    cols: int
    rectangular: bool
    transpose: bool


def _layout(arrays, upstream_status, *, transpose=False, restart=0, block_minres=False, single=False):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device CSR batches do not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device CSR batches require CPU, CUDA or Vulkan")
    if upstream_status is not None:
        arrays["upstream_status"] = upstream_status
    dtype = check_sparse_arrays(
        arrays, ("row_offsets", "column_indices", "orders", "shapes", "states",
                 "limit", "status", "iterations", "upstream_status")
    )
    cols = int(arrays["out" if transpose else "x"].shape[0])
    entries = int(arrays["values"].shape[0])
    if "shapes" in arrays:
        slots, odd = divmod(int(arrays["shapes"].shape[0]), 2)
        if odd:
            raise ValueError("shapes must have two elements per slot")
        rows = int(arrays["row_offsets"].shape[0]) - slots
    else:
        slots = 1 if single else int(arrays["orders"].shape[0])
        rows = cols
    if min(slots, rows, cols, entries) <= 0 or any(size % slots for size in (rows, cols, entries)):
        raise ValueError("Each slot requires positive, equal storage bounds for rows, columns and entries")
    # Python integers here. check_sparse_arrays also bounds every complete
    # allocation (including workspace) in bytes before any i32 device math.
    sizes = dict(
        row_offsets=rows + slots, column_indices=entries, states=2 * slots, b=rows, weights=rows,
        x=rows if transpose else cols, out=cols if transpose else rows, gradient=cols, direction=cols,
        lower=cols, upper=cols, scale=cols, error=slots, residual=cols, initial=cols, inverse_diagonal=cols,
        workspace=5 * cols if block_minres else slots * workspace_size(cols // slots, restart),
        limit=slots, status=slots, iterations=slots,
        upstream_status=slots,
    )
    for name, size in sizes.items():
        if name in arrays and arrays[name].shape != (size,):
            raise ValueError(f"{name} must have length {size} for this batch")
    return rows // slots, cols // slots, entries // slots, dtype, slots


def prepare_batch_solve(
    row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
    *, orders, states, method, preconditioner, initial, upstream_status, atol, rtol,
    restart=None, transpose=False, inverse_diagonal=None, block_cholesky=None,
):
    restart, preconditioner = _check_method(method, preconditioner, restart, transpose, inverse_diagonal)
    arrays = dict(
        row_offsets=row_offsets, column_indices=column_indices, values=values, b=b, x=x,
        residual=residual, workspace=workspace, limit=limit, status=status, iterations=iterations, states=states,
    )
    ports = tuple(arrays)
    arrays["orders"] = orders
    if initial is not None:
        arrays["initial"] = initial
    if inverse_diagonal is not None:
        arrays["inverse_diagonal"] = inverse_diagonal
    order, _, capacity, dtype, slots = _layout(
        arrays, upstream_status, restart=restart, block_minres=block_cholesky is not None and method == "minres",
    )
    width = bind_blocks(arrays, block_cholesky, dtype, order, slots, method, preconditioner)
    options = SolveOptions(
        order, capacity, dtype, method, preconditioner, _tolerance(atol, "atol", dtype),
        _tolerance(rtol, "rtol", dtype), initial is not None, upstream_status is not None, slots, restart, transpose, width,
    )
    ports += ("initial" if options.warm else "b", "upstream_status" if options.chained else "states", "orders")
    if inverse_diagonal is not None:
        ports += ("inverse_diagonal",)
    if width:
        ports += ("block_factor", "block_status")
    return solve_kernel(options), ports, arrays, options


@lru_cache(maxsize=128)
def _matvec_kernel(options):
    rows, cols, capacity, dtype = options.order, options.cols, options.capacity, options.dtype
    index = ti.types.ndarray(ti.i32, 1)
    vector = ti.types.ndarray(dtype, 1)
    check = _batch_index_check(rows, capacity, cols)
    nonfinite, invalid, _, _, _, _, accumulate, row, _ = _arithmetic(dtype, rows, capacity)
    inputs, outputs = (rows, cols) if options.transpose else (cols, rows)

    @ti.kernel
    def multiply(
        offsets: index, columns: index, values: vector, x: vector, out: vector,
        status: index, dimensions: index, states: index, upstream: index,
    ):
        for slot in range(options.slots):
            m = 0
            n = 0
            if ti.static(options.rectangular):
                m = dimensions[2 * slot]
                n = dimensions[2 * slot + 1]
            else:
                m = dimensions[slot]
                n = m
            start = slot * inputs
            dst = slot * outputs
            prior = 0
            if ti.static(options.chained):
                prior = upstream[slot]
            code = check(offsets, columns, states, prior, slot, m, n)
            if code == 0:
                for j in range(states[2 * slot]):
                    value = values[slot * capacity + j]
                    if nonfinite(value):
                        code = 2
                    elif invalid(value) and code == 0:
                        code = 3
                for i in range(m if ti.static(options.transpose) else n):
                    if nonfinite(x[start + i]):
                        code = 2
                    elif invalid(x[start + i]) and code == 0:
                        code = 3
            for j in range(outputs):
                out[dst + j] = dtype(0.0)
            if code == 0:
                for i in range(m):
                    if ti.static(options.transpose):
                        r = slot * (rows + 1) + i
                        for j in range(offsets[r], offsets[r + 1]):
                            k = slot * capacity + j
                            col = dst + columns[k]
                            value, bad = accumulate(out[col], values[k], x[start + i])
                            out[col] = value
                            if bad:
                                code = 3
                    else:
                        ax, bad = row(offsets, columns, values, x, i, slot, start)
                        out[dst + i] = ax
                        if bad:
                            code = 3
            if code != 0:
                for j in range(outputs):
                    out[dst + j] = dtype(0.0)
            status[slot] = code

    return multiply


def prepare_batch_matvec(
    row_offsets, column_indices, values, x, out, status,
    *, orders, states, upstream_status, shapes=None, transpose=False,
):
    if (orders is None) == (shapes is None):
        raise ValueError("Specify exactly one of orders or shapes")
    if not isinstance(transpose, bool):
        raise TypeError("transpose must be a bool")
    arrays = dict(
        row_offsets=row_offsets, column_indices=column_indices, values=values, x=x, out=out, status=status,
    )
    if shapes is None:
        arrays["orders"] = orders
    else:
        arrays["shapes"] = shapes
    arrays["states"] = states
    ports = tuple(arrays) + ("upstream_status" if upstream_status is not None else "states",)
    rows, cols, capacity, dtype, slots = _layout(arrays, upstream_status, transpose=transpose)
    options = ProductOptions(
        rows, capacity, dtype, slots, upstream_status is not None, cols, shapes is not None, transpose,
    )
    return _matvec_kernel(options), ports, arrays, options


def device_csr_batch_solve(
    row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
    *, orders, states, method="cg", preconditioner=None, initial=None, upstream_status=None, atol=1e-5, rtol=0.0,
    restart=None, transpose=False, inverse_diagonal=None, block_cholesky=None,
):
    """Solve each independent, fully stored square CSR system in one device kernel.

    Optional block_cholesky=(factor, factor_status) follows device_csr_solve.
    Supply [S*(N//d),d,d] and i32[S*(N//d)] in slot order. The positive
    block width d must divide N and each active order (otherwise status 2).
    Skip unused blocks. Block MINRES needs 5*N scratch per slot.

    Each of S slots owns N+1 local offsets, M local columns and values,
    N elements per vector and 4*N scratch except for GMRES and block MINRES. S = len(orders),
    N = len(x)//S, M = len(values)//S. Supply disjoint flat scalar ndarrays.
    Use i32 for indices, orders, interleaved states (count, overflow),
    limit, status, iterations and optional upstream_status (one per slot
    except states). All floating arrays must share f32 or f64.

    Use CG or Jacobi CG for SPD systems and unpreconditioned BiCGSTAB
    for general systems. MINRES requires fully stored
    symmetric nonsingular matrices. For general nonsingular systems use
    method='gmres', optionally with transpose=True. Both accept an optional
    read-only inverse_diagonal as in device_csr_solve. Supply N entries per
    slot. Only the active prefix is read. For GMRES reserve
    (r+2)*N + r*r + 4*r + 1 scratch elements per slot, r=min(restart,N),
    restart in [1,32] (default 16). Active order caps each cycle, with
    one total Arnoldi budget per slot. Use the device_csr_solve tolerances
    and true residual test. Status 6 disables a zero-order slot and 7
    indicates MINRES or GMRES cannot continue (single-system code 6).
    Output vectors have zero tails. Only the first orders[s]
    seed elements are used. Reset or remap initial on identity change.
    """
    kernel, ports, arrays, _ = prepare_batch_solve(
        row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
        orders=orders, states=states, method=method, preconditioner=preconditioner, initial=initial,
        upstream_status=upstream_status, atol=atol, rtol=rtol, restart=restart, transpose=transpose,
        inverse_diagonal=inverse_diagonal, block_cholesky=block_cholesky,
    )
    kernel(*(arrays[name] for name in ports))


def device_csr_batch_matvec(
    row_offsets, column_indices, values, x, out, status,
    *, orders=None, states, upstream_status=None, shapes=None, transpose=False,
):
    """Compute J*x (or J^T*x with transpose=True) per independent CSR slot.

    Supply square orders or interleaved i32 shapes (rows, cols). With shapes,
    the row bound is the offset stride minus one. The column bound comes from
    x for J*x and out for J^T*x. Only active entries are read. A (0, 0) shape
    disables a slot. Pass upstream_status to select successful results.
    Nonzero upstream status gives code 5 for active slots. Only status 0
    produces a product. Failed slots and output tails are zeroed.
    """
    kernel, ports, arrays, _ = prepare_batch_matvec(
        row_offsets, column_indices, values, x, out, status,
        orders=orders, states=states, upstream_status=upstream_status, shapes=shapes, transpose=transpose,
    )
    kernel(*(arrays[name] for name in ports))
