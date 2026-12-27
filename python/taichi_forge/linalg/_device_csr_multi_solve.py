"""Independent Krylov solves on dense columns sharing a mutable square CSR."""

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._operations._device_sparse import bind_array, check_sparse_arrays
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.linalg._device_csr_gmres import workspace_size
from taichi_forge.linalg._device_csr_krylov import solve_kernel
from taichi_forge.linalg._device_csr_matmul import _dense_layout
from taichi_forge.linalg._device_csr_solve import SolveOptions, _check_method, _tolerance


def prepare_multi_solve(
    row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
    *, extent, orders, states, method, restart, transpose, initial, upstream_status, atol, rtol,
):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device CSR solves do not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device CSR solves require CPU, CUDA or Vulkan")
    if not isinstance(method, str) or method not in ("cg", "gmres"):
        raise ValueError("method must be 'cg' or 'gmres'")
    restart, _ = _check_method(method, None, restart, transpose, None)
    batched = extent is None
    if batched:
        if orders is None or states is None:
            raise ValueError("Supply extent or both orders and states")
    elif orders is not None or states is not None:
        raise ValueError("extent cannot be combined with orders or states")
    elif not isinstance(extent, DeviceExtent):
        raise TypeError("extent must be a DeviceExtent")

    arrays = dict(
        row_offsets=row_offsets, column_indices=column_indices, values=values, workspace=workspace,
        limit=limit, status=status, iterations=iterations, states=states if batched else extent.state,
    )
    if batched:
        arrays["orders"] = orders
    if upstream_status is not None:
        arrays["upstream_status"] = upstream_status
    dtype = check_sparse_arrays(arrays, arrays.keys() - {"values", "workspace"})
    if not isinstance(b, ScalarNdarray):
        raise TypeError("b must be a dense scalar ndarray")
    order, _, width, slots = _dense_layout(b.shape, b.shape, dtype, batched, False)
    for name, buf in (("b", b), ("x", x), ("residual", residual)):
        bind_array(arrays, name, buf, dtype, b.shape)
    if initial is not None:
        bind_array(arrays, "initial", initial, dtype, b.shape)

    capacity, remainder = divmod(int(values.shape[0]), slots)
    if capacity <= 0 or remainder or column_indices.shape != values.shape:
        raise ValueError("Each slot needs equal positive capacity for columns and values")
    if not batched and extent.capacity != capacity:
        raise ValueError("extent capacity must match the CSR storage")
    # Keep all products in host integers until complete allocations have
    # passed the signed byte limits in check_sparse_arrays and _dense_layout.
    size = workspace_size(order, restart)
    for name, stride in (
        ("row_offsets", order + 1), ("orders", 1), ("states", 2), ("upstream_status", 1),
        ("workspace", width * size), ("limit", width), ("status", width), ("iterations", width),
    ):
        if name in arrays and arrays[name].shape != (slots * stride,):
            raise ValueError(f"{name} must have length {slots * stride}")

    options = SolveOptions(
        order, capacity, dtype, method, None, _tolerance(atol, "atol", dtype), _tolerance(rtol, "rtol", dtype),
        initial is not None, upstream_status is not None, slots if batched else 0, restart, transpose,
        rhs_columns=width,
    )
    ports = (
        "row_offsets", "column_indices", "values", "b", "x", "residual", "workspace", "limit", "status",
        "iterations", "states", "initial" if options.warm else "b",
        "upstream_status" if options.chained else "states", "orders" if batched else "states",
    )
    return solve_kernel(options), ports, arrays, options


def device_csr_multi_solve(
    row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
    *, extent=None, orders=None, states=None, method="cg", restart=None, transpose=False,
    initial=None, upstream_status=None, atol=1e-5, rtol=0.0,
):
    """Solve op(A) X = B with independent columns sharing each device CSR.

    For one DeviceExtent use (N,K) arrays for b, x, residual and optional
    initial. For a batch use (S,N,K) with orders and states as in
    device_csr_batch_solve. Use disjoint scalar ndarrays. Each matrix has
    one optional upstream_status. limit, status and iterations are flat i32
    arrays indexed by slot*K + column. Start at zero if initial is omitted.

    Use CG for fully stored SPD matrices or GMRES for general nonsingular
    matrices. Only GMRES accepts transpose=True or restart (1..32, default
    16). Reserve a flat workspace of 4*N elements per column for CG or
    (r+2)*N+r*r+4*r+1 for GMRES with r=min(restart,N). No preconditioning.

    Status 0 requires the stored solution's true residual norm to be at
    most max(atol, rtol*norm(b_column)). Status 1 retains the latest x and
    residual. Higher codes follow device_csr_solve or device_csr_batch_solve
    respectively and clear that column. Tails are zero. Pass status to
    the matching CSR matmul as upstream_status with column_status=True.
    """
    kernel, ports, arrays, _ = prepare_multi_solve(
        row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
        extent=extent, orders=orders, states=states, method=method, restart=restart, transpose=transpose,
        initial=initial, upstream_status=upstream_status, atol=atol, rtol=rtol,
    )
    kernel(*(arrays[name] for name in ports))
