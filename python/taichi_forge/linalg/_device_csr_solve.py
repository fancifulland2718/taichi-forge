"""Solve a small square system assembled in a bounded device CSR prefix."""

from dataclasses import dataclass
import math
import operator
from numbers import Real
import struct

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._operations._device_sparse import check_sparse_arrays
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.linalg._device_csr_block_preconditioner import bind_blocks
from taichi_forge.linalg._device_csr_gmres import workspace_size
from taichi_forge.linalg._device_csr_krylov import solve_kernel


@dataclass(frozen=True)
class SolveOptions:
    order: int
    capacity: int
    dtype: object
    method: str
    preconditioner: str | None
    atol: float
    rtol: float
    warm: bool
    chained: bool
    slots: int = 0
    restart: int = 0
    transpose: bool = False
    block_width: int = 0
    rhs_columns: int = 0


def _check_method(method, preconditioner, restart, transpose, inverse_diagonal):
    if not isinstance(method, str) or method not in ("cg", "bicgstab", "minres", "gmres"):
        raise ValueError("method must be 'cg', 'bicgstab', 'minres' or 'gmres'")
    if preconditioner is not None and (
        not isinstance(preconditioner, str) or preconditioner != "jacobi" or method != "cg"
    ):
        raise ValueError("Only CG supports preconditioner='jacobi'")
    if inverse_diagonal is not None:
        if method not in ("minres", "gmres") or preconditioner is not None:
            raise ValueError("inverse_diagonal requires MINRES or GMRES without another preconditioner")
        preconditioner = "inverse_diagonal"
    if not isinstance(transpose, bool):
        raise TypeError("transpose must be a bool")
    if method != "gmres":
        if restart is not None or transpose:
            raise ValueError("restart and transpose=True require method='gmres'")
        return 0, preconditioner
    if restart is None:
        return 16, preconditioner
    if isinstance(restart, bool):
        raise TypeError("restart must be an integer from 1 to 32")
    restart = operator.index(restart)
    if not 1 <= restart <= 32:
        raise ValueError("restart must be an integer from 1 to 32")
    return restart, preconditioner


def _tolerance(value, name, dtype):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    try:
        rounded = float(value)
        if dtype == ti.f32:
            rounded = struct.unpack("f", struct.pack("f", rounded))[0]
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds the {dtype} range") from exc
    minimum = 2.0**(-126 if dtype == ti.f32 else -1022)
    if value == 0:
        return 0.0
    if not math.isfinite(rounded) or rounded < minimum:
        raise ValueError(f"{name} must be zero or round to a positive normal {dtype}")
    return rounded


def prepare_solve(
    row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
    *, extent, method, preconditioner, initial, upstream_status, atol, rtol,
    restart=None, transpose=False, inverse_diagonal=None, block_cholesky=None,
):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device CSR solve does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device CSR solve requires CPU, CUDA or Vulkan")
    if not isinstance(extent, DeviceExtent):
        raise TypeError("extent must be a DeviceExtent")
    restart, preconditioner = _check_method(method, preconditioner, restart, transpose, inverse_diagonal)
    arrays = dict(
        row_offsets=row_offsets, column_indices=column_indices, values=values, b=b, x=x,
        residual=residual, workspace=workspace, limit=limit, status=status, iterations=iterations,
        state=extent.state,
    )
    ports = tuple(arrays)
    if initial is not None:
        arrays["initial"] = initial
    if inverse_diagonal is not None:
        arrays["inverse_diagonal"] = inverse_diagonal
    if upstream_status is not None:
        arrays["upstream_status"] = upstream_status
    dtype = check_sparse_arrays(
        arrays, ("row_offsets", "column_indices", "limit", "status", "iterations", "state", "upstream_status")
    )
    n, capacity = int(b.shape[0]), extent.capacity
    if capacity <= 0 or values.shape != (capacity,) or column_indices.shape != (capacity,):
        raise ValueError("column_indices and values must match the positive extent capacity")
    if n <= 0 or row_offsets.shape != (n + 1,):
        raise ValueError("row_offsets must have one more element than the positive order of the system")
    for name in ("x", "residual", "initial", "inverse_diagonal"):
        if name in arrays and arrays[name].shape != (n,):
            raise ValueError(f"{name} must have the same length as b")
    width = bind_blocks(arrays, block_cholesky, dtype, n, 1, method, preconditioner)
    size = 5 * n if width and method == "minres" else workspace_size(n, restart)
    if workspace.shape != (size,):
        raise ValueError(f"workspace must have length {size}")
    for name in ("limit", "status", "iterations", "upstream_status"):
        if name in arrays and arrays[name].shape != (1,):
            raise ValueError(f"{name} must have length one")
    options = SolveOptions(
        n, capacity, dtype, method, preconditioner, _tolerance(atol, "atol", dtype), _tolerance(rtol, "rtol", dtype),
        initial is not None, upstream_status is not None, restart=restart, transpose=transpose, block_width=width,
    )
    # Unused read-only arguments share an existing input port. No hidden buffers.
    ports += ("initial" if options.warm else "b", "upstream_status" if options.chained else "state")
    if inverse_diagonal is not None:
        ports += ("inverse_diagonal",)
    if width:
        ports += ("block_factor", "block_status")
    return solve_kernel(options), ports, arrays, options


def device_csr_solve(
    row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
    *, extent, method="cg", preconditioner=None, initial=None, upstream_status=None, atol=1e-5, rtol=0.0,
    restart=None, transpose=False, inverse_diagonal=None, block_cholesky=None,
):
    """Solve A x = b on the current device using a mutable square CSR prefix.

    Use CG only for a fully stored symmetric positive definite operator.
    Optional 'jacobi' uses the sum of each row's diagonal contributions.
    Use method='bicgstab' without preconditioning for nonsymmetric systems.
    Use method='minres' for real symmetric nonsingular systems, including
    indefinite matrices. Symmetry is not tested.
    For general nonsingular matrices use method='gmres'
    with restart in [1, 32] (default 16). Set transpose=True only with
    GMRES to solve A.T x = b directly from the same CSR. Count Arnoldi
    steps across cycles and check the stored x against that operator.
    For MINRES and GMRES, optionally pass a separate read-only vector
    inverse_diagonal=P of positive normal inverse scales, fixed during
    the solve. MINRES uses sqrt(P) on both sides. GMRES uses op(A) P.
    Invalid entries return 2, unrepresentable arithmetic returns 3.
    All allow unsorted repeated columns. Start at zero or a separate initial.

    For CG, MINRES or GMRES, block_cholesky=(factor, factor_status) selects
    an exclusive SPD preconditioner. Use device_cholesky_factor outputs
    [n//d,d,d] and i32[n//d] in contiguous row groups of width d dividing n.
    Keep both fixed during the solve. A failed factor returns 5, an invalid
    lower triangle returns 2. Block MINRES needs 5*n workspace entries.

    Other arrays are disjoint rank-one scalar ndarrays. CSR indices, limit, status,
    iterations and optional upstream_status use i32. The latter four each
    have one element. Use f32 or f64 throughout the floating arrays, with
    n entries per vector. For GMRES let r=min(restart,n) and supply
    (r+2)*n + r*r + 4*r + 1 workspace entries. Otherwise use 4*n except for block MINRES.
    Use zero or a finite positive normal value of the chosen dtype for each tolerance.

    Status 0 requires ||b - op(A) x||_2 <= max(atol, rtol * ||b||_2) for the
    stored x. Status 1 retains x and its true residual on budget exhaustion.
    Codes 2 (bad input), 3 (numerical breakdown), 4 (invalid or overflowing
    extent), 5 (upstream failure) and 6 (MINRES or GMRES cannot continue) clear
    both outputs. A zero first update can be valid. iterations counts
    finished updates, including a converged BiCGSTAB alpha step. Pass status
    to device_csr_matvec or device_csr_transpose_matvec as upstream_status
    to accept only converged results in the matching direction.
    """
    kernel, ports, arrays, _ = prepare_solve(
        row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
        extent=extent, method=method, preconditioner=preconditioner, initial=initial,
        upstream_status=upstream_status, atol=atol, rtol=rtol, restart=restart, transpose=transpose,
        inverse_diagonal=inverse_diagonal, block_cholesky=block_cholesky,
    )
    kernel(*(arrays[name] for name in ports))
