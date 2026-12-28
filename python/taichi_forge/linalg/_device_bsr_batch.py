"""Independent small systems sharing one bounded BSR topology."""

from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._operations._device_sparse import check_record_arrays
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.lang.matrix import MatrixNdarray, VectorNdarray
from taichi_forge.linalg._device_bsr_solve import _block_product, prepare_bsr_solve
from taichi_forge.linalg._device_coo_pattern import prepare_update
from taichi_forge.linalg._device_coo_to_csr import invalid_sparse_value
from taichi_forge.linalg._device_csr_krylov import _checked_arithmetic, _column_index
from taichi_forge.linalg._device_csr_matvec import _csr_index_check


def prepare_batch_update(
    values, row_offsets, columns, targets, pattern_status, output_values, status,
    extent, pattern_extent, ncols, active, upstream_status,
):
    if active is None:
        raise TypeError("active must be an i32 slot mask")
    return prepare_update(
        values, row_offsets, columns, targets, pattern_status, output_values, status,
        extent, pattern_extent, ncols, upstream_status, active,
    )


def prepare_batch_solve(
    row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
    extent, active, preconditioner, initial, upstream_status, atol, rtol,
):
    if active is None:
        raise TypeError("active must be an i32 slot mask")
    kernel, ports, arrays, _ = prepare_bsr_solve(
        row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
        extent=extent, active=active, preconditioner=preconditioner, initial=initial,
        upstream_status=upstream_status, atol=atol, rtol=rtol,
    )
    return kernel, ports, arrays


def prepare_batch_dirichlet(
    row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
    extent, active, preconditioner, initial, upstream_status, atol, rtol, fixed, prescribed, reaction,
):
    if active is None or fixed is None or prescribed is None or reaction is None:
        raise TypeError("active, fixed, prescribed and reaction are required")
    kernel, ports, arrays, _ = prepare_bsr_solve(
        row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
        extent=extent, active=active, preconditioner=preconditioner, initial=initial,
        upstream_status=upstream_status, atol=atol, rtol=rtol, fixed=fixed, prescribed=prescribed, reaction=reaction,
    )
    return kernel, ports, arrays


def prepare_batch_matvec(row_offsets, column_indices, values, x, out, status, extent, active, upstream_status):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Batch BSR matvec does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Batch BSR matvec requires CPU, CUDA or Vulkan")
    if not isinstance(extent, DeviceExtent):
        raise TypeError("extent must be a DeviceExtent")
    if not isinstance(values, MatrixNdarray) or values.dtype not in (ti.f32, ti.f64):
        raise TypeError("values must contain f32 or f64 matrix records")
    arrays = dict(row_offsets=row_offsets, column_indices=column_indices, values=values, x=x, out=out,
                  status=status, state=extent.state, active=active)
    if upstream_status is not None:
        arrays["upstream_status"] = upstream_status
    kinds = dict(values=MatrixNdarray, x=VectorNdarray, out=VectorNdarray)
    dtype, d = values.dtype, values.n
    check_record_arrays(arrays, dict.fromkeys(kinds, dtype), payloads=kinds, record_types=kinds)
    slots, rows, capacity = int(active.shape[0]), int(row_offsets.shape[0]) - 1, extent.capacity
    if min(slots, rows, capacity) <= 0 or d not in (2, 3) or values.m != d:
        raise ValueError("Batch BSR matvec requires positive dimensions and 2x2 or 3x3 blocks")
    if column_indices.shape != (capacity,) or values.shape != (slots * capacity,):
        raise ValueError("Require shared columns and one block buffer per slot")
    for name in ("x", "out"):
        if arrays[name].shape != (slots * rows,) or arrays[name].n != d:
            raise ValueError(f"{name} must have one vector of width {d} per block row per slot")
    for name in ("status", "upstream_status"):
        if name in arrays and arrays[name].shape != (slots,):
            raise ValueError(f"{name} must have one entry per slot")
    chained = upstream_status is not None
    ports = tuple(arrays) if chained else (*arrays, "active")
    return _matvec(slots, rows, capacity, dtype, d, chained), ports, arrays


@lru_cache(maxsize=128)
def _matvec(slots, rows, capacity, dtype, d, chained):
    index = ti.types.ndarray(ti.i32, 1)
    blocks = ti.types.ndarray(ti.types.matrix(d, d, dtype), 1)
    vectors = ti.types.ndarray(ti.types.vector(d, dtype), 1)
    check = _csr_index_check(rows, rows, capacity)
    invalid = invalid_sparse_value(dtype)
    _, add, _, _, accumulate = _checked_arithmetic(dtype, _column_index(rows*d, 0, False), invalid)
    apply = _block_product(d, dtype, invalid, add, accumulate, validate=True)

    @ti.kernel
    def multiply(
        offsets: index, columns: index, values: blocks, x: vectors, out: vectors, status: index,
        state: index, active: index, upstream: index,
    ):
        for slot in range(slots):
            code = 0
            if active[slot] == 0:
                code = 6
            elif active[slot] != 1:
                code = 2
            if ti.static(chained):
                if code == 0 and upstream[slot] != 0:
                    code = 5
            if code == 0:
                issue = check(offsets, columns, state, 0)
                if issue == 1:
                    code = 4
                elif issue != 0:
                    code = 2
            if code == 0:
                for row in range(rows):
                    for j in range(offsets[row] + 1, offsets[row + 1]):
                        if columns[j] <= columns[j - 1]:
                            code = 2
            vb = slot * rows
            if code == 0:
                for k in range(rows*d):
                    y, bad = apply(offsets, columns, values, x, k, slot * capacity, vb, False)
                    if bad:
                        code = 3
                        break
                    out[vb + k // d][k % d] = y
            if code != 0:
                for row in range(rows):
                    out[vb + row] = ti.Vector.zero(dtype, d)
            status[slot] = code

    return multiply


def _dispatch(prepared):
    kernel, ports, arrays = prepared
    kernel(*(arrays[name] for name in ports))


def device_bsr_batch_update(
    values, row_offsets, columns, targets, pattern_status, output_values, status,
    *, extent, pattern_extent, ncols, active, upstream_status=None,
):
    """Refill square 2x2 or 3x3 BSR systems sharing one device_coo_pattern.

    Pass an i32 mask of S slots (0 disabled, 1 enabled). Store each slot's
    contributions and output blocks consecutively with strides extent.capacity
    and pattern_extent.capacity. Only active prefixes contribute, in source order.
    Status 0 succeeds, 2 invalid structure, 3 arithmetic, 4 invalid extent,
    5 upstream error, 6 disabled. Nonzero status clears that slot's blocks.
    """
    _dispatch(prepare_batch_update(
        values, row_offsets, columns, targets, pattern_status, output_values, status,
        extent, pattern_extent, ncols, active, upstream_status,
    ))


def device_bsr_batch_solve(
    row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
    *, extent, active, preconditioner=None, initial=None, upstream_status=None, atol=1e-5, rtol=0.0,
):
    """Run independent CG or block Jacobi PCG on fully stored SPD systems.

    Use the device_bsr_solve contract with S consecutive slots, one block
    capacity, R vectors and one scratch stride per slot. The stride is 2*R*d
    plus R*d*(d+1)//2 for 'block_jacobi'. Mask, limit, statuses and iterations
    have S entries. A disabled slot (active=0) returns 6 with cleared outputs.
    A zero budget still checks the actual seed. Status 1 retains x and residual.
    Keep initial separate and remap or clear it when reassigning a slot.
    """
    _dispatch(prepare_batch_solve(
        row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
        extent, active, preconditioner, initial, upstream_status, atol, rtol,
    ))


def device_bsr_batch_dirichlet(
    row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
    *, extent, active, fixed, prescribed, reaction, preconditioner=None, initial=None, upstream_status=None,
    atol=1e-5, rtol=0.0,
):
    """Solve a shared BSR batch with component-wise prescribed values.

    Use the device_bsr_batch_solve layout and scratch size. The i32 vector
    mask fixed and the floating vectors prescribed and reaction match x in
    shape. A one selects prescribed, a zero selects initial (default zero).
    The caller guarantees symmetry and positive definiteness on free DOFs.
    'block_jacobi' factors only the free part of each current diagonal.

    Return b-Ax on free components of residual and Ax-b on fixed components
    of reaction, zero elsewhere. Scale rtol by the free RHS after elimination.
    Status 1 keeps this candidate and both outputs. Errors and disabled slots
    clear all three. Keep all arrays disjoint and inputs fixed until completion.
    """
    _dispatch(prepare_batch_dirichlet(
        row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
        extent, active, preconditioner, initial, upstream_status, atol, rtol, fixed, prescribed, reaction,
    ))


def device_bsr_batch_matvec(row_offsets, column_indices, values, x, out, status, *, extent, active, upstream_status=None):
    """Multiply each enabled square BSR slot by its vector, in storage order.

    Share the batch solve layout, mask and status convention. A nonzero
    upstream status on an enabled slot returns 5 and clears its product.
    Keep all disjoint arrays alive and inputs fixed until completion.
    """
    _dispatch(prepare_batch_matvec(row_offsets, column_indices, values, x, out, status, extent, active, upstream_status))
