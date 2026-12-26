"""Matrix-free weighted, damped least squares over a mutable device CSR prefix."""

from functools import lru_cache
from itertools import combinations
import math
from numbers import Real
import struct

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.linalg._device_csr_matvec import _csr_index_check


def _positive_f32(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    try:
        rounded = struct.unpack("f", struct.pack("f", float(value)))[0]
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds the f32 range") from exc
    if not math.isfinite(rounded) or rounded <= 0:
        raise ValueError(f"{name} must round to a finite positive f32")
    return rounded


def prepare_least_squares(
    row_offsets,
    column_indices,
    values,
    b,
    weights,
    x,
    gradient,
    direction,
    limit,
    status,
    iterations,
    *,
    extent,
    mu,
    atol=1e-5,
):
    arrays, mu, atol = _least_squares_arrays(
        row_offsets,
        column_indices,
        values,
        b,
        weights,
        x,
        gradient,
        direction,
        limit,
        status,
        iterations,
        extent=extent,
        mu=mu,
        atol=atol,
    )
    kernel = _solver(int(b.shape[0]), int(x.shape[0]), extent.capacity, mu, atol)
    return kernel, arrays, mu, atol


def _least_squares_arrays(
    row_offsets,
    column_indices,
    values,
    b,
    weights,
    x,
    gradient,
    scratch,
    limit,
    status,
    iterations,
    *,
    extent,
    mu,
    atol,
    scratch_name="direction",
    extra=None,
):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device CSR least squares does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device CSR least squares requires CPU, CUDA or Vulkan")
    if not isinstance(extent, DeviceExtent):
        raise TypeError("extent must be a DeviceExtent")
    mu = _positive_f32(mu, "mu")
    atol = _positive_f32(atol, "atol")
    arrays = {
        "row_offsets": row_offsets,
        "column_indices": column_indices,
        "values": values,
        "b": b,
        "weights": weights,
        "x": x,
        "gradient": gradient,
        scratch_name: scratch,
        "limit": limit,
        "status": status,
        "iterations": iterations,
        "state": extent.state,
    }
    if extra:
        arrays.update(extra)
    for name, array in arrays.items():
        dtype = (
            ti.i32 if name in ("row_offsets", "column_indices", "limit", "status", "iterations", "state") else ti.f32
        )
        if not isinstance(array, ScalarNdarray) or len(array.shape) != 1 or array.dtype != dtype:
            raise TypeError(f"{name} must be a one-dimensional scalar {dtype} ndarray")
        array._check_runtime()
    rows, cols, capacity = int(b.shape[0]), int(x.shape[0]), extent.capacity
    if capacity <= 0 or values.shape != (capacity,) or column_indices.shape != (capacity,):
        raise ValueError("column_indices and values must match the positive extent capacity")
    if not 0 < rows < 0x7FFFFFFF or row_offsets.shape != (rows + 1,) or weights.shape != (rows,):
        raise ValueError("b and weights require one element per row, row_offsets includes the terminal count")
    if not 0 < cols <= 0x7FFFFFFF or gradient.shape != (cols,) or scratch.shape != (cols,):
        raise ValueError(f"x, gradient and {scratch_name} require one element per column")
    if any(buf.shape != (1,) for buf in (limit, status, iterations)):
        raise ValueError("limit, status and iterations must each have length one")
    for left, right in combinations(arrays, 2):
        if _same_ndarray_storage(arrays[left], arrays[right]):
            raise ValueError(f"Device CSR least squares {left} and {right} must not alias")
    return arrays, mu, atol


def _least_squares_ops(rows, cols, capacity, mu):
    """Shared CSR validation and true-gradient evaluation for both solvers."""
    index_error = _csr_index_check(rows, cols, capacity)

    @ti.func
    def nonfinite(value):
        return (ti.bit_cast(value, ti.i32) & 0x7F800000) == 0x7F800000

    @ti.func
    def row_dot(offsets: ti.template(), columns: ti.template(), values: ti.template(), v: ti.template(), r: ti.i32):
        result = ti.f32(0.0)
        for i in range(offsets[r], offsets[r + 1]):
            result += values[i] * v[columns[i]]
        return result

    @ti.func
    def evaluate(
        offsets: ti.template(),
        columns: ti.template(),
        values: ti.template(),
        b: ti.template(),
        weights: ti.template(),
        x: ti.template(),
        gradient: ti.template(),
    ):
        # Recompute from the stored candidate even on the last allowed step.
        # Inconsistent targets can leave a large data residual at the optimum.
        bad = False
        for j in range(cols):
            gradient[j] = ti.f32(mu) * x[j]
        for r in range(rows):
            if weights[r] > 0 and offsets[r] < offsets[r + 1]:
                residual = row_dot(offsets, columns, values, x, r) - b[r]
                weighted = weights[r] * residual
                if nonfinite(residual) or nonfinite(weighted):
                    bad = True
                for i in range(offsets[r], offsets[r + 1]):
                    j = columns[i]
                    gradient[j] = gradient[j] + values[i] * weighted
        maximum = ti.f32(0.0)
        for j in range(cols):
            if nonfinite(gradient[j]):
                bad = True
            maximum = ti.max(maximum, ti.abs(gradient[j]))
        return bad, maximum

    @ti.func
    def validate(
        offsets: ti.template(),
        columns: ti.template(),
        values: ti.template(),
        b: ti.template(),
        weights: ti.template(),
        limit: ti.template(),
        state: ti.template(),
    ):
        code = 0
        invalid = index_error(offsets, columns, state, 0)
        if invalid == 1:
            code = 4
        elif invalid != 0 or limit[0] < 0:
            code = 2
        else:
            for i in range(ti.device_extent_count(state)):
                if nonfinite(values[i]):
                    code = 2
            for r in range(rows):
                w = weights[r]
                if nonfinite(b[r]) or nonfinite(w) or w < 0:
                    code = 2
                # Refuse to silently disable a weight on a flush-to-zero device.
                elif w == 0 and (ti.bit_cast(w, ti.i32) & 0x7FFFFFFF) != 0:
                    code = 3
        return code

    return validate, evaluate, row_dot, nonfinite


@lru_cache(maxsize=128)
def _solver(rows, cols, capacity, mu, atol):
    index = ti.types.ndarray(ti.i32, 1)
    vector = ti.types.ndarray(ti.f32, 1)
    validate, evaluate, row_dot, nonfinite = _least_squares_ops(rows, cols, capacity, mu)

    @ti.func
    def curvature(
        offsets: ti.template(),
        columns: ti.template(),
        values: ti.template(),
        weights: ti.template(),
        direction: ti.template(),
    ):
        # p^T (J^T W J + mu I) p without storing a transpose or Gram matrix.
        result = ti.f32(0.0)
        for j in range(cols):
            result += ti.f32(mu) * direction[j] * direction[j]
        for r in range(rows):
            if weights[r] > 0:
                projected = row_dot(offsets, columns, values, direction, r)
                result += weights[r] * projected * projected
        return result

    @ti.kernel
    def solve(
        offsets: index,
        columns: index,
        values: vector,
        b: vector,
        weights: vector,
        x: vector,
        gradient: vector,
        direction: vector,
        limit: index,
        status: index,
        iterations: index,
        state: index,
    ):
        for writer in range(1):
            steps = 0
            code = validate(offsets, columns, values, b, weights, limit, state)
            for j in range(cols):
                x[j] = ti.f32(0.0)
                direction[j] = ti.f32(0.0)

            previous = ti.f32(0.0)
            while code == 0:
                bad, maximum = evaluate(offsets, columns, values, b, weights, x, gradient)
                if bad:
                    code = 3
                    break
                if maximum <= ti.f32(atol):
                    break
                if steps >= limit[0]:
                    code = 1
                    break

                squared = ti.f32(0.0)
                for j in range(cols):
                    squared += gradient[j] * gradient[j]
                if nonfinite(squared) or squared <= 0:
                    code = 3
                    break
                beta = ti.f32(0.0)
                if steps > 0:
                    beta = squared / previous
                for j in range(cols):
                    direction[j] = beta * direction[j] - gradient[j]
                denom = curvature(offsets, columns, values, weights, direction)
                if nonfinite(denom) or denom <= 0:
                    code = 3
                    break
                alpha = squared / denom
                if nonfinite(alpha) or alpha <= 0:
                    code = 3
                    break
                for j in range(cols):
                    x[j] = x[j] + alpha * direction[j]
                    if nonfinite(x[j]):
                        code = 3
                previous = squared
                steps += 1

            # A limited run retains its last checked candidate and gradient.
            if code >= 2:
                for j in range(cols):
                    x[j] = ti.f32(0.0)
                    gradient[j] = ti.f32(0.0)
            status[0] = code
            iterations[0] = steps

    return solve


def device_csr_least_squares(
    row_offsets,
    column_indices,
    values,
    b,
    weights,
    x,
    gradient,
    direction,
    limit,
    status,
    iterations,
    *,
    extent,
    mu,
    atol=1e-5,
):
    """Minimize sum(weights * (J x - b)^2) + mu * ||x||^2 from a zero start.

    Use disjoint rank-one ndarrays. The CSR index arrays and one-element
    limit, status and iterations are i32. Other arrays are f32. Supply
    row-sized b and weights, column-sized x, gradient and direction scratch,
    and a DeviceExtent for the active CSR entries. Both mu and atol must
    round to positive finite f32 values.

    Status 0 means max(abs(gradient)) <= atol for the recomputed gradient
    J^T W (J x - b) + mu x. Code 1 retains the last candidate and gradient
    on budget exhaustion. Codes 2 (invalid input), 3 (numerical failure)
    and 4 (invalid or overflowing extent) clear both. Consume x only on
    success. iterations counts updates, including the last checked step.
    """
    kernel, arrays, _, _ = prepare_least_squares(
        row_offsets,
        column_indices,
        values,
        b,
        weights,
        x,
        gradient,
        direction,
        limit,
        status,
        iterations,
        extent=extent,
        mu=mu,
        atol=atol,
    )
    kernel(*arrays.values())
