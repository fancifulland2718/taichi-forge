"""Multiply a mutable, bounded scalar or block CSR prefix by a dense vector on the current device."""

from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._operations._device_sparse import check_record_arrays, check_sparse_arrays, sparse_float_checks
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.lang.matrix import MatrixNdarray, VectorNdarray
from taichi_forge.linalg._device_matmul import _coefficient


def prepare_csr_matvec(
    row_offsets, column_indices, values, x, out, status, extent, upstream_status, *, transpose, blocked=False,
    alpha=1.0, beta=0.0, rhs=None, bind_weights=False,
):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device CSR products do not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device CSR products require CPU, CUDA or Vulkan")
    if not isinstance(extent, DeviceExtent):
        raise TypeError("extent must be a DeviceExtent")
    arrays = dict(
        row_offsets=row_offsets,
        column_indices=column_indices,
        values=values,
        x=x,
        out=out,
        status=status,
        state=extent.state,
    )
    if upstream_status is not None:
        arrays["upstream_status"] = upstream_status
    if rhs is not None:
        arrays["rhs"] = rhs
    block_shape = ()
    if blocked:
        if not isinstance(values, MatrixNdarray) or values.dtype not in (ti.f32, ti.f64):
            raise TypeError("values must be a one-dimensional f32 or f64 MatrixNdarray")
        dtype = values.dtype
        kinds = {"values": MatrixNdarray, "x": VectorNdarray, "out": VectorNdarray}
        if rhs is not None:
            kinds["rhs"] = VectorNdarray
        check_record_arrays(arrays, dict.fromkeys(kinds, dtype), payloads=kinds, record_types=kinds)
        if rhs is not None and rhs.n != out.n:
            raise ValueError("rhs vector width must match out")
        block_shape = (values.n, values.m)
        if min(block_shape) <= 0 or ((x.n, out.n) if transpose else (out.n, x.n)) != block_shape:
            raise ValueError("Vector widths must match the positive block shape and product direction")
    else:
        dtype = check_sparse_arrays(arrays, arrays.keys() - {"values", "x", "out", "rhs"})
    capacity = extent.capacity
    if capacity <= 0 or values.shape != (capacity,) or column_indices.shape != (capacity,):
        raise ValueError("column_indices and values must match the positive extent capacity")
    rows = int(row_offsets.shape[0]) - 1
    row_vector, column_vector = (x, out) if transpose else (out, x)
    cols = int(column_vector.shape[0])
    if not 0 < rows < 0x7FFFFFFF or row_vector.shape != (rows,):
        raise ValueError("row_offsets must have one more entry than the positive row dimension")
    if not 0 < cols <= 0x7FFFFFFF:
        raise ValueError("The column dimension must be positive and fit in i32")
    if status.shape != (1,) or (upstream_status is not None and upstream_status.shape != (1,)):
        raise ValueError("Each status must have length one")
    if rhs is not None and rhs.shape != (rows,):
        raise ValueError("rhs must have one entry per row")
    chained = upstream_status is not None
    if transpose:
        return _product_kernel(rows, cols, capacity, dtype, transpose, chained, block_shape), arrays

    # Choose from fixed schedules without reading the live device count.
    # Validation adds a dispatch and needs more work to amortize on CUDA.
    arch = ti.cfg.arch
    schedule = "serial"
    if arch == ti.vulkan:
        if rows >= 128 or (rows >= 16 and capacity >= 1024):
            schedule = "parallel_checks"
    elif arch == ti.cuda:
        if rows >= 2048 or (rows >= 16 and capacity >= 16384):
            schedule = "parallel_checks"
        elif rows >= 128 or (rows >= 16 and capacity >= 4096):
            schedule = "parallel_rows"
    elif rows >= 2048 and capacity * (values.n * values.m if blocked else 1) >= 524288:
        schedule = "cpu_team"

    plain = type(alpha) is float and type(beta) is float and alpha == 1.0 and beta == 0.0
    if plain and not blocked and rhs is None and schedule == "serial":
        kernel = _product_kernel(rows, cols, capacity, dtype, transpose, chained, block_shape)
    else:
        fixed = ()
        if not plain:
            alpha = _coefficient("alpha", alpha, dtype)
            beta = _coefficient("beta", beta, dtype)
            if bind_weights:
                # Retained graphs bind arrays only. Freeze validated coefficients.
                fixed = (alpha.hex(), beta.hex())
            else:
                # Eager callers can vary weights without recompiling the kernel.
                if not chained:
                    arrays["upstream_status"] = extent.state
                arrays["alpha"], arrays["beta"] = alpha, beta
        kernel = _forward_kernel(dtype, chained, not plain, rhs is not None, schedule, block_shape, fixed)
    return kernel, arrays


@ti.func
def _csr_header(offsets: ti.template(), state: ti.template(), upstream: ti.i32, rows: ti.i32, capacity: ti.i32):
    """Resolve upstream, length and endpoint failures in priority order."""
    size = ti.device_extent_count(state)
    error = 0
    if upstream != 0:
        error = 5
    elif size < 0 or size > capacity or ti.device_extent_overflowed(state):
        error = 1
    elif offsets[0] != 0 or offsets[rows] != size:
        error = 2
    return size, error


@ti.func
def _check_csr_prefix(
    offsets: ti.template(), columns: ti.template(), state: ti.template(),
    upstream: ti.i32, rows: ti.i32, cols: ti.i32, capacity: ti.i32,
):
    """Validate the full active prefix before any indirect vector access."""
    size, error = _csr_header(offsets, state, upstream, rows, capacity)
    if error == 0:
        for r in range(rows):
            if offsets[r] < 0 or offsets[r] > offsets[r + 1] or offsets[r + 1] > size:
                error = 2
        if error == 0:
            for i in range(size):
                if columns[i] < 0 or columns[i] >= cols:
                    error = 3
    return error


def _csr_index_check(rows, cols, capacity):
    @ti.func
    def check(offsets: ti.template(), columns: ti.template(), state: ti.template(), upstream: ti.i32):
        return _check_csr_prefix(offsets, columns, state, upstream, rows, cols, capacity)

    return check


@lru_cache(maxsize=128)
def _forward_kernel(dtype, chained, weighted, residual, schedule, block_shape=(), fixed=()):
    parallel = schedule != "serial"
    cpu_team = schedule == "cpu_team"
    parallel_checks = cpu_team or schedule == "parallel_checks"
    index = ti.types.ndarray(ti.i32, 1)
    blocked = bool(block_shape)
    if blocked:
        width, inner = block_shape
        coefficients = ti.types.ndarray(ti.types.matrix(width, inner, dtype), 1)
        inputs = ti.types.ndarray(ti.types.vector(inner, dtype), 1)
        outputs = ti.types.ndarray(ti.types.vector(width, dtype), 1)
    else:
        width = inner = 1
        coefficients = inputs = outputs = ti.types.ndarray(dtype, 1)
    fixed_alpha, fixed_beta = map(float.fromhex, fixed) if fixed else (1.0, 0.0)
    nonfinite, _ = sparse_float_checks(dtype)

    @ti.func
    def scalar_row(
        offsets: ti.template(), columns: ti.template(), values: ti.template(), x: ti.template(),
        out: ti.template(), rhs: ti.template(), r, alpha, beta,
    ):
        # One store per row. Preserve the input order, including repeated columns.
        dot = dtype(0.0)
        bad = False
        for i in range(offsets[r], offsets[r + 1]):
            a, b = values[i], x[columns[i]]
            product = a * b
            dot = dot + product
            if nonfinite(a) or nonfinite(b) or nonfinite(product) or nonfinite(dot):
                bad = True
                break
        if ti.static(residual):
            base = rhs[r]
            dot = base - dot
            bad = bad or nonfinite(base)
        elif ti.static(weighted):
            dot = alpha * dot
            bad = bad or nonfinite(dot)
            if beta != 0.0:
                base = out[r]
                scaled = beta * base
                dot = dot + scaled
                bad = bad or nonfinite(base) or nonfinite(scaled)
        out[r] = dot
        return bad or nonfinite(dot)

    @ti.func
    def block_row(
        offsets: ti.template(), columns: ti.template(), values: ti.template(), x: ti.template(),
        out: ti.template(), rhs: ti.template(), r, alpha, beta,
    ):
        acc = ti.Vector.zero(dtype, width)
        bad = False
        for i in range(offsets[r], offsets[r + 1]):
            src = columns[i]
            # Round each block dot before adding it, including duplicate columns.
            for d in ti.static(range(width)):
                dot = dtype(0.0)
                for j in ti.static(range(inner)):
                    a, b = values[i][d, j], x[src][j]
                    product = a * b
                    dot = dot + product
                    if nonfinite(a) or nonfinite(b) or nonfinite(product) or nonfinite(dot):
                        bad = True
                acc[d] = acc[d] + dot
                if nonfinite(acc[d]):
                    bad = True
            if bad:
                break
        if ti.static(residual or weighted):
            for d in ti.static(range(width)):
                if ti.static(residual):
                    base = rhs[r][d]
                    acc[d] = base - acc[d]
                    bad = bad or nonfinite(base)
                else:
                    acc[d] = alpha * acc[d]
                    bad = bad or nonfinite(acc[d])
                    if beta != 0.0:
                        base = out[r][d]
                        scaled = beta * base
                        acc[d] = acc[d] + scaled
                        bad = bad or nonfinite(base) or nonfinite(scaled)
                bad = bad or nonfinite(acc[d])
        out[r] = acc
        return bad

    forward = block_row if blocked else scalar_row

    @ti.func
    def clear_row(out: ti.template(), r):
        if ti.static(blocked):
            out[r] = ti.Vector.zero(dtype, width)
        else:
            out[r] = dtype(0.0)

    @ti.func
    def run(
        offsets: ti.template(), columns: ti.template(), values: ti.template(), x: ti.template(),
        out: ti.template(), status: ti.template(), state: ti.template(), upstream: ti.template(), rhs: ti.template(),
        alpha, beta,
    ):
        # Shape-independent specialization for changing systems and right-hand sides.
        rows = out.shape[0]
        if ti.static(parallel_checks):
            prior = 0
            if ti.static(chained):
                prior = upstream[0]
            size, error = _csr_header(offsets, state, prior, rows, values.shape[0])
            status[0] = 0
            # Check the two bounded arrays independently. No offset or column
            # becomes an address until this entire task has finished.
            limit = ti.select(error == 0, ti.max(rows, size), 0)
            if ti.static(cpu_team):
                ti.loop_config(parallelize=8)
            for i in range(limit):
                if i < rows:
                    # Given endpoints 0 and size, monotonicity implies bounds.
                    if offsets[i] > offsets[i + 1]:
                        ti.atomic_or(status[0], 2)
                if i < size:
                    if columns[i] < 0 or columns[i] >= x.shape[0]:
                        ti.atomic_or(status[0], 1)
            if error != 0:
                status[0] = error
            elif status[0] != 0:
                # A malformed partition wins even if a column is also invalid.
                status[0] = 2 if status[0] & 2 else 3
        else:
            for _ in range(1):
                prior = 0
                if ti.static(chained):
                    prior = upstream[0]
                error = _check_csr_prefix(offsets, columns, state, prior, rows, x.shape[0], values.shape[0])
                if ti.static(not parallel):
                    if error == 0:
                        for r in range(rows):
                            if forward(offsets, columns, values, x, out, rhs, r, alpha, beta):
                                error = 4
                                break
                    if error != 0:
                        for r in range(rows):
                            clear_row(out, r)
                status[0] = error

        if ti.static(parallel):
            # Preserve validation before any indirect load. Only error reporting
            # needs an atomic operation; each row owns its output.
            valid = status[0] == 0
            if ti.static(cpu_team):
                ti.loop_config(parallelize=8)
            for r in range(rows):
                if valid:
                    if forward(offsets, columns, values, x, out, rhs, r, alpha, beta):
                        ti.atomic_max(status[0], 4)
            if status[0] != 0:
                for r in range(rows):
                    clear_row(out, r)

    # The unused argument in each specialization reuses a bound array.
    if weighted and not fixed:
        @ti.kernel
        def affine(
            offsets: index, columns: index, values: coefficients, x: inputs, out: outputs,
            status: index, state: index, upstream: index, alpha: dtype, beta: dtype,
        ):
            run(offsets, columns, values, x, out, status, state, upstream, out, alpha, beta)

        return affine

    if residual and chained:
        @ti.kernel
        def subtract_after(
            offsets: index, columns: index, values: coefficients, x: inputs, out: outputs,
            status: index, state: index, upstream: index, rhs: outputs,
        ):
            run(offsets, columns, values, x, out, status, state, upstream, rhs, 1.0, 0.0)

        return subtract_after

    if residual:
        @ti.kernel
        def subtract(
            offsets: index, columns: index, values: coefficients, x: inputs, out: outputs,
            status: index, state: index, rhs: outputs,
        ):
            run(offsets, columns, values, x, out, status, state, state, rhs, 1.0, 0.0)

        return subtract

    if chained:
        @ti.kernel
        def after(
            offsets: index, columns: index, values: coefficients, x: inputs, out: outputs,
            status: index, state: index, upstream: index,
        ):
            run(offsets, columns, values, x, out, status, state, upstream, out, dtype(fixed_alpha), dtype(fixed_beta))

        return after

    @ti.kernel
    def multiply(
        offsets: index, columns: index, values: coefficients, x: inputs, out: outputs, status: index, state: index,
    ):
        run(offsets, columns, values, x, out, status, state, state, out, dtype(fixed_alpha), dtype(fixed_beta))

    return multiply


@lru_cache(maxsize=128)
def _product_kernel(rows, cols, capacity, dtype, transpose, chained, block_shape):
    index_error = _csr_index_check(rows, cols, capacity)
    index = ti.types.ndarray(ti.i32, 1)
    if block_shape:
        output_width, input_width = block_shape[::-1] if transpose else block_shape
        coefficients = ti.types.ndarray(ti.types.matrix(*block_shape, dtype), 1)
        inputs = ti.types.ndarray(ti.types.vector(input_width, dtype), 1)
        outputs = ti.types.ndarray(ti.types.vector(output_width, dtype), 1)
    else:
        output_width = input_width = 1
        coefficients = inputs = outputs = ti.types.ndarray(dtype, 1)
    output_size = cols if transpose else rows

    nonfinite, _ = sparse_float_checks(dtype)
    blocked = bool(block_shape)

    @ti.func
    def clear(out: ti.template()):
        for j in range(output_size):
            if ti.static(blocked):
                out[j] = ti.Vector.zero(dtype, output_width)
            else:
                out[j] = dtype(0.0)

    @ti.func
    def apply(
        offsets: ti.template(),
        columns: ti.template(),
        values: ti.template(),
        x: ti.template(),
        out: ti.template(),
        status: ti.template(),
        state: ti.template(),
        upstream: ti.i32,
    ):
        error = index_error(offsets, columns, state, upstream)

        clear(out)
        if error == 0:
            # One writer visits entries in storage order. In transpose mode
            # this also serializes contributions to a column shared by rows.
            for r in range(rows):
                for i in range(offsets[r], offsets[r + 1]):
                    src = columns[i]
                    dst = r
                    if ti.static(transpose):
                        src = r
                        dst = columns[i]
                    if ti.static(blocked):
                        # Finish each dot before adding its contribution to the destination.
                        acc = out[dst]
                        for d in ti.static(range(output_width)):
                            dot = dtype(0.0)
                            for j in ti.static(range(input_width)):
                                a = dtype(0.0)
                                if ti.static(transpose):
                                    a = values[i][j, d]
                                else:
                                    a = values[i][d, j]
                                b = x[src][j]
                                product = a * b
                                dot = dot + product
                                if nonfinite(a) or nonfinite(b) or nonfinite(product) or nonfinite(dot):
                                    error = 4
                            acc[d] = acc[d] + dot
                            if nonfinite(acc[d]):
                                error = 4
                        if error != 0:
                            break
                        out[dst] = acc
                    else:
                        a = values[i]
                        b = x[src]
                        product = a * b
                        acc = out[dst] + product
                        if nonfinite(a) or nonfinite(b) or nonfinite(product) or nonfinite(acc):
                            error = 4
                            break
                        out[dst] = acc
                if error != 0:
                    break
            if error != 0:
                clear(out)
        status[0] = error

    if chained:

        @ti.kernel
        def after(
            offsets: index,
            columns: index,
            values: coefficients,
            x: inputs,
            out: outputs,
            status: index,
            state: index,
            upstream: index,
        ):
            for writer in range(1):
                apply(offsets, columns, values, x, out, status, state, upstream[0])

        return after

    @ti.kernel
    def standalone(
        offsets: index,
        columns: index,
        values: coefficients,
        x: inputs,
        out: outputs,
        status: index,
        state: index,
    ):
        for writer in range(1):
            apply(offsets, columns, values, x, out, status, state, 0)

    return standalone


def device_csr_matvec(
    row_offsets, column_indices, values, x, out, status, *, extent, upstream_status=None, alpha=1.0, beta=0.0,
):
    """Compute out = alpha * (J x) + beta * out from the current CSR prefix.

    Coefficients must be zero or round to finite normal values of the operand dtype.
    A zero beta ignores previous output. A zero alpha still checks the product.

    Use disjoint rank-one arrays. Row offsets (including the terminal count),
    column indices and one-element statuses are i32. Coefficients, x and out
    share one dtype (f32 or f64). The lengths of out and x define the row
    and column dimensions.
    Within each row every stored entry contributes, including repeats.

    Check status[0] before consuming out. Zero means success. Failure clears
    out. Codes are 1 for invalid count or overflow, 2 for invalid offsets,
    3 for a column outside the vector domain, 4 for a nonfinite operand,
    product or sum, and 5 for a nonzero optional upstream_status[0].
    """
    kernel, arrays = prepare_csr_matvec(
        row_offsets, column_indices, values, x, out, status, extent, upstream_status, transpose=False,
        alpha=alpha, beta=beta,
    )
    kernel(*arrays.values())


def device_csr_residual(row_offsets, column_indices, values, x, rhs, out, status, *, extent, upstream_status=None):
    """Write rhs - J x without storing the intermediate product.

    Use device_csr_matvec layouts and status codes. The disjoint, read-only
    rhs must have the same length and dtype as out. Failures clear out.
    """
    if rhs is None:
        raise TypeError("rhs must be a one-dimensional scalar ndarray")
    kernel, arrays = prepare_csr_matvec(
        row_offsets, column_indices, values, x, out, status, extent, upstream_status, transpose=False, rhs=rhs
    )
    kernel(*arrays.values())


def device_csr_transpose_matvec(row_offsets, column_indices, values, x, out, status, *, extent, upstream_status=None):
    """Overwrite out with J^T x using the same CSR arrays as device_csr_matvec.

    Here x has one entry per row and out has one entry per column. Sum
    contributions in storage order, leaving untouched columns at zero.
    The same status and failure rules apply. When x is a prior product,
    pass its status as upstream_status to propagate failure on device.
    """
    kernel, arrays = prepare_csr_matvec(
        row_offsets, column_indices, values, x, out, status, extent, upstream_status, transpose=True
    )
    kernel(*arrays.values())


def device_bsr_matvec(
    row_offsets, column_indices, values, x, out, status, *, extent, upstream_status=None, alpha=1.0, beta=0.0,
):
    """Compute out = alpha * A x + beta * out for a mutable prefix of p-by-q blocks.

    Coefficients must be zero or round to finite normal values of the block
    dtype. A zero beta ignores the previous output. Validate A and x even
    when alpha is zero.

    Use disjoint rank-one arrays. Each stored block is a matrix in values.
    x and out hold q- and p-vectors respectively, all in the same f32 or f64
    precision. The i32 offsets count blocks, including repeated or unsorted
    columns. extent counts active blocks, not scalar coefficients.
    Each dot product visits input components in increasing order. Add the
    resulting vectors in storage order. Failures clear all of out and use
    the same status codes as device_csr_matvec. Keep inputs stable until done.
    """
    kernel, arrays = prepare_csr_matvec(
        row_offsets, column_indices, values, x, out, status, extent, upstream_status,
        transpose=False, blocked=True, alpha=alpha, beta=beta,
    )
    kernel(*arrays.values())


def device_bsr_residual(row_offsets, column_indices, values, x, rhs, out, status, *, extent, upstream_status=None):
    """Write rhs - A x in one pass using device_bsr_matvec layouts and status codes.

    The read-only rhs must match the output vector array and use separate
    storage. Empty rows retain their rhs. Failures clear the entire output.
    """
    if rhs is None:
        raise TypeError("rhs must be a one-dimensional VectorNdarray")
    kernel, arrays = prepare_csr_matvec(
        row_offsets, column_indices, values, x, out, status, extent, upstream_status,
        transpose=False, blocked=True, rhs=rhs,
    )
    kernel(*arrays.values())


def device_bsr_transpose_matvec(row_offsets, column_indices, values, x, out, status, *, extent, upstream_status=None):
    """Overwrite out with A^T x from the original block rows and matrices.

    For p-by-q blocks, x holds a p-vector per block row and out a q-vector
    per block column. Use device_bsr_matvec ordering and failure semantics.
    Pass the preceding operation's status as upstream_status for chaining.
    """
    kernel, arrays = prepare_csr_matvec(
        row_offsets, column_indices, values, x, out, status, extent, upstream_status, transpose=True, blocked=True
    )
    kernel(*arrays.values())
