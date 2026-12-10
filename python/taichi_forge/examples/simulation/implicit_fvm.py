"""Linearly implicit finite-volume transport of five reacting species.

Run with python -m taichi_forge.examples.simulation.implicit_fvm --arch cpu --check
"""

import argparse
import time

import numpy as np
import taichi_forge as ti


SPECIES = 5
F32 = ti.types.ndarray(dtype=ti.f32, ndim=1)


@ti.kernel
def assemble(cells: ti.i32, state: F32, courant: ti.f32, dt: ti.f32, values: F32, diagonal: F32, rhs: F32):
    for cell in range(cells):
        upwind = (cell + cells - 1) % cells
        # Sorted BSR columns: only the periodic wrap places the diagonal first.
        diag_slot = 2 * cell + ti.cast(cell != 0, ti.i32)
        up_slot = 2 * cell + ti.cast(cell == 0, ti.i32)
        for i in ti.static(range(SPECIES)):
            prev = ti.static((i - 1) % SPECIES)
            c = state[cell * SPECIES + i]
            p = state[cell * SPECIES + prev]
            # Species i converts to i+1 at rate k_i c_i (1+c_i).
            loss = (i + 1) * c * (1 + c)
            gain = (prev + 1) * p * (1 + p)
            rhs[cell * SPECIES + i] = courant * (state[upwind * SPECIES + i] - c) + dt * (gain - loss)
            for j in ti.static(range(SPECIES)):
                local = 0.0
                if ti.static(j == i):
                    local = 1 + courant + dt * (i + 1) * (1 + 2 * c)
                if ti.static(j == prev):
                    local = -dt * (prev + 1) * (1 + 2 * p)
                offset = i * SPECIES + j
                values[diag_slot * SPECIES**2 + offset] = local
                values[up_slot * SPECIES**2 + offset] = -courant if ti.static(i == j) else 0.0
                diagonal[cell * SPECIES**2 + offset] = local


@ti.kernel
def advance(state: F32, increment: F32):
    for i in range(state.shape[0]):
        state[i] += increment[i]


def upload(values, dtype):
    array = ti.ndarray(dtype, shape=values.size)
    array.from_numpy(values.reshape(-1))
    return array


def reference_step(state, courant, dt):
    from scipy.sparse import bsr_matrix, eye, kron, diags
    from scipy.sparse.linalg import spsolve

    cells = len(state)
    rates = np.arange(1, SPECIES + 1) * state * (1 + state)
    flux = courant * (np.roll(state, 1, axis=0) - state)
    rhs = flux + dt * (np.roll(rates, 1, axis=1) - rates)
    jac = np.empty((cells, SPECIES, SPECIES))
    transfer = np.roll(np.eye(SPECIES), 1, axis=0) - np.eye(SPECIES)
    jac[:] = transfer * (np.arange(1, SPECIES + 1) * (1 + 2 * state))[:, None, :]
    reaction = bsr_matrix((jac, np.arange(cells), np.arange(cells + 1)), shape=(state.size, state.size))
    upwind = diags([np.ones(cells - 1), [1.0]], [-1, cells - 1], shape=(cells, cells))
    matrix = kron(eye(cells) * (1 + courant) - courant * upwind, eye(SPECIES)) - dt * reaction
    return matrix.tocsr(), rhs.ravel(), state + spsolve(matrix.tocsc(), rhs.ravel()).reshape(state.shape)


def simulate(cells=128, steps=4, check=False, timings=False):
    if cells < 2 or steps < 1:
        raise ValueError("at least two periodic cells and one step are required")
    # Unit interval, constant velocity 1, dt proportional to the cell width.
    courant = 0.4
    dt = courant / cells
    x = (np.arange(cells)[:, None] + 0.5) / cells
    initial = (0.6 + 0.2 * np.sin(2 * np.pi * x + np.arange(SPECIES)[None, :])).astype(np.float32)
    state = upload(initial, ti.f32)
    indices = np.arange(cells, dtype=np.int32)
    columns = np.sort(np.column_stack(((indices - 1) % cells, indices)), axis=1)
    pattern = ti.linalg.SparsePattern.bsr(
        cells, cells, SPECIES, upload(2 * np.arange(cells + 1, dtype=np.int32), ti.i32), upload(columns, ti.i32)
    )
    values = ti.ndarray(ti.f32, shape=2 * cells * SPECIES**2)
    diagonal = ti.ndarray(ti.f32, shape=cells * SPECIES**2)
    rhs = ti.ndarray(ti.f32, shape=initial.size)
    increment = ti.ndarray(ti.f32, shape=initial.size)
    builder = ti.linalg.SmallBlockInverseBuilder(SPECIES, cells)
    inverse = ti.ndarray(ti.f32, shape=diagonal.shape)
    status = ti.ndarray(ti.i32, shape=cells)
    reference = initial.astype(np.float64)
    for step in range(steps):
        if timings:
            ti.sync()
            started = time.perf_counter()
        assemble(cells, state, courant, dt, values, diagonal, rhs)
        builder.build(diagonal, out=inverse, status=status)
        if check and np.any(status.to_numpy()):
            raise ArithmeticError("singular or nonfinite cell Jacobian")
        if step == 0:
            matrix = pattern.matrix(values)
            preconditioner = ti.linalg.inverse_block_diagonal(inverse, SPECIES, assume_nonsingular=True)
            plan = ti.linalg.experimental.SolvePlan(
                ti.linalg.aslinearoperator(matrix), method="gmres", preconditioner=preconditioner,
                restart=8, max_iterations=48, rtol=1e-6, atol=1e-8,
            )
        else:
            matrix.update_values(values)
            # GPU compiled actions publish a new immutable numeric generation.
            # This loop owns the plan and has published exactly one per step.
            if ti.cfg.arch in (ti.cuda, ti.vulkan):
                preconditioner.update_numeric(inverse, expected_topology_version=1, expected_numeric_version=step)
            else:
                preconditioner.update_numeric(inverse)
        if timings:
            ti.sync()
            prepared = time.perf_counter()
        result = plan.solve(rhs, out=increment)
        if not result.converged:
            raise ArithmeticError(f"GMRES stopped with {result.termination_reason}")
        advance(state, increment)
        if timings:
            ti.sync()
            updated = time.perf_counter()
            print(
                f"step {step + 1}  assemble/inverse/plan {(prepared - started) * 1000:.3f} ms  "
                f"solve/advance {(updated - prepared) * 1000:.3f} ms  "
                f"{result.iterations} iterations  residual {result.residual_norm:.3g}"
            )
        if check:
            system, expected_rhs, reference = reference_step(reference, courant, dt)
            residual = np.linalg.norm(system @ increment.to_numpy() - expected_rhs)
            if residual > 3e-6 * max(1.0, np.linalg.norm(expected_rhs)):
                raise ArithmeticError(f"true residual {residual:g}")
            np.testing.assert_allclose(state.to_numpy().reshape(reference.shape), reference, atol=2e-6, rtol=2e-6)
    return state.to_numpy().reshape(initial.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--cells", type=int, default=128)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--check", action="store_true", help="compare each step to a float64 SciPy solve")
    parser.add_argument("--timings", action="store_true", help="synchronize and time each phase")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False)
    final = simulate(args.cells, args.steps, args.check, args.timings)
    print(f"{args.steps} steps, {args.cells} cells, mean total concentration {final.sum(axis=1).mean():.8f}")
