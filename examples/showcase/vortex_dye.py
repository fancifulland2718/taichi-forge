"""Vortex Dye. Five reacting inks transported by prescribed periodic shears."""

import math

import numpy as np
import taichi_forge as ti

import _frames

F = ti.types.ndarray(ti.f32, ndim=1)
I = ti.types.ndarray(ti.i32, ndim=1)


@ti.func
def slope(a, b, c):
    # Monotonized central slope in the direction of flow.
    d, e = b - a, c - b
    return ti.max(0.0, ti.min(1.45 * d, 1.45 * e, 0.5 * (d + e))) + ti.min(
        0.0, ti.max(1.45 * d, 1.45 * e, 0.5 * (d + e))
    )


@ti.kernel
def assemble(
    n: ti.i32,
    axis: ti.i32,
    strength: ti.f32,
    shift: ti.f32,
    dt: ti.f32,
    reaction: ti.f32,
    cols: I,
    state: F,
    values: F,
    diagonal: F,
    rhs: F,
):
    for cell in range(n * n):
        j, i = cell // n, cell % n
        line, k, stride = j, i, 1
        if axis == 1:
            line, k, stride = i, j, n
        y = (line + 0.5) / n - 0.5
        y = y + shift - ti.floor(y + shift + 0.5)
        speed = strength * 1.36 * ti.sin(2 * math.pi * y) * ti.exp(-8 * y * y)
        step = 1 if speed > 0 else -1
        c = ti.abs(speed)
        up = cell + stride * ((k - step + n) % n - k)
        up2 = cell + stride * ((k - 2 * step + n) % n - k)
        down = cell + stride * ((k + step + n) % n - k)
        for s in range(5):
            prev = (s + 4) % 5
            a, b = state[5 * up2 + s], state[5 * up + s]
            u, d = state[5 * cell + s], state[5 * down + s]
            # Backward upwind flux with a deferred, conservative face correction.
            adv = c * (b - u + 0.5 * (1 + c) * (slope(a, b, u) - slope(b, u, d)))
            loss, gain = dt * reaction * (s + 1), dt * reaction * (prev + 1)
            rhs[5 * cell + s] = adv + gain * state[5 * cell + prev] - loss * u
            diagonal[25 * cell + 6 * s] = 1 + c + loss
            diagonal[25 * cell + 5 * s + prev] = -gain
            for slot in range(5 * cell, 5 * cell + 5):
                col = cols[slot]
                values[25 * slot + 6 * s] = (1 + c + loss) if col == cell else (-c if col == up else 0.0)
                values[25 * slot + 5 * s + prev] = -gain if col == cell else 0.0


@ti.kernel
def advance(state: F, increment: F):
    for i in range(state.shape[0]):
        state[i] += increment[i]


def upload(a):
    dst = ti.ndarray(ti.i32 if a.dtype == np.int32 else ti.f32, a.size)
    dst.from_numpy(a.flatten())
    return dst


def drops(n, styled=False):
    y, x = (np.mgrid[:n, :n] + 0.5) / n - 0.5
    inks = []
    for k in range(5):
        angle = k * 2 * np.pi / 5 - 0.93
        dx, dy = x - 0.196 * np.cos(angle), y - 0.196 * np.sin(angle)
        a = np.arctan2(dy, dx)
        r = np.hypot(dx, dy) / (0.145 + 0.011 * np.cos(3 * a + k) + 0.006 * np.sin(7 * a - k))
        rings = 0.52 + 0.33 * np.cos(19 * r + 0.72 * np.sin(5 * a)) + 0.15 * np.cos(44 * r + k)
        if styled:
            r *= 1.0 + 0.097 * np.sin(4 * a + 1.7 * k) + 0.049 * np.cos(7 * a + 2 * k) + 0.023 * np.sin(17 * a + k)
            rings = (
                0.54
                + 0.25 * np.cos(16 * r + 1.2 * np.sin(4 * a))
                + 0.12 * np.cos(38 * r + k)
                + 0.08 * np.sin(86 * r + 6 * a)
            )
        inks.append((0.15 + 0.85 * rings) * np.clip((1 - r) * 12, 0, 1))
    return np.stack(inks, axis=-1).astype("f")


def pigment(state, style=0):
    if style:
        # Optical density and emission use the actual concentrations. The
        # metallic lines follow contours of total pigment and its gradient.
        palettes = [
            [
                [0.78, 0.044, 0.013],
                [1.0, 0.58, 0.052],
                [0.042, 0.28, 0.24],
                [0.038, 0.053, 0.089],
                [0.53, 0.016, 0.043],
            ],
            [[0.98, 0.35, 0.22], [1.0, 0.76, 0.29], [0.11, 0.80, 0.64], [0.024, 0.36, 0.51], [0.05, 0.14, 0.165]],
            [[0.85, 0.016, 0.51], [1.0, 0.29, 0.02], [0.023, 0.98, 0.82], [0.07, 0.32, 1.0], [0.34, 0.04, 1.0]],
            [
                [0.026, 0.031, 0.038],
                [0.71, 0.69, 0.63],
                [0.42, 0.46, 0.43],
                [0.081, 0.091, 0.10],
                [0.255, 0.272, 0.267],
            ],
        ]
        paint = np.array(palettes[style - 1], "f")
        total = state.sum(-1)
        sy, sx = np.gradient(total)
        edge = np.hypot(sx, sy)
        lines = (0.5 + 0.5 * np.sin(58 * total + 2 * np.sin(17 * total))) ** 6
        relief = (total * lines + 0.11 * np.sin(23 * total) ** 2) * (0.19 + edge * 5)
        paper = np.exp((state @ np.log(paint)) * (1.95 + 0.33 * np.cos(20 * total[..., None])))
        color = paper * np.array([0.96, 0.927, 0.845], "f")
        if style == 1:
            color = (0.034 + 1.3 * (state @ paint)) * (1.12 + 0.22 * np.cos(27 * total[..., None]))
            color += relief[..., None] * [1.47, 0.91, 0.26]
        elif style == 2:
            color += relief[..., None] * [0.54, 0.28, 0.05]
        elif style == 3:
            color = (state @ paint) * (1.15 + 0.45 * np.cos(24 * total[..., None])) + [0.012, 0.017, 0.056]
            color += relief[..., None] * [0.69, 0.83, 1.42]
        else:
            color = 0.86 * np.sqrt(color) * (0.89 + 0.11 * np.cos(10 * total[..., None]))
            color -= relief[..., None] * 0.22
        return np.rint(255 * np.clip(color, 0, 1)).astype("B")
    # Fixed optical density per species. Concentrations are never rescaled.
    palette = np.array(
        [[0.85, 0.10, 0.20], [1.0, 0.62, 0.06], [0.05, 0.67, 0.59], [0.035, 0.29, 0.60], [0.42, 0.086, 0.42]], "f"
    )
    # Fine contour lines pick out filaments at low concentration.
    ink = state * (1.42 + 0.58 * np.cos(34 * state) + 0.24 * np.cos(70 * state))
    reflectance = np.exp(ink @ np.log(palette))
    return np.rint(8 + reflectance * [243, 237, 220]).astype("B")


def reference(old, axis, strength, dt, offset, reaction):
    # Independent f64 periodic stencil and direct solve on a small square.
    n = len(old)
    field = old if axis == 0 else old.transpose(1, 0, 2)
    result = np.empty_like(field)
    systems = []
    for j, row in enumerate(field):
        y = ((j + 0.5) / n + offset) % 1.0 - 0.5
        v = strength * 1.36 * np.sin(2 * np.pi * y) * np.exp(-8 * y * y)
        shift = np.roll(np.eye(n), 1 if v > 0 else -1, axis=0)
        left, right = row - shift @ row, shift.T @ row - row
        m = (
            0.5
            * (np.sign(left) + np.sign(right))
            * np.minimum(1.45 * np.minimum(abs(left), abs(right)), abs(left + right) / 2)
        )
        rates = reaction * np.arange(1, 6)
        react = (np.eye(5) - np.roll(np.eye(5), 1, axis=0)) * rates
        matrix = np.eye(n * 5) + abs(v) * np.kron(np.eye(n) - shift, np.eye(5)) + dt * np.kron(np.eye(n), react)
        rhs = (row + 0.5 * abs(v) * (1 + abs(v)) * (shift @ m - m)).flatten()
        result[j] = np.linalg.solve(matrix, rhs).reshape(n, 5)
        systems.append((matrix, rhs))
    return result, systems


def simulate(n, steps, check=False, styled=False, reaction=0.085):
    if n < 4 or steps < 1:
        raise ValueError("need n >= 4 and at least one step")
    count = n * n
    ids = np.arange(count, dtype="i").reshape(n, n)
    cols = np.stack([ids] + [np.roll(ids, offset, axis) for axis in (0, 1) for offset in (-1, 1)], -1)
    columns = upload(np.sort(cols, axis=-1))
    pattern = ti.linalg.SparsePattern.bsr(count, count, 5, upload(5 * np.arange(count + 1, dtype="i")), columns)
    builder = ti.linalg.SmallBlockInverseBuilder(5, count)
    state = upload(drops(n, styled))
    matrix_data = ti.ndarray(ti.f32, count * 125)
    diagonal = ti.ndarray(ti.f32, count * 25)
    matrix_data.fill(0)
    diagonal.fill(0)
    inverse = ti.ndarray(ti.f32, count * 25)
    status = ti.ndarray(ti.i32, count)
    rhs, inc = (ti.ndarray(ti.f32, count * 5) for _ in range(2))
    dt = 0.56 / n
    peak = 0.0
    for step in range(steps):
        axis = step // max(1, n // 6) % 2
        strength = (0.49 + 0.09 * math.cos(step * 8 / n)) * (1 - 2 * axis)
        offset = 0.0
        if styled:
            # Rapid symmetric splitting with slowly wandering shear axes.
            axis = (step // 2 + step) % 2
            t = step * dt
            offset = 0.063 * math.sin(t * 3.6 + axis * 1.4)
            strength = (0.475 + 0.116 * math.cos(t * 4.7 + axis * 2.82)) * (1 - 2 * axis)
        if check:
            axis, strength = step % 2, (0.48 if step < 2 else -0.48)
            expected, systems = reference(
                state.to_numpy().reshape(n, n, 5).astype(float), axis, strength, dt, offset, reaction
            )
        assemble(n, axis, strength, offset, dt, reaction, columns, state, matrix_data, diagonal, rhs)
        builder.build(diagonal, out=inverse, status=status)
        if status.to_numpy().any():
            raise ArithmeticError("invalid block inverse")
        if step == 0:
            matrix = pattern.matrix(matrix_data)
            pre = ti.linalg.inverse_block_diagonal(inverse, 5, assume_nonsingular=True)
            plan = ti.linalg.experimental.SolvePlan(
                ti.linalg.aslinearoperator(matrix),
                method="gmres",
                preconditioner=pre,
                restart=16,
                max_iterations=40,
                rtol=2e-6,
                atol=1e-8,
            )
        else:
            matrix.update_values(matrix_data)
            if ti.cfg.arch == ti.cpu:
                pre.update_numeric(inverse)
            else:
                pre.update_numeric(inverse, expected_topology_version=1, expected_numeric_version=step)
        result = plan.solve(rhs, out=inc)
        if not result.converged:
            raise ArithmeticError(str(result.termination_reason))
        advance(state, inc)
        if check:
            y = state.to_numpy().reshape(n, n, 5)
            lines = y if axis == 0 else y.transpose(1, 0, 2)
            np.testing.assert_allclose(lines, expected, atol=2e-6, rtol=2e-6)
            for row, (a, b) in zip(lines, systems):
                peak = max(peak, np.linalg.norm(a @ row.ravel() - b))
        yield state
    if check:
        print(f"reversed-flow check, max line residual {peak:.3g}")
        if peak > 5e-6:
            raise ArithmeticError("linear residual too large")
    print(f"{steps} solves converged, last stop: {result.termination_reason}")


if __name__ == "__main__":
    parser = _frames.parser(__doc__, "vulkan", 512, "celadon")
    parser.add_argument("--grid", type=int, default=384)
    parser.add_argument("--steps", type=int, help="default advances about 3.1 time units")
    parser.add_argument(
        "--passive",
        action="store_true",
        help="keep transport and the block pattern fixed but disable chemical conversion",
    )
    args = parser.parse_args()
    rate = 0.0 if args.passive else 0.085
    if args.grid < 4 or (args.steps is not None and args.steps < 1):
        parser.error("need grid >= 4 and steps >= 1")
    _frames.start(args, "vortex_dye")
    if args.check:
        list(simulate(9, 4, True, args.look != 0, rate))
    n = args.grid
    steps = args.steps if args.steps is not None else round(n * 5.5)
    times = np.rint(np.linspace(0, steps, args.frames)).astype(int) if args.sequence else [steps]
    inks = drops(n, args.look != 0)
    mass = inks.sum(dtype=float)
    initial = inks.sum(axis=(0, 1), dtype=float)
    low, drift, index = 0.0, 0.0, 0
    while times[index] == 0:
        _frames.save(args, pigment(inks, args.look), index)
        index += 1
    for t, data in enumerate(simulate(n, steps, styled=args.look != 0, reaction=rate), 1):
        if t == times[index] or t % 20 == 0:
            inks = data.to_numpy().reshape(n, n, 5)
            low = min(low, float(inks.min()))
            drift = max(drift, abs(inks.sum(dtype=float) / mass - 1))
            if not np.isfinite(inks).all() or low < -0.0001 or drift > 0.0001:
                raise ArithmeticError(f"step {t}: minimum {low}, drift {drift}")
            while index < len(times) and t == times[index]:
                _frames.save(args, pigment(inks, args.look), index)
                index += 1
    final = inks.sum(axis=(0, 1), dtype=float)
    if args.passive:
        np.testing.assert_allclose(final, initial, rtol=1e-4)
    print("initial and final species shares", initial / mass, final / mass)
    print(f"sampled relative mass drift {drift:.3g}, minimum {low:.3g}, dt {0.56/n:.6g}")
