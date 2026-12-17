"""Frost Atlas. A hexagonal diffusion and freezing automaton on sparse blocks."""

from functools import lru_cache

import numpy as np
import taichi_forge as ti

import _frames

B = 16
NEIGHBORS = ((1, 0), (-1, 0), (0, 1), (0, -1), (-1, 1), (1, -1))
BETA = 0.611
DEPOSIT = 0.00082


@ti.data_oriented
class Frost:
    def __init__(self, size, styled=False):
        self.styled = styled
        self.n = size
        self.blocks = size // B
        self.ptr = ti.root.pointer(ti.ij, self.blocks)
        # Zero-filled storage is ambient vapor, including unallocated neighbors.
        self.mass = ti.field(ti.f32)
        self.free = ti.field(ti.f32)
        self.born = ti.field(ti.i32)
        self.ptr.dense(ti.ij, B).place(self.mass, self.free, self.born)
        self.occupied = ti.field(ti.i32, shape=(self.blocks, self.blocks))

    @ti.kernel
    def seed(self, i: ti.i32, j: ti.i32, t: ti.i32):
        self.mass[i, j] = 1.0
        self.born[i, j] = t + 1
        self.occupied[i // B, j // B] = 1

    @ti.kernel
    def extend(self):
        # Separate activation from sparse traversal. In eight ticks the
        # ice front can move at most eight sites, well inside the two-block halo.
        for i, j in self.occupied:
            if self.occupied[i, j]:
                for a, b in ti.ndrange((-2, 3), (-2, 3)):
                    if 0 <= i + a < self.blocks and 0 <= j + b < self.blocks:
                        ti.activate(self.ptr, [i + a, j + b])

    @ti.func
    def get(self, field: ti.template(), i, j):
        value = 0.0
        if 0 <= i < self.n and 0 <= j < self.n:
            value = field[i, j]
        return value

    @ti.kernel
    def separate(self):
        for i, j in self.mass:
            near = self.born[i, j] > 0
            for a, b in ti.static(NEIGHBORS):
                near = near or self.get(self.born, i + a, j + b) > 0
            # Store the free (diffusing) component relative to ambient.
            self.free[i, j] = -BETA if near else self.mass[i, j]

    @ti.kernel
    def diffuse(self, tick: ti.i32, noise: ti.f32):
        for i, j in self.free:
            total = 0.0
            for a, b in ti.static(NEIGHBORS):
                total += self.get(self.free, i + a, j + b)
            salt = (i * 7321 + j * 1637 + i * j * 37 + 73) % 997
            gain = DEPOSIT * (1 + noise * (salt / 498.0 - 1)) if self.free[i, j] == -BETA else 0.0
            if ti.static(self.styled):
                # A slow humidity gradient breaks the sixfold symmetry.
                gain *= 1.0 + 0.36 * ti.sin(0.031 * i + 0.012 * j + 0.004 * tick) + 0.23 * ti.cos(0.054 * j - 0.009 * i)
            self.mass[i, j] += 0.5 * (total / 6 - self.free[i, j]) + gain
            if self.mass[i, j] >= 1 - BETA and self.born[i, j] == 0:
                self.born[i, j] = tick + 1
                ti.atomic_max(self.occupied[i // B, j // B], 1)

    @ti.kernel
    def active(self, mask: ti.types.ndarray(ndim=2)):
        # Mark the first cell of each block actually visited by the sparse loop.
        for i, j in self.mass:
            if i % B == 0 and j % B == 0:
                mask[i // B, j // B] = 1

    def tick(self, t, noise=0.48):
        if t % 8 == 0:
            self.extend()
        self.separate()
        self.diffuse(t, noise)


def validate(styled=False):
    n = 96
    crystal = Frost(n, styled)
    i, j = np.mgrid[:n, :n]
    crystal.seed(n // 2, n // 2, 0)
    s = np.full((n, n), BETA)
    s[n // 2, n // 2] += 1.0

    def neighbors(a):
        return np.stack([np.roll(a, d, (0, 1)) for d in NEIGHBORS])

    for t in range(24):
        crystal.tick(t, 0.0)
        frozen = s >= 1.0
        near = frozen | neighbors(frozen).any(0)
        vapor = np.where(near, 0.0, s)
        weather = (
            1.0 + 0.36 * np.sin(0.031 * i + 0.012 * j + 0.004 * t) + 0.23 * np.cos(0.054 * j - 0.009 * i)
            if styled
            else 1.0
        )
        s += 0.5 * (neighbors(vapor).mean(0) - vapor) + DEPOSIT * near * weather
    actual = crystal.mass.to_numpy()
    np.testing.assert_allclose(actual, s - BETA, atol=3e-6, rtol=0)
    np.testing.assert_array_equal(crystal.born.to_numpy() > 0, s >= 1.0)
    print(f"24-step dense comparison: max error {abs(actual-(s-BETA)).max():.3g}")


@lru_cache(maxsize=1)
def optics(n, style):
    # Hex lattice directions are (1,0) and (1/2,sqrt(3)/2). Multiple samples
    # per lattice cell resolve the ridges when the image is reduced.
    side = 1024
    y, x = (np.mgrid[:side, :side].astype("f") + 0.5) / side - 0.5
    u, v = 0.96 * x - 0.28 * y, 0.28 * x + 0.96 * y
    j = (n // 2 + v * 525).round().astype(int)
    i = (n // 2 + u * 455 - 0.5 * (j - n // 2)).round().astype(int)
    # Defocused highlights on the glass behind the ice.
    glow = np.exp(-7 * ((x + 0.28) ** 2 + (y + 0.31) ** 2))
    rim = np.exp(-11 * ((x - 0.38) ** 2 + (y - 0.34) ** 2))
    bg = np.array([3, 7, 20], "f") + glow[..., None] * np.array([3, 49, 67], "f")
    bg += rim[..., None] * [39, 33, 76]
    if style == 1:
        bg = [12, 7, 11] + glow[..., None] * [68, 8, 3] + rim[..., None] * [63, 28, 7]
    elif style == 2:
        bg = [8, 29, 35] + glow[..., None] * [33, 74, 63] + rim[..., None] * [13, 56, 44]
    elif style == 3:
        bg = [6, 3, 22] + glow[..., None] * [31, 11, 84] + rim[..., None] * [53, 6, 73]
    elif style == 4:
        bg = [38, 52, 61] + glow[..., None] * [62, 63, 63] + rim[..., None] * [28, 27, 29]
    rng = np.random.default_rng(73)
    for cx, cy, r, strength in rng.uniform([0, 0, 2, 4], [side, side, 48, 43], (110, 4)):
        a, b = int(cx), int(cy)
        radius = int(r * 2)
        ys, xs = slice(max(0, b - radius), min(side, b + radius)), slice(max(0, a - radius), min(side, a + radius))
        yy, xx = np.mgrid[ys, xs]
        d2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / r**2
        if style == 4:
            strength *= 0.19
        bg[ys, xs] += (strength * np.exp(-(d2**2)))[..., None] * [0.56, 0.89, 1.0]
    return i, j, bg


def glass(crystal, tick, overlay=False, style=0):
    i, j, bg = optics(crystal.n, style)
    born = crystal.born.to_numpy()
    mass = crystal.mass.to_numpy()
    ice = born[i, j] > 0
    h = np.where(ice, mass[i, j], 0)

    def blur(a):
        for axis in (0, 1):
            a = 0.25 * (np.roll(a, 1, axis) + 2 * a + np.roll(a, -1, axis))
        return a

    relief = blur(blur(h))
    dy, dx = np.gradient(relief)
    tilt = (0.47 - 1.7 * dx - 2.7 * dy) / np.sqrt(1 + 16 * (dx**2 + dy**2))
    if style:
        angle = 0.72 + 0.46 * np.sin(tick * 0.006)
        tilt = (0.36 - 3.1 * (np.cos(angle) * dx + np.sin(angle) * dy)) / np.sqrt(1 + 16 * (dx**2 + dy**2))
    shine = np.clip(tilt, 0, 1) ** 5
    fresh = np.maximum(0.0, 1.0 - (tick + 1 - born[i, j]) / 64.0) * ice
    frost = np.clip(blur(ice.astype("f")) + 0.17 * relief, 0, 1)
    color = [12, 69, 126] + np.clip(tilt + 0.12, 0, 1)[..., None] * [95, 137, 137]
    color += (shine + 0.15 * relief + 0.69 * fresh)[..., None] * [224, 151, 98]
    color += np.maximum(0.0, -tilt)[..., None] * [36, 114, 149]
    haze = [8, 24, 43]
    if style:
        base, light, haze = [
            ([94, 36, 5], [255, 188, 85], [39, 17, 3]),
            ([19, 99, 84], [194, 173, 128], [9, 34, 25]),
            ([52, 27, 142], [70, 210, 237], [15, 19, 64]),
            ([43, 53, 57], [219, 208, 195], [19, 17, 16]),
        ][style - 1]
        color = base + np.clip(tilt + 0.19, 0, 1)[..., None] * light
        color += (shine + 0.63 * fresh)[..., None] * [147, 138, 134]
        if style == 3:
            color += np.maximum(-tilt, 0)[..., None] * [173, 31, 98]
    rgb = bg + (color - bg) * frost[..., None] + blur(blur(frost))[..., None] * haze
    if overlay:
        mask = np.zeros((crystal.blocks, crystal.blocks), "i")
        crystal.active(mask)
        grid = (mask[i // B, j // B] == 1) & ((i % B == 0) | (j % B == 0))
        if style:
            # Distinguish the reserved diffusion halo and the frozen interior.
            occupied = crystal.occupied.to_numpy()[i // B, j // B] > 0
            rgb[grid & occupied] = 0.62 * rgb[grid & occupied] + [19, 72, 84]
            rgb[grid & ~occupied] = [245, 171, 60]
            print(f"tick {tick+1}: {mask.sum()} blocks visited")
        else:
            rgb[grid] = [246, 169, 64]
    return np.clip(rgb, 0, 255).astype("B")


if __name__ == "__main__":
    parser = _frames.parser(__doc__, "vulkan", 512, "aurora")
    parser.add_argument("--steps", type=int, default=960)
    parser.add_argument("--overlay", action="store_true", help="draw the allocated blocks")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("need at least one step")
    _frames.start(args, "frost_atlas")
    if args.check:
        validate(args.look != 0)
    lattice = Frost(768, args.look != 0)
    seeds = {0: (364, 382), 264: (557, 155), 432: (248, 644), 544: (110, 493)}
    start = min(134, args.steps) if args.look else 1
    times = np.rint(np.linspace(start, args.steps, args.frames)).astype(int) if args.sequence else [args.steps]
    frame = 0
    for t in range(args.steps):
        if t in seeds:
            lattice.seed(*seeds[t], t)
        lattice.tick(t)
        if t + 1 == times[frame]:
            pixels = glass(lattice, t, args.overlay, args.look)
            while frame < len(times) and t + 1 == times[frame]:
                _frames.save(args, pixels, frame)
                frame += 1
    mask = np.zeros((lattice.blocks, lattice.blocks), "i")
    lattice.active(mask)
    print(f"{mask.sum()} / {mask.size} active blocks, {np.count_nonzero(lattice.born.to_numpy())} frozen sites")
