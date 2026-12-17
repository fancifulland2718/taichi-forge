"""Taichi Splash. A two-color liquid disk falls on a polished sphere.

The weakly compressible MLS-MPM update follows Taichi's mpm3d example.
Both colors share one velocity grid. A conservative particle-grid exchange
models mixing of a passive dye. Exchange fractions are artistic parameters,
chosen for this scene. The renderer traces an isosurface of
smoothed particle density, with a studio reflection and shadow approximation.
"""

import numpy as np
import taichi_forge as ti

import _frames
import _ink
import _splash_materials as materials


N, R = 88, 176
DT = 0.00026
EXCHANGE = {"original": 0.0, "urushi": 0.0, "celadon": 0.00065, "aurora": 0.002, "ink": 0.00012}
BALL = (0.5, 0.072, 0.5)
RADIUS = 0.134
V = ti.math.vec3


def disk():
    # A volume of material points, with each particle carrying one of two inks.
    d = 1 / (R * 1.35)
    axis = np.arange(-0.30, 0.30, d)
    x, y, z = np.meshgrid(axis, axis, np.arange(-0.15, 0.15, d), indexing="ij")
    radial = np.hypot(x, y)
    inside = (radial / 0.294) ** 2 + (z / 0.14) ** 2 < 1
    x, y, z = x[inside], y[inside], z[inside]
    top, bottom = np.hypot(x, y - 0.146), np.hypot(x, y + 0.146)
    ink = ((x > 0) | (top < 0.146)) & (bottom >= 0.146)
    ink ^= np.minimum(top, bottom) < 0.048
    pos = np.stack([0.5 + x, 0.632 + y, 0.5 + z], -1)
    vel = np.stack([-3.3 * y, 3.3 * x, -1.04 * x], -1)
    return pos.astype("f"), vel.astype("f"), ink.astype("f")


@ti.func
def weights(f):
    return 0.5 * (1.5 - f) ** 2, 0.75 - (f - 1.0) ** 2, 0.5 * (f - 0.5) ** 2


@ti.func
def weight(w, k: ti.template()):
    return w[k[0]][0] * w[k[1]][1] * w[k[2]][2]


@ti.data_oriented
class Liquid:
    def __init__(self, styled=False, exchange=0.0):
        self.exchange = exchange
        self.styled = styled
        pos, vel, ink = disk()
        if styled:
            vel += np.array([0.16, 0.0, 0.13], dtype="f")
            vel[:, 2] += 0.91 * (pos[:, 1] - 0.632)
        n = len(pos)
        self.x = ti.Vector.field(3, ti.f32, n)
        self.v = ti.Vector.field(3, ti.f32, n)
        self.ink = ti.field(ti.f32, n)
        self.ink_sum = ink.sum(dtype=float)
        self.previous_variance = ink.var(dtype=float)
        if exchange:
            self.pigment = ti.field(ti.f32, (N, N, N))
        self.affine = ti.Matrix.field(3, 3, ti.f32, n)
        self.volume = ti.field(ti.f32, n)
        self.mass = ti.field(ti.f32, (N, N, N))
        self.grid = ti.Vector.field(3, ti.f32, (N, N, N))
        self.density = ti.Vector.field(2, ti.f32, (R, R, R))
        self.scratch = ti.Vector.field(2, ti.f32, (R, R, R))
        if styled:
            self.raw = ti.Vector.field(2, ti.f32, (R, R, R))
        self.x.from_numpy(pos)
        self.v.from_numpy(vel)
        self.ink.from_numpy(ink)
        self.volume.fill(1.0)
        print(f"{n} particles, {N}^3 grid, dt={DT}")

    @ti.kernel
    def step(self):
        for i in ti.grouped(self.mass):
            self.grid[i], self.mass[i] = V(0.0), 0.0
            if ti.static(self.exchange > 0):
                self.pigment[i] = 0.0
        for p in self.x:
            pos = self.x[p] * N
            base = ti.cast(pos - 0.5, ti.i32)
            f = pos - base
            w = weights(f)
            # Equal reference masses cancel in the grid velocity update.
            pressure = -4.0 * DT * 145.0 * N**2 * (self.volume[p] - 1.0)
            affine = self.affine[p] + ti.Matrix.identity(ti.f32, 3) * pressure
            for k in ti.static(ti.grouped(ti.ndrange(3, 3, 3))):
                m = weight(w, k)
                self.grid[base + k] += m * (self.v[p] + affine @ ((k - f) / N))
                self.mass[base + k] += m
                if ti.static(self.exchange > 0):
                    self.pigment[base + k] += m * self.ink[p]
        for i in ti.grouped(self.mass):
            if self.mass[i] > 0:
                if ti.static(self.exchange > 0):
                    self.pigment[i] /= self.mass[i]
                v = self.grid[i] / self.mass[i] + V(0.0, -9.81 * DT, 0.0)
                q = ti.cast(i, ti.f32) / N - V(BALL)
                if q.norm_sqr() < RADIUS**2:
                    n = q.normalized(1e-10)
                    v -= ti.min(v.dot(n), 0.0) * n
                # The upper lip of the circular slip wall deflects the sheet inward.
                rise = ti.max(q.y - 0.105, 0.0)
                q.y = 0.0
                lip = 1.0
                if ti.static(self.styled):
                    azimuth = ti.atan2(q.z, q.x)
                    lip += 0.33 * ti.sin(7 * azimuth) + 0.19 * ti.sin(13 * azimuth + 0.58)
                if q.norm() > 0.447 - ti.min(0.088, 1.55 * rise * rise) * lip:
                    n = (q.normalized() + V(0.0, ti.min(0.74, 3.1 * rise) * lip, 0.0)).normalized()
                    v -= ti.max(v.dot(n), 0.0) * n
                mask = ((i < 5) & (v < 0)) | ((i > N - 5) & (v > 0))
                self.grid[i] = ti.select(mask, 0.0, v)
        for p in self.x:
            pos = self.x[p] * N
            base = ti.cast(pos - 0.5, ti.i32)
            f = pos - base
            w = weights(f)
            v = V(0.0)
            c = ti.Matrix.zero(ti.f32, 3, 3)
            change = 0.0
            for k in ti.static(ti.grouped(ti.ndrange(3, 3, 3))):
                dm = weight(w, k) * self.grid[base + k]
                v += dm
                c += 4 * N * dm.outer_product(k - f)
                if ti.static(self.exchange > 0):
                    # Same weights and particle positions as the scatter above.
                    # At each node the mass-weighted deviations sum to zero.
                    change += weight(w, k) * (self.pigment[base + k] - self.ink[p])
            if ti.static(self.exchange > 0):
                self.ink[p] += self.exchange * change
            self.x[p] = ti.math.clamp(self.x[p] + DT * v, 0.019, 0.981)
            self.v[p], self.affine[p] = v, c
            self.volume[p] *= 1 + DT * c.trace()

    @ti.kernel
    def deposit(self):
        for i in ti.grouped(self.density):
            self.density[i] = ti.math.vec2(0.0)
        for p in self.x:
            pos = self.x[p] * R
            base = ti.cast(pos - 0.5, ti.i32)
            f = pos - base
            w = weights(f)
            for k in ti.static(ti.grouped(ti.ndrange(3, 3, 3))):
                self.density[base + k] += weight(w, k) * ti.math.vec2(1.0, self.ink[p]) / 1.35**3

    @ti.kernel
    def smooth(self, src: ti.template(), dst: ti.template(), axis: ti.types.vector(3, ti.i32)):
        for i in ti.grouped(src):
            if i.min() >= 2 and i.max() < R - 2:
                dst[i] = (src[i] * 6 + (src[i - axis] + src[i + axis]) * 4 + src[i - 2 * axis] + src[i + 2 * axis]) / 16

    @ti.func
    def lookup(self, field: ti.template(), pt):
        p = ti.math.clamp(pt * R, 0.0, R - 2.0)
        index = ti.cast(p, ti.i32)
        t = p - index
        result = ti.math.vec2(0.0)
        for i, j, k in ti.static(ti.ndrange(2, 2, 2)):
            off = ti.Vector([i, j, k])
            w = ti.select(off == 0, 1 - t, t)
            result += w.x * w.y * w.z * field[index + off]
        return result

    @ti.func
    def sample(self, pt):
        return self.lookup(self.scratch, pt)

    @ti.func
    def surface_dye(self, pt, eye):
        # Sample just inside the liquid. Keep the color boundary independent
        # of the wider density filter used for the lighting normals.
        pair = self.lookup(self.raw, pt - 0.007 * eye)
        if pair.x < 0.02:
            pair = self.sample(pt - 0.006 * eye)
        return ti.math.clamp(pair.y / ti.max(pair.x, 1.0e-6), 0.0, 1.0)

    @ti.func
    def shadow(self, p):
        amount = 0.0
        for k in range(24):
            index = ti.cast((p + (0.013 + k * 0.023) * V(-0.52, 0.79, 0.32)) * R, ti.i32)
            if index.min() >= 0 and index.max() < R:
                amount += self.scratch[index].x
        return 0.35 + 0.65 * ti.exp(-0.37 * amount)

    @ti.func
    def studio(self, r):
        top = ti.exp(-22 * (r.y - 0.67) ** 2) * (1.0 - 0.6 * ti.abs(r.x))
        strip = ti.exp(-150 * (r.x + 0.73) ** 2) * ti.max(0.0, r.z)
        edge = ti.exp(-80 * (r.y + 0.39) ** 2) * ti.max(0.0, r.x)
        return V(1.0, 0.93, 0.84) * (
            top + 0.96 * strip + 0.82 * ti.exp(-55 * (r.x - 0.42) ** 2 - 35 * (r.y - 0.56) ** 2)
        ) + V(0.46, 0.81, 1.0) * (0.49 * edge + 0.28 * ti.max(r.y, 0.0))

    @ti.kernel
    def trace(self, t: ti.f32, styled: ti.template(), style: ti.i32, pixels: ti.types.ndarray(ndim=3)):
        for y, x in ti.ndrange(pixels.shape[0], pixels.shape[1]):
            u, v = (x + 0.5) / pixels.shape[1] - 0.5, 0.5 - (y + 0.5) / pixels.shape[0]
            uv = ti.math.vec2(u, v)
            if ti.static(styled):
                if style == 4:
                    u += 0.0065 * (_ink.fiber(5 * uv) - 0.5)
                    v += 0.0065 * (_ink.fiber(5 * uv + 8.0) - 0.5)
            s = ti.math.smoothstep(0.08, 0.77, t)
            pitch, yaw = 0.27 + 0.76 * s, -0.19 + 0.82 * t
            if ti.static(styled):
                pitch, yaw = 0.24 + 0.79 * s, -0.21 + 0.88 * ti.math.smoothstep(0.0, 1.0, t)
                if style == 4:
                    pitch, yaw = 0.20 + 0.83 * s, -0.095 + 0.765 * ti.math.smoothstep(0.0, 1.0, t)
            eye = V(ti.sin(yaw) * ti.cos(pitch), ti.sin(pitch), ti.cos(yaw) * ti.cos(pitch))
            right = V(ti.cos(yaw), 0.0, -ti.sin(yaw))
            focus = V(
                0.5, 0.493 - 0.26 * ti.math.smoothstep(0.025, 0.46, t) + 0.15 * ti.math.smoothstep(0.41, 0.68, t), 0.5
            )
            origin = focus + (u * right + v * eye.cross(right)) * (1.015 + 0.19 * s) + 0.87 * eye
            delta = origin - V(BALL)
            b = delta.dot(eye)
            disc = b * b - delta.norm_sqr() + RADIUS**2
            depth = (origin.y - 0.05) / eye.y
            kind = 0
            if disc > 0 and b - ti.sqrt(disc) < depth:
                depth = b - ti.sqrt(disc)
                kind = 1
            # March just inside the grid, refining the first density crossing.
            safe = ti.select(ti.abs(eye) < 1e-6, 1e-6, eye)
            a, z = origin / safe, (origin - 1.0) / safe
            dist = ti.min(a, z).max()
            stop = ti.min(depth, ti.max(a, z).min())
            # Isolated MPM particles below the surface threshold leave a
            # translucent spray. Integrate only up to the first opaque surface.
            spray = 0.0
            while dist < stop:
                p = origin - eye * dist
                idx = ti.math.clamp(ti.cast(p * R + 0.5, ti.i32), 0, R - 1)
                if ti.static(styled):
                    if style == 4:
                        spray += self.scratch[idx].x
                if self.scratch[idx].x > 0.026 and self.sample(p).x > 0.24:
                    lo, hi = dist - 0.42 / R, dist
                    for k in range(5):
                        mid = 0.5 * (lo + hi)
                        if self.sample(origin - mid * eye).x < 0.24:
                            lo = mid
                        else:
                            hi = mid
                    depth = hi
                    kind = 2
                    break
                dist += 0.42 / R
            p = origin - depth * eye
            col = V(0.0)
            if ti.static(styled):
                if style == 4:
                    col = materials.ink(self, p, eye, kind, uv)
                else:
                    col = materials.finish(self, p, eye, kind, style)
                if style == 4 and kind == 0:
                    stain = ti.min(0.36, spray * 0.063)
                    col *= 1.0 - stain * (0.41 + 0.7 * _ink.fiber(uv * 7))
            else:
                shade = self.shadow(p)
                radius = (p.xz - 0.5).norm()
                col = V(0.021, 0.034, 0.060) + V(0.125, 0.192, 0.246) * ti.exp(-1.9 * radius * radius)
                col += V(0.19, 0.31, 0.41) * ti.exp(-10000 * (radius - 0.466) ** 2)
                col *= shade * (1.0 - 0.76 * ti.exp(-50 * radius**2))
                col += V(0.025, 0.059, 0.094) * ti.exp(-4 * (u + 0.32) ** 2 - 10 * (v - 0.05) ** 2)
                if kind > 0:
                    n = (p - V(BALL)).normalized(1e-8)
                    base = V(0.86, 0.53, 0.21)
                    if kind == 2:
                        grad = V(0.0)
                        for axis in ti.static(range(3)):
                            d = ti.Vector.unit(3, axis) / R
                            grad[axis] = self.sample(p - d).x - self.sample(p + d).x
                        n = grad.normalized(1e-10)
                        dye = self.sample(p - eye * 0.008)
                        f = ti.math.smoothstep(0.32, 0.68, dye.y / ti.max(dye.x, 0.001))
                        base = ti.math.mix(V(0.011, 0.61, 0.65), V(1.0, 0.225, 0.036), f)
                    light = ti.max(0.0, n.dot(V(-0.52, 0.79, 0.32)))
                    fresnel = (1 - ti.max(0.0, n.dot(eye))) ** 3
                    r = 2.0 * n.dot(eye) * n - eye
                    col = base * (0.51 + 0.56 * light) * shade + self.studio(r) * (0.59 + 0.44 * fresnel)
                    col += V(0.55, 0.86, 1.0) * (0.49 * fresnel + 0.14 * ti.max(0.0, -n.y))
            for k in ti.static(range(3)):
                pixels[y, x, k] = ti.cast(255 * ti.math.clamp(col[k], 0.0, 1.0), ti.u8)

    def render(self, t, image, style=0):
        self.deposit()
        # One or three passes across all three axes, always ending in scratch.
        src, dst = self.density, self.scratch
        for pass_index in range(3 if style else 1):
            for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                self.smooth(src, dst, axis)
                src, dst = dst, src
            if pass_index == 0 and style == 4:
                self.raw.copy_from(src)
        self.trace(t, style != 0, style, image)

    def report_ink(self, verbose=True):
        c = self.ink.to_numpy().astype(float)
        drift = abs(c.sum() / self.ink_sum - 1)
        mixed = np.mean((c > 0.1) & (c < 0.9))
        if not (drift < 1e-5 and c.min() >= -1e-6 and c.max() <= 1.000001):
            raise ArithmeticError("pigment mass or range check failed")
        if self.exchange == 0 and np.any((c != 0.0) & (c != 1.0)):
            raise ArithmeticError("particles must retain their original labels")
        variance = c.var()
        if variance > self.previous_variance + 1e-7:
            raise ArithmeticError("a conservative averaging step should not increase pigment variance")
        self.previous_variance = variance
        if verbose:
            print(f"exchange {self.exchange}, relative pigment drift {drift:.3g}, fraction 0.1 < c < 0.9: {mixed:.4%}")

    def check(self):
        x, j = self.x.to_numpy(), self.volume.to_numpy()
        if not (np.isfinite(x).all() and np.isfinite(j).all() and x.min() > 0.02 and x.max() < 0.98 and j.min() > 0):
            raise ArithmeticError(f"invalid particle x=[{x.min()}, {x.max()}] J=[{j.min()}, {j.max()}]")
        return j.min(), j.max(), j.mean(), x[:, 1].mean()


if __name__ == "__main__":
    parser = _frames.parser(__doc__, "cuda", 512, "ink")
    parser.add_argument("--steps", type=int, default=2700)
    parser.add_argument("--exchange", type=float, help="fraction of local dye difference exchanged per MPM step (0-1)")
    args = parser.parse_args()
    exchange = EXCHANGE[args.style] if args.exchange is None else args.exchange
    if not 0 <= exchange <= 1:
        parser.error("exchange must lie in [0,1]")
    if args.steps < 1:
        parser.error("need at least one step")
    _frames.start(args, "taichi_splash")
    fluid = Liquid(args.look != 0, exchange)
    image = ti.ndarray(ti.u8, (args.width, args.width, 3))
    times = (
        np.rint(np.linspace(0, args.steps, args.frames)).astype(int) if args.sequence else [round(0.79 * args.steps)]
    )
    previous = 0
    stats = []
    for i, t in enumerate(times):
        for k in range(previous, t):
            fluid.step()
            if args.check and (k + 1) % 100 == 0:
                stats.append(fluid.check())
                fluid.report_ink(verbose=False)
        stats.append(fluid.check())
        fluid.render(t / args.steps, image, args.look)
        _frames.save(args, image.to_numpy(), i)
        previous = t
    fluid.report_ink()
    if args.check and args.steps >= 600 and stats[-1][3] >= 0.61:
        raise ArithmeticError("expected center of mass to fall")
    print(
        "sampled J min/max, last mean J and center height",
        min(s[0] for s in stats),
        max(s[1] for s in stats),
        *stats[-1][2:],
    )
