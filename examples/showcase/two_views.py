"""Two Views. Solve pinned wire shapes once, then orbit an orthographic camera."""

import math

import numpy as np
import taichi_forge as ti

import _frames
import _ink
import _strokes

vec3 = ti.math.vec3
curve = ti.geometry.curve
points = ti.types.ndarray(dtype=vec3, ndim=2)


@ti.kernel
def straight_rate() -> vec3:
    a, b, c = vec3(0.0), vec3(1.0, 0.0, 0.0), vec3(2.0, 0.0, 0.0)
    r = curve.turning_vector(curve.turning_angle(a, b, c))
    result = vec3(0.0)
    if r.valid and r.smooth:
        result = curve.turning_vector_jvp(r, a, vec3(0.0, 1.0, 0.0), a)
    return result


@ti.kernel
def bending(x: points, v: ti.types.ndarray(dtype=vec3, ndim=1), out: ti.types.ndarray(ndim=3)):
    for i, k in ti.ndrange(x.shape[0], x.shape[1] - 2):
        r = curve.turning_vector(curve.turning_angle(x[i, k], x[i, k + 1], x[i, k + 2]))
        out[i, k, 0] = -1.0
        if r.valid and r.smooth:
            a, b, c = curve.turning_vector_vjp(r, r.value)
            out[i, k, 0] = 0.5 * r.value.norm_sqr()
            out[i, k, 1] = a.dot(v[i])
            out[i, k, 2] = b.dot(v[i])
            out[i, k, 3] = c.dot(v[i])


def evaluate(x, direction):
    n, m, _ = x.shape
    terms = np.empty((n, m - 2, 4), np.float32)
    bending(x.astype("f"), direction.astype("f"), terms)
    if not np.isfinite(terms).all() or terms[:, :, 0].min() < 0:
        raise ArithmeticError("invalid turn or derivative")
    grad = np.zeros((n, m))
    for k in range(3):
        grad[:, k : k + m - 2] += terms[:, :, k + 1]
    return terms[:, :, 0].sum(axis=1, dtype=float), grad


def solve(check):
    p, pins = _strokes.make_seed()
    n = p.shape[1] - 1
    v = (p[:, -1] - p[:, 0]) * [1, 0, -1]
    h = ((pins[:, 0] - p[:, n // 2, 0]) / v[:, 0])[:, None] * (1 - abs(np.linspace(-1, 1, n + 1)))
    free = np.flatnonzero(np.arange(n + 1) % (n // 2))
    # Translate and scale each wire before evaluating small differences in f32.
    scale = np.linalg.norm(v, axis=1)[:, None]
    u = v / scale
    base = (p - p[:, :1]) / scale[:, None]
    initial = p + h[:, :, None] * v[:, None]
    e, g = evaluate(base + h[:, :, None] * u[:, None], u)
    e0 = e.sum()
    if check:
        # A straight middle point has zero energy gradient. Its transverse
        # displacement makes the turning vector grow twice as fast.
        np.testing.assert_allclose(np.asarray(straight_rate()), [0.0, 2.0, 0.0])
        straight = np.array([[[0, 0, 0], [1, 0, 0], [2, 0, 0]]], float)
        d = np.array([[0.0, 1.0, 0.0]])
        np.testing.assert_allclose(evaluate(straight, d)[1], 0)
        straight[0, 1, 1] = 0.001
        np.testing.assert_allclose(evaluate(straight, d)[1][0, 1], 0.004, rtol=1e-4)
        delta = np.zeros_like(h)
        delta[:, free] = np.random.default_rng(73).normal(size=(len(h), len(free)))

        def energy(s):
            edges = np.diff(initial + s * delta[:, :, None] * v[:, None], axis=1)
            return 0.5 * (np.diff(np.arctan2(edges[..., 2], edges[..., 0]), axis=1) ** 2).sum(1)

        fd = (energy(1e-7) - energy(-1e-7)) / 2e-7
        np.testing.assert_allclose(fd, (g * delta).sum(1), atol=0.002, rtol=0.0003)
    # Gauss-Newton metric: differentiate the direction of each planar
    # edge wrt its height difference, then difference adjacent directions.
    diff = np.diff(np.eye(n + 1), axis=0)[:, free]
    for _ in range(16):
        edge = np.diff(base + h[:, :, None] * u[:, None], axis=1)
        rate = (edge[..., 0] * u[:, None, 2] - edge[..., 2] * u[:, None, 0]) / (edge**2).sum(2)
        jac = np.diff(rate[:, :, None] * diff, axis=1)
        step = np.linalg.solve(jac.transpose(0, 2, 1) @ jac, g[:, free, None])[..., 0]
        if abs(step).max() < 2e-6:
            break
        for _ in range(12):
            trial = h.copy()
            trial[:, free] -= step
            feasible = abs(np.diff(trial, axis=1)).max(1) < 1 / n
            cost, grad = evaluate(base + trial[:, :, None] * u[:, None], u)
            retry = ~feasible | (cost > e + 1e-7)
            if not retry.any():
                break
            step[retry] *= 0.5
        if retry.any():
            raise ArithmeticError("no feasible descent step")
        h, e, g = trial, cost, grad
    wires = p + h[:, :, None] * v[:, None]
    _strokes.check(wires, 32)
    np.testing.assert_allclose(wires[:, n // 2], pins, atol=1e-12, rtol=0)
    if e.sum() >= 0.2 * e0:
        raise ArithmeticError("insufficient bend reduction")
    print(f"{len(wires)} wires, energy {e0:.7f} -> {e.sum():.7f}, max |dh| {abs(np.diff(h,axis=1)).max():.6f}")
    return wires


TILE = 20


def bins(lines, w, h, radius):
    # Conservative screen bounds for each capsule. A pixel only tests its tile.
    nx = (w + TILE - 1) // TILE
    ny = (h + TILE - 1) // TILE
    a, b = lines[:, 0, :2], lines[:, 1, :2]
    lo = np.maximum(0, np.floor((np.minimum(a, b) - radius) / TILE)).astype(int)
    hi = np.minimum([nx, ny], np.ceil((np.maximum(a, b) + radius) / TILE)).astype(int)
    dx, dy = np.maximum(0, hi - lo).T
    counts = dx * dy
    ids = np.repeat(np.arange(len(lines)), counts)
    k = np.arange(len(ids)) - (counts.cumsum() - counts)[ids]
    cells = (lo[ids, 1] + k // dx[ids]) * nx + lo[ids, 0] + k % dx[ids]
    offsets = np.r_[0, np.bincount(cells, minlength=nx * ny).cumsum()]
    return offsets.astype("i"), ids[np.argsort(cells)].astype("i")


@ti.func
def enamel(n, wire, x, depth):
    # Long softboxes on opposite sides of a dark studio.
    metal = vec3(1.0, 0.64, 0.285)
    if wire % 7 < 2:
        metal = vec3(0.95, 0.41, 0.18)
    if wire % 17 == 3:
        metal = vec3(0.23, 0.80, 0.77)
    r = 2 * n.z * n - vec3(0.0, 0.0, 1.0)
    streak = ti.exp(-24 * (r.y + 0.53) ** 2) * (0.55 + 0.45 * ti.cos(9 * x + 0.7 * depth))
    side = ti.exp(-10 * (r.x - 0.68) ** 2 - 3 * r.y**2)
    glow = 0.44 + 0.19 * ti.cos(6 * x - depth) + 0.29 * ti.max(0.0, -n.y)
    gold = metal * (glow + 0.97 * streak + 0.74 * side)
    rim = vec3(0.36, 0.65, 0.82) * (0.6 * ti.exp(-35 * (r.y - 0.78) ** 2) + 0.3 * (1 - n.z) ** 3)
    return gold + rim + vec3(0.35, 0.29, 0.19) * streak


@ti.kernel
def shade(
    lines: points,
    offsets: ti.types.ndarray(),
    ids: ti.types.ndarray(),
    radius: ti.f32,
    style: ti.i32,
    phase: ti.f32,
    image: ti.types.ndarray(dtype=ti.u8, ndim=3),
):
    for y, x in ti.ndrange(image.shape[0], image.shape[1]):
        w, h = image.shape[1], image.shape[0]
        cell = (y // TILE) * ((w + TILE - 1) // TILE) + x // TILE
        pixel = ti.math.vec2(x + 0.5, y + 0.5)
        best, hit = -1e8, -1
        normal = vec3(0.0)
        for k in range(offsets[cell], offsets[cell + 1]):
            i = ids[k]
            a = lines[i, 0]
            d = lines[i, 1] - a
            q = pixel - a.xy
            l2 = ti.max(1e-10, d.xy.norm_sqr())
            t = q.dot(d.xy) / l2
            gap = radius**2 - (q - t * d.xy).norm_sqr()
            if gap >= 0.0:
                # Front intersection with the infinite cylinder, then round caps.
                dz = ti.sqrt(gap * d.norm_sqr() / l2)
                u = t + dz * d.z / d.norm_sqr()
                z = a.z + t * d.z + dz
                if u < 0 or u > 1:
                    u = ti.math.clamp(u, 0.0, 1.0)
                    cap = radius**2 - (q - u * d.xy).norm_sqr()
                    z = a.z + u * d.z + ti.sqrt(ti.max(cap, 0.0)) if cap >= 0 else -1e9
                if z > best:
                    best, hit = z, i
                    normal = (vec3(pixel, z) - (a + u * d)).normalized()
        sx, sy = (x + 0.5) / w - 0.5, (y + 0.5) / h - 0.5
        col = vec3(0.024, 0.037, 0.060) + vec3(0.057, 0.084, 0.104) * ti.exp(-5 * sx**2 - 3 * (sy + 0.15) ** 2)
        xy = ti.math.vec2(sx, sy * 0.30)
        if style == 1:
            col = vec3(0.048, 0.022, 0.02) + vec3(0.102, 0.018, 0.016) * ti.exp(-11 * (sx + 0.22) ** 2 - 4.0 * sy * sy)
        elif style == 2:
            col = vec3(0.04, 0.13, 0.138) + vec3(0.06, 0.19, 0.145) * ti.exp(-9 * (sx + 0.25) ** 2 - 2 * sy**2)
        elif style == 3:
            col = vec3(0.017, 0.015, 0.055) + vec3(0.073, 0.037, 0.133) * ti.exp(-6 * sx**2 - 4 * sy**2)
        elif style == 4:
            col = _ink.paper(xy) * vec3(0.803, 0.87, 0.898)
        if hit >= 0:
            col = enamel(normal, hit // 16, sx, best / w)
            if style:
                layer = 0.5 + 0.5 * ti.sin(5.7 * (hit // 16))
                sweep = ti.cos(2 * math.pi * phase + 1.4 * sx + 0.61 * best / w)
                r = 2 * normal.z * normal - vec3(0.0, 0.0, 1.0)
                glow = 0.44 + 0.23 * layer + 0.12 * sweep + 0.21 * ti.max(-normal.y, 0.0)
                glint = ti.exp(-23 * (r.y + 0.45 - 0.35 * sweep) ** 2)
                if style == 1:
                    col = vec3(1.0, 0.56, 0.19) * glow + vec3(0.86, 0.77, 0.58) * glint
                    if layer < 0.17:
                        col *= vec3(1.0, 0.51, 0.32)
                elif style == 2:
                    col = ti.math.mix(vec3(0.27, 0.82, 0.72), vec3(1.0, 0.94, 0.77), layer) * glow + 0.52 * glint
                elif style == 3:
                    tint = 0.52 + 0.48 * ti.cos(4.1 * sx + normal.y + 0.87 * sweep + vec3(2.1, 0.31, 5.93))
                    col = vec3(0.16, 0.15, 0.49) + tint * glow + 0.59 * glint
                else:
                    wet = 0.95 - 0.21 * layer + 0.36 * (_ink.fiber(xy * 2) - 0.5) - 0.1 * glint
                    col = _ink.wash(xy, wet)
        for c in ti.static(range(3)):
            image[y, x, c] = ti.cast(ti.math.clamp(col[c] * 255 + 0.5, 0.0, 255.0), ti.u8)


def render(wires, phase, width, style=0):
    t = min(1.0, max(0.0, (abs(2 * phase - 1) - 0.21) / 0.58))
    yaw = (1 - t * t * (3 - 2 * t)) * math.pi / 2
    if style:
        progress = min(1.0, max(0.0, (abs(2 * phase - 1) - 0.14) / 0.72))
        yaw = (1 - progress**3 * (10 - 15 * progress + 6 * progress**2)) * math.pi / 2
    pitch = math.sin(2 * yaw) * (0.29 if phase < 0.5 else -0.23)
    c, s = math.cos(yaw), math.sin(yaw)
    a, b = math.cos(pitch), math.sin(pitch)
    camera = np.array([[c, 0, s], [-s * b, -a, c * b], [-s * a, b, c * a]])
    w, h = width * 3, round(width * 0.30) * 3
    scale = w / (5.1 + 1.85 * math.sin(2 * yaw))
    xyz = wires @ camera.T * scale + [w / 2, h / 2, 0]
    lines = np.stack((xyz[:, :-1], xyz[:, 1:]), axis=2).reshape(-1, 2, 3).astype("f")
    image = np.empty((h, w, 3), "B")
    radius = (0.015 if style == 4 else 0.0137) * scale
    shade(lines, *bins(lines, w, h, radius), radius, style, phase, image)
    return image


if __name__ == "__main__":
    parser = _frames.parser(__doc__, "cuda", 1000, "urushi")
    parser.add_argument("--phase", type=float, default=0.0, help="0 = TAICHI, 0.25 = oblique, 0.5 = FORGE")
    parser.add_argument("--save-wires", help="write solved XYZ centers as .npy")
    args = parser.parse_args()
    _frames.start(args, "two_views")
    sculpture = solve(args.check)
    if args.save_wires:
        np.save(args.save_wires, sculpture)
    for frame in range(args.frames if args.sequence else 1):
        phase = frame / args.frames if args.sequence else args.phase
        _frames.save(args, render(sculpture, phase, args.width, args.look), frame)
