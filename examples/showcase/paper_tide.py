"""Paper Tide. A kinematic fan installation lit with hardware ray queries."""

import math

import numpy as np
import taichi_forge as ti

import _frames
import _fan_materials as material

V = ti.math.vec3
array = ti.types.ndarray(ndim=2)
PLEATS = 30
BETA = 2.78 / PLEATS
FANS = 4


@ti.func
def rib(q, k):
    # Unit directions on alternating cones. Adjacent directions have dot
    # product cos(beta) for every opening q. Return the tangent wrt q too.
    a = BETA * q
    r = ti.cos(0.5 * BETA) / ti.cos(0.5 * a)
    dr = 0.5 * BETA * r * ti.tan(0.5 * a)
    z = ti.sqrt(1 - r * r)
    sign = 1.0 if k % 2 == 0 else -1.0
    t = k * a
    u = V(ti.sin(t), ti.cos(t), 0.0)
    return r * u + V(0.0, 0.0, sign * z), dr * u + r * k * BETA * V(u.y, -u.x, 0.0) - V(0.0, 0.0, sign * r * dr / z)


@ti.kernel
def folds(target: ti.types.ndarray(), rows: array, errors: array):
    for f in range(target.shape[0]):
        q = 0.65
        origin = V(0.0)
        for it in range(8):
            b, db = rib(q, 0)
            c, dc = rib(q, 1)
            d, dd = rib(q, -1)
            h = ti.geometry.hinge(origin, b, c, d, 0.0)
            if h.raw_ok and h.relative_ok:
                speed = ti.geometry.hinge_jvp(h, origin, db, dc, dd).raw
                q = ti.math.clamp(q - (h.raw + target[f]) / speed, 0.12, 0.987)
        base = f * (PLEATS + 2)
        for k in range(PLEATS + 1):
            b, _ = rib(q, k - PLEATS // 2)
            for j in ti.static(range(3)):
                rows[base + k + 1, j] = b[j]
            if k < PLEATS:
                c, _ = rib(q, k + 1 - PLEATS // 2)
                F = ti.Matrix.cols([b, (c - ti.cos(BETA) * b) / ti.sin(BETA)])
                s = ti.geometry.principal_stretches(F)
                ix = f * PLEATS + k
                errors[ix, 0] = ti.max(abs(s.maximum - 1), abs(s.minimum - 1)) if s.valid else 10.0
                errors[ix, 1] = 0.0
                if k > 0:
                    d, _ = rib(q, k - 1 - PLEATS // 2)
                    h = ti.geometry.hinge(origin, b, c, d, 0.0)
                    sign = 1 if (k - PLEATS // 2) % 2 == 0 else -1
                    errors[ix, 1] = abs(h.raw + sign * target[f]) if h.raw_ok and h.relative_ok else 10.0


@ti.kernel
def right_angle() -> ti.f32:
    return ti.geometry.hinge(V(0.0), V(1.0, 0.0, 0.0), V(0.0, 1.0, 0.0), V(0.0, 0.0, -1.0), 0.0).raw


def pose(t, styled=False, single=False):
    count = 3 if styled else FANS
    phase = 2 * np.pi * t - np.arange(count) * 1.64
    opening = 1 - (0.5 - 0.5 * np.cos(phase)) ** 2.35
    opening[0] = 0.5 + 0.5 * np.cos(2 * np.pi * t)
    if styled:
        phase = 2 * np.pi * t - np.array([0.0, 1.89, 3.96])
        drive = 0.5 + 0.5 * np.cos(phase - 0.22 * np.sin(phase))
        opening = 0.09 + 0.86 * drive**0.76
        opening[0] = 0.28 + 0.72 * drive[0] ** 0.87
        if single:
            opening[0] = 0.023 + 0.977 * drive[0]
    targets = (2.47 - 1.8 * opening).astype("f")
    rows = np.zeros((count * (PLEATS + 2), 3), "f")
    errors = np.empty((count * PLEATS, 2), "f")
    folds(targets, rows, errors)
    peak = errors.max(axis=0)
    fans = rows.reshape(count, PLEATS + 2, 3)
    lengths = np.linalg.norm(np.diff(fans[:, 1:], axis=1), axis=-1)
    edge = max(abs(lengths / (2 * math.sin(BETA / 2)) - 1).max(), abs(np.linalg.norm(fans[:, 1:], axis=-1) - 1).max())
    for i in range(count):
        angle = [0.03, -0.37, 0.19, 0.95][i] + 0.31 * np.sin(phase[i])
        tilt = -0.49 + 0.19 * (1 - opening[i]) if i == 0 else -0.59 + 1.96 * (1 - opening[i]) ** 0.82
        if styled:
            angle = [0.10, -0.45, 0.38][i] + 0.22 * np.sin(phase[i] - 0.32)
            tilt = -0.32 + 0.15 * np.sin(phase[i]) if i == 0 else -0.5 + 0.58 * (1 - opening[i])
        span = np.array([np.cos(angle), 0, np.sin(angle)])
        up = np.array([-np.sin(angle) * np.sin(tilt), np.cos(tilt), np.cos(angle) * np.sin(tilt)])
        basis = np.stack([span, up, np.cross(span, up)])
        x, z = [(0.05, 1.52), (1.26, -0.71), (-1.27, -1.52), (-2.60, 0.45)][i]
        if styled:
            x, z = [(0.0, 1.49), (1.84, -0.29), (-1.34, -1.92)][i]
        center = [x, 0.069 if styled else 0.018, z]
        fans[i] = center + ([2.04, 1.12, 1.32][i] if styled else [2.04, 1.58, 1.75, 1.18][i]) * fans[i] @ basis
    return rows, np.array([peak[1], edge, peak[0]])


@ti.func
def vector(a: ti.template(), i, start):
    return V(a[i, start], a[i, start + 1], a[i, start + 2])


@ti.func
def set_ray(r: ti.template(), i, p, d):
    for j in ti.static(range(3)):
        r[i, j], r[i, j + 4] = p[j], d[j]
    r[i, 3], r[i, 7] = 0.0003, 40.0


@ti.kernel
def camera(rays: array, w: ti.i32, angle: ti.f32, pitch: ti.f32):
    for i in range(rays.shape[0]):
        x = ((i % w + 0.5) / w - 0.5) * 5.18
        y = (0.5 - (i // w + 0.5) / w) * 5.18
        side = V(ti.cos(angle), 0.0, -ti.sin(angle))
        eye = V(ti.sin(angle) * ti.cos(pitch), ti.sin(pitch), ti.cos(angle) * ti.cos(pitch))
        center = V(0.0, 0.78, 0.24)
        set_ray(rays, i, center + side * x + eye.cross(side) * y + 9 * eye, -eye)


@ti.kernel
def surfaces(rays: array, verts: array, ids: array, hits: array, surface: array):
    for i in range(rays.shape[0]):
        p, d = vector(rays, i, 0), vector(rays, i, 4)
        prim = ids[i, 0]
        normal = V(0.0, 1.0, 0.0)
        p0 = p - d * (p.y / d.y)
        albedo = V(0.042, 0.142, 0.212) * (0.48 + 0.73 * ti.exp(-0.052 * p0.norm_sqr()))
        if prim >= 0:
            p0 = p + d * hits[i, 0]
            k = prim // PLEATS * (PLEATS + 2)
            j = k + prim % PLEATS + 1
            a = vector(verts, k, 0)
            normal = (vector(verts, j + 1, 0) - a).cross(vector(verts, j, 0) - a).normalized()
            albedo = V(1.0, 0.945, 0.819)
            if normal.dot(d) > 0.0:
                normal = -normal
                albedo = V(0.98, 0.19, 0.088)
            u, v = hits[i, 1], hits[i, 2]
            r = u + v
            # Polar paper coordinates are attached to the material.
            t = ((prim % PLEATS) + v / ti.max(r, 0.00001) - PLEATS * 0.5) * BETA
            px, py = r * ti.sin(t), r * ti.cos(t)
            vermilion = V(0.89, 0.135, 0.049)
            gold = V(1.0, 0.68, 0.25)
            if (px - 0.30) ** 2 + (py - 0.64) ** 2 < 0.036:
                albedo = vermilion
            swell = py + 0.112 * ti.sin(6 * px + 0.5 + prim // PLEATS * 3.0) + 0.04 * ti.sin(px * 9.0)
            if swell < 0.42 and r < 0.86:
                albedo = V(0.048, 0.197, 0.255) if prim < PLEATS else V(0.71, 0.08, 0.025)
                if ti.sin(swell * 119 + 3 * ti.sin(px * 5)) > 0.61:
                    albedo = gold
            if 0.865 < r < 0.882 or r > 0.985 or r < 0.096 or 0.19 < r < 0.204:
                albedo = V(1.0, 0.665, 0.226)
            if 0.897 < r < 0.964 or r < 0.062:
                albedo = V(0.90, 0.12, 0.052)
            if ti.min(u, v) < 0.007 or (r < 0.19 and ti.min(u, v) < 0.013):
                albedo *= V(0.65, 0.57, 0.52)
            albedo *= (0.53 + 0.47 * ti.sqrt(r)) * (0.82 + 0.18 * ti.min(1.0, 11 * ti.min(u, v)))
        for j in ti.static(range(3)):
            surface[i, j] = p0[j]
            surface[i, 3 + j] = normal[j]
            surface[i, 6 + j] = albedo[j]
        surface[i, 9] = 0.0


@ti.kernel
def shadow_rays(surface: array, rays: array, direction: V):
    for i in range(rays.shape[0]):
        set_ray(rays, i, vector(surface, i, 0), direction)


@ti.kernel
def accumulate(surface: array, hits: array, direction: V):
    for i in range(hits.shape[0]):
        if hits[i, 0] < 0:
            n = vector(surface, i, 3)
            surface[i, 9] += ti.max(0.0, n.dot(direction)) + 0.11 * abs(n.dot(direction))


@ti.kernel
def develop(surface: array, w: ti.i32, count: ti.i32, image: ti.types.ndarray(ndim=3)):
    for i in range(surface.shape[0]):
        n = vector(surface, i, 3)
        key = surface[i, 9] / count
        ambient = 0.56 + 0.08 * n.y + 0.065 * n.z
        col = vector(surface, i, 6) * (ambient * V(0.91, 0.98, 1.12) + key * V(0.55, 0.49, 0.45))
        for c in ti.static(range(3)):
            image[i // w, i % w, c] = ti.cast(255 * ti.math.clamp(col[c], 0.0, 1.0), ti.u8)


def check_hits(vertices, faces, rays, hits):
    # Compare a fixed set of primary rays with independent plane/barycentric tests.
    tri = vertices[faces].astype(float)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    n = np.cross(b - a, c - a)
    count = 0
    for i in np.linspace(0, len(hits) - 1, 311, dtype=int):
        p, d = rays[i, :3], rays[i, 4:7]
        denom = n @ d
        valid = np.abs(denom) > 1e-14
        dist = np.einsum("ij,ij->i", n, a - p) / np.where(valid, denom, 1.0)
        point = p + dist[:, None] * d
        inside = valid & (dist >= rays[i, 3]) & (dist <= rays[i, 7])
        for v, end in ((a, b), (b, c), (c, a)):
            inside &= np.einsum("ij,ij->i", n, np.cross(end - v, point - v)) >= 0
        nearest = min(dist[inside], default=-1.0)
        count += nearest > 0
        np.testing.assert_allclose(nearest, hits[i, 0], atol=0.0002)
    if not count:
        raise AssertionError("no sampled hits")
    print(f"311 primary rays checked, {count} hits")


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def render(args):
    styled = args.look != 0
    study = args.shadow_study
    w = args.width * 2
    faces = np.array(
        [[f * (PLEATS + 2) + j for j in (0, k + 1, k + 2)] for f in range(FANS) for k in range(PLEATS)], "i"
    )
    initial = pose(0.0, styled)[0]
    if styled:
        if study:
            initial = initial[: PLEATS + 2]
        initial, faces, coords = material.frame_mesh(initial, PLEATS)
        uv = ti.ndarray(ti.f32, coords.shape)
        uv.from_numpy(coords)
        rgb = ti.ndarray(ti.f32, (w * w, 3))
    verts = ti.ndarray(ti.f32, initial.shape)
    indices = ti.ndarray(ti.i32, faces.shape)
    indices.from_numpy(faces)
    rays, hits, surface = [ti.ndarray(ti.f32, (w * w, m)) for m in (8, 4, 14 if styled else 10)]
    ids = ti.ndarray(ti.i32, (w * w, 4))
    image = ti.ndarray(ti.u8, (w, w, 3))
    peak = np.zeros(3)
    verts.from_numpy(initial)
    with ti.hardware.ray.triangle_scene(verts, indices) as scene:
        for i in range(args.frames if args.sequence else 1):
            t = (i / args.frames + 0.04) % 1.0 if args.sequence else args.phase
            # Isolate one hinge drive and the lighting. Open under a fixed
            # lamp, lock the pose, sweep the source, then close under it.
            lamp = 0.0
            if study:
                clock = i / args.frames if args.sequence else args.phase
                t = 0.44 - 0.375 * ease((0.5 - abs(clock - 0.5)) / 0.27)
                lamp = math.sin(2 * math.pi * ease((clock - 0.27) / 0.46))
            vertices, error = pose(t, styled, study)
            if study:
                vertices = vertices[: PLEATS + 2]
            if styled:
                vertices = material.frame_mesh(vertices, PLEATS)[0]
            peak = np.maximum(error, peak)
            verts.from_numpy(vertices)
            scene.refit(verts)
            if styled:
                angle = 2 * math.pi * t if not study else 0.38
                material.camera(
                    rays,
                    w,
                    -0.14 + 0.18 * math.sin(angle),
                    0.83 if study else 0.59 - 0.105 * math.cos(angle),
                    4.94 if study else 4.64 + 0.25 * math.cos(angle),
                    int(study),
                )
            else:
                camera(rays, w, -0.16 + 0.34 * math.sin(2 * math.pi * t), 0.83 - 0.13 * math.cos(2 * math.pi * t))
            scene.trace_typed(rays, hits, ids)
            if args.check and i == 0:
                check_hits(vertices, faces, rays.to_numpy(), hits.to_numpy())
            if styled:
                material.project(rays, verts, indices, uv, ids, hits, surface, args.look, 0)
                scene.trace_typed(rays, hits, ids)
                material.project(rays, verts, indices, uv, ids, hits, surface, args.look, 1)
            else:
                surfaces(rays, verts, ids, hits, surface)
            for j in range(args.samples):
                theta = j * 2.39996
                radius = 0.30 * math.sqrt((j + 0.5) / args.samples)
                light = np.array([-1.27 + radius * math.cos(theta), 1.0, 0.25 + radius * math.sin(theta)])
                if study:
                    light = np.array(
                        [0.56 * lamp + 0.16 * math.cos(theta) * radius, 1.0, -1.18 + 0.14 * radius * math.sin(theta)]
                    )
                light = (light / np.linalg.norm(light)).astype("f")
                shadow_rays(surface, rays, light)
                scene.trace_typed(rays, hits, ids)
                accumulate(surface, hits, light)
            if styled:
                material.finish(surface, args.samples, args.look, rgb)
                material.lens(surface, rgb, w, image)
            else:
                develop(surface, w, args.samples, image)
            _frames.save(args, image.to_numpy(), i)
    print("maximum angle residual, relative edge error, stretch error", peak)
    if not np.isfinite(peak).all() or peak.max() > 0.001:
        raise ArithmeticError("fan constraint failed")


if __name__ == "__main__":
    parser = _frames.parser(__doc__, "vulkan", 512, "urushi")
    parser.add_argument("--phase", type=float, default=0.19)
    parser.add_argument("--samples", type=int, default=12, help="area light samples")
    parser.add_argument(
        "--shadow-study", action="store_true", help="one fan with separate motion and lighting intervals"
    )
    args = parser.parse_args()
    if args.shadow_study and args.style == "original":
        parser.error("--shadow-study requires one of the four material styles")
    if args.arch == "cpu" or args.samples < 1:
        parser.error("requires hardware ray queries and at least one light sample")
    _frames.start(args, "paper_tide")
    if args.check:
        np.testing.assert_allclose(right_angle(), math.pi / 2, atol=1e-5)
    render(args)
