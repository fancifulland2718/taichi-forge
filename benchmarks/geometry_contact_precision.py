"""Local double precision contact experiment. Independent rational reference."""

from fractions import Fraction

import numpy as np
import taichi_forge as ti

from benchmarks.geometry_ray_boundary import arrays
from benchmarks.geometry_ray_precision import sweep


def reference(p, tri):
    # Solve the normal equations over rationals, plus three closed segments.
    q, a, b, c = np.vectorize(Fraction, otypes=[object])(np.vstack((p, tri)).astype(float))
    e, f, r = b - a, c - a, q - a
    den = (e @ e) * (f @ f) - (e @ f) ** 2
    if den:
        v = ((e @ r) * (f @ f) - (f @ r) * (e @ f)) / den
        w = ((f @ r) * (e @ e) - (e @ r) * (e @ f)) / den
        if v >= 0 and w >= 0 and v + w <= 1:
            gap = r - v * e - w * f
            return gap @ gap, np.array([1 - v - w, v, w], float), gap.astype(float)
    choices = []
    for i, (x, y) in enumerate(((a, b), (b, c), (c, a))):
        h = y - x
        t = max(0, min(1, ((q - x) @ h) / (h @ h))) if h @ h else 0
        gap = q - x - h * t
        choices.append((gap @ gap, np.roll(np.array([1 - t, t, 0], float), i), gap.astype(float)))
    return min(choices, key=lambda x: x[0])


def samples(n):
    a = np.zeros(3)
    base = np.array([a, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    for i in range(min(128, n)):
        b = np.array([15640 + i, 14495 + (i * 7) % 64, 11452]) / 16384
        c = 0.625 * b + np.array([1, 2, -2]) / (2 ** (14 + i % 8))
        p = b / 8 + c / 4 + np.array([-1, 1, 0]) / 524288
        yield "thin", p, np.array([a, b, c]), base + [0, 0, 2], 4.0
        b, c = np.array([[1, 0.25, 0.5], [0.25, 0.5, 1.0]])
        p = (i + 1) / 256 * b + (-1.0) ** i * 2.0 ** (-20 - i % 10) * c + np.cross(b, c) / 1024
        yield "edge", p, np.array([a, b, c]), base + [0, 0, 2], 4.0
    for i in range(1, 33):
        yield "segment", np.array([i / 48, 0.25, 0.125]), np.array(
            [a, [0.75, 0.5, 0.25], [0.375, 0.25, 0.125]]
        ), base + [0, 0, 2], 4.0
    for z in (0.0, -(2**-28), 2**-28):
        yield "radius", np.array([0.25, 0.25, 0.25]), base + [0, 0, z], base + [0, 0, 1], 0.25
    yield "winner", np.array([0.25, 0.25, 0.25]), base - [0, 0, 2**-28], base, 1.0
    for label, center in (("world", 0.0), ("local", 0.25)):
        x = 0.25 - center
        yield label, np.array([x + 2**-28, 0.25, 0.25]), base[:, [2, 0, 1]] + [x, 0, 0], base + [0, 0, 2], 1.0


@ti.func
def closest64(p, a, b, c):
    q, x, y, z = ti.cast(p, ti.f64), ti.cast(a, ti.f64), ti.cast(b, ti.f64), ti.cast(c, ti.f64)
    e, f, r = y - x, z - x, q - x
    normal = e.cross(f)
    area = normal.dot(normal)
    best = ti.cast(1.0e20, ti.f64)
    gap, weights = ti.Vector.zero(ti.f64, 3), ti.Vector.zero(ti.f64, 3)
    if area > 0.0:
        v = r.cross(f).dot(normal) / area
        w = e.cross(r).dot(normal) / area
        if v >= 0.0 and w >= 0.0 and v + w <= 1.0:
            weights = ti.Vector([1.0 - v - w, v, w])
            gap = normal * (normal.dot(r) / area)
            best = gap.dot(gap)
    if weights.sum() == 0.0:
        for j in ti.static(range(3)):
            start = ti.static((0, 1, 2)[j])
            end = ti.static((1, 2, 0)[j])
            vertices = [x, y, z]
            h = vertices[end] - vertices[start]
            r = q - vertices[start]
            t = ti.cast(0.0, ti.f64)
            if h.dot(h) > 0.0:
                t = ti.min(1.0, ti.max(0.0, r.dot(h) / h.dot(h)))
            residual = r - t * h
            d2 = residual.dot(residual)
            if d2 < best:
                gap, best = residual, d2
                weights = ti.Vector.zero(ti.f64, 3)
                weights[start], weights[end] = 1.0 - t, t
    return weights, gap, best


def compare(n):
    cases = list(samples(n))
    names, p, a, b, radii = zip(*cases)
    tris = np.array([a, b], np.float32).transpose(1, 0, 2, 3)
    p = np.array(p, np.float32)
    x, q = arrays(tris), arrays(p)
    radius = ti.ndarray(ti.f32, shape=len(p))
    radius.from_numpy(np.array(radii, np.float32))
    result = ti.ndarray(ti.f32, shape=(len(p), 8))

    @ti.kernel
    def query(
        x: ti.types.ndarray(ti.math.vec3, 3),
        p: ti.types.ndarray(ti.math.vec3, 1),
        r: ti.types.ndarray(ti.f32, 1),
        out: ti.types.ndarray(ti.f32, 2),
        wide: ti.template(),
    ):
        for i in range(p.shape[0]):
            selected = -1
            best = ti.cast(r[i], ti.f64) ** 2
            for j in range(2):
                a, b, c = x[i, j, 0], x[i, j, 1], x[i, j, 2]
                d2 = ti.cast(0.0, ti.f64)
                w, norm = ti.math.vec3(0.0), ti.math.vec3(0.0)
                if ti.static(wide):
                    weights, gap, dist = closest64(p[i], a, b, c)
                    d2 = dist
                    w = ti.cast(weights, ti.f32)
                    if dist > 0.0:
                        norm = ti.cast(gap / ti.sqrt(dist), ti.f32)
                else:
                    h = ti.geometry.closest_point_triangle(p[i], a, b, c)
                    w = h.weights
                    d2 = ti.cast(h.distance_squared, ti.f64)
                    if h.distance_squared > 0.0:
                        norm = (p[i] - h.point) / ti.sqrt(h.distance_squared)
                if d2 < best or (d2 == best and selected < 0):
                    selected, best = j, d2
                if j == 0:
                    out[i, 0] = ti.cast(ti.sqrt(d2), ti.f32)
                    for k in ti.static(range(3)):
                        out[i, 1 + k], out[i, 4 + k] = w[k], norm[k]
            out[i, 7] = ti.cast(selected, ti.f32)

    refs = []
    for pt, pair, r in zip(p, tris, radii):
        d2, w, gap = reference(pt, pair[0])
        other = reference(pt, pair[1])[0]
        hit = -1 if min(d2, other) > Fraction(r) ** 2 else int(other < d2)
        dist = float(d2) ** 0.5
        refs.append([dist, *w, *(gap / dist if dist else gap), hit])
    refs = np.array(refs)
    report = {}
    for wide in (False, True):
        query(x, q, radius, result, wide)
        actual = result.to_numpy()
        for name in sorted(set(names)):
            choose = np.array(names) == name
            y, ref = actual[choose], refs[choose]
            delta = np.abs(y - ref)
            report[name + ("_wide" if wide else "_base")] = dict(
                count=len(y),
                distance_error=float(delta[:, 0].max()),
                weight_error=float(delta[:, 1:4].max()),
                normal_error=float(delta[:, 4:7].max()),
                region=int(np.any((y[:, 1:4] > 0) != (ref[:, 1:4] > 0), axis=1).sum()),
                winner=int(np.count_nonzero(delta[:, 7])),
                first_distance=float(y[0, 0]),
            )
    return report


if __name__ == "__main__":
    sweep(compare)
