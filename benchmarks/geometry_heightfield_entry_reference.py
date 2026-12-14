"""Independent numerical check for the regular, transverse entry fixtures."""

import sys
from decimal import Decimal as D
from decimal import localcontext

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_entry_witness import contacts
from taichi_forge.geometry._terrain.heightfield_witness import FINE, STANDARD

from benchmarks.geometry_heightfield_prefix import verify
from benchmarks.geometry_heightfield_threshold import examples
from benchmarks.geometry_ray_precision import identity


def nearest(field, p, r):
    # Enumerate closed edges and stationary points of each candidate
    # cell. Eliminate u from d(distance^2)/du before solving for v.
    xyz = field.vertices.astype(float).reshape(field.rows, field.cols, 3)
    best = None
    for j in range(field.rows - 1):
        for i in range(field.cols - 1):
            a, b, c, d = xyz[j : j + 2, i : i + 2].reshape(4, 3)
            if np.any(p[:2] < a[:2] - r) or np.any(p[:2] > d[:2] + r):
                continue
            x, y, z = a - p
            dx, dy = d[:2] - a[:2]
            b, c, twist = b[2] - a[2], c[2] - a[2], d[2] + a[2] - b[2] - c[2]
            pairs = []
            for t in (0.0, 1.0):
                slope = b + twist * t
                pairs.append(
                    (
                        np.clip(
                            -(dx * x + slope * (z + c * t)) / (dx * dx + slope * slope),
                            0,
                            1,
                        ),
                        t,
                    )
                )
                slope = c + twist * t
                pairs.append(
                    (
                        t,
                        np.clip(
                            -(dy * y + slope * (z + b * t)) / (dy * dy + slope * slope),
                            0,
                            1,
                        ),
                    )
                )
            den = np.array([dx * dx + b * b, 2 * b * twist, twist * twist])
            num = -np.array([dx * x + b * z, b * c + twist * z, twist * c])
            poly = np.convolve([dy * y, dy * dy], np.convolve(den, den)) + np.convolve(
                c * den + twist * num,
                np.convolve([z, c], den) + np.convolve([b, twist], num),
            )
            for root in np.roots(poly[::-1]):
                v = root.real
                if 0 < v < 1 and abs(root.imag) < 1.0e-8:
                    slope = b + twist * v
                    u = -(dx * x + slope * (z + c * v)) / (dx * dx + slope * slope)
                    if 0 < u < 1:
                        pairs.append((u, v))
            for u, v in pairs:
                value = (
                    (x + u * dx) ** 2
                    + (y + v * dy) ** 2
                    + (z + b * u + c * v + twist * u * v) ** 2
                )
                if best is None or value < best[0]:
                    best = value, j, i, u, v
    return best[1:]


def reference(field, row, m, hit):
    a, b = [tuple(map(D, p)) for p in row[:6].astype(float).reshape(2, 3)]
    velocity = [y - x for x, y in zip(a, b)]
    radius = D(float(row[6]))
    r = radius + D(m)
    t = (D(hit.lower) + D(hit.upper)) / 2
    for _ in range(8):
        center = [x + t * y for x, y in zip(a, velocity)]
        j, i, u, v = nearest(field, np.array(center, float), float(r) + 1e-6)
        z, b0, c0, d0 = map(D, field.heights[j : j + 2, i : i + 2].astype(float).flat)
        b1, c1, twist = b0 - z, c0 - z, d0 - b0 - c0 + z
        x, y, _ = map(D, field.vertices[j * field.cols + i].astype(float))
        dx, dy = D(float(field.axes[0][i + 1])) - x, D(float(field.axes[1][j + 1])) - y
        u, v = D(float(u)), D(float(v))
        freeu, freev = 0 < u < 1, 0 < v < 1
        for _ in range(6):
            point = [x + u * dx, y + v * dy, z + b1 * u + c1 * v + twist * u * v]
            rx, ry, rz = [q - p for q, p in zip(point, center)]
            sx, sy = b1 + twist * v, c1 + twist * u
            gu, gv = dx * rx + sx * rz, dy * ry + sy * rz
            xx, yy, xy = dx * dx + sx * sx, dy * dy + sy * sy, sx * sy + rz * twist
            if freeu and freev:
                det = xx * yy - xy * xy
                u, v = u - (yy * gu - xy * gv) / det, v - (xx * gv - xy * gu) / det
            elif freeu:
                u -= gu / xx
            elif freev:
                v -= gv / yy
        assert 0 <= u <= 1 and 0 <= v <= 1
        diff = [p - q for p, q in zip(center, point)]
        length = sum(x * x for x in diff).sqrt()
        normal = [x / length for x in diff]
        speed = sum(x * y for x, y in zip(normal, velocity))
        if abs(length - r) < D("1e-42"):
            assert D(hit.lower) <= t <= D(hit.upper) and speed < 0
            return (
                t,
                point,
                normal,
                [p - radius * n for p, n in zip(center, normal)],
                speed,
            )
        t -= (length - r) / speed
    raise ArithmeticError("transverse solve did not converge")


def check(field, q, m):
    answers = [
        contacts(field, q, m, limits=limits).check() for limits in (STANDARD, FINE)
    ]
    decisions = answers[0].decisions.hits
    verify(field, q, m, decisions)
    assert len(answers[0].witnesses) == sum(h.state == 1 for h in decisions)
    assert answers[1].witnesses == answers[0].witnesses
    errors = []

    def distance(a, b):
        return sum((D(float(x)) - y) ** 2 for x, y in zip(a, b)).sqrt()

    for w in answers[0].witnesses:
        assert w.support and w.motion == "approach"
        _, pt, axis, support, speed = reference(field, q[w.row], m, decisions[w.row])
        e = distance(w.point, pt)
        arm = distance(w.support, support)
        n = np.array(axis, float)
        theta = np.arctan2(np.linalg.norm(np.cross(n, w.axis)), np.dot(n, w.axis))
        assert e <= D(w.position_error) and arm <= D(w.support_error)
        assert theta <= w.angle_error
        assert D(w.normal_speed[0]) <= speed <= D(w.normal_speed[1])
        j, i = w.cell
        nodes = field.vertices.reshape(field.rows, field.cols, 3)[
            j : j + 2, i : i + 2
        ].reshape(4, 3)
        np.testing.assert_allclose(
            np.array(w.weights) @ nodes, w.point, rtol=0, atol=1.0e-15
        )
        errors.append(
            [float(e), theta, float(arm), w.normal_speed[1] - w.normal_speed[0]]
        )
    print(
        "count, peak point/angle/support/speed width",
        len(errors),
        np.max(errors, axis=0),
    )


if __name__ == "__main__":
    arch = getattr(ti, sys.argv[1])
    ti.init(arch=arch, fast_math=False, offline_cache=False, enable_fallback=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    with localcontext() as ctx:
        ctx.prec = 55
        for name, h, x, y, q in examples():
            field = Heightfield(h, x, y)
            for m in (0.0, 0.01):
                print(name, m, flush=True)
                check(field, q, m)
