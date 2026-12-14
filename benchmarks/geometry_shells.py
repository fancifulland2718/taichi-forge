"""Host-only synthetic shape error and exhaustive f64 triangle references."""

import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from taichi_forge.geometry import SurfaceData as D


def dot(x, y):
    return (x * y).sum(-1)


def norm(v):
    return np.linalg.norm(v, axis=-1)


def unit(v):
    return v / norm(v)[..., None]


def stats(x):
    x = np.atleast_1d(x)
    return dict(
        n=len(x),
        median=float(np.median(x)),
        p95=float(np.percentile(x, 95)),
        maximum=float(x.max()),
        worst=int(x.argmax()),
    )


def closest(p, tri):
    # Orthogonal plane coordinates and the minimum over three closed segments.
    a, b, c = tri.transpose(1, 0, 2)
    e, f = b - a, c - a
    n = np.cross(e, f)
    q = p - a
    v = dot(np.cross(q, f), n) / dot(n, n)
    w = dot(np.cross(e, q), n) / dot(n, n)
    weights = np.column_stack((1 - v - w, v, w))
    d2 = dot(q, n) ** 2 / dot(n, n)
    d2[weights.min(1) < 0] = np.inf
    for k in range(3):
        start = tri[:, k]
        edge = tri[:, (k + 1) % 3] - start
        t = np.clip(dot(p - start, edge) / dot(edge, edge), 0, 1)
        delta = p - start - t[:, None] * edge
        d = dot(delta, delta)
        better = d < d2
        d2[better] = d[better]
        weights[better] = 0
        weights[better, k] = 1 - t[better]
        weights[better, (k + 1) % 3] = t[better]
    i = d2.argmin()
    return i, np.sqrt(d2[i]), weights[i], np.sqrt(np.partition(d2, 1)[1]) - np.sqrt(d2[i])


def cast(o, d, tri, lo=0, hi=10):
    a, b, c = tri.transpose(1, 0, 2)
    mat = np.stack((a - b, a - c, np.broadcast_to(d, a.shape)), 2)
    keep = np.flatnonzero(np.linalg.det(mat) != 0)
    if len(keep):
        u, v, t = np.linalg.solve(mat[keep], (a[keep] - o)[..., None])[..., 0].T
        take = np.flatnonzero((u >= 0) & (v >= 0) & (u + v <= 1) & (t >= lo) & (t <= hi))
        if len(take):
            j = take[t[take].argmin()]
            return keep[j], t[j], np.array([1 - u[j] - v[j], u[j], v[j]])
    return -1, np.inf, np.zeros(3)


def ellipsoid_area(r):
    # Integral over unit sphere of det(S) |S^-T n|, dphi d(cos theta).
    x, w = np.polynomial.legendre.leggauss(96)
    a, b = np.meshgrid(np.pi * (x + 1), x)
    c = np.sqrt(1 - b * b)
    p = np.stack((c * np.cos(a), c * np.sin(a), b), axis=-1)
    return np.pi * np.prod(r) * np.sum(norm(p / r) * np.outer(w, w))


axes = np.array([1.0, 1.25, 1.5])
box = np.array([1.0, 0.75, 0.5])
pi = np.pi
cases = {
    "sphere": (lambda n: D.sphere(1, n, n // 2), 4 * pi, 4 * pi / 3),
    "ellipsoid": (lambda n: D.ellipsoid(axes, n, n // 2), None, 4 * pi * np.prod(axes) / 3),
    "capsule": (lambda n: D.capsule(1, 0.5, n, n // 4), 6 * pi, 7 * pi / 3),
    "cylinder": (lambda n: D.cylinder(1, 0.5, n), 4 * pi, pi),
    "box": (lambda n: D.box(box), 8 * sum(box * np.roll(box, 1)), 8 * np.prod(box)),
    "torus": (lambda n: D.torus(1, 0.375, n, n // 2), 4 * pi * pi * 0.375, 2 * pi * pi * 0.375**2),
    "washer": (lambda n: D.washer(0.5, 1, 0.25, n), 3 * pi, 0.375 * pi),
}


def surface(name, p):
    """Return Euclidean projections and outward normals on the sampled smooth strata."""
    z = p[:, 2]
    axis = np.zeros_like(p)
    radial = unit(p[:, :2])
    if name == "sphere":
        return unit(p), unit(p)
    if name == "capsule":
        axis[:, 2] = np.clip(z, -0.5, 0.5)
        n = unit(p - axis)
        return axis + n, n
    if name == "torus":
        axis[:, :2] = radial
        n = unit(p - axis)
        return axis + 0.375 * n, n
    if name == "ellipsoid":
        # Samples lie in the regular multiplier branch above -min(r_i^2).
        low, high = np.full(len(p), -0.999999999), np.full(len(p), 16.0)
        for _ in range(60):
            m = (low + high) / 2
            far = norm(p * axes / (axes**2 + m[:, None])) > 1
            low[far] = m[far]
            high[~far] = m[~far]
        q = p * axes**2 / (axes**2 + m[:, None])
        np.testing.assert_allclose(norm(q / axes), 1, atol=2e-12, rtol=0)
        return q, unit(q / axes**2)
    if name == "box":
        q = np.clip(p, -box, box)
        k = (np.abs(p) - box).argmax(1)
        n = np.eye(3)[k] * np.sign(p)
        inside = np.all(q == p, axis=1)
        q[inside] = np.where(n[inside] != 0, box * n[inside], q[inside])
        return q, n
    h, inner = (0.5, 0) if name == "cylinder" else (0.25, 0.5)
    r = norm(p[:, :2])
    # Select the closest point on the rectangle in the meridian section.
    candidates = []
    for radius in ([1.0, inner] if inner else [1.0]):
        q = np.column_stack((radius * radial, np.clip(z, -h, h)))
        n = np.column_stack((radial * (1 if radius == 1 else -1), np.zeros(len(z))))
        candidates.append((q, n))
    for sign in (1.0, -1.0):
        q = np.column_stack((np.clip(r, inner, 1)[:, None] * radial, np.full(len(r), sign * h)))
        candidates.append((q, np.broadcast_to([0, 0, sign], p.shape)))
    j = norm(np.array([q for q, _ in candidates]) - p).argmin(0)
    return tuple(np.array(a)[j, np.arange(len(p))] for a in zip(*candidates))


def depth(name, o, d):
    def roots(p):
        return [v.real for v in np.roots(p) if abs(v.imag) < 1e-9 and v.real > 0]

    def sphere(a, b, r):
        return roots([a @ a, 2 * a @ b, b @ b - r * r])

    if name == "box":
        a, b = (-box - o) / d, (box - o) / d
        t = np.minimum(a, b).max()
        return t if t <= np.maximum(a, b).min() else np.inf
    if name in ("sphere", "ellipsoid"):
        r = axes if name == "ellipsoid" else 1.0
        ts = sphere(d / r, o / r, 1.0)
    elif name == "torus":
        a = np.array([d @ d, 2 * d @ o, o @ o + 1 - 0.375**2])
        p = np.convolve(a, a)
        p[-3:] -= 4 * np.array([d[:2] @ d[:2], 2 * d[:2] @ o[:2], o[:2] @ o[:2]])
        ts = roots(p)
    else:
        h, r = (0.25, 0.5) if name == "washer" else (0.5, 0.0)
        ts = [t for radius in ([1, r] if r else [1]) for t in sphere(d[:2], o[:2], radius) if abs(o[2] + t * d[2]) <= h]
        for s in (-1, 1):
            if name == "capsule":
                ts.extend(t for t in sphere(d, o - [0, 0, s * h], 1) if s * (o[2] + t * d[2]) >= h)
            else:
                t = (s * h - o[2]) / d[2]
                if t > 0 and r <= norm((o + t * d)[:2]) <= 1:
                    ts.append(t)
    return min(ts, default=np.inf)


def measure(name, n):
    build, area, volume = cases[name]
    if area is None:
        area = ellipsoid_area(axes)
    start = perf_counter()
    data = build(n)
    generated = perf_counter()
    inc = data.incidence
    _ = data.fans
    topology = perf_counter()
    mapping = data.render
    end = perf_counter()
    tri = data.positions.astype(float)[data.triangles]
    a, b, c = tri.transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    origin = data.positions.astype(float).mean(0)
    report = dict(
        faces=len(a),
        edges=len(inc.edges),
        rows=len(mapping.rows),
        host_ms=(1000 * np.diff([start, generated, topology, end])).tolist(),
        area_abs=abs(norm(cross).sum() / 2 - area),
        volume_abs=abs(dot(a - origin, cross).sum() / 6 - volume),
    )
    # Positive barycentric weights exclude sharp edges and the poles.
    weights = np.array([0.27, 0.36, 0.37])
    p = weights @ tri
    exact, normals = surface(name, p)
    report["to_exact"] = stats(norm(exact - p))

    def angle(v):
        return stats(np.degrees(np.arctan2(norm(np.cross(v, normals)), dot(v, normals))))

    report["face_deg"] = angle(unit(cross))
    report["shade_deg"] = angle(unit(weights @ data.normals().shading[data.normal_indices]))
    rng = np.random.default_rng(7621)
    dirs = unit(rng.normal(size=(64, 3)))
    probes = dirs * 3
    points, _ = surface(name, probes)
    report["to_poly"] = stats([closest(q, tri)[1] for q in points])
    report["outside"] = stats([abs(closest(q, tri)[1] - norm(q - target)) for q, target in zip(probes, points)])
    # Fixed camera plus an independently seeded oblique holdout.
    for label, seed in (("fixed", 62), ("held", 1093)):
        rng = np.random.default_rng(seed)
        o = np.array([0.08, 0.03, 4.0]) if label == "fixed" else np.array([2.1, -2.7, 3.5])
        ds = unit(rng.uniform(-1.55, 1.55, (256, 3)) * [1, 1, 0.3] - o)
        errors = []
        false_pos = miss = grazing = 0
        for d in ds:
            t = depth(name, o, d)
            _, z, _ = cast(o, d, tri)
            if np.isinf(t):
                false_pos += int(np.isfinite(z))
            elif np.isinf(z):
                miss += 1
            elif abs(surface(name, (o + t * d)[None])[1][0] @ d) < 0.2:
                grazing += 1
            else:
                errors.append(abs(t - z))
        report[label] = dict(depth=stats(errors), false_pos=false_pos, miss=miss, grazing=grazing, total=len(ds))
    return report


if __name__ == "__main__":
    path = Path(sys.argv[1])
    results = {}
    for name in cases:
        results[name] = [measure(name, n) for n in (8, 16, 32)]
        path.write_text(json.dumps(results, indent=2))
        print(name, [round(a["to_exact"]["maximum"], 6) for a in results[name]], flush=True)
