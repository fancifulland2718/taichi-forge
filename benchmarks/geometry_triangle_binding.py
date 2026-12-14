"""Independent f64 exhaustive projection on well-separated synthetic layers."""

from time import perf_counter

import numpy as np
from taichi_forge.geometry._material.triangle_binding import bind


def enumerate_feet(rest, triangles, points):
    """Thin QR per triangle. Used away from rank and containment thresholds."""
    tri = rest[triangles].astype(float)
    origin = tri[:, 0]
    q, r = np.linalg.qr((tri[:, 1:] - origin[:, None]).transpose(0, 2, 1))
    delta = points[:, None] - origin
    rhs = np.einsum("tij,mti->mtj", q, delta)
    uv = np.linalg.solve(r[None], rhs[..., None])[..., 0]
    weights = np.concatenate((1 - uv.sum(axis=2, keepdims=True), uv), axis=2)
    feet = np.einsum("mti,tij->mtj", weights, tri)
    d = np.linalg.norm(feet - points[:, None], axis=2)
    d[weights.min(axis=2) < -1e-12] = np.inf
    rows = np.arange(len(points))
    face = np.argmin(d, axis=1)
    return face, weights[rows, face], d[rows, face]


def fixture():
    rng = np.random.default_rng(555)
    # A tilted grid with two independent, parallel layers.
    ij = np.indices((10, 10)).reshape(2, -1).T
    i, j = ij.T
    x = np.column_stack((i, j, (2 * i - j) / 8))
    rest = np.vstack((x, x + [0, 0, 0.25]))
    a = np.arange(100).reshape(10, 10)[:-1, :-1].ravel()
    t = np.stack((a, a + 10, a + 1, a + 11, a + 1, a + 10), axis=1).reshape(-1, 3)
    triangles = np.vstack((t, t + 100))
    ids = rng.integers(len(triangles), size=256)
    weights = rng.uniform(0.2, 1, (len(ids), 3))
    weights /= weights.sum(axis=1, keepdims=True)
    points = np.einsum("ij,ijk->ik", weights, rest[triangles[ids]])
    points[::2, 2] += 0.03125
    return dict(
        rest=rest,
        triangles=triangles,
        vertex_index=rng.permutation(len(rest)),
        points=points,
    )


def main():
    layout = fixture()
    p = layout["points"]
    x = layout["rest"]
    t = layout["triangles"]
    face, w, d = enumerate_feet(x, t, p)
    start = perf_counter()
    table = bind(**layout, tolerance=1e-13, project=0.05)
    cold = perf_counter() - start
    np.testing.assert_array_equal(table.face, face)
    np.testing.assert_array_equal(
        table.status, np.where(d <= 1e-13, "attached", "projected")
    )
    np.testing.assert_allclose(table.weights, w, rtol=0, atol=2e-14)
    np.testing.assert_allclose(
        np.linalg.norm(table.residual, axis=1), d, rtol=0, atol=4e-15
    )
    v = x[:, [1, 2, 0]] + [0.125, 0.25, 0.5]
    rng = np.random.default_rng(550)
    j = rng.normal(size=p.shape)
    f = table.transpose(j, len(x), **layout)
    rows = layout["vertex_index"]
    gathered = table.gather(v, **layout)
    np.testing.assert_allclose(
        gathered, np.einsum("ij,ijk->ik", w, v[t[face]]), rtol=0, atol=1e-14
    )
    np.testing.assert_allclose(
        (f[rows] * v).sum(), (j * gathered).sum(), rtol=0, atol=1e-12
    )
    origin = np.array([3.0, -1.0, 0.5])
    np.testing.assert_allclose(f.sum(axis=0), j.sum(axis=0), rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        np.cross(x - origin, f[rows]).sum(axis=0),
        np.cross(p - table.residual - origin, j).sum(axis=0),
        rtol=0,
        atol=1e-12,
    )
    times = []
    for _ in range(101):
        start = perf_counter()
        table.transport(v, **layout)
        times.append(1e3 * (perf_counter() - start))
    print(
        "NumPy",
        len(p),
        "points",
        len(t),
        "faces",
        table.candidates.sum(),
        "box candidates",
    )
    print(
        "build ms", cold * 1000, "transport ms p50/p99", np.percentile(times, [50, 99])
    )


if __name__ == "__main__":
    main()
