"""Host-only cancellation, quantization and construction checks on synthetic shapes."""

from fractions import Fraction
from math import fsum
from time import perf_counter
import tracemalloc

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.features.surface_moments import _terms, _tetrahedra, inertia, integrate


def box_reference(boxes):
    """Exact Cartesian product integrals at the represented endpoints."""
    v, first, second = 0, np.zeros(3, object), np.zeros((3, 3), object)
    for sign, points in boxes:
        lo, hi = [np.array([Fraction(float(x)) for x in row]) for row in (points.min(0), points.max(0))]
        width, c = hi - lo, (hi + lo) / 2
        weight = sign * np.prod(width)
        v += weight
        first += weight * c
        second += weight * (np.diag(width**2 / 12) + np.outer(c, c))
    if not v:
        return None
    center = first / v
    cov = second / v - np.outer(center, center)
    return float(v), np.asarray(center, float), np.asarray(np.trace(cov) * np.eye(3, dtype=int) - cov, float)


def cancellation(topology, p):
    """Ratios of absolute tetrahedral contributions to net raw moments."""
    _, _, w, tri, apex = _tetrahedra(topology, p)

    def ratio(x):
        total = abs(fsum(x))
        return fsum(abs(x)) / total if total else np.inf

    return np.array([ratio(x) for x in _terms(w, tri, apex)])


def errors(value, reference, length):
    v, c, j = value
    volume, center, tensor = reference
    omega = np.array([1.0, 2.0, -1.0])
    return np.array(
        [
            abs(v / volume - 1),
            np.max(abs(c - center)) / length,
            np.linalg.norm(j - tensor) / np.linalg.norm(tensor),
            abs(np.linalg.eigvalsh(j.astype(float))[0] / np.linalg.eigvalsh(tensor)[0] - 1),
            abs((omega @ j @ omega) / (omega @ tensor @ omega) - 1),
        ]
    )


def rounded_terms(topology, p):
    """Keep the same apex and origin, round products before either reduction."""
    _, _, _, tri, apex = _tetrahedra(topology, p)
    tri, apex = tri.astype(np.float32), apex.astype(np.float32)
    a, b, c = tri.transpose(1, 0, 2)
    w = np.sum((a - apex) * np.cross(b - a, c - a), axis=1)
    # Examine V and S_xx directly to separate product and reduction errors.
    terms = list(_terms(w, tri, apex))
    return np.array([[np.sum(terms[i]), fsum(terms[i])] for i in (0, 4)], float)


def shell():
    data = ti.geometry.SurfaceData.box([1, 1, 1])
    x = data.positions.astype(float)
    faces = np.vstack([data.triangles, 8 + data.triangles[:, ::-1]])
    print("thickness, shift, input volume error, kV, kFirstX, kSecondXX, max errors [V, centroid/L, J, Jmin, energy]")
    for a, shift in [(2.0**-b, 0) for b in (10, 16, 20, 22, 24)] + [
        (1.4e-5, 0),
        (1.4e-3, 1536),
        (2.0**-12, 1024),
        (2.0**-12, 16384),
    ]:
        vertices = np.vstack((x, x * (1 - a) + [a / 4, 0, 0])) + shift
        p = vertices.astype(np.float32)

        def ref(points):
            return box_reference([(1, points[:8]), (-1, points[8:])])

        stored = ref(p)
        if stored is None or np.any(p[8:].min(0) <= p[:8].min(0)) or np.any(p[8:].max(0) >= p[:8].max(0)):
            print(a, shift, "lost clearance at input")
            continue
        top = ti.geometry.SurfaceTopology(len(p), faces)
        k = cancellation(top, p)
        err = []
        for order in [
            faces,
            faces.reshape(2, -1, 3).transpose(1, 0, 2).reshape(-1, 3),
            np.random.default_rng(1701).permutation(faces),
        ]:
            m = integrate(ti.geometry.SurfaceTopology(len(p), order), p)
            c, C = m.central()
            err.append(errors((m.volume, c, inertia(C)), stored, 2))
        worst = np.max(err, axis=0)
        print(a, shift, stored[0] / ref(vertices)[0] - 1, k[[0, 1, 4]], worst)
        if shift == 0:
            v, center, j = stored
            xx = v * (j.trace() / 2 - j[0, 0] + center[0] ** 2)
            ratios = rounded_terms(top, p) / np.array([[6 * v], [120 * xx]])
            print("f32 products [V, Sxx], columns [f32 sum, fsum] relative errors", ratios - 1)
        assert np.max(worst) < 2e-8


def bar():
    data = ti.geometry.SurfaceData.box([1, 1, 1])
    basis = np.array([[1, 2, -2], [2, 1, 2], [2, -2, -1]], float)
    for b in (8, 13, 17, 20):
        h = 2.0**-b
        p = (data.positions @ (basis * [1, h, h / 2]).T).astype(np.float32)
        m = integrate(data.topology, p)
        J = inertia(m.central()[1])
        ref = 3 * (h * h + (h / 2) ** 2)
        print(
            "bar",
            b,
            "exact, f64, f32 axial moments",
            ref,
            np.linalg.eigvalsh(J)[0],
            np.linalg.eigvalsh(J.astype("f").astype(float))[0],
        )


def cost():
    def measure(fn, n):
        first = perf_counter()
        fn()
        cold = 1e3 * (perf_counter() - first)
        samples = []
        for _ in range(n):
            start = perf_counter()
            fn()
            samples.append(1e3 * (perf_counter() - start))
        tracemalloc.start()
        fn()
        peak = tracemalloc.get_traced_memory()[1] / 1024
        tracemalloc.stop()
        return np.round([cold, np.median(samples), peak], 3)

    print("faces, fresh and retained topology [first ms, median ms, peak KiB]")
    for n in (16, 32, 64, 128):
        d = ti.geometry.SurfaceData.sphere(1, segments=n, rings=n // 2)

        def fresh():
            return integrate(ti.geometry.SurfaceTopology(len(d.positions), d.triangles), d.positions)

        _ = d.topology.diagnostics
        print(len(d.triangles), measure(fresh, 3), measure(lambda: integrate(d.topology, d.positions), 9))


if __name__ == "__main__":
    shell()
    bar()
    cost()
