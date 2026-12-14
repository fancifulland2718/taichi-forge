"""Independent host checks on a block with a circular or elliptic bore."""

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.features.surface_moments import integrate, inertia
from taichi_forge.examples.features.volume_representatives import represent


def moments(p, w):
    v = w.sum()
    c = w @ p / v
    y = p - c
    return v, c, inertia(y.T @ (w[:, None] * y))


def reference(extent, axis, radii):
    # Subtract the analytic elliptic cylinder in a common frame.
    block = ti.geometry.SurfaceData.box(extent)
    m = integrate(block.topology, block.positions)
    volume = np.pi * radii.prod() * 2 * extent[2]
    c = np.r_[axis, 0.0]
    hole = np.diag([radii[0] ** 2 / 4, radii[1] ** 2 / 4, extent[2] ** 2 / 3])
    remaining = m.volume - volume
    center = -volume * c / remaining
    second = m.second - volume * (hole + np.outer(c, c)) - remaining * np.outer(center, center)
    return remaining, center, inertia(second)


def groups(p, w, index, inside, check):
    x, weights = [], []
    loss = np.zeros((3, 3))
    for i in np.unique(index):
        nodes, volumes = p[index == i], w[index == i]
        center = np.average(nodes, weights=volumes, axis=0)
        y = nodes - center
        loss += y.T @ (volumes[:, None] * y)
        if check:
            result = represent(nodes, volumes, inside)
            x.extend(result.positions)
            weights.extend(result.weights)
        else:
            x.append(center)
            weights.append(volumes.sum())
    return np.asarray(x, dtype=float), np.asarray(weights), loss


def evaluate(axis, radii):
    # The same midpoint samples feed every variant, without volume calibration.
    extent = np.array([1.5, 1.0, 0.25])
    ref = reference(extent, axis, radii)
    shape = np.array([18, 18, 12])
    cells = np.indices(shape).reshape(3, -1).T
    nodes = extent * ((cells + 0.5) * 2 / shape - 1)

    def inside(x):
        return (np.max(abs(x) / extent, axis=1) < 1) & (np.sum(((x[:, :2] - axis) / radii) ** 2, axis=1) > 1)

    keep = inside(nodes)
    p = nodes[keep]
    w = np.full(len(p), np.prod(2 * extent / shape))
    print("axis", axis, "radii", radii, "queries", len(nodes), "inside", len(p))

    def emit(name, x, weights):
        x = x.astype(np.float32).astype(float)
        v, c, j = moments(x, weights)
        misses = ~inside(x)
        print(
            name,
            len(x),
            int(misses.sum()),
            weights[misses].sum() / v,
            v / ref[0] - 1,
            np.linalg.norm(c - ref[1]),
            np.linalg.norm(j - ref[2]) / np.linalg.norm(ref[2]),
            np.linalg.eigvalsh(j)[0] / np.linalg.eigvalsh(ref[2])[0] - 1,
        )
        assert (weights > 0).all()
        np.testing.assert_allclose(v, w.sum(), rtol=2e-13)
        np.testing.assert_allclose(c, np.average(p, weights=w, axis=0), rtol=0, atol=1e-7)
        if name in ("checked", "fine"):
            assert not misses.any()

    emit("fine", p, w)
    for name, width in [("mean", 6), ("checked", 6), ("refined", 3)]:
        ids = np.ravel_multi_index((cells[keep] // width).T, shape // width)
        x, v, loss = groups(p, w, ids, inside, name == "checked")
        if name != "checked":
            # Check before rounding. Replacing a group by its mean subtracts
            # exactly the inertia of its internal offsets.
            np.testing.assert_allclose(moments(p, w)[2] - moments(x, v)[2], inertia(loss), atol=1e-13)
        emit(name, x, v)


if __name__ == "__main__":
    print("rule, points, outside, outside fraction, dV/V, centroid error, relative J error, relative axial error")
    evaluate(np.array([-1.0, 0.0]), np.array([0.30, 0.19]))
    evaluate(np.array([-0.96, -0.03]), np.array([0.30, 0.19]))
    evaluate(np.array([-1.0, 0.0]), np.array([0.03, 0.03]))
