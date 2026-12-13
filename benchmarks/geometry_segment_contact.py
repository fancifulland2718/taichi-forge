"""Analytic checks for the segment contact example.

Run python -m benchmarks.geometry_segment_contact cpu result.json [--strict].
"""

from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import taichi_forge as ti

from benchmarks.geometry_ray_precision import identity
from taichi_forge.examples.features.segment_contact import CLEAR, CONTACT, query


def family():
    """Build exact dyadic inputs and roots from the moving lines."""
    samples = []
    for power, swap, flip_a, flip_b, axis in product((-26, -11, 0, 5), range(2), range(2), range(2), range(3)):
        order = [flip_a, 1 - flip_a, 2 + flip_b, 3 - flip_b]
        if swap:
            order = order[2:] + order[:2]
        scale = 2.0**power

        def add(name, begin, end, radius, time, shift=True):
            x = np.stack((begin, end))[:, order] * scale
            if shift:
                x[1] += np.array([3.5, -5.25, 1.125]) * scale
            x = np.roll(x, axis, axis=2)
            np.testing.assert_array_equal(x.astype("f"), x)
            samples.append((name, x.reshape(8, 3), radius * scale, time))

        # Before the first touch the height difference alone separates
        # the segments. At that time the projections overlap at the origin.
        a = np.array([[-1, -2, 1], [3, 6, 1], [-3, 3, 0], [1, -1, 0]], float)
        for name, z, h in [("skew", -0.5, 0.25), ("late", -(2.0**-22), 0.0), ("clear", 0.5, 0.25)]:
            b = a.copy()
            b[:2, 2] = z
            add(name, a, b, h, (1.0 - h) / (1.0 - z) if z < h else np.inf)
        for name in ("point-edge", "point-point"):
            a[:2] = [0, 0, 1]
            if name == "point-point":
                a[2:] = 0
            b = a.copy()
            b[:2, 2] = -0.5
            add(name, a, b, 0.25, 0.5)

        # A point starts outside the opposite interval and slides into it.
        a = np.array([[2, 0, 1], [2, 0, 1], [-1, 0, 0], [1, 0, 0]], float)
        b = a.copy()
        b[:2] = [-2, 0, -0.5]
        add("switch", a, b, 0.25, 0.5)

        # The projection stays interior even at very small relative angle.
        delta = 2.0**-31
        a = np.array([[-2, 0, 1], [2, 0, 1], [-2, -delta, 0], [2, delta, 0]])
        b = a.copy()
        b[:2, 2] = -0.5
        add("shallow", a, b, 0.25, 0.5, shift=False)

        for rate in (4.0, 16.0, 32.0):
            a = np.array([[-2, 0, 0.25 + rate], [2, 0, 0.25 - rate], [0, -1, 0], [0, 1, 0]])
            h = 2.0**-7
            # d = (.5-t)/2 / hypot(1, rate*(t-.5)) on the approach.
            root = 0.5 - h / np.sqrt(0.25 - (rate * h) ** 2)
            add("turn", a, a * [1, 1, -1], h, root)
    groups, x, h, t = zip(*samples)
    return np.array(groups), np.array(x, "f"), np.array(h, "f"), np.array(t)


def check(groups, x, h, t, y):
    hit = np.isfinite(t)
    np.testing.assert_array_equal(y[:, 0], np.where(hit, CONTACT, CLEAR))
    assert (y[hit, 1] <= t[hit]).all() and (t[hit] <= y[hit, 2]).all()
    assert (y[hit, 2] - y[hit, 1] <= 1.0e-6).all()
    assert (y[hit, 3] <= h[hit].astype(float) + 1.0e-8).all()
    assert (y[:, 4] <= 32).all()
    assert ((0 <= y[:, 5:7]) & (y[:, 5:7] <= 1)).all()
    u, v = y[:, 5], y[:, 6]
    w = np.stack((1 - u, u, v - 1, -v), axis=1)
    frames = x.astype(float).reshape(-1, 2, 4, 3)
    delta = frames[:, 1] - frames[:, 0]
    current = frames[:, 0] + delta * y[:, 1, None, None]
    residual = np.einsum("ij,ijk->ik", w, current)
    velocity = np.einsum("ij,ijk->ik", w, delta)
    err = abs(np.linalg.norm(residual, axis=1) - y[:, 3])
    scale = np.max(abs(frames), axis=(1, 2, 3))
    assert (err <= scale * 1.0e-12).all()
    assert (np.max(abs(velocity - y[:, 11:]), axis=1) <= scale * 1.0e-12).all()
    np.testing.assert_allclose(y[groups == "shallow", 5:7], 0.5, atol=1.0e-12, rtol=0)
    return dict(
        count=len(x),
        contacts=int(hit.sum()),
        lower_error=float((t[hit] - y[hit, 1]).max()),
        witness_error=float(err.max()),
        samples={str(g): np.percentile(y[groups == g, 4], [50, 95, 100]).tolist() for g in np.unique(groups)},
    )


def main():
    arch = getattr(ti, sys.argv[1])
    fast = "--strict" not in sys.argv
    ti.init(arch=arch, enable_fallback=False, offline_cache=False, fast_math=fast)
    assert ti.cfg.arch == arch
    groups, x, h, t = family()
    coords = ti.ndarray(ti.f32, x.shape)
    radii = ti.ndarray(ti.f32, h.shape)
    out = ti.ndarray(ti.f64, (len(x), 14))
    coords.from_numpy(x)
    radii.from_numpy(h)
    ti.sync()

    def run():
        start = perf_counter()
        query(coords, radii, out)
        ti.sync()
        return 1.0e3 * (perf_counter() - start)

    first = run()
    report = check(groups, x, h, t, out.to_numpy())
    for _ in range(10):
        run()
    timings = [run() for _ in range(200)]
    report.update(device=identity(arch), fast_math=fast, first_ms=first, ms=np.percentile(timings, [50, 99]).tolist())
    print(report)
    Path(sys.argv[2]).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
