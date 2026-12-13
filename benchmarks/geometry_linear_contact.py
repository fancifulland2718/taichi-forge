"""Independent analytic controls for the linear contact example.

python -m benchmarks.geometry_linear_contact cpu sweep.json [--strict]
"""

import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import taichi_forge as ti

from benchmarks.geometry_ray_precision import identity
from taichi_forge.examples.features.linear_contact import BAND, CLEAR, CONTACT, UNRESOLVED, query


def family(count=4096):
    """Use dyadic input values. Compute each root after quantization."""
    rng = np.random.default_rng(33152)
    x = np.empty((count, 2, 4, 3), "f")
    h = np.empty(count, "f")
    roots = np.empty(count)
    names = []
    plate = np.array([[-1.0, -1, 0], [2.0, -1, 0], [0.5, 2.0, 0]])
    for i in range(count):
        k = i % 6
        names.append(("plate", "switch", "late", "away", "line", "turn")[k])
        offset = rng.integers(-16, 17, 3) / 8.0
        end_shift = rng.integers(-128, 129, 3) / 8.0
        start = np.vstack(([0.25, 0, 1], plate))
        end = start.copy()
        end[0, 2] = -0.5
        h[i] = rng.integers(1, 16) / 256.0
        if k == 1:
            start[0, 0], end[0, 0] = -2.0, 1.0
        if k == 2:
            # Keep tiny z components at their original scale.
            offset[2] = end_shift[2] = 0.0
            end[0, 2] = -(2.0 ** -int(rng.integers(21, 26)))
            h[i] = 0 if i % 4 == 0 else 2.0**-26
        if k == 3:
            end[0, 2] = 0.25
        if k == 4:
            start[1:, 1] = 0.0
            end[1:, 1] = 0.0
        if k == 5:
            rate = 2.0 ** int(rng.integers(0, 5))
            start = np.array([[0, 0, 0.25], [-1, -1, rate / 2], [1, -1, -rate / 2], [0, 2, 0]])
            end = start * [1, 1, -1]
            h[i] = 2.0**-7
        x[i, 0] = start + offset
        x[i, 1] = end + offset + end_shift

        a, b = x[i].astype(float)
        thickness = float(h[i])
        if k == 5:
            # The perpendicular foot remains inside. z = rate*(t-.5)*x.
            rate = a[1, 2] - a[2, 2]
            roots[i] = 0.5 - thickness / np.sqrt(0.25 - (rate * thickness) ** 2)
        elif k == 3:
            assert min(a[0, 2] - a[1, 2], b[0, 2] - b[1, 2]) > thickness
            roots[i] = np.inf
        else:
            # Plane distance rules out every earlier time. At the
            # candidate time the projected point belongs to the primitive.
            z0, z1 = a[0, 2] - a[1, 2], b[0, 2] - b[1, 2]
            t = (z0 - thickness) / (z0 - z1)
            roots[i] = t
            p, u, v, w = a + t * (b - a)
            if k == 4:
                assert u[0] < p[0] < v[0] and p[1] == u[1]
            else:
                bary = np.linalg.solve(np.stack((v - u, w - u), axis=1)[:2], (p - u)[:2])
                assert min(bary) > 0 and sum(bary) < 1
    return x.reshape(count, 8, 3), h, roots, np.array(names)


def inspect(x, h, roots, names, y):
    state = y[:, 0]
    hit = state == CONTACT
    unknown = (state == UNRESOLVED) | (state == BAND)
    assert (hit | unknown | (state == CLEAR)).all()
    assert np.isinf(roots[state == CLEAR]).all()
    assert (y[hit, 1] <= roots[hit]).all() and (roots[hit] <= y[hit, 2]).all()
    assert (y[hit, 2] - y[hit, 1] <= 1e-6).all() and y[:, 4].max() <= 32

    p = x[hit].astype(float).reshape(-1, 2, 4, 3)
    current = p[:, 0] + y[hit, 1, None, None] * (p[:, 1] - p[:, 0])
    weights = y[hit, 5:]
    assert (weights >= 0).all()
    np.testing.assert_allclose(weights.sum(1), 1.0, rtol=0, atol=2e-14)
    witness = (weights[:, :, None] * current[:, 1:]).sum(1)
    error = abs(np.linalg.norm(current[:, 0] - witness, axis=1) - y[hit, 3])
    assert (y[hit, 3] <= h[hit].astype(float) + 1.0e-8).all()
    assert error.max() < 1e-12

    report = {}
    for name in np.unique(names):
        where = names == name
        report[str(name)] = dict(
            contact=int(sum(where & hit)),
            clear=int(sum(where & (state == CLEAR))),
            unresolved=int(sum(where & unknown)),
            samples=np.percentile(y[where, 4], [50, 95, 100]).tolist(),
        )
    worst = int(np.flatnonzero(hit)[(roots[hit] - y[hit, 1]).argmax()])
    failures = np.flatnonzero(unknown)

    def record(i):
        return dict(row=int(i), x=x[i].tolist(), h=float(h[i]), root=float(roots[i]), result=y[i].tolist())

    return dict(
        groups=report,
        lower_error=float((roots[hit] - y[hit, 1]).max()),
        witness_error=float(error.max()),
        worst=record(worst),
        first_unresolved=record(failures[0]) if len(failures) else None,
    )


def main():
    arch = getattr(ti, sys.argv[1])
    fast = "--strict" not in sys.argv
    ti.init(arch=arch, enable_fallback=False, offline_cache=False, fast_math=fast)
    assert ti.cfg.arch == arch
    x, h, root, names = family()
    coords = ti.ndarray(ti.f32, x.shape)
    radii = ti.ndarray(ti.f32, h.shape)
    output = ti.ndarray(ti.f64, (len(x), 8))
    coords.from_numpy(x)
    radii.from_numpy(h)
    ti.sync()

    def batch():
        t = perf_counter()
        query(coords, radii, output)
        ti.sync()
        return 1e3 * (perf_counter() - t)

    cold = batch()
    result = inspect(x, h, root, names, output.to_numpy())
    for _ in range(10):
        batch()
    times = [batch() for _ in range(200)]
    result.update(device=identity(arch), fast_math=fast, first_ms=cold, ms=np.percentile(times, [50, 99]).tolist())
    print(result["groups"], result["ms"])
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    # Preserve a reproducer if a supported analytic family regresses.
    assert result["first_unresolved"] is None, result["first_unresolved"]


if __name__ == "__main__":
    main()
