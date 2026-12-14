"""Finite grid events and an independent, slow rational reference."""

import argparse
import json
from bisect import bisect_right
from fractions import Fraction as F
from itertools import product
from math import lcm

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry import GridRays

from benchmarks.geometry_chain import once, timed
from benchmarks.geometry_ray_precision import identity


@ti.kernel
def batch(
    query: ti.template(),
    rays: ti.types.ndarray(ti.f32, 2),
    ordinal: ti.i32,
    out: ti.types.ndarray(ti.f64, 2),
):
    for i in range(rays.shape[0]):
        o = ti.Vector([rays[i, k] for k in ti.static(range(3))])
        d = ti.Vector([rays[i, k + 3] for k in ti.static(range(3))])
        h = query.event(o, d, rays[i, 6], rays[i, 7], ordinal, 128)
        out[i, 0], out[i, 1], out[i, 2], out[i, 3] = h.kind, h.t, h.visited, h.tested
        out[i, 4], out[i, 5] = h.gradient_valid, h.end
        for k in ti.static(range(3)):
            out[i, 6 + k] = h.gradient[k]
            out[i, 9 + k] = h.cell[k]
            out[i, 12 + k] = h.local[k]


def _trim(a):
    while a and not a[-1]:
        a.pop()
    return a


def _evaluate(p, x):
    y = 0
    for c in reversed(p):
        y = y * x + c
    return y


def _isolate(coeff):
    """Distinct roots on [0,1]. Exact Sturm variations, dyadic enclosures."""
    p = _trim(list(coeff))
    if not p:
        return None
    seq = [p]
    if len(p) > 1:
        seq.append([i * c for i, c in enumerate(p) if i])
        while len(seq[-1]) > 1:
            a, b = seq[-2][:], seq[-1]
            while len(a) >= len(b):
                factor = F(a[-1], b[-1])
                j = len(a) - len(b)
                for k, c in enumerate(b):
                    a[j + k] -= factor * c
                _trim(a)
            if not a:
                break
            seq.append([-x for x in a])
    # Remove common factors before evaluating at repeated roots.
    if len(seq[-1]) > 1:
        b = seq[-1]
        a = p[:]
        q = [0] * (len(a) - len(b) + 1)
        while len(a) >= len(b):
            j = len(a) - len(b)
            q[j] = F(a[-1], b[-1])
            for k, c in enumerate(b):
                a[j + k] -= q[j] * c
            _trim(a)
        return _isolate(q)
    polys = []
    for row in seq:
        den = lcm(*(F(x).denominator for x in row))
        polys.append([int(x * den) for x in row])

    def changes(n, d):
        prev = total = 0
        for row in polys:
            v = 0
            factor = 1
            for c in reversed(row):
                v = v * n + c * factor
                factor *= d
            if v:
                total += int(v * prev < 0)
                prev = v
        return total

    out = [F(0)] if p[0] == 0 else []
    work = [(0, 1, changes(0, 1), changes(1, 1))]
    while work:
        i, d, a, b = work.pop()
        if a == b:
            continue
        if d >= 1 << 52 and a - b == 1:
            hi = F(i + 1, d)
            out.append(hi if _evaluate(p, hi) == 0 else F(2 * i + 1, 2 * d))
            continue
        mid = changes(2 * i + 1, 2 * d)
        work.extend([(2 * i + 1, 2 * d, mid, b), (2 * i, 2 * d, a, mid)])
    return out


def reference(grid, first, spacing, level, o, d, lo, hi, upper=None):
    """Rational knot times and polynomial coefficients for quantized f32 input."""

    def vec(x):
        return [F(float(v)) for v in np.broadcast_to(np.asarray(x, "f"), 3)]

    o, d = vec(o), vec(d)
    first = np.broadcast_to(np.float32(first), 3)
    h = np.broadcast_to(np.float32(spacing), 3)
    level = F(float(np.float32(level)))
    axes = [
        [F(float(t)) for t in first[k] + np.arange(n, dtype="f") * h[k]]
        for k, n in enumerate(grid.shape)
    ]
    lo, hi = F(float(np.float32(lo))), F(float(np.float32(hi)))
    cuts = set()
    for k, axis in enumerate(axes):
        if upper is not None and vec(upper)[k] > axis[-1]:
            axis.append(vec(upper)[k])
        if d[k]:
            times = [(v - o[k]) / d[k] for v in axis]
            lo, hi = max(lo, min(times)), min(hi, max(times))
            cuts.update(times)
        elif not axis[0] <= o[k] <= axis[-1]:
            return []
    if hi < lo:
        return []
    times = [lo] + sorted(t for t in cuts if lo < t < hi) + [hi]
    events = []
    for a, b in zip(times, times[1:]):
        mid = (a + b) / 2
        idx = []
        for k, axis in enumerate(axes):
            i = max(0, min(len(axis) - 2, bisect_right(axis, o[k] + d[k] * mid) - 1))
            idx.append(i)
        ids = [(i, min(i + 1, n - 1)) for i, n in zip(idx, grid.shape)]
        box = grid[np.ix_(*ids)]
        if float(box.min()) > level or float(box.max()) < level:
            continue
        basis = []
        for k, i in enumerate(idx):
            width = axes[k][i + 1] - axes[k][i]
            u = (o[k] + a * d[k] - axes[k][i]) / width
            v = (b - a) * d[k] / width
            basis.append(((1 - u, -v), (u, v)))
        coeff = [F(0)] * 4
        for corner in product(range(2), repeat=3):
            term = [F(float(box[corner])) - level]
            for k, j in enumerate(corner):
                u, v = basis[k][j]
                term = [u * x + v * y for x, y in zip(term + [0], [0] + term)]
            coeff = [x + y for x, y in zip(coeff, term)]
        roots = _isolate(coeff)
        intervals = (
            [(a, b)] if roots is None else [(a + t * (b - a),) * 2 for t in roots]
        )
        for start, end in intervals:
            if events and events[-1][1] == start:
                events[-1] = (events[-1][0], end)
            else:
                events.append((start, end))
    return [(float(a), float(b)) for a, b in events]


def example():
    grid = np.zeros((10, 2, 2), "f")
    grid[5] = 9 / 16
    rays = np.array(
        [
            [0, 0.5, 0.5, 1, 0, 0, 0, 9],
            [2, 0.5, 0.5, 2, 0, 0, 0, 3.5],
            [9, 0.5, 0.5, -1, 0, 0, 0, 9],
        ],
        "f",
    )
    return grid, rays


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    parser.add_argument("--reps", type=int, default=16)
    args = parser.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, enable_fallback=False, fast_math=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    grid, rays = example()
    x = ti.field(ti.f32, grid.shape)
    x.from_numpy(grid)
    query = GridRays(x, 0.0, 1.0, 0.5)
    out = np.empty((len(rays), 15))
    expected = [reference(grid, 0.0, 1.0, 0.5, r[:3], r[3:6], *r[6:]) for r in rays]
    for k in range(3):
        batch(query, rays, k, out)
        if k < 2:
            assert (out[:, 0] == (GridRays.ENTER if k == 0 else GridRays.EXIT)).all()
            np.testing.assert_allclose(
                out[:, 1], [t[k][0] for t in expected], atol=1e-12, rtol=0
            )
            print(k, rays[:, 0] + out[:, 1] * rays[:, 3])
        else:
            assert (out[:, 0] == GridRays.MISS).all()
    # Repeated oblique rays, uniform negative-inside field. The measured
    # update is the upload of a new array snapshot of the same shape.
    n = 32
    data = (
        np.linalg.norm(np.moveaxis(np.indices((n + 1,) * 3), 0, -1) / n - 0.5, axis=-1)
        - 0.301
    ).astype("f")
    p = np.indices((20, 20)).reshape(2, -1).T / 25 + 0.11
    r = np.column_stack(
        (
            p - [0.25, 0.125],
            np.full(len(p), -0.5),
            np.tile([0.25, 0.125, 1.0, 0.0, 2.0], (len(p), 1)),
        )
    ).astype("f")
    results = np.empty((len(r), 15))

    def build():
        return GridRays(ti.field(ti.f32, data.shape), 0.0, 1.0 / n, inside_high=False)

    field, setup = once(build)

    def frame(views):
        field.x.from_numpy(data)
        for _ in range(views):
            batch(field, r, 0, results)

    _, first = once(lambda: frame(1))
    for j in range(0, len(r), 19):
        hit = reference(data, 0.0, 1.0 / n, 0.0, r[j, :3], r[j, 3:6], *r[j, 6:])
        assert results[j, 0] == (GridRays.ENTER if hit else GridRays.MISS)
        if hit:
            np.testing.assert_allclose(results[j, 1], hit[0][0], atol=1.0e-10, rtol=0)
    print(
        json.dumps(
            dict(
                build=setup,
                first=first,
                reps=args.reps,
                visits=results[:, 2].mean(),
                polynomials=results[:, 3].mean(),
                unresolved=int(sum(results[:, 0] < 0)),
                **timed(args.reps, one=lambda: frame(1), eight=lambda: frame(8)),
            )
        )
    )


if __name__ == "__main__":
    main()
