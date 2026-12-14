"""Run python -m benchmarks.geometry_heightfield_threshold cpu|cuda|vulkan."""

import sys
import tracemalloc
from fractions import Fraction as F
from itertools import combinations
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._core.homogeneous import _cross, _dot
from taichi_forge.geometry._core.integer import _ints, _sub, _units
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_segment import _nearest, _scale, segments
from taichi_forge.geometry._terrain.heightfield_segment_screen import _PAD, _corners, _proposal, _range, screen
from taichi_forge.geometry._terrain.heightfield_threshold import threshold

from benchmarks.geometry_ray_precision import identity


@ti.kernel
def _trace(
    f: ti.template(),
    q: ti.types.ndarray(ti.f32, 2),
    m: ti.f64,
    out: ti.types.ndarray(ti.f64, 3),
):
    for k in range(q.shape[0]):
        p = ti.Vector([ti.cast(q[k, j], ti.f64) for j in ti.static(range(3))])
        b = ti.Vector([ti.cast(q[k, 3 + j], ti.f64) for j in ti.static(range(3))])
        v = b - p
        r = ti.cast(q[k, 6], ti.f64) + m
        wide = r + ti.f64(_PAD) * r
        x0, _ = _range(f, 0, ti.min(p.x, b.x), wide, f.cols, 1)
        _, x1 = _range(f, 0, ti.max(p.x, b.x), wide, f.cols, 1)
        y0, _ = _range(f, 1, ti.min(p.y, b.y), wide, f.rows, f.cols)
        _, y1 = _range(f, 1, ti.max(p.y, b.y), wide, f.rows, f.cols)
        z = 0
        for j in range(y0, y1):
            for i in range(x0, x1):
                a, c, d, e = _corners(f, i, j, p)
                n = _proposal(a, c, d, e, v)
                pad = ti.f64(2.0**-38) * ti.max(
                    a.dot(a), c.dot(c), d.dot(d), e.dot(e), v.dot(v), r * r
                )
                h = ti.min(n.dot(a), n.dot(c), n.dot(d), n.dot(e)) - ti.max(
                    ti.f64(0.0), n.dot(v)
                )
                out[k, z, 0], out[k, z, 1] = j, i
                out[k, z, 2], out[k, z, 3], out[k, z, 4] = (
                    h / pad,
                    (h - r * n.norm()) / pad,
                    (n.dot(n) - r * r) / pad,
                )
                z += 1


def _hull(f, row, j, i):
    unit = max(f.unit, _units(row))
    a, b = _ints(row[:6].reshape(2, 3), unit)
    k = j * f.cols + i
    points = [
        _scale(f.nodes[h], unit // f.unit)
        for h in (k, k + 1, k + f.cols, k + f.cols + 1)
    ]

    def inside(z):
        v = points[0]
        u, w, t = [_sub(p, v) for p in points[1:]]
        d = _sub(z, v)
        det = _dot(u, _cross(w, t))
        if det == 0:
            return False
        y = [
            F(_dot(p, _cross(q, r)), det)
            for p, q, r in [(d, w, t), (u, d, t), (u, w, d)]
        ]
        return min(y) >= 0 and sum(y) <= 1

    if inside(a) or inside(b):
        return F(0)
    return min(_nearest(a, b, t)[0] for t in combinations(points, 3)) / unit**2


def diagnose(name, f, q, m, truth, initial):
    """Both synthetic tables have strictly positive initial side by construction."""
    ix = np.flatnonzero(initial < 0)
    if not len(ix):
        return
    out = np.full((len(ix), f.heights.size, 5), np.nan)
    _trace(f, q[ix], m, out)
    counts = dict(
        side=0,
        support=0,
        missing_point=0,
        guard=0,
        budget=0,
        hull_zero=0,
        hull_intersects=0,
        weak_direction=0,
    )
    for k, t in zip(ix, out):
        t = t[np.isfinite(t[:, 0])]
        counts["side"] += int(t[:, 2].min() <= 1)
        counts["guard"] += int(any(abs(t[:, j].min()) <= 1 for j in (2, 3, 4)))
        counts["budget"] += int(len(t) > 256)
        counts["missing_point"] += int(truth[k] == 1 and t[:, 4].min() >= -1)
        r2 = (F(float(q[k, 6])) + F(m)) ** 2
        best = min(
            (_hull(f, q[k], int(j), int(i)) for j, i, _, gap, _ in t if gap <= 1),
            default=np.inf,
        )
        counts["hull_zero"] += int(best == 0)
        if truth[k] == 0 and t[:, 3].min() <= 1:
            counts["support"] += 1
            counts["hull_intersects" if best <= r2 else "weak_direction"] += 1
    print(name, m, "overlapping causes", counts, flush=True)


def examples():
    rng = np.random.default_rng(480)
    h = rng.uniform(-0.14, 0.14, (5, 7)).astype("f")
    rows = rng.uniform(
        [-1.49, -0.87, 0.141, -1.49, -0.87, 0.141, 0.01],
        [1.49, 0.87, 0.3, 1.49, 0.87, 0.3, 0.22],
        (96, 7),
    ).astype("f")
    yield "twisted", h, (-1.5, 1.5), (-0.875, 0.875), rows
    yy, xx = np.mgrid[-1:1:19j, -1:1:17j]
    h = (0.04 * np.sin(3 * xx + yy) * np.cos(5 * yy)).astype("f")
    rows = (
        np.random.default_rng(48)
        .uniform(
            [-0.6, -0.6, 0.05, -0.6, -0.6, 0.05, 0.04],
            [0.6, 0.6, 0.12, 0.6, 0.6, 0.12, 0.09],
            (96, 7),
        )
        .astype("f")
    )
    yield "smooth", h, (-1, 1), (-1, 1), rows


def timed(fn, n):
    times = []
    for _ in range(n):
        start = perf_counter()
        out = fn()
        ti.sync()
        times.append((perf_counter() - start) * 1e3)
    return out, np.round(np.percentile(times, [50, 99]), 4).tolist()


def compare(name, f, q, m, truth=None, repeats=24, slow=3):
    def original():
        return screen(f, q, m).check()

    def host():
        return np.array(
            [
                -1 if t is None else int(t)
                for t in (
                    s.active(m) for s in segments(f, q, tolerance=1.0e-10).check()
                )
            ]
        )

    def refined():
        return threshold(f, q, m).check()

    def host_review():
        return threshold(f, q, m, patch_budget=0).check()

    if truth is None:
        truth, reference = timed(host, slow)
    else:
        reference = None
    old, baseline = timed(original, slow)
    mid, partial = timed(host_review, slow)
    res, full = timed(refined, repeats)
    for result in (old, mid, res):
        np.testing.assert_equal(result.state, truth)
        assert np.all((result.raw < 0) | (result.raw == truth))
    tracemalloc.start()
    refined()
    ti.sync()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print(
        "RUN",
        name,
        len(q),
        m,
        "ms",
        reference,
        baseline,
        partial,
        full,
        "hits/old/new/unknown",
        sum(truth == 1),
        len(old.reviewed_ids),
        len(res.reviewed_ids),
        sum(res.state < 0),
        "peak",
        peak,
        flush=True,
    )
    print(
        "WORK",
        name,
        m,
        np.percentile(
            [res.cells, res.patches, res.depth, mid.host_patches, res.host_patches],
            [50, 99, 100],
            axis=1,
        )
        .round(2)
        .tolist(),
        flush=True,
    )

    return truth, old.raw


def main(arch):
    ti.init(arch=arch, enable_fallback=False, offline_cache=False, fast_math=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    for name, h, x, y, rows in examples():
        f, build = timed(lambda: Heightfield(h, x, y), 1)
        _, initial = timed(lambda: screen(f, rows, review_budget=0).check(), 1)
        _, extra = timed(lambda: threshold(f, rows, review_budget=0).check(), 1)
        print("first ms", name, build[0], initial[0], extra[0], flush=True)
        for margin in (0.0, 0.01):
            truth, initial = compare(name, f, rows, margin)
            diagnose(name, f, rows, margin, truth, initial)


if __name__ == "__main__":
    main(getattr(ti, sys.argv[1]))
