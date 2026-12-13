"""Run with python -m benchmarks.geometry_chain_pairs cuda."""

import argparse
import json

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._chain_pairs import (
    KEEP,
    ONE_RING,
    SHARED,
    TOO_FAR,
    ChainPairs,
)

from benchmarks.geometry_chain import create, once, timed
from benchmarks.geometry_ray_precision import identity


def reference(a, b, c, d):
    # f64 least squares on the two infinite lines plus four boundary minima.
    u, v = b - a, d - c
    candidates = [(s, np.clip((a + s * u - c) @ v / (v @ v), 0.0, 1.0)) for s in (0.0, 1.0)]
    candidates.extend((np.clip((c + t * v - a) @ u / (u @ u), 0.0, 1.0), t) for t in (0.0, 1.0))
    (s, t), _, rank, _ = np.linalg.lstsq(np.stack((u, -v), axis=1), c - a, rcond=None)
    if rank == 2 and 0 <= s <= 1 and 0 <= t <= 1:
        candidates.append((s, t))
    return min((np.linalg.norm(a + s * u - c - t * v), s, t) for s, t in candidates)


def inspect_pairs(q):
    n = q.pairs.require()
    ids = q.pairs.rows.to_numpy()[:n]
    reason = q.reason.to_numpy()[:n]
    gap = q.gap.to_numpy()[:n]
    st = q.params.to_numpy()[:n]
    direction = q.direction.to_numpy()[:n]
    valid = (reason == KEEP) & (direction != 0)
    order = np.lexsort((ids[:, 1], ids[:, 0]))
    return np.column_stack((ids, reason, gap, st, direction))[order], dict(
        raw=n,
        shared=int(sum(reason == SHARED)),
        ring=int(sum(reason == ONE_RING)),
        outside=int(sum(reason == TOO_FAR)),
        kept=int(sum(reason == KEEP)),
        usable=int(sum(valid)),
    )


def check_self(p, rows, r, limit):
    # Enumerate independent closed boxes, then recompute every surviving
    # distance on small chains. Larger tables also compare all output keys.
    p = p.astype(float)
    low = np.minimum(p[:-1], p[1:]) - r - limit / 2
    high = np.maximum(p[:-1], p[1:]) + r + limit / 2
    pairs = []
    for i in range(len(low)):
        other = np.flatnonzero((low[i] <= high).all(1) & (low <= high[i]).all(1))
        pairs.extend((i, j) for j in other if j > i)
    np.testing.assert_array_equal(rows[:, :2], np.array(pairs).reshape(-1, 2))
    err = 0.0
    for k, (i, j) in enumerate(pairs):
        if j - i <= 2:
            assert rows[k, 2] == (SHARED if j - i == 1 else ONE_RING)
        elif len(p) <= 65 or k % 53 == 0:
            dist, s, t = reference(p[i], p[i + 1], p[j], p[j + 1])
            gap = dist - 2 * r
            err = max(err, abs(rows[k, 3] - gap))
            assert rows[k, 2] == (KEEP if gap <= limit else TOO_FAR)
            y, z = rows[k, 4:6]
            delta = (p[i] + y * (p[i + 1] - p[i])) - (p[j] + z * (p[j + 1] - p[j]))
            assert abs(np.linalg.norm(delta) - dist) < 2.0e-6
    assert err < 2.0e-6
    return err


def compare(name, p, v, reps=24, balls=None, limit=0.024, capacity=None):
    n = len(p) - 1
    (path, _), build = once(lambda: create(p, p, v, p[:, 0], 0.018))
    runs = {}
    data = {}
    buffer = n * 5 if capacity is None else capacity
    for method in ("direct", "index"):

        def setup():
            return ChainPairs(
                path,
                capacity=buffer,
                balls=balls,
                limit=limit,
                reject_shared=True,
                reject_ring=True,
                indexed=method == "index",
            )

        q, cold = once(setup)

        def frame(q=q):
            path.update_all()
            path.out.fill(0)
            if balls is not None:
                balls[2].fill(0)
            q.run()
            q.apply(1.0)
            return q.pairs.report()

        status, first = once(frame)
        assert status[0] == 0, status
        rows, counts = inspect_pairs(q)
        if method == "direct":
            base = rows
            expected = path.out.to_numpy()
            if balls is None:
                counts["err"] = check_self(p, rows, 0.018, limit)
        else:
            np.testing.assert_allclose(rows, base, atol=2e-6, rtol=0)
            np.testing.assert_allclose(path.out.to_numpy(), expected, atol=3e-5, rtol=1e-5)
        runs[method] = frame
        data[method] = dict(cold=[cold, first], **counts)
    result = dict(case=name, n=n, capacity=buffer, build=build, **data, hot=timed(reps, **runs))
    for frame in runs.values():
        assert frame()[0] == 0
    print(json.dumps(result), flush=True)
    return base


def folded(n):
    i = np.arange(n + 1)
    return np.column_stack((0.16 * (i % 2), 0.00173 * i, 0.002 * np.sin(0.5 * i))).astype("f")


def main(arch, reps):
    ti.init(arch=arch, enable_fallback=False, fast_math=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch), reps)
    p = np.array([[-80, -150, 0], [-80, 150, 0], [80, 150, 0], [80, -150, 0]], "f") * 0.001
    center, speed, out = [ti.Vector.field(3, ti.f32, shape=2) for _ in range(3)]
    center[1] = [0.003, 0.0, 0.0]
    rows = compare("u", p, p, reps, (center, speed, out, [0.07, 0.07]), limit=0.07, capacity=6)
    np.testing.assert_allclose(rows[:, 3], [-0.008, 0.062, -0.008, -0.005, 0.062, -0.011], atol=1e-7)
    print("two probes, segment IDs, reasons, gaps, parameters, direction flags", rows)
    for n in (32, 256):
        x = folded(n)
        compare("fold", x, x, reps, capacity=min(36 * n, n * (n - 1) // 2))
    s = np.arange(1025) * 0.0243
    x = np.column_stack((s, 0.01 * np.sin(s), 0.01 * np.cos(s))).astype("f")
    compare("sparse", x, x, reps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=["cpu", "cuda", "vulkan"])
    parser.add_argument("--reps", type=int, default=24)
    args = parser.parse_args()
    main(getattr(ti, args.arch), args.reps)
