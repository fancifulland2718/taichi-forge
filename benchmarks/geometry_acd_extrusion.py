"""Synthetic caps, independent clearance controls and a seam contact witness."""

import numpy as np
import taichi_forge as ti
from benchmarks.geometry_convex_partition import fixture, windows, extrude, host_distance
from taichi_forge.geometry._processing import acd as ac
from time import perf_counter
import tracemalloc
from functools import lru_cache


def rotation(angle):
    if angle == "r":
        c, s = 0.8, 0.6
    else:
        r = np.deg2rad(angle)
        c, s = np.cos(r), np.sin(r)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def rotated(angle, kind="skew"):
    v, t = fixture(kind)
    return (v @ rotation(angle)).astype(np.float32), t


ANGLES = (*range(0, 90, 5), "r")


def build(x, t, strategy="prism", limit=4):
    return ac.partition(
        ti.geometry.SurfaceTopology(len(x), t),
        x,
        max_error=1.0e-8,
        max_pieces=limit,
        output_dtype=np.float32,
        strategy=strategy,
    )


def alternate_cap(x, t):
    """Change the top diagonals only in an extrude() fixture."""
    t = t.copy()
    for i in range(0, len(t) - 3, 4):
        if np.ptp(x[t[i], 2]) != 0:
            break
        a, b, c = t[i + 1]
        d = t[i + 3, 2]
        t[i + 1] = (a, b, d)
        t[i + 3] = (b, c, d)
    return x, t


def irregular():
    # A nonorthogonal three-arm profile independent of the annular controls.
    return extrude(
        np.array([(-5, -3), (6, -2), (5, 4), (2, 3), (1, -0.5), (-1, 0), (-2, 4), (-6, 3)]) * 0.001,
        [(0, 1, 4, 5), (1, 2, 3, 4), (0, 5, 6, 7)],
        0.002,
    )


def seam():
    """Cross a top-cap interface in the synthetic skew plate at 5 um steps."""
    v, _ = fixture("skew")
    a, b = v[8], v[12]
    tangent = (b - a) / np.linalg.norm(b - a)
    offsets = np.arange(-80, 81) * 5.0e-6
    return 0.5 * (a + b) + offsets[:, None] * np.cross(tangent, [0.0, 0.0, 1.0])


def candidates(pieces, height=-20.0e-6, radius=0.00075):
    # CPU reference for the spherical probe center above the top surface.
    centers = seam() + [0.0, 0.0, height + radius]
    return np.stack([host_distance((p,), centers) - radius for p in pieces], axis=1)


def run():
    for strategy, limit in [("cost", 4), ("prism-triangles", 8), ("prism", 4)]:
        accepted = []
        reasons = {}
        times = []
        for angle in ANGLES:
            v, t = rotated(angle)
            start = perf_counter()
            result = build(v, t, strategy, limit)
            times.append(1.0e3 * (perf_counter() - start))
            if result.pieces:
                dist = host_distance(result.pieces, np.zeros((1, 3)))[0]
                accepted.append((angle, len(result.pieces), dist * 1e3))
            else:
                reasons[result.reason] = reasons.get(result.reason, 0) + 1
        print(
            strategy,
            "accepted",
            accepted,
            "other",
            reasons,
            "first ms",
            times[0],
            "p50/p99 ms",
            np.percentile(times, [50, 99]),
        )
        v, t = rotated(0)
        tracemalloc.start()
        build(v, t, strategy, limit)
        print("peak Python bytes", tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()

        @lru_cache(maxsize=1)
        def cached(data, indices):
            return build(
                np.frombuffer(data, np.float32).reshape(-1, 3),
                np.frombuffer(indices, np.int32).reshape(-1, 3),
                strategy,
                limit,
            )

        expected = cached(v.tobytes(), t.tobytes())
        start = perf_counter()
        for _ in range(2000):
            current = cached(v.tobytes(), t.tobytes())
        print("hot lookup us", 1e6 * (perf_counter() - start) / 2000)
        assert current is expected
    v, t = rotated(0)
    result = build(v, t)
    gaps = candidates(result.pieces)
    print("seam 100 um, candidate gaps um", gaps[100] * 1e6)
    for margin in [0.0, 50.0e-6]:
        print("margin um", margin * 1e6, "active counts", np.bincount(np.sum(gaps <= margin, axis=1)))
    for kind, (x, t) in [("slot", fixture("slot")), ("windows", windows(4)), ("irregular", irregular())]:
        output = build(x.astype("f"), t, limit=16)
        print(kind, len(output.pieces), output.status, output.reason)


if __name__ == "__main__":
    run()
