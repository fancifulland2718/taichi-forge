"""python -m benchmarks.geometry_heightfield_entry cpu|cuda|vulkan old|new|verify"""

import sys
from collections import Counter
from fractions import Fraction as F
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_entry import entries
from taichi_forge.geometry._terrain.heightfield_sweep import Point, sweep

from benchmarks.geometry_heightfield_prefix import reached, verify
from benchmarks.geometry_heightfield_threshold import examples
from benchmarks.geometry_ray_precision import identity


def audit(field, q, m):
    out = entries(field, q, m).check()
    hits = out.hits
    print("sampled", verify(field, q, m, hits))
    order = np.random.default_rng(51).permutation(len(q))
    permuted = entries(field, q[order], m).check().hits
    assert tuple(hits[i] for i in order) == permuted
    losses = []
    for row, h in zip(q, hits):
        a, b = (tuple(map(F, map(float, p))) for p in (row[:3], row[3:6]))
        radius = F(float(row[6])) + F(m)

        def at(t):
            return tuple(x + F(t) * (y - x) for x, y in zip(a, b))

        if isinstance(h.proof, Point):
            i, j = h.proof.cell
            u, v = map(F, h.proof.uv)
            x, y = field.axes
            assert 0 <= u <= 1 and 0 <= v <= 1 and h.proof.time == h.upper
            c, d, e, f = field.corners(i, j)
            p = (
                x[i] * (1 - u) + x[i + 1] * u,
                y[j] * (1 - v) + y[j + 1] * v,
                (c * (1 - u) + d * u) * (1 - v) + (e * (1 - u) + f * u) * v,
            )
            assert sum((s - t) ** 2 for s, t in zip(at(h.upper), p)) <= radius**2
        if h.state == 1:
            lo, hi = F(h.lower), F(h.upper)
            speed = sum(abs(y - x) for x, y in zip(a, b))
            assert (hi - lo) * max(speed, 1) <= F(1e-6)
            stored = tuple(map(F, map(float, h.position32)))
            for step in range(9):
                mid = (lo + hi) / 2
                # Optional extra decimal places for travel loss only.
                # Both enclosing endpoints have already been certified.
                try:
                    inside = reached(field, a, at(mid), radius)
                except ArithmeticError:
                    print(
                        "kept certified loss bracket",
                        len(losses),
                        step,
                        float(lo),
                        float(hi),
                    )
                    break
                if inside:
                    hi = mid
                else:
                    lo = mid
            # For the actual stored endpoint, the maximum L1 loss over
            # the bracket occurs at an endpoint by convexity.
            loss = max(sum(abs(x - y) for x, y in zip(at(t), stored)) for t in (lo, hi))
            losses.append((float(loss), float(speed * (hi - F(float(h.safe32))))))
    print(
        "stored / ideal travel loss um",
        np.percentile(np.array(losses) * 1.0e6, [50, 100], axis=0),
    )
    print("reviews", out.reviewed_ids)


def report(field, rows, m, old):

    def timed(q):
        start = perf_counter()
        out = (sweep(field, q, m) if old else entries(field, q, m)).check()
        ti.sync()
        return (perf_counter() - start) * 1000, out

    cold, out = timed(rows)
    result = out if old else out.hits
    ids = [i for i, s in enumerate(result) if s.state == 1]
    print(
        "cold",
        round(cold, 3),
        Counter(s.state for s in result),
        "entry",
        ids,
        flush=True,
    )
    assert len(ids) and all(s.state >= 0 for s in result)
    for label, q in (("one", rows[ids[:1]]), ("all", rows), ("entry", rows[ids])):
        reps = (9 if label == "one" else 3) if old else 50
        samples = []
        for _ in range(reps):
            ms, out = timed(q)
            samples.append(ms)
        hits = out if old else out.hits
        work = np.array([[z.patches, z.check_patches] for z in hits])
        print(
            label,
            len(q),
            reps,
            "ms",
            np.percentile(samples, [50, 99]).round(4).tolist(),
            "patches",
            np.percentile(work, [50, 99, 100], axis=0).round(1).tolist(),
            flush=True,
        )
        if not old:
            import tracemalloc

            tracemalloc.start()
            timed(q)
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            print(
                "stats",
                len(out.reviewed_ids),
                max(out.depth),
                out.bytes_used,
                peak,
                np.percentile(out.work, [50, 99, 100], axis=0).round(1).tolist(),
            )


if __name__ == "__main__":
    arch = getattr(ti, sys.argv[1])
    start = perf_counter()
    ti.init(arch=arch, enable_fallback=False, offline_cache=False, fast_math=False)
    assert ti.cfg.arch == arch
    print("init", 1000 * (perf_counter() - start), identity(arch))
    for name, h, x, y, q in examples():
        start = perf_counter()
        field = Heightfield(h, x, y)
        ti.sync()
        print(name, "build", 1000 * (perf_counter() - start))
        for offset in (0.0, 0.01):
            print(name, offset, flush=True)
            if sys.argv[2] == "verify":
                audit(field, q, offset)
            else:
                report(field, q, offset, sys.argv[2] == "old")
