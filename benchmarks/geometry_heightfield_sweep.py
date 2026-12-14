"""python -m benchmarks.geometry_heightfield_sweep cpu|cuda|vulkan [repeats] [--threshold-only]"""

import sys
import tracemalloc
from collections import Counter
from hashlib import sha256
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_sweep import sweep
from taichi_forge.geometry._terrain.heightfield_threshold import threshold
from taichi_forge.geometry._collision.sweep import CONTACT, INITIAL

from benchmarks.geometry_heightfield_threshold import examples
from benchmarks.geometry_ray_precision import identity


def run(name, field, q, m, repeat, threshold_only=False):
    single = 2 if name == "twisted" else 12
    methods = (
        ("049", threshold),
        ("graph", sweep),
        ("display", lambda f, b, h: sweep(f, b, h, linear=True)),
    )
    results = []
    for label, query in methods:

        def measure(rows):
            t = perf_counter()
            out = query(field, rows, m).check()
            ti.sync()
            return (perf_counter() - t) * 1000, out

        first, out = measure(q)
        small = q[single : single + 1]
        measure(small)
        timings = []
        for batch, count in ((small, 5 * repeat), (q, repeat)):
            times = [measure(batch)[0] for _ in range(count)]
            timings.extend(np.percentile(times, [50, 99]))
        tracemalloc.start()
        measure(q)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        print(
            name,
            m,
            label,
            "ms first one50/99 batch50/99",
            np.round([first, *timings], 4).tolist(),
            "traced KiB",
            peak // 1024,
            flush=True,
        )
        if label == "049":
            print(
                "bool",
                Counter(out.state),
                "reviews",
                len(out.reviewed_ids),
                "max host patches",
                max(out.host_patches),
            )
            if threshold_only:
                return
            hits = out.state
            continue
        work = np.array(
            [[s.patches, s.check_patches, s.patches + s.check_patches] for s in out]
        )
        events = [
            (s, row) for s, row in zip(out, q.astype(float)) if s.state == CONTACT
        ]
        for s, row in events:
            assert 0 < s.safe32 < s.lower <= s.upper <= 1
            assert (s.upper - s.lower) * max(
                1, np.linalg.norm(row[:3] - row[3:6])
            ) <= 1e-6
            assert s.proof.interval[1] <= s.upper
        data = np.array(
            [[s.state, s.lower, s.upper, s.safe32, *s.position32] for s in out],
            dtype="<f8",
        )
        print(
            label,
            Counter(s.state for s in out),
            "patches",
            np.percentile(work, [50, 99, 100], axis=0).round(1).tolist(),
            "digest",
            sha256(data.tobytes()).hexdigest()[:16],
        )
        if label == "graph":
            np.testing.assert_array_equal(
                hits, [int(s.state in (INITIAL, CONTACT)) for s in out]
            )
        results.append(out)
    pairs = list(zip(*results))
    print(
        "graph only / display only / both event disjoint times",
        sum(a.state > 0 and b.state == 0 for a, b in pairs),
        sum(a.state == 0 and b.state > 0 for a, b in pairs),
        sum(
            a.state > 0
            and b.state > 0
            and max(a.lower, b.lower) > min(a.upper, b.upper)
            for a, b in pairs
        ),
    )


if __name__ == "__main__":
    arch = getattr(ti, sys.argv[1])
    t0 = perf_counter()
    ti.init(arch=arch, enable_fallback=False, offline_cache=False, fast_math=False)
    assert ti.cfg.arch == arch
    print("init ms", 1000 * (perf_counter() - t0), identity(arch))
    for name, h, x, y, q in examples():
        t0 = perf_counter()
        field = Heightfield(h, x, y)
        ti.sync()
        print(name, "build ms", 1000 * (perf_counter() - t0))
        for margin in (0.0, 0.01):
            run(
                name,
                field,
                q,
                margin,
                int(sys.argv[2]) if len(sys.argv) > 2 else 5,
                "--threshold-only" in sys.argv[3:],
            )
