"""Time complete proxy selection. Run each case in a separate process for first-use cost."""

import argparse
import tracemalloc
from functools import lru_cache
from time import perf_counter

import numpy as np

from benchmarks.geometry_acd_fit import build_proxy, fit_case, uniform, workspace
from benchmarks.geometry_acd_sections import sleeve
from benchmarks.geometry_acd_sweeps import check


@lru_cache(maxsize=8)
def cook(vertices, indices, scale, requirements, limit, error, policy):
    # The cache accepts little local fixtures with a fixed vertex and index
    # format. Inputs are in local units. Constraints and error are in metres.
    x = np.frombuffer(vertices, np.float32).reshape(-1, 3) * np.float32(scale)
    t = np.frombuffer(indices, np.int32).reshape(-1, 3)
    if policy == "baseline":
        return uniform(workspace(x, t, error), limit)
    return build_proxy(x, t, requirements, limit, error=error, policy=policy)


def compare(repeat):
    """Charge each alternative for verifying exactly the same fit."""
    x, t = sleeve()
    req = fit_case()
    timings = {"combined": [], "move": [], "fine": []}
    for i in range(repeat + 1):
        names = list(timings)
        rotation = i % len(names)
        candidates = {}
        for policy in names[rotation:] + names[:rotation]:
            start = perf_counter()
            if policy == "fine":
                part = uniform(workspace(x, t), 64)
                verdict = check(part.pieces, req)
                assert verdict.passed
            else:
                choice = build_proxy(x, t, req, 32, policy=policy)
                assert choice.status == "accepted"
                part = choice.result
            elapsed = 1.0e3 * (perf_counter() - start)
            if i:
                timings[policy].append(elapsed)
            candidates[policy] = tuple(p.vertices.tobytes() for p in part.pieces)
        assert candidates["combined"] == candidates["move"]
    for policy, samples in timings.items():
        print(
            policy,
            "p50/p99 ms",
            np.percentile(samples, [50, 99]),
            "mean extra ms",
            np.mean(np.asarray(samples) - timings["fine"]),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=["A", "B", "base", "fine", "compare"])
    parser.add_argument("--repeat", type=int, default=10)
    args = parser.parse_args()
    if args.case == "compare":
        return compare(args.repeat)
    x, t = sleeve()
    limit = 64 if args.case in ("B", "fine") else 32
    policy = "baseline" if args.case in ("base", "fine") else "combined"
    spec = fit_case(48 if args.case == "B" else 40)

    def call():
        return cook(x.tobytes(), t.tobytes(), 1.0, spec, limit, 35.0e-6, policy)

    times = []
    for _ in range(args.repeat + 1):
        cook.cache_clear()
        start = perf_counter()
        result = call()
        times.append((perf_counter() - start) * 1.0e3)
        assert result.status == "accepted"
    if policy == "combined":
        samples = []
        for _ in range(30):
            start = perf_counter()
            verdict = check(result.result.pieces, spec)
            samples.append((perf_counter() - start) * 1.0e3)
            assert verdict.passed
        print("predicate p50/p99 ms", np.percentile(samples, [50, 99]))
    start = perf_counter()
    for _ in range(1000):
        hit = call()
        assert result is hit
    print(
        args.case,
        "first ms",
        times[0],
        "hot p50/p99 ms",
        np.percentile(times[1:], [50, 99]),
        "hit mean us",
        1.0e3 * (perf_counter() - start),
    )
    cook.cache_clear()
    tracemalloc.start()
    call()
    print("peak Python bytes", tracemalloc.get_traced_memory()[1])
    tracemalloc.stop()


if __name__ == "__main__":
    main()
