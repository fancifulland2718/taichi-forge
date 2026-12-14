"""Triangulation controls for the cross-face section example."""

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._core.homogeneous import _Unresolved
from taichi_forge.geometry._processing.acd_cross import CrossSections, Limits

from benchmarks.geometry_acd_fit import (
    Choice,
    _scores,
    choose,
    fit_case,
    spans,
    workspace,
)
from benchmarks.geometry_acd_sections import sleeve

SHIFTS = ((1, 0), (1, -1), (2, 0), (3, 2), (5, -3))


def shifted(top=3, bottom=2, flip=False):
    x, t = sleeve()
    n = len(x) // 5
    rows = t.reshape(5, n, 2, 3)
    for i, shift in ((1, top), (4, bottom)):
        for j in range(n):
            a, b, c = rows[i, j, 0]
            d = rows[i, j, 1, 2]
            c, d = (v // n * n + (v % n + shift) % n for v in (c, d))
            rows[i, j] = ((a, b, d), (b, c, d)) if flip else ((a, b, c), (a, c, d))
    return x, t


def seat(offset=1, extra=8, flip=False):
    """Synthetic guide in mm. Additional longitudinal ribs sample only the outside."""
    n = 72
    phi = np.arange(n) * 2 * np.pi / n
    bore = 4.7 / np.cos(np.pi / n) * (1 + 0.013 * (1 + np.cos(phi)) + 0.009 * np.sin(phi) ** 2)
    extra_at = set(np.arange(0, n, n // extra)) if extra else set()
    indices = [k + s for k in range(n) for s in ((0, 0.5) if k in extra_at else (0,))]
    angles = np.asarray(indices) * 2 * np.pi / n
    outer = 9.1 + 0.18 * np.cos(angles) + 0.04 * np.cos(3 * angles + 0.4)
    x = []

    def ring(a, r, z):
        start = len(x)
        x.extend(zip(r * np.cos(a), r * np.sin(a), np.full(len(a), z)))
        return list(range(start, len(x)))

    bottom = ring(angles, outer, -3.0)
    top = ring(angles, outer, 3.0)
    mouth = ring(phi, bore + 1.1, 3.0)
    lead = ring(phi, bore + 0.25, 1.8)
    neck = ring(phi, bore, 0.6)
    end = ring(phi, bore, -3.0)
    faces = []

    def band(a, b):
        for i in range(len(a)):
            j = (i + 1) % len(a)
            if flip:
                faces.extend(((a[i], a[j], b[i]), (a[j], b[j], b[i])))
            else:
                faces.extend(((a[i], a[j], b[j]), (a[i], b[j], b[i])))

    def cap(a, b, reverse):
        for k, u in enumerate(indices):
            i = int(u)
            j = (k + 1) % len(a)
            c, d = b[(i + offset + 1) % n], b[(i + offset) % n]
            if indices[j] == i + 0.5:
                cells = [(a[k], a[j], d)]
            elif flip:
                cells = [(a[k], a[j], d), (a[j], c, d)]
            else:
                cells = [(a[k], a[j], c), (a[k], c, d)]
            faces.extend(row[::-1] if reverse else row for row in cells)

    band(bottom, top)
    cap(top, mouth, False)
    band(mouth, lead)
    band(lead, neck)
    band(neck, end)
    cap(bottom, end, True)
    v = (np.asarray(x) * 0.001).astype(np.float32)
    # Independent fixture gauges approach from the void side of each facet.
    from benchmarks.geometry_acd_fit import Requirements, Sweep

    rim = v[end, :2].astype(float)
    edge = np.roll(rim, -1, axis=0) - rim
    inside = np.column_stack((-edge[:, 1], edge[:, 0])) / np.linalg.norm(edge, axis=1)[:, None]
    q = (rim + 0.5 * edge + inside * 0.000498).astype(np.float32)
    axis = (0.0, 0.0, 1.0)
    stops = tuple(Sweep((float(a), float(b), 0.0), axis, 0.0005) for a, b in q)
    req = Requirements(
        (Sweep((0.0, 0.0, 0.0), axis, 0.00469), Sweep((0.0, 0.0, 0.0), (0.012, 0.0, 1.0), 0.00465)),
        (Sweep((0.0, 0.0, 0.0), axis, 0.00475),) + stops,
    )
    return v, np.array(faces, np.int32), req


def refine(x, t, row=132, step=False):
    """Split one cap triangle, optionally moving the new corner one stored ULP."""
    a, b, c = t[row]
    mid = x[[a, b, c]].astype(float).mean(axis=0).astype(np.float32)
    if step:
        mid[2] = np.nextafter(mid[2], np.float32(np.inf))
    k = len(x)
    rows = np.array([(a, b, k), (b, c, k), (c, a, k)], np.int32)
    return np.vstack((x, mid)), np.vstack((t[:row], rows, t[row + 1 :]))


def prepare(x, t, *, error=35e-6, limits=Limits()):
    return CrossSections(ti.geometry.SurfaceTopology(len(x), t), x, max_error=error, limits=limits)


def build(x, t, spec, limit, *, limits=Limits(), error=35e-6):
    try:
        b = prepare(x, t, limits=limits, error=error)
    except _Unresolved as exc:
        return Choice("inconclusive", str(exc), 0)
    except ValueError as exc:
        return Choice("rejected", str(exc), 0)
    return choose(b, spec, limit, policy="move")


def key(pieces):
    return sorted(tuple(sorted(map(tuple, p.vertices))) for p in pieces)


def describe(b, spec, limit):
    from collections import Counter

    r = choose(b, spec, limit, policy="move")
    if r.result is None:
        print(limit, r.status, r.reason)
        return
    pieces = r.result.pieces
    counts = Counter(i for p in pieces for i in p.source_faces)
    clear, stop = _scores(spans(r.result), spec)
    print(
        limit,
        "shared source faces",
        sum(v > 1 for v in counts.values()),
        "max owners",
        max(counts.values()),
        "bound, passage, stop um",
        np.round(np.array([max(p.error_bound for p in pieces), clear.min(), stop.min()]) * 1e6, 5),
    )
    return r.result


def profile(name, x, t, spec, limit, repeat):
    import tracemalloc
    from functools import lru_cache
    from time import perf_counter

    @lru_cache(maxsize=2)
    def cached(data, indices, req, budget, mode, error, limits):
        v = np.frombuffer(data, np.float32).reshape(-1, 3)
        f = np.frombuffer(indices, np.int32).reshape(-1, 3)
        if mode == "cross":
            return build(v, f, req, budget, error=error, limits=limits)
        return choose(workspace(v, f, error), req, budget, policy="move")

    for mode in ("edges", "cross"):

        def call():
            return cached(x.tobytes(), t.tobytes(), spec, limit, mode, 35e-6, Limits())

        samples = []
        for _ in range(repeat + 1):
            cached.cache_clear()
            start = perf_counter()
            result = call()
            samples.append(1e3 * (perf_counter() - start))
        start = perf_counter()
        for _ in range(1000):
            hit = call()
            assert hit is result
        lookup = 1e3 * (perf_counter() - start)
        cached.cache_clear()
        tracemalloc.start()
        call()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        print(
            name,
            mode,
            result.status,
            "first ms",
            samples[0],
            "p50/p99 ms",
            np.percentile(samples[1:], [50, 99]),
            "lookup us",
            lookup,
            "peak Python bytes",
            peak,
            flush=True,
        )


def main():
    import argparse

    from benchmarks.geometry_acd_sections_audit import audit

    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["native", "shifted", "seat", "fine"])
    parser.add_argument("--repeat", type=int, default=10)
    args = parser.parse_args()
    if args.profile:
        data = {
            "native": (*sleeve(), fit_case(), 32),
            "shifted": (*shifted(), fit_case(), 32),
            "fine": (*shifted(), fit_case(48), 64),
            "seat": (*seat(), 36),
        }
        profile(args.profile, *data[args.profile], args.repeat)
        return
    for pair in SHIFTS:
        x, t = shifted(*pair)
        b = prepare(x, t)
        print(
            pair, "regions", len(workspace(x, t).order), len(b.order), "pairs/fragments", b.candidates, len(b.fragments)
        )
        for runout, limit in ((40, 32), (48, 32), (48, 64)):
            r = describe(b, fit_case(runout), limit)
            if pair == (3, 2) and r:
                audit(x, t, r.pieces)
    for args in ((1, 8, False), (2, 12, True), (3, 9, False)):
        x, t, spec = seat(*args)
        b = prepare(x, t)
        print(
            "seat",
            args,
            len(t),
            "regions",
            len(workspace(x, t).order),
            len(b.order),
            "pairs/fragments",
            b.candidates,
            len(b.fragments),
        )
        r = describe(b, spec, 36)
        if args[0] == 1 and r:
            audit(x, t, r.pieces)


if __name__ == "__main__":
    main()
