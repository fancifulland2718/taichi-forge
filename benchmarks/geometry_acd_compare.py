"""Paired end-to-end builds, clearance probes and optional Nsight Systems ranges."""

import argparse
from contextlib import ExitStack
from importlib.metadata import version
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._processing import acd as _acd
from taichi_forge.geometry._processing.acd_search import CutSearch

from benchmarks.geometry_convex_partition import fixture, host_distance, windows
from benchmarks.geometry_ray_precision import identity


def case(name):
    if name == "convex":
        from scipy.spatial import ConvexHull

        k = np.arange(642)
        z = 1.0 - 2.0 * (k + 0.5) / len(k)
        phi = k * np.pi * (3.0 - np.sqrt(5.0))
        r = np.sqrt(1.0 - z * z)
        x = (np.column_stack((r * np.cos(phi), r * np.sin(phi), z)) * 0.05).astype("f")
        t = ConvexHull(x).simplices.copy()
        a, b, c = x[t].transpose(1, 0, 2)
        reverse = np.sum(a * np.cross(b - a, c - a), axis=1) < 0
        t[reverse] = t[reverse, ::-1]
        return x, t, [], 1
    if name in ("plate", "slot", "small"):
        v, t = fixture("slot" if name == "slot" else "hole")
        if name == "plate":
            v[np.abs(v[:, 0]) < 0.01, :2] *= 15
        elif name == "slot":
            v[np.abs(v[:, 0]) < 0.01, 0] *= 15
        lines = [(0.0, 0.020 if name == "slot" else 0.0, 0.001 if name == "small" else 0.015)]
        candidates = 4
    else:
        count = int(name)
        v, t = windows(count)
        lines = [(0.015 + 0.020 * i, 0.0, 0.005) for i in range(count)]
        candidates = 2 * count + 2
    return v.astype(np.float32), t, lines, candidates


def probe(pieces, lines, source):
    if not lines:
        from scipy.spatial import cKDTree

        if len(pieces) != 1:
            raise ValueError("expected one hull")
        target = pieces[0].vertices
        # A nearest vertex witness extends to the hull by convexity.
        bound = max(cKDTree(a).query(b)[0].max() for a, b in [(source, target), (target, source)])
        return dict(parts=1, vertex_bound_um=bound * 1.0e6)
    z = np.arange(-100, 101) * 0.00025
    points = np.vstack([np.column_stack((np.full_like(z, x), np.full_like(z, y), z)) for x, y, _ in lines])
    reference = np.concatenate([np.hypot(r, np.maximum(abs(z) - 0.003, 0.0)) for _, _, r in lines])
    distance = host_distance(pieces, points)
    actual = distance.reshape(len(lines), -1).min(axis=1)
    err = actual - np.array([r for _, _, r in lines])
    return dict(
        parts=len(pieces),
        max_error_um=float(abs(reference - distance).max() * 1e6),
        blocked=int(np.count_nonzero(err <= -0.00025)),
        leaked=int(np.count_nonzero(err > 0.0001)),
    )


def coacd_builder():
    import coacd

    if version("coacd") != "1.0.14":
        raise RuntimeError("the comparison uses coacd==1.0.14")
    coacd.set_log_level("error")

    def build(x, t):
        v = x.astype(float)
        origin = (v.min(0) + v.max(0)) * 0.5
        scale = np.ptp(v, axis=0).max()
        result = coacd.run_coacd(
            coacd.Mesh((v - origin) / scale, t),
            threshold=0.05,
            preprocess_mode="off",
            resolution=2000,
            mcts_nodes=20,
            mcts_iterations=100,
            mcts_max_depth=3,
            merge=True,
            decimate=False,
            seed=0,
            real_metric=True,
        )
        if not result:
            raise ValueError("empty CoACD result")
        return tuple(SimpleNamespace(vertices=(v * scale + origin).astype(np.float32), triangles=f) for v, f in result)

    return build


def _sample(fn, repeat):
    start = perf_counter()
    for _ in range(repeat):
        parts = fn()
    return parts, (perf_counter() - start) * 1.0e3 / repeat


def compare(name, rounds, coacd):
    x, t, lines, candidates = case(name)
    ws = CutSearch(len(t), candidates, depth=6)

    def build(search):
        topology = ti.geometry.SurfaceTopology(len(x), t)
        result = _acd.partition(
            topology, x, max_error=1.0e-8, max_pieces=128, max_nodes=512, output_dtype=np.float32, search=search
        )
        if not result.pieces:
            raise RuntimeError(result.reason)
        return result.pieces

    jobs = [("host", lambda: build(None), 3)]
    if lines:
        jobs.append(("planned", lambda: build(ws), 3))
    if coacd:
        jobs.append(("coacd", lambda: coacd(x, t), 1))
    metrics = {}
    baseline = {}
    for label, fn, _ in jobs:
        first, elapsed = _sample(fn, 1)
        metrics[label] = []
        baseline[label] = probe(first, lines, x)
        print(name, label, "first ms", round(elapsed, 3), baseline[label], flush=True)
    for i in range(rounds):
        for label, fn, count in jobs[:: 1 if i % 2 == 0 else -1]:
            parts, elapsed = _sample(fn, count)
            if probe(parts, lines, x) != baseline[label]:
                raise RuntimeError(f"changed outcome for {label}")
            metrics[label].append(elapsed)
    for label, row in metrics.items():
        print(
            name,
            label,
            "mean ms",
            round(np.mean(row), 4),
            "p50/p99",
            np.percentile(row, [50, 99]).round(4),
            "rounds ms",
            np.round(row, 3),
            flush=True,
        )


def trace(name):
    import nvtx

    x, t, _, candidates = case(name)
    ws = CutSearch(len(t), candidates, depth=6)

    def build():
        result = _acd.partition(
            ti.geometry.SurfaceTopology(len(x), t),
            x,
            max_error=1.0e-8,
            max_pieces=128,
            max_nodes=512,
            output_dtype=np.float32,
            search=ws,
        )
        if not result.pieces:
            raise RuntimeError(result.reason)

    build()
    with ExitStack() as stack:
        # Instrument only the benchmark process. Use the exact dimensions
        # from the preceding build for isolated repetitions.
        original = ws.dispatch

        def dispatch(*shape):
            ws.active = shape
            original(*shape)

        stack.enter_context(patch.object(ws, "dispatch", nvtx.annotate("dispatch")(dispatch)))
        for obj, key in [
            (_acd, "_embedded"),
            (_acd, "_hull"),
            (_acd, "_check_packed_sections"),
            (_acd, "_emit"),
            (CutSearch, "plan"),
        ]:
            stack.enter_context(patch.object(obj, key, nvtx.annotate(key)(getattr(obj, key))))
        with nvtx.annotate("acd-sample"):
            for _ in range(3):
                with nvtx.annotate("build"):
                    build()
            with nvtx.annotate("dispatch-only"):
                for _ in range(15):
                    ws.dispatch(*ws.active)
                ti.sync()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=["cpu", "cuda", "vulkan"], default="cpu")
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=["plate", "slot", "small", "2", "8", "24", "convex"],
        default=["plate", "slot", "2"],
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--coacd", action="store_true")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1 or (args.trace and (len(args.cases) != 1 or args.coacd or "convex" in args.cases)):
        parser.error("use positive rounds, and trace one Forge case at a time")
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, enable_fallback=False, offline_cache=False)
    if ti.cfg.arch != arch:
        raise RuntimeError("backend mismatch")
    print("device", identity(arch), flush=True)
    backend = coacd_builder() if args.coacd else None
    for name in args.cases:
        if args.trace:
            trace(name)
        else:
            compare(name, args.rounds, backend)
