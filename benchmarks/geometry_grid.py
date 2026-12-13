"""Compare three sign filters including compact fallback, synchronization and host consumption."""

import json
from pathlib import Path
from runpy import run_path
import sys
from time import perf_counter

import numpy as np
import taichi_forge as ti

from benchmarks.geometry_ray_precision import identity


prefilter = run_path(str(Path(ti.__file__).parent / "examples/features/grid_filter.py"))["prefilter"]


def timed(fn, n=1):
    ti.sync()
    start = perf_counter()
    for _ in range(n):
        val = fn()
        ti.sync()
    return val, (perf_counter() - start) * 1e3 / n


def compare(grid, first, h, points, distance, exact, band, error, *, mask=None, repeats=5):
    """Start resident. exact(points) returns signed decisions for the compact remainder."""
    first, h = np.asarray(first, "f"), np.asarray(h, "f")
    shape = grid.shape
    if mask is None:
        mask = np.ones(shape, np.int32)
    assert mask.shape == shape and len(distance) == len(points)

    def build():
        v = ti.ndarray(ti.f32, shape)
        m = ti.ndarray(ti.i32, shape)
        x = ti.Vector.ndarray(3, ti.f32, len(points))
        y = ti.ndarray(ti.i32, len(points))
        v.from_numpy(grid)
        m.from_numpy(mask)
        x.from_numpy(points)
        return v, m, x, y

    (v, m, x, y), setup = timed(build)
    result = dict(n=len(points), upload_ms=setup, bytes=int(8 * grid.size + 16 * len(points)), modes={})
    for mode in ("direct", "band", "variance", "intersection"):

        def sample():
            prefilter(
                x, first, h, v, m, error, band if mode == "band" else 0.0, "band" if mode == "direct" else mode, y
            )

        _, cold = timed(sample)
        _, resident = timed(sample, repeats)
        a, readback = timed(y.to_numpy, repeats)
        uncertain = a == 0
        bad = (a != 0) & (a != np.sign(distance))

        def finish(b):
            pending = b == 0
            if pending.any():
                b[pending] = exact(np.ascontiguousarray(points[pending]))
            return b

        def pipeline():
            sample()
            return finish(y.to_numpy())

        before = points[uncertain]
        exact_ms = 0.0
        if len(before):
            _, exact_ms = timed(lambda: exact(before), repeats)
        final, full = timed(pipeline, repeats)
        assert np.isin(a, [-1, 0, 1]).all()
        worst = int(np.argmax(np.where(bad, np.abs(distance), -1))) if bad.any() else None
        result["modes"][mode] = dict(
            correct=int((~uncertain & ~bad).sum()),
            wrong=int(bad.sum()),
            fallback=int(uncertain.sum()),
            fn=int(((final >= 0) & (distance < 0)).sum()),
            fp=int(((final < 0) & (distance >= 0)).sum()),
            worst=points[worst].tolist() if worst is not None else None,
            worst_gap=float(abs(distance[worst])) if worst is not None else 0.0,
            first_ms=cold,
            resident_ms=resident,
            readback_ms=readback,
            exact_ms=exact_ms,
            full_ms=full,
        )
    return result


def check():
    rng = np.random.default_rng(615)
    first = np.full(3, -1, "f")
    h = np.array([1 / 16, 1 / 12, 1 / 8], np.float32)
    xyz = first + np.moveaxis(np.indices((33, 25, 17)), 0, -1) * h
    points = rng.uniform(-0.99, 0.99, (32768, 3)).astype("f")
    records = {}
    for name in ["ball", "wall"]:

        def signed(q):
            gap = np.linalg.norm(q.astype(float), axis=-1) - 0.71
            return gap if name == "ball" else abs(gap) - 0.018

        values = signed(xyz).astype("f")
        for n in (64, len(points)):
            p = points[:n]
            r = compare(values, first, h, p, signed(p), lambda x: np.sign(signed(x)), 1.5 * h.max(), 2e-7)
            records[name + str(n)] = r
            for mode, counts in r["modes"].items():
                if mode != "direct":
                    assert counts["correct"] and not (counts["wrong"] or counts["fn"] or counts["fp"]), counts
            print(name, n, [(m, c["wrong"], c["fallback"]) for m, c in r["modes"].items()])
    return records


if __name__ == "__main__":
    arch = getattr(ti, sys.argv[1])
    start = perf_counter()
    ti.init(arch=arch, offline_cache=False, enable_fallback=False)
    init = (perf_counter() - start) * 1e3
    assert ti.cfg.arch == arch
    result = dict(device=identity(arch), init_ms=init, cases=check())
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2, allow_nan=False))
