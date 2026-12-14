"""Ordered finite ray pages on a repeated sheet stack and staggered open bores."""

import argparse
import tracemalloc
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._collision.layers import UNKNOWN, Rays
from taichi_forge.geometry._collision.scene import Assets, Instances
from taichi_forge.geometry._collision.solid import Solid

from benchmarks.geometry_acd_cross import shifted
from benchmarks.geometry_convex_partition import extrude
from benchmarks.geometry_ray_precision import identity


def collect(rays, size):
    # Compact only unfinished rows. The consumer keeps scalar reductions,
    # not an unbounded history of triangles or an image-sized layer stack.
    page = rays.page(size, exact_budget=len(rays._q))
    count = np.zeros(len(page.rows), "i")
    tail = np.zeros_like(count)
    first = np.full_like(count, -1)
    stats = np.zeros(7, np.int64)
    calls = refined = continued = 0
    while page is not None:
        assert not np.any(page.state == UNKNOWN)
        valid = page.count > 0
        rows = page.rows[valid]
        ids = page.instance[valid]
        initial = count[rows] == 0
        first[rows[initial]] = ids[initial, 0]
        count[rows] += page.count[valid]
        for j in range(size):
            add = j < page.count[valid]
            tail[rows[add]] += ids[add, j] * (count[rows[add]] - page.count[valid][add] + j + 1)
        stats += page.visits.sum(0)
        refined += page.refined.sum()
        continued += page.more.sum()
        calls += 1
        page = rays.page(size, previous=page, exact_budget=len(count))
    return count, first, tail, stats, calls, continued, refined


def repeated(world, q):
    # Favorable to repeated f32 first hit on this ordinary, separable stack.
    # It loses the second layer in the equal-reported-depth control.
    remaining = np.arange(len(q))
    batch = q.copy()
    count = np.zeros(len(q), "i")
    first = np.full(len(q), -1, "i")
    tail = np.zeros_like(count)
    tests = 0
    while len(batch):
        h = world.pick(batch, exact_budget=len(batch))
        tests += h.visits[:, 3].sum()
        ok = h.state > 0
        remaining = remaining[ok]
        if not len(remaining):
            break
        initial = count[remaining] == 0
        first[remaining[initial]] = h.instance[ok][initial]
        count[remaining] += 1
        tail[remaining] += count[remaining] * h.instance[ok]
        batch = batch[ok]
        batch[:, 6] = np.nextafter(h.upper[ok].astype("f"), np.float32(np.inf))
        valid = batch[:, 6] <= batch[:, 7]
        remaining, batch = remaining[valid], batch[valid]
    return count, first, tail, tests


def ms(fn):
    a = perf_counter()
    fn()
    ti.sync()
    return 1000 * (perf_counter() - a)


def measure(world, q, modes, repeats):
    all_rows = Rays(world, q)
    filtered = Rays(world, q, modes=modes)
    calls = dict(
        first=filtered.nearest,
        any=filtered.occluded,
        full=lambda: collect(all_rows, 12),
        four=lambda: collect(all_rows, 4),
        one=lambda: collect(all_rows, 1),
        repeat=lambda: repeated(world, q),
    )
    print("first calls ms", ms(calls["first"]), ms(calls["full"]))
    first, any_hit = calls["first"](), calls["any"]()
    assert not (first.state < 0).any() and np.array_equal(first.state, any_hit.state)
    print("first/any visits", first.visits.sum(0), any_hit.visits.sum(0))
    base = calls["full"]()
    for key in ("full", "four", "one", "repeat"):
        res = calls[key]()
        for i in range(3):
            assert np.array_equal(base[i], res[i]), key
        print(key, "work", *res[3:])
    print("hits", base[0].sum(), "first accepted", sum(first.state == 1))
    # Trailing submission, transfer and synchronization costs are included.
    times = {k: [] for k in calls}
    for i in range(repeats + 3):
        keys = list(calls)
        offset = i % len(keys)
        for k in keys[offset:] + keys[:offset]:
            value = ms(calls[k])
            if i >= 3:
                times[k].append(value)
    for name, times_ms in times.items():
        tracemalloc.start()
        calls[name]()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        print(name, "ms", *np.percentile(times_ms, [50, 99]).round(4), "peak", peak)


def stack(n, repeats):
    x, t = extrude([(-1, -1), (1, -1), (1, 1), (-1, 1)], [(0, 1, 2, 3)], 1.0)
    x = x.astype("f")
    x[:, 2] = (x[:, 2] + 1) * 2.0**-17
    p = np.tile(np.eye(3, 4, dtype="f"), (12, 1, 1))
    ids = np.arange(12)[::-1] * 7 + 5
    p[:, 2, 3] = np.arange(12) * 2.0**-15
    started = perf_counter()
    solid = Solid(x, t)
    assets = Assets([solid], [np.full(len(t), 2)])
    world = Instances(assets, ids, [0] * 12, p)
    ti.sync()
    print(
        "prepare ms",
        1000 * (perf_counter() - started),
        "payload",
        solid.payload_bytes,
        assets.payload_bytes,
        world.payload_bytes,
    )
    rng = np.random.default_rng(624)
    q = np.zeros((n, 8), "f")
    q[:, 0:2] = rng.uniform(-0.92, 0.92, (n, 2))
    q[:, 2], q[:, 5], q[:, 7] = -1.0, 1.0, 2.0
    for name in ("single", "partial", "stack"):
        p[:, 0, 3] = 0.0
        modes = np.ones(12, "i")
        if name != "stack":
            p[:-1, 0, 3] = np.arange(1, 12) * 3.0
            if name == "partial":
                p[0, 0, 3] = 1.53
                modes[0] = 0
        else:
            modes[:8] = 0
        world.update(ids, p)
        print(name, "rays", n, "samples", repeats)
        measure(world, q, modes, repeats)


def held():
    # Exhaustive independent f64 systems over all triangles and instances.
    # Random oblique rays away from edges, with perturbed bore wall indexing.
    x, t = shifted(top=4, bottom=1, flip=True)
    rng = np.random.default_rng(20261224)
    ids = [41, 3, 17]
    p = np.tile(np.eye(3, 4, dtype="f"), (3, 1, 1))
    for i, theta in enumerate([0.21, -0.13, 0.09]):
        c, s = np.cos(theta), np.sin(theta)
        p[i, :, :3] = [[c, 0, s], [0.05, 1.0, 0], [-s, 0, c]]
        p[i, :, 3] = [0.001 * i, -0.0005 * i, 0.006 * i]
    solid = Solid(x, t, face_order=rng.permutation(len(t)), vertex_map=rng.permutation(len(x)))
    world = Instances(Assets([solid]), ids, [0] * len(ids), p)
    q = np.column_stack(
        [
            rng.uniform(-0.012, 0.012, (128, 2)),
            np.full(128, -0.01),
            rng.uniform(-0.004, 0.004, (128, 2)),
            np.full(128, 0.035),
            np.zeros(128),
            np.ones(128),
        ]
    ).astype("f")
    rays = Rays(world, q, closed=(False, False))
    expected = [[] for _ in q]
    for source, pose in zip(ids, p):
        a, b, c = (x.astype(float) @ pose[:, :3].T + pose[:, 3])[t].transpose(1, 0, 2)
        for i, row in enumerate(q.astype(float)):
            system = np.stack((b - a, c - a, np.broadcast_to(-row[3:6], a.shape)), axis=2)
            valid = abs(np.linalg.det(system)) > 1.0e-24
            sol = np.linalg.solve(system[valid], (row[:3] - a[valid])[..., None])[..., 0]
            u, v, depth = sol.T
            for j in np.flatnonzero((u >= 0) & (v >= 0) & (u + v <= 1) & (depth > 0) & (depth < 1)):
                face = np.flatnonzero(valid)[j]
                expected[i].append(
                    (depth[j], source, face, 1 - u[j] - v[j], u[j], v[j], np.linalg.det(system[face]) > 0)
                )
    lengths = np.array(list(map(len, expected)))
    print("held", len(q), lengths.sum(), lengths.max(), np.count_nonzero(lengths))
    for size in (1, 3, 8):
        seen = np.zeros(len(q), "i")
        page = rays.page(size, exact_budget=len(q))
        errors = np.zeros(2)
        continued = refined = 0
        while page is not None:
            assert np.all(page.state >= 0)
            continued += page.more.sum()
            refined += page.refined.sum()
            inst, face = page.instance, page.face
            for i, row in enumerate(page.rows):
                ref = sorted(expected[row])
                for j in range(page.count[i]):
                    depth, source, f, a, b, c, front = ref[seen[row]]
                    assert (inst[i, j], face[i, j], page.front[i, j]) == (source, f, front)
                    errors = np.maximum(
                        errors, [abs(page.depth[i, j] - depth), max(abs(page.weights[i, j] - [a, b, c]))]
                    )
                    seen[row] += 1
            page = rays.page(size, previous=page, exact_budget=len(q))
        assert np.array_equal(seen, lengths) and errors.max() < 1.0e-9
        print("held size/continued/refined/depth and bary", size, continued, refined, errors)
    assert np.array_equal(rays.occluded(exact_budget=len(q)).state, lengths > 0)


def controls():
    """Small caller-side example. Material acceptance is separate from ray pagination."""
    x, t = extrude([(-1, -1), (1, -1), (1, 1), (-1, 1)], [(0, 1, 2, 3)], 1.0)
    x = x.astype("f")
    x[:, 2] = (x[:, 2] + 1) * 2.0**-17
    p = np.tile(np.eye(3, 4, dtype="f"), (2, 1, 1))
    world = Instances(Assets([Solid(x, t)], [np.full(len(t), 2)]), [17, 5], [0, 0], p)
    for distance, gap in [(1.0, 2.0**-12), (1.0, 2.0**-15), (4096.0, 2.0**-13)]:
        p[1, 2, 3] = gap
        world.update([5], p[1:])
        speeds = np.array([0.25, 1.0, 4.0])
        q = np.array([[0, 0.125, -distance, 0, 0, d, 0, (distance + 2.0) / d] for d in speeds], "f")
        rays = Rays(world, q, closed=(False, False))
        first = rays.page(1, exact_budget=3)
        assert np.all(first.instance == 17) and first.more.all()
        # A caller can reject 17 after a texture lookup, then keep only
        # unfinished rows. Neither a t offset nor a display depth is needed.
        second = rays.page(1, previous=first, active=first.instance[:, 0] == 17, exact_budget=3)
        assert np.all(second.instance == 5) and not second.more.any()
        assert np.all(second.depth[:, 0] * speeds == distance + gap)
        opacity = {17: 0.25, 5: 0.5}
        transmission = np.ones(3)
        for page in (first, second):
            transmission[page.rows] *= [1.0 - opacity[j] for j in page.instance[:, 0]]
        assert np.all(transmission == 0.375)
        opaque = Rays(world, q, modes=[0, 2], closed=(False, False))
        assert np.all(opaque.occluded(exact_budget=3).state == 1)
        assert np.array_equal(opaque.nearest(exact_budget=3).instance, second.instance)
        z = first.depth[:, 0].astype("f")
        next_hit = second.depth[:, 0].astype("f")
        print(
            "distance/gap",
            distance,
            gap,
            "ordered",
            first.instance[1, 0],
            second.instance[1, 0],
            "transmission",
            transmission,
            "refined",
            first.refined.sum(),
            second.refined.sum(),
            "lost by strict offset",
            next_hit <= z + np.float32(1.0e-4),
            "lost by closed nextafter",
            next_hit < np.nextafter(z, np.float32(np.inf)),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    parser.add_argument("--rows", type=int, default=512)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--controls", action="store_true", help="run just the two-sheet counterexamples")
    args = parser.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, fast_math=False, offline_cache=False, enable_fallback=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    if args.controls:
        controls()
        return
    stack(args.rows, args.repeat)
    held()


if __name__ == "__main__":
    main()
