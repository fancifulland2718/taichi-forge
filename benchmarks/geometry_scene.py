"""Reproducible private placement comparison. Wall times include the host snapshot."""

import argparse
import tracemalloc
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._collision.scene import Assets, Instances
from taichi_forge.geometry._collision.solid import Solid
from taichi_forge.geometry._collision.sweep import sweep
from taichi_forge.geometry._collision.sweep_exact import resolve

from benchmarks.geometry_acd_cross import shifted
from benchmarks.geometry_convex_partition import extrude
from benchmarks.geometry_ray_precision import identity


def measure(fn):
    start = perf_counter()
    fn()
    ti.sync()
    return 1.0e3 * (perf_counter() - start)


def hot(n, **jobs):
    times = {key: [] for key in jobs}
    for i in range(n + 3):
        keys = list(jobs)
        off = i % len(keys)
        for key in keys[off:] + keys[:off]:
            elapsed = measure(jobs[key])
            if i >= 3:
                times[key].append(elapsed)
    for key, values in times.items():
        print(key, "ms", *np.percentile(values, [50, 99]).round(4))


def solve(x, t, poses, ids, rays):
    """Unculled f64 linear systems for ordinary, non-edge samples."""
    tris = [(x.astype(float) @ p[:, :3].T + p[:, 3])[t] for p in poses]
    picks = []
    for row in rays.astype(float):
        o, d = row[:3], row[3:6]
        best = None
        for source, tri in zip(ids, tris):
            a, b, c = tri.transpose(1, 0, 2)
            mat = np.stack([b - a, c - a, np.broadcast_to(-d, a.shape)], axis=2)
            ok = abs(np.linalg.det(mat)) > 1.0e-25
            sol = np.linalg.solve(mat[ok], (o - a[ok])[..., None])[..., 0]
            u, v, depth = sol.T
            valid = (u >= 0) & (v >= 0) & (u + v <= 1) & (depth >= row[6]) & (depth <= row[7])
            for j in np.flatnonzero(valid):
                key = float(np.float32(depth[j])), int(source), np.flatnonzero(ok)[j]
                if best is None or key < best[:3]:
                    best = (*key, np.array([1 - u[j] - v[j], u[j], v[j]]))
        picks.append(best)
    return picks


def audit(world, poses, ids, q, rays):
    """Force all placements through integer root isolation, without the top index."""
    s = world.assets.solids[0]
    exact = np.empty((len(poses), len(q), 13))
    for p, out in zip(poses, exact):
        z = (s.x.astype(float) @ p[2, :3] + p[2, 3]).min()
        assert np.all(q[:, 2] + q[:, 6] < z)
        resolve(SimpleNamespace(asset=s, pose=p), q, np.arange(len(q)), np.zeros(len(q), int), out)
    raw = world.sweep(q)
    h = world.sweep(q, exact_budget=len(q))
    r = world.pick(rays, exact_budget=len(rays))
    oracle = solve(s.x, s.t, poses, ids, rays)
    winner = np.array([min(range(len(ids)), key=lambda k: (exact[k, i, 2], ids[k])) for i in range(len(q))])
    ref = exact[winner, np.arange(len(q))]
    hit = ref[:, 0] == 1
    print(
        "sweep sample",
        len(q),
        "hits",
        hit.sum(),
        "miss/fp/unknown",
        np.sum(hit & (raw.state == 0)),
        np.sum(~hit & (raw.state == 1)),
        np.sum(raw.state < 0),
        "ambiguous",
        h.ambiguous.sum(),
    )
    assert np.array_equal(h.state, ref[:, 0])
    assert np.all(h.lower <= ref[:, 2]) and np.all(h.upper >= ref[:, 1])
    unique = hit & ~h.ambiguous
    assert np.array_equal(h.instance[unique], ids[winner[unique]])
    assert np.array_equal(h.face[unique], ref[unique, 3])
    attr = s.x[s.t]
    points = world.interpolate(h, [attr])
    approx = np.einsum("ij,ijk->ik", ref[unique, 5:8], attr[h.face[unique]])
    print(
        "unique",
        unique.sum(),
        "max bary/attribute delta",
        abs(h.weights[unique] - ref[unique, 5:8]).max(initial=0.0),
        abs(points[unique] - approx).max(initial=0.0),
    )
    rw = []
    for i, result in enumerate(oracle):
        if result is None:
            assert r.state[i] == 0
        else:
            t, instance, face, w = result
            assert (r.upper[i], r.instance[i], r.face[i]) == (t, instance, face)
            rw.append(abs(w - r.weights[i]).max())
    print("ray sample/hits/refined/max bary", len(rays), len(rw), r.refined.sum(), max(rw, default=0))
    assert max(rw, default=0) < 1.0e-9


def workload(assets, n, count, dense, repeats, verify):
    rng = np.random.default_rng(90123)
    ids = rng.permutation(n).astype("i") + 250
    p = np.tile(np.eye(3, 4, dtype="f"), (n, 1, 1))
    # Rounded rotations plus a small shear. Forward map, no orthogonality assumption.
    angle = np.arange(n) * 0.13
    p[:, 0, 0] = p[:, 1, 1] = np.cos(angle)
    p[:, 1, 0] = np.sin(angle)
    p[:, 0, 1] = -np.sin(angle) + 0.003
    p[:, 0, 3] = np.arange(n) * (0.00002 if dense else 0.03125)
    p[:, 2, 3] = np.arange(n) * 2.0**-19
    target = p[np.arange(count) % n, :, 3]
    a = rng.uniform(-np.pi, np.pi, count)
    radius = rng.uniform(0.0045, 0.0108, count)
    start = target + np.column_stack((radius * np.cos(a), radius * np.sin(a), np.full(count, -0.004)))
    delta = np.tile([0, 0, 0.008], (count, 1))
    q = np.column_stack((start, start + delta, np.full(count, 0.0001), np.zeros(count))).astype("f")
    rays = np.column_stack((start, delta, np.zeros(count), np.ones(count))).astype("f")
    s = assets.solids[0]
    print("overlap" if dense else "sparse", "instances", n, "rows", count, "samples", repeats)
    start = perf_counter()
    expanded = [s.place(pose) for pose in p]
    ti.sync()
    print("expand ms", 1.0e3 * (perf_counter() - start), "extra bytes", sum(u.payload_bytes for u in expanded))
    start = perf_counter()
    world = Instances(assets, ids, [0] * n, p)
    ti.sync()
    print("bind ms", 1.0e3 * (perf_counter() - start), "extra bytes", world.payload_bytes)

    def serial():
        # Full batch per placement, excluding even the final cross-call reduction.
        for u in expanded:
            sweep(u, q)

    # A more favorable expanded baseline. Use the same outward placement
    # boxes and precompute candidate lists before starting the timer.
    b = q.astype(float)
    l = np.nextafter(np.minimum(b[:, :3], b[:, 3:6]) - b[:, 6:7], -np.inf)
    u = np.nextafter(np.maximum(b[:, :3], b[:, 3:6]) + b[:, 6:7], np.inf)
    groups = []
    for obj, (lo, hi) in zip(expanded, world._limits.reshape(-1, 2, 3)):
        active = ((lo <= u) & (l <= hi)).all(1)
        if active.any():
            groups.append((obj, q[active]))
    print("grouped calls and candidate rows", len(groups), sum(len(batch) for _, batch in groups))

    def grouped():
        for obj, batch in groups:
            sweep(obj, batch)

    def shared():
        return world.sweep(q)

    def pick():
        return world.pick(rays)

    def both():
        shared()
        pick()

    print("first serial/sweep/pick ms", measure(serial), measure(shared), measure(pick))
    for fn in (shared, pick):
        tracemalloc.start()
        h = fn()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        print(
            fn.__name__,
            "top/places/nodes/tri/doubts/overflow",
            h.visits.sum(0),
            "unknown",
            sum(h.state < 0),
            "host peak",
            peak,
        )
    if verify:
        audit(world, p, ids, q[:verify], rays[:verify])
    hot(repeats, serial=serial, grouped=grouped, shared=shared, pick=pick, both=both)
    moved = p[:1].copy()

    def move():
        moved[0, 2, 3] = 2.0**-15 - moved[0, 2, 3]
        world.update(ids[:1], moved)

    def rebuild():
        expanded[0] = s.place(moved[0])

    def frame():
        move()
        both()

    def reuse():
        move()
        for _ in range(4):
            both()

    print("first scatter+refit ms", measure(move))
    hot(repeats, expand_one=rebuild, update=move, frame=frame, reuse4=reuse)


def affine():
    """Held-out forward transforms, mixed starts, zero radii and signed rays."""
    x, t = extrude([(-1, -1), (1, -1), (1, 1), (-1, 1)], [(0, 1, 2, 3)], 1.0)
    x = x.astype("f")
    s = Solid(x, t, vertex_map=np.roll(np.arange(len(x)), 2), face_order=np.arange(len(t))[::-1])
    rng = np.random.default_rng(230711)
    p = np.zeros((5, 3, 4), "f")
    for i in range(5):
        R, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        p[i, :, :3] = R @ np.array([[0.5, 0.2, 0.125], [0, 1.4, 0.4], [0, 0, 0.25]])
        p[i, :, 3] = rng.uniform(-1, 1, 3)
    ids = np.array([2000000000, 8, 23, 6, 12])
    world = Instances(Assets([s]), ids, [0] * len(ids), p)
    n = 512
    a = rng.uniform(-3, 3, (n, 3))
    b = rng.uniform(-3, 3, (n, 3))
    b[::10] = a[::10]
    q = np.column_stack([a, b, rng.uniform(0, 0.5, n), rng.uniform(0, 0.02, n)]).astype("f")
    q[::13, 6:] = 0
    r = np.column_stack([a, b - a, np.full(n, -0.25), np.full(n, 0.875)]).astype("f")
    h = world.sweep(q, exact_budget=n)
    ray = world.pick(r, exact_budget=n)
    world.reorder()
    for fn, rows, old in ((world.sweep, q, h), (world.pick, r, ray)):
        after = fn(rows, exact_budget=n)
        for name in ("state", "lower", "upper", "instance", "face", "weights", "ambiguous"):
            assert np.array_equal(getattr(after, name), getattr(old, name)), name
    print("REORDER OK")
    ex = np.empty((len(ids), n, 13))
    for j, pose in enumerate(p):
        resolve(SimpleNamespace(asset=s, pose=pose), q, np.arange(n), np.ones(n, int), ex[j])
    winner = [min(range(len(ids)), key=lambda j: (ex[j, i, 0] == 0, ex[j, i, 2], ids[j])) for i in range(n)]
    z = ex[winner, np.arange(n)]
    print(
        "SWEEP ref",
        np.unique(z[:, 0], return_counts=True),
        "pending",
        h.refined.sum(),
        "amb",
        h.ambiguous.sum(),
        "state wrong",
        np.sum(h.state != z[:, 0]),
        "early",
        np.sum(h.upper < z[:, 1]),
        "late",
        np.sum(h.lower > z[:, 2]),
    )
    unique = (h.state > 0) & ~h.ambiguous
    assert np.array_equal(h.state, z[:, 0]) and np.all(h.lower <= z[:, 2]) and np.all(h.upper >= z[:, 1])
    weights = abs(h.weights[unique] - z[unique, 5:8]).max()
    # Sweep weights locate a feasible upper endpoint, while exact weights are at entry.
    # Reconstruct each reported witness and check feasibility in world coordinates.
    slot = np.array([np.flatnonzero(ids == v)[0] for v in h.instance[unique]])
    attr = world.interpolate(h, [x[t]])[unique]
    xyz = np.einsum("ijk,ik->ij", p[slot, :, :3], attr) + p[slot, :, 3]
    end = q[unique].astype(float)
    center = end[:, :3] + h.upper[unique, None] * (end[:, 3:6] - end[:, :3])
    gap = np.linalg.norm(center - xyz, axis=1) - end[:, 6:].sum(1)
    # An interior start can be far from its nearest boundary.
    gap = gap[h.state[unique] == 1]
    print("unique", len(slot), "max bary", weights, "max outside at upper", gap.max())
    assert gap.max() <= 2.0e-14
    assert np.all(ids[winner][unique] == h.instance[unique]) and np.all(h.face[unique] == z[unique, 3])
    ref = solve(x, t, p, ids, r)
    wrong = 0
    delta = []
    for i, sol in enumerate(ref):
        if sol is None:
            wrong += int(ray.state[i] != 0)
        else:
            wrong += int(sol[:3] != (ray.upper[i], ray.instance[i], ray.face[i]))
            delta.append(abs(sol[3] - ray.weights[i]).max())
    print("RAY", len(delta), ray.refined.sum(), wrong, max(delta))
    assert not wrong and max(delta) < 1.0e-9


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--instances", type=int, default=16)
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--verify", type=int, default=32)
    parser.add_argument("--affine", action="store_true", help="run only the affine correctness audit")
    args = parser.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, fast_math=False, offline_cache=False, enable_fallback=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    if args.affine:
        affine()
        return
    start = perf_counter()
    solid = Solid(*shifted())
    ti.sync()
    print("solid ms", 1.0e3 * (perf_counter() - start), "bytes", solid.payload_bytes)
    start = perf_counter()
    assets = Assets([solid])
    ti.sync()
    print("pack ms", 1.0e3 * (perf_counter() - start), "bytes", assets.payload_bytes)
    for dense in (False, True):
        workload(assets, args.instances, args.rows, dense, args.repeat, args.verify)


if __name__ == "__main__":
    main()
