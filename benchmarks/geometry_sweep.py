"""Sweep the stored positions, including missed-through contacts and exact tangencies."""

import argparse
import tracemalloc
from fractions import Fraction as F
from time import perf_counter as now

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.features import linear_contact as old
from taichi_forge.geometry._collision.solid import Solid
from taichi_forge.geometry._collision.sweep import CLEAR, CONTACT, INITIAL, UNKNOWN, sweep
from taichi_forge.geometry._collision.sweep_exact import resolve

from benchmarks.geometry_acd_cross import seat
from benchmarks.geometry_compound import guide
from benchmarks.geometry_convex_partition import extrude
from benchmarks.geometry_ray_precision import identity
from benchmarks.geometry_sweep_reference import axial, isolate


def bore(xy):
    return (np.array([[a, b, -3.2, a, b, 3.2, 0.1, 0.0] for a, b in xy]) * 0.001).astype("f")


def calibrate(parts, u):
    angle = np.pi / 32
    q = bore([[4.9, 0.0], [4.91 * np.cos(angle), 4.91 * np.sin(angle)]])
    proxy = np.vstack([p.vertices for p in parts])
    offset = np.cumsum([0] + [len(p.vertices) for p in parts])
    pt = np.vstack([part.triangles + j for part, j in zip(parts, offset)])
    for name, x, t in (("source", u.asset.x, u.asset.t), ("proxy", proxy, pt)):
        truth = isolate(x, t, u.pose, q)
        print(name, "status and times", [(s, float(l), float(h)) for s, l, h in truth])
        times = axial(x, t, q, inspect_gaps=True)
        for val, (state, l, r) in zip(times, truth):
            assert (val is None) == (state == CLEAR)
            if val is not None:
                assert l <= F(val) <= r
    h = sweep(u, q)
    print("direct", h.state, h.lower, h.upper, h.face, h.ambiguous)
    slot = [(-3, -3), (3, -3), (3, 3), (2, 3), (2, -2), (-2, -2), (-2, 3), (-3, 3)]
    x, t = extrude(slot, [(0, 1, 4, 5), (1, 2, 3, 4), (0, 5, 6, 7)], 1.0)
    body = Solid(x.astype("f"), t).place()
    row = np.array([[-1.75, 0.0, 0.0, 2.25, 0.0, 0.0, 0.25, 0.0], [0.25, 0.0, 0.0, 2.25, 0.0, 0.0, 0.25, 0.0]], "f")
    z = sweep(body, row, exact_budget=2)
    print("slot initial and restart", z.state, z.lower, z.upper, "reentry", 0.5 + 0.5 * z.upper[1])
    assert z.state[0] == INITIAL and z.touching_at_start[0] and z.state[1] == CONTACT
    assert 0.5 + 0.5 * z.lower[1] <= 0.875 <= 0.5 + 0.5 * z.upper[1]


def validate(u, q, h, ids):
    ref = isolate(u.asset.x, u.asset.t, u.pose, q[ids])
    # Audit the optional integer solver even on device-decided rows.
    out = np.zeros((len(q), 12))
    resolve(u, q, ids, np.full(len(q), UNKNOWN), out)
    rounded_late = 0
    for i, (state, left, right) in zip(ids, ref):
        assert out[i, 0] == state and F(out[i, 1]) <= right and F(out[i, 2]) >= left, (i, state, left, right, out[i])
        assert h.state[i] in (state, UNKNOWN)
        if state == CONTACT:
            rounded_late += int(F(float(np.float32(float(right)))) > right)
            assert F(float(h.safe32[i])) < right and F(h.safe[i]) < right
            if h.state[i] == CONTACT:
                assert F(h.lower[i]) <= right and F(h.upper[i]) >= left, (i, left, right, h.lower[i], h.upper[i])
    print("reference rows", len(ids), "contacts", sum(z[0] == CONTACT for z in ref), "nearest f32 late", rounded_late)


def conservative(u, rows):
    # Outside starts, identity map and no margin for this comparison.
    tri = u.asset.x[u.asset.t]
    lo, hi = tri.min(1), tri.max(1)
    counts = np.zeros(6, int)
    pair = []
    offsets = [0]
    for row in rows.astype(float):
        a, b = row[:3], row[3:6]
        lower = np.nextafter(np.minimum(a, b) - row[6], -np.inf)
        upper = np.nextafter(np.maximum(a, b) + row[6], np.inf)
        ids = np.flatnonzero(((hi >= lower) & (lo <= upper)).all(1))
        for i in ids:
            pair.append([a, *tri[i], b, *tri[i]])
        offsets.append(len(pair))
    result = np.zeros(len(rows), int)
    if pair:
        y = np.empty((len(pair), 8), float)
        old.query(np.array(pair, "f"), np.repeat(rows[:, 6], np.diff(offsets)), y)
        counts = np.bincount(y[:, 0].astype(int), minlength=6)
        for i, (a, b) in enumerate(zip(offsets, offsets[1:])):
            group = y[a:b, 0]
            if np.any((group == old.CONTACT) | (group == old.INITIAL)):
                result[i] = CONTACT
            elif np.any(group != old.CLEAR):
                result[i] = UNKNOWN
    return counts, result


def run(u, q, label, repeats, *, sample=None, baseline=True):
    print(label, len(q))
    t0 = now()
    h = sweep(u, q)
    cold = 1e3 * (now() - t0)
    ids = np.arange(len(q)) if sample is None else sample
    if label == "bore":
        roots = axial(u.asset.x, u.asset.t, q)
        late = 0
        for i, t in enumerate(roots):
            if t is None:
                assert h.state[i] == CLEAR
            else:
                assert h.state[i] == CONTACT and F(h.lower[i]) <= F(t) <= F(h.upper[i])
                assert F(float(h.safe32[i])) < F(t)
                late += F(float(np.float32(float(t)))) > F(t)
        print("full axial rows", len(roots), "nearest f32 late", late)
    validate(u, q, h, ids)
    fixed = sweep(u, q, exact_budget=len(q))
    assert (fixed.state != UNKNOWN).all()
    hit = fixed.state == CONTACT
    p = q[:, :3].astype(float)
    v = q[:, 3:6].astype(float) - p
    residual = np.abs(
        np.linalg.norm((p + v * fixed.upper[:, None] - fixed.point)[hit], axis=1) - q[hit, 6].astype(float) - q[hit, 7]
    )
    endpoints = [u.classify(q[:, cols], exact_budget=len(q)).state for cols in ([0, 1, 2, 6, 7], [3, 4, 5, 6, 7])]
    missed = (endpoints[0] == CLEAR) & (endpoints[1] == CLEAR) & hit
    print(
        "raw clear/contact/initial/unknown",
        *[sum(h.state == z) for z in (CLEAR, CONTACT, INITIAL, UNKNOWN)],
        "refined",
        fixed.refined.sum(),
        "endpoint misses",
        missed.sum(),
        "ambiguous",
        fixed.ambiguous.sum(),
        "width",
        np.max((fixed.upper - fixed.lower)[hit], initial=0.0),
        "residual",
        residual.max(initial=0.0),
    )
    print(
        "mean initial nodes / sweep nodes / leaves / features / bisections",
        np.round([h.initial_nodes.mean(), h.nodes.mean(), h.leaves.mean(), h.features.mean(), h.iterations.mean()], 3),
    )
    if baseline:
        counts, result = conservative(u, q[ids])
        print(
            "old pair counts",
            counts,
            "paths clear/contact/unknown",
            *[sum(result == z) for z in (CLEAR, CONTACT, UNKNOWN)],
        )
    times = []
    for _ in range(repeats):
        start = now()
        sweep(u, q)
        times.append((now() - start) * 1e3)
    tracemalloc.start()
    sweep(u, q)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(
        "first / hot p50 p99 ms",
        round(cold, 4),
        np.percentile(times, [50, 99]).round(4),
        "host traced peak B",
        peak,
        "sweep transfer B",
        int(136 * sum((endpoints[0] == CLEAR) & np.any(q[:, :3] != q[:, 3:6], axis=1))),
    )
    if np.any(h.state == UNKNOWN):
        times = []
        for _ in range(min(10, repeats)):
            start = now()
            sweep(u, q, exact_budget=len(q))
            times.append((now() - start) * 1e3)
        print("with exact CPU rows ms", len(times), np.percentile(times, [50, 99]).round(4))
    print(flush=True)


def held(seed, repeats, wide=False):
    rng = np.random.default_rng(seed)
    x, t, _ = seat(3, 9, True)
    angle = np.arctan2(x[:, 1], x[:, 0]).astype(float)
    x[:, :2] *= (1.0 + 0.027 * np.cos(4 * angle + rng.uniform(-3.0, 3.0)))[:, None] * [1.12, 0.91]
    asset = Solid(x, t, vertex_map=rng.permutation(len(x)), face_order=rng.permutation(len(t)))
    for scale in (0.25, 1.5):
        pose = np.array([[0.8, 0.0, 0.6, 0.125], [0.0, 1.0, 0.0, -0.125], [-0.6, 0.0, 0.8, 0.25]], "f")
        pose[:, :3] *= scale
        u = asset.place(pose)
        a = rng.uniform(0, 2 * np.pi, 64)
        p = np.column_stack([0.0056 * np.cos(a), 0.00455 * np.sin(a), np.full(len(a), -0.004)])
        if wide:
            p[:, :2] *= rng.uniform(0.72, 1.35, (len(p), 1))
        end = p + rng.uniform(-0.0008, 0.0008, p.shape)
        end[:, 2] = 0.004
        q = np.column_stack(
            (
                p @ pose[:, :3].T + pose[:, 3],
                end @ pose[:, :3].T + pose[:, 3],
                rng.uniform(0.00005, 0.0002, len(p)) * scale,
                np.zeros(len(p)),
            )
        ).astype("f")
        run(u, q, f"held {seed} {scale}", repeats, baseline=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, fast_math=False, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch), "samples", args.repeats)
    parts, _, x, t = guide("A")
    start = now()
    asset = Solid(x, t)
    u = asset.place()
    ti.sync()
    print("prepare ms", 1e3 * (now() - start), "device payload B", asset.payload_bytes + u.payload_bytes)
    a = np.pi / 32
    small = bore(
        [
            [4.9, 0.0],
            [4.91 * np.cos(a), 4.91 * np.sin(a)],
            [0.0, 0.0],
            [1.0, 1.0],
            [3.0, 2.0],
            [0.0, -1.0],
            [20.0, 5.0],
            [11.0, 1.0],
        ]
    )
    run(u, small, "sparse", args.repeats)
    calibrate(parts, u)
    rng = np.random.default_rng(502371)
    angles = rng.uniform(-np.pi, np.pi, 4096)
    radii = rng.uniform(4.73, 5.23, 4096)
    q = bore(np.column_stack((np.cos(angles) * radii, np.sin(angles) * radii)))
    run(u, q, "bore", args.repeats, sample=rng.choice(len(q), 96, replace=False))
    vertices, faces = extrude([(-1, -1), (1, -1), (1, 1), (-1, 1)], [(0, 1, 2, 3)], 1.0)
    box = Solid(vertices.astype("f"), faces).place()
    critical = np.tile(
        np.array(
            [
                [1.0625, 1.28125, 1.25, 1.25, 1.1875, 1.25, 0.375, 0],
                [1.0625, 1.34375, 0.125, 1.3125, 1.15625, 0.125, 0.3125, 0],
                [0.25, 0.125, 2, 0.25, 0.125, 1.25, 0.25, 0],
                [-0.4, 0.2, 1.25 + 2.0**-22, 0.8, 0.2, 1.25 - 2.0**-22, 0.25, 0],
            ],
            "f",
        ),
        (24, 1),
    )
    critical[4::12, 6] = np.nextafter(critical[4::12, 6], np.float32(0))
    critical[8::12, 6] = np.nextafter(critical[8::12, 6], np.float32(1))
    run(box, critical, "critical", args.repeats)
    if args.seed is not None:
        held(args.seed, args.repeats)
        held(args.seed + 1, args.repeats, wide=True)


if __name__ == "__main__":
    main()
