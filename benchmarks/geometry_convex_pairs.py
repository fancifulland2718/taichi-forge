"""Directional insertion and static compound pairs. World coordinates in metres."""

import argparse
import tracemalloc
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._processing.acd import Piece
from taichi_forge.geometry._collision.compound import Compound
from taichi_forge.geometry._collision.compound_exact import source_witness
from taichi_forge.geometry._collision.convex_pairs import clearance
from taichi_forge.geometry._collision.convex_pairs_exact import retry

from benchmarks.geometry_compound import guide
from benchmarks.geometry_convex_partition import build
from benchmarks.geometry_pair_reference import distance
from benchmarks.geometry_ray_precision import identity


def prism(xy, half):
    n = len(xy)
    x = np.array([[a, b, h] for h in (-half, half) for a, b in xy], "f")
    faces = []
    for i in range(1, n - 1):
        faces.extend([(0, i + 1, i), (n, n + i, n + i + 1)])
    for i in range(n):
        j = (i + 1) % n
        faces.extend([(i, j, j + n), (i, j + n, i + n)])
    return Piece(x, np.array(faces, "i"), (), ())


def plate():
    return [Piece(p.vertices.astype("f"), p.triangles, (), ()) for p in build("hole").pieces]


def square():
    return prism(np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * 0.00075, 0.001)


def regular(n, radius):
    a = np.arange(n) * (2 * np.pi / n)
    return radius * np.column_stack((np.cos(a), np.sin(a)))


def identity_maps(n):
    return np.tile(np.eye(3, 4, dtype="f"), (n, 1, 1))


def axial(degrees, offset, z=-0.006):
    p = identity_maps(len(degrees))
    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    p[:, 0, 0], p[:, 1, 1], p[:, 0, 1], p[:, 1, 0] = c, c, -s, s
    p[:, 0, 3], p[:, 2, 3] = offset, z
    return p


def batch(n):
    ix = np.column_stack([np.arange(n, dtype="i"), np.zeros(n, "i")])
    q = np.zeros((n, 4), "f")
    q[:, 2] = 0.012
    return ix, q


def audit(a, b, ix, q, h):
    resolved = np.empty((len(q), 28))
    for i in range(len(q)):
        assert retry(a, b, ix[i], q[i], resolved[i])
    truth = resolved[:, 0]
    assert not np.any((h.state != -1) & (h.state != truth))
    assert np.all(h.lower <= resolved[:, 2]) and np.all(h.upper >= resolved[:, 1])
    return resolved[:, 2]


def controls():
    t = 45.0 - np.rad2deg(np.arccos(1 / (0.75 * np.sqrt(2))))
    angles = np.array([0.0, 45.0, t - 0.001, t, t + 0.001, 0.0, 0.0, 0.0])
    offsets = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.00024995, 0.00025, 0.00025005])
    p = axial(angles, offsets)
    parts = plate()
    pin = square()
    a = Compound([pin], 1, p)
    b = Compound(parts, 1)
    ix, q = batch(len(p))
    raw = clearance(a, b, ix, q)
    h = clearance(a, b, ix, q, exact_budget=len(p))
    exact = audit(a, b, ix, q, h)
    ideal = 0.001 - offsets - 0.00075 * (np.cos(np.deg2rad(angles)) + np.sin(np.deg2rad(angles)))
    stored = (
        float(np.float32(0.001))
        - p[:, 0, 3].astype(float)
        - float(pin.vertices[:, 0].max()) * abs(p[:, 0, :2].astype(float)).sum(1)
    )
    np.testing.assert_allclose(exact, np.maximum(stored, 0.0), rtol=0, atol=2.0e-18)
    print("square degrees, ideal/stored lateral um, distance um, raw/checked, fraction")
    print(np.column_stack([angles, ideal * 1e6, stored * 1e6, exact * 1e6, raw.state, h.state, h.fraction]))
    # One common rigid rotation on exactly representable axes, then a
    # large translation. Re-evaluate the actual stored relative pose.
    r = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], "f")
    for shift in (np.zeros(3), np.array([256.0, 32.0, -8.0])):
        placed = (r @ p).astype("f")
        placed[:, :, 3] += shift
        other = np.column_stack((r, shift)).astype("f")
        a.update(placed)
        b.update(other[None])
        moved = q.copy()
        moved[:, :3] = q[:, :3] @ r.T
        hit = clearance(a, b, ix, moved, exact_budget=len(q))
        truth = audit(a, b, ix, moved, hit)
        print("common map", shift, "max stored distance change um", 1e6 * abs(exact - truth).max(), "states", hit.state)
        if not shift.any():
            np.testing.assert_allclose(truth, exact, rtol=0, atol=1.0e-18)
    # Probe the two separated endpoints and then the nominal -4 mm lip.
    p = axial([45.0, 45.0, 45.0], 0.0, np.array([-0.006, 0.006, -0.004]))
    ix, q = batch(len(p))
    q[:] = 0
    h = clearance(Compound([pin], 1, p), Compound(parts, 1), ix, q, exact_budget=len(p))
    print("endpoints and lip", h.state, h.lower)
    assert not h.state[:2].any()


def seam(parts, x, t):
    # Neighbours may triangulate a common cut differently. A triangle
    # whose three vertices belong to both solids lies in both convex sets.
    clouds = [set(map(tuple, part.vertices)) for part in parts]
    for i, part in enumerate(parts):
        for face in part.vertices[part.triangles]:
            for j, vertices in enumerate(clouds):
                if j != i and all(tuple(p) in vertices for p in face):
                    p = face.astype(float).mean(0)
                    original, _, _, d2 = source_witness(x, t, p)
                    if d2 > 1.0e-14:
                        return i, j, original, np.sqrt(d2) * 1.0e6
    raise AssertionError("no internal cut found")


def sleeve(parts, x, t):
    pin = prism(regular(8, 0.00491), 0.001)
    source = Piece(x, t, (), ())
    angles = np.repeat([0.0, 2.8125, 22.5], 5)
    p = axial(angles, np.tile([0.0, 80.0e-6, 90.0e-6, 100.0e-6, 120.0e-6], 3))
    ix, q = batch(len(p))
    a, b = Compound([pin], 1, p), Compound(parts, len(p))
    h = clearance(a, b, ix, q, exact_budget=len(p))
    exact = audit(a, b, ix, q, h)
    eye = identity_maps(1)[0]
    reference = np.array([distance(pin, source, m, eye, v[:3], surface=True) for m, v in zip(p, q)])
    outer = Compound([prism(x[:64, :2], 0.003)], 1)
    closed = clearance(a, outer, ix, q, exact_budget=len(p))
    assert np.all(closed.state == 1)
    probe = np.zeros((len(p), 5), "f")
    probe[:, 0] = p[:, 0, 3]
    probe[:, 3] = 0.00491
    ball = b.overlaps(probe, exact_budget=len(probe))
    print("sleeve deg, x um, source/union distance um, middle sphere")
    print(np.column_stack((angles, p[:, 0, 3] * 1.0e6, reference * 1.0e6, exact * 1.0e6, ball.state)))
    print(
        "fill/omit",
        sum((exact == 0) & (reference > 0)),
        sum((exact > 0) & (reference == 0)),
        "hull blocks",
        sum(closed.state == 1),
        "internal seam parts, source face, um",
        seam(parts, x, t),
    )


def held():
    # Frozen skew prism, oblique relative motion, non-orthogonal stored maps.
    rng = np.random.default_rng(20261225)
    pin = prism(
        np.array([[-0.83, -0.17], [-0.35, -0.60], [0.46, -0.59], [0.85, 0.06], [0.29, 0.73], [-0.63, 0.47]]) * 0.001,
        0.00125,
    )
    parts = plate()
    n = 96
    p = axial(rng.uniform(-65.0, 65.0, n), rng.uniform(-0.00032, 0.00032, n))
    p[:, 1, 3] = rng.uniform(-0.0002, 0.0002, n)
    p[:, 0, 2] = rng.uniform(-0.18, 0.18, n)
    p[:, 1, 2] = 0.052
    a, b = Compound([pin], 1, p), Compound(parts, 1)
    ix, q = batch(n)
    q[:, :2] = rng.uniform(-0.00032, 0.00032, (n, 2))
    q[1::3, :3] = 0
    q[:, 3] = rng.uniform(0, 50.0e-6, n)
    raw = clearance(a, b, ix, q)
    exact = audit(a, b, ix, q, raw)
    h = clearance(a, b, ix, q, exact_budget=n)
    distances = np.array([[distance(pin, part, m, identity_maps(1)[0], v[:3]) for part in parts] for m, v in zip(p, q)])
    np.testing.assert_allclose(distances.min(1), exact, rtol=0, atol=1.0e-14)
    assert np.array_equal(h.state, exact <= q[:, 3])
    primal = dual = 0.0
    for i in range(n):
        u = h.point_a[i] - h.point_b[i]
        norm = np.linalg.norm(u)
        primal = max(primal, norm - h.upper[i])
        if h.lower[i] > 0.0:
            u /= norm
            av = pin.vertices.astype(float) @ p[i, :, :3].T + p[i, :, 3]
            support = (av @ u).min() + min(0.0, u @ q[i, :3]) - (parts[h.blocks[i, 1]].vertices.astype(float) @ u).max()
            dual = max(dual, h.lower[i] - support)
    print(
        "held n/hit/intersect/pending/retry",
        n,
        h.state.sum(),
        h.intersect.sum(),
        np.sum(raw.state < 0),
        h.refined.sum(),
        "primal/dual residual",
        primal,
        dual,
        "feature delta",
        abs(distances.min(1) - exact).max(),
    )
    assert primal < 1.0e-14 and dual < 1.0e-10


def time_ms(fn):
    before = perf_counter()
    fn()
    ti.sync()
    return 1.0e3 * (perf_counter() - before)


def profile(parts, n, repeats, all_rows):
    rng = np.random.default_rng(25)
    p = axial(rng.uniform(-25.0, 25.0, n), rng.uniform(-0.00013, 0.00013, n))
    pin = prism(regular(8, 0.00491), 0.001)
    start = perf_counter()
    a = Compound([pin], 1, p)
    b = Compound(parts, 1)
    ti.sync()
    print("pack ms", 1.0e3 * (perf_counter() - start), "bytes", a.payload_bytes + b.payload_bytes)
    ix, q = batch(n)
    print("first stroke ms", time_ms(lambda: clearance(a, b, ix, q)))
    for name in ("far", "critical", "stroke"):
        ix, q = batch(n)
        pose = p.copy()
        if name != "stroke":
            q[:] = 0.0
            pose[:, 2, 3] = 0.0
            if name == "far":
                pose[:, 0, 3] += 0.03
            else:
                near = clearance(Compound([pin], 1, pose), b, ix, q)
                q[:, 3] = near.upper
                q[::3, 3] = 0.0
        a.update(pose)
        jobs = {
            "nearest": lambda: clearance(a, b, ix, q),
            "any": lambda: clearance(a, b, ix, q, decision=True),
            "scan": lambda: clearance(a, b, ix, q, scan=True),
            "retry8": lambda: clearance(a, b, ix, q, exact_budget=8),
            "update": lambda: a.update(pose),
        }

        def frame():
            a.update(pose)
            return clearance(a, b, ix, q)

        jobs["frame"] = frame
        raw = jobs["nearest"]()
        for key in ("nearest", "any", "scan", "retry8"):
            h = jobs[key]()
            known = (h.state != -1) & (raw.state != -1)
            assert np.all(h.state[known] == raw.state[known])
            assert (h.lower <= raw.upper).all() and (raw.lower <= h.upper).all()
            print(
                name,
                key,
                "hit/unknown/refined",
                sum(h.state == 1),
                sum(h.state == -1),
                h.refined.sum(),
                "checks/visited/support",
                h.work[:, :3].sum(0),
                "peak calls p50/99/max",
                np.percentile(h.work[:, 3], [50, 99, 100]),
            )
        sample = rng.choice(n, min(n, 16), replace=False)
        if all_rows:
            sample = np.arange(n)
        truth = audit(a, b, ix[sample], q[sample], clearance(a, b, ix[sample], q[sample]))
        print(name, "audit rows/blocked", len(sample), sum(truth <= q[sample, 3]))
        if all_rows:
            checked = clearance(a, b, ix, q, exact_budget=n)
            assert np.array_equal(checked.state, truth <= q[:, 3])
            print(name, "refined", checked.refined.sum(), "remaining", np.sum(checked.state < 0))
        times = {k: [] for k in jobs}
        for i in range(repeats + 3):
            keys = list(jobs)
            j = i % len(keys)
            for k in keys[j:] + keys[:j]:
                elapsed = time_ms(jobs[k])
                if i >= 3:
                    times[k].append(elapsed)
        for key, ms in times.items():
            tracemalloc.start()
            jobs[key]()
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            print(name, key, "ms", *np.percentile(ms, [50, 99]).round(4), "host peak", peak)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    parser.add_argument("--rows", type=int, default=512)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--audit-all", action="store_true", help="integer replay of every timed input")
    args = parser.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, fast_math=False, offline_cache=False, enable_fallback=False)
    assert ti.cfg.arch == arch
    print(identity(arch), "rows/repeats", args.rows, args.repeat)
    controls()
    held()
    if not args.quick:
        start = perf_counter()
        parts, _, x, t = guide("A")
        print("partition s", perf_counter() - start)
        sleeve(parts, x, t)
        profile(parts, args.rows, args.repeat, args.audit_all)


if __name__ == "__main__":
    main()
