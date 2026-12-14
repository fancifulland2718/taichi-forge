"""Reproducible occupied-set and witness controls, in metres."""

import argparse
from dataclasses import replace
from itertools import combinations
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._processing.acd import Piece
from taichi_forge.geometry._collision.compound import UNKNOWN, Compound, _pack
from taichi_forge.geometry._collision.compound_exact import refine, source_witness

from benchmarks.geometry_acd_cross import build, seat, shifted
from benchmarks.geometry_acd_cross_projection import sample
from benchmarks.geometry_acd_fit import fit_case, spans
from benchmarks.geometry_convex_partition import host_distance
from benchmarks.geometry_ray_precision import identity


def controls():
    x, q, r = sample()
    probes = np.array(
        [[*q, r, 0], [0.00020799999765586108, -5.3000225307187065e-05, 0.006687125191092491, 0.007021522149443626, 0]],
        "f",
    )
    faces = np.array([[1, 3, 0], [2, 0, 3], [2, 1, 0], [2, 3, 1]], "i")
    part = Piece(x, faces, (), ())
    bodies = Compound([part], 2)
    hit = bodies.nearest(probes)
    assert np.all(hit.state == 1) and np.all(bodies.overlaps(probes).state == 1)
    for i, row in enumerate(probes):
        q, r = row[:3], float(row[3])
        heights = []
        for f in faces[:2]:
            a, b, c = x[f].astype(float)
            n = np.cross(b - a, c - a)
            n /= np.linalg.norm(n)
            k = np.float32(-n @ a)
            axis = n.astype("f")
            heights.append((np.sum(axis * q) + k) / np.sqrt(np.sum(axis * axis)))
        edge = np.inf
        for a, b in combinations(x.astype(float), 2):
            v = b - a
            w = np.clip((q - a) @ v / (v @ v), 0, 1)
            edge = min(edge, np.linalg.norm(q - a - w * v))
        face, _, _, d2 = source_witness(x, faces, q)
        assert hit.lower2[i] <= d2 <= hit.upper2[i] and edge > r > np.sqrt(d2)
        print(
            "packed heights um",
            np.array(heights, float) * 1e6,
            "nearest face",
            faces[face],
            "gap / edge gap um",
            (np.sqrt(d2) - r) * 1e6,
            (edge - r) * 1e6,
        )


def guide(name):
    if name == "seat":
        x, t, spec = seat()
        limit, radius = 36, 0.00465
    else:
        x, t = shifted()
        spec = fit_case(40 if name == "A" else 48)
        limit, radius = (32 if name == "A" else 64), 0.00495
    choice = build(x, t, spec, limit)
    assert choice.status == "accepted", choice.reason
    result = choice.result
    # Shift the pin towards a tight radial support, retaining the original
    # stop centers and the central axial sweep.
    tri = spans(result)[:, :, :2].astype(float)
    e = np.roll(tri, -1, axis=1) - tri
    den = (e * e).sum(2)
    s = np.divide(-(e * tri).sum(2), den, out=np.zeros_like(den), where=den > 0)
    p = (tri + e * np.clip(s, 0, 1)[:, :, None]).reshape(-1, 2)
    radial = p[np.argmin(np.linalg.norm(p, axis=1))]
    q = np.zeros((2049, 5))
    q[:, 2] = np.linspace(-0.008, 0.008, len(q))
    pin = q.copy()
    pin[:, :2] = radial * (spec.clear[0].radius - radius) / np.linalg.norm(radial)
    pin[:, 3], q[:, 3] = radius, spec.stops[0].radius
    stops = [[*s.origin, 0.0005, 0] for s in spec.stops[1:]]
    return result.pieces, np.vstack((pin, q, stops)).astype("f"), x, t


def reference(parts, q, pose):
    cloud = [replace(p, vertices=p.vertices.astype(float) @ pose[:, :3].T) for p in parts]
    return host_distance(cloud, q[:, :3].astype(float) - pose[:, 3])


def exact(parts, q, poses):
    rows = np.empty((len(q), 18))
    refine(*_pack(parts), poses, q, np.arange(len(q)), rows)
    return rows[:, 3:5].mean(1), rows[:, 0], rows[:, 5].astype(int)


def audit(parts, q, poses, h, d2, truth):
    assert np.all((h.state == UNKNOWN) | (h.state == truth))
    if not hasattr(h, "weights"):
        return
    assert np.all((h.lower2 <= d2) & (d2 <= h.upper2))
    surface = h.triangle >= 0
    assert np.all(h.weights[surface] >= 0)
    assert np.all(h.weights[surface].sum(1) == 1)
    np.testing.assert_array_equal(q[~surface, :3], h.point[~surface])
    for i, pose in enumerate(poses.astype(float)):
        for j, p in enumerate(parts):
            ids = np.flatnonzero(surface & (h.instance == i) & (h.part == j))
            if not len(ids):
                continue
            x = p.vertices.astype(float) @ pose[:, :3].T
            tri = x[p.triangles[h.triangle[ids]]]
            y = np.einsum("ij,ijk->ik", h.weights[ids], tri)
            delta = q[ids, :3].astype(float) - pose[:, 3] - y
            residual = np.maximum(0.0, np.einsum("ij,ikj->ik", delta, x[None] - y[:, None]).max(1))
            m = max(abs(x).max(), abs(delta).max())
            np.testing.assert_allclose(y + pose[:, 3], h.point[ids], rtol=2e-15, atol=1e-14 * m)
            np.testing.assert_allclose(h.residual[ids], residual, rtol=0, atol=1e-13 * m * m)


def held_out(seed):
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(seed)
    parts = []
    for i in range(13):
        v = (rng.normal(size=(16, 3)) * [0.4, 0.1, 2.0 ** (-i - 4)] + rng.uniform(-1, 1, 3)).astype("f")
        hull = ConvexHull(v)
        keep, inv = np.unique(hull.simplices, return_inverse=True)
        x, t = v[keep], inv.reshape(-1, 3)
        for f, n in zip(t, hull.equations):
            a, b, c = x[f].astype(float)
            if np.cross(b - a, c - a) @ n[:3] < 0:
                f[1], f[2] = f[2], f[1]
        parts.append(Piece(x, t, (), ()))
    poses = np.zeros((3, 3, 4), "f")
    poses[:, :, :3] = Rotation.random(3, random_state=rng).as_matrix()
    poses[:, :, 3] = [[0, 0, 0], [1, 0, -0.7], [2048, -8192, 128]]
    q = np.zeros((384, 5), "f")
    q[:, :3] = rng.uniform(-2, 2, (len(q), 3)) + poses[np.arange(len(q)) % 3, :, 3]
    d = np.min([reference(parts, q, p) for p in poses], axis=0)
    q[:, 3] = d
    q[1::3, 3] = np.nextafter(q[1::3, 3], np.float32(0))
    q[2::3, 3] = np.nextafter(q[2::3, 3], np.float32(np.inf))
    d2, truth, winner = exact(parts, q, poses)
    np.testing.assert_allclose(d, np.sqrt(d2), rtol=1e-12, atol=1e-14)
    print("holdout", seed, len(q), "CPU reference max difference", abs(d - np.sqrt(d2)).max())
    for workers in (1, 8):
        u = Compound(parts, len(q), poses, workers=workers)
        h = u.nearest(q)
        for result in (h, u.nearest(q, scan=True), u.overlaps(q)):
            audit(parts, q, poses, result, d2, truth)
            if hasattr(result, "part"):
                chosen = result.instance * len(parts) + result.part
                assert np.all(result.ambiguous | (chosen == winner))
        z = u.nearest(q, exact_budget=len(q))
        assert np.array_equal(z.state, truth)
        print("workers", workers, "pending", z.refined.sum(), "support", h.residual.max(), "blocks", h.visited.mean())


def profile(parts, q, workers, repeats, hard=False):
    pose = np.eye(3, 4, dtype="f")[None]
    if hard:
        d2, truth, _ = exact(parts, q, pose)
    else:
        d = reference(parts, q, pose[0])
        d2 = d * d
        truth = d <= q[:, 3].astype(float) + q[:, 4]
    start = perf_counter()
    u = Compound(parts, len(q), workers=workers)
    ti.sync()
    prep = (perf_counter() - start) * 1e3
    print("batch", len(q), "workers", workers, "payload", u.payload_bytes, "prep ms", round(prep, 4))
    methods = dict(bounded=u.nearest, scan=lambda rows: u.nearest(rows, scan=True), any_hit=u.overlaps)
    if hard:
        methods["with_cpu"] = lambda rows: u.nearest(rows, exact_budget=len(rows))
    samples = {key: [] for key in methods}
    for step in range(repeats + 1):
        for key, call in methods.items():
            start = perf_counter()
            h = call(q)
            samples[key].append((perf_counter() - start) * 1e3)
            if not step:
                if key == "with_cpu":
                    assert np.array_equal(h.state, truth)
                else:
                    audit(parts, q, pose, h, d2, truth)
                print(
                    key,
                    "blocks / projections",
                    round(h.visited.mean(), 2),
                    round(h.projected.mean(), 2),
                    "unknown / refined",
                    sum(h.state == UNKNOWN),
                    sum(h.refined),
                )
    for key, times in samples.items():
        print(key, "first / hot p50 p99 ms", round(times[0], 4), np.percentile(times[1:], [50, 99]).round(4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    parser.add_argument("--asset", choices=("A", "B", "seat"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=60)
    args = parser.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, enable_fallback=False, offline_cache=False, fast_math=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    controls()
    if args.seed is not None:
        held_out(args.seed)
    if args.asset:
        parts, q, x, t = guide(args.asset)
        profile(parts, q, args.workers, args.repeats)
        profile(parts, q[:8], args.workers, args.repeats)
        sample_rows = q[::67].copy()
        sample_rows[:, 3] = reference(parts, sample_rows, np.eye(3, 4))
        hard = np.tile(sample_rows, (3, 1))
        n = len(sample_rows)
        hard[:n, 3] = np.nextafter(hard[:n, 3], np.float32(0))
        hard[-n:, 3] = np.nextafter(hard[-n:, 3], np.float32(np.inf))
        profile(parts, hard, args.workers, args.repeats, True)
        for row in [q[0], q[len(q) // 2]]:
            print("source face / weights / normal / squared distance", source_witness(x, t, row[:3]))


if __name__ == "__main__":
    main()
