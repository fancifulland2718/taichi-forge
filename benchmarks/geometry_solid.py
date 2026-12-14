"""Compare a source BVH with fully paid and retained occupancy certificates."""

import argparse
from time import perf_counter as now

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._collision.compound import UNKNOWN
from taichi_forge.geometry._collision.solid import Solid, _walk
from taichi_forge.geometry._collision.solid_exact import refine
from taichi_forge.geometry._collision.solid_screen import CertifiedSections

from benchmarks.geometry_acd_cross import seat
from benchmarks.geometry_acd_fit import choose, fit_case
from benchmarks.geometry_compound import guide
from benchmarks.geometry_ray_precision import identity


def _dot(x, y):
    return np.einsum("ij,ij->i", x, y)


def reference(x, t, pose, q):
    """Independent exhaustive distance and solid-angle winding on stored inputs."""
    r = pose[:, :3].astype(float)
    cloud = x.astype(float) @ r.T
    p = q[:, :3].astype(float) - pose[:, 3]
    d2 = np.full(len(p), np.inf)
    winding = np.zeros(len(p))
    for a, b, c in cloud[t]:
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n)
        inside = np.ones(len(p), bool)
        for u, v in ((a, b), (b, c), (c, a)):
            h = v - u
            rel = p - u
            inside &= (rel @ np.cross(n, h)) >= 0.0
            e = rel - np.clip((rel @ h) / (h @ h), 0, 1)[:, None] * h
            d2 = np.minimum(d2, _dot(e, e))
        d2[inside] = np.minimum(d2[inside], ((p[inside] - a) @ n) ** 2)
        u, v, w = a - p, b - p, c - p
        l, m, k = [np.sqrt(_dot(z, z)) for z in (u, v, w)]
        winding += 2 * np.arctan2(_dot(u, np.cross(v, w)), l * m * k + _dot(u, v) * k + _dot(v, w) * l + _dot(w, u) * m)
    return np.sqrt(d2), abs(winding) > 2 * np.pi


def exact(u, q, ids):
    r = np.zeros((len(q), 11))
    refine(u.asset.x, u.asset.t, u.pose, q, ids, r, True)
    return r[ids]


def audit(u, q, *, force=False):
    d, inside = reference(u.asset.x, u.asset.t, u.pose, q)
    r = q[:, 3].astype(float) + q[:, 4]
    truth = inside | (d <= r)
    ids = np.flatnonzero((d < 1.0e-12) | (abs(d - r) < 1.0e-12) | force)
    if len(ids):
        rows = exact(u, q, ids)
        ed = np.sqrt(rows[:, 4:6].mean(1))
        np.testing.assert_allclose(ed, d[ids], rtol=1.0e-12, atol=1.0e-13)
        safe = ed > 1.0e-12
        np.testing.assert_array_equal(inside[ids][safe], rows[safe, 3])
        d[ids], inside[ids], truth[ids] = ed, rows[:, 3], rows[:, 0]
    h = u.nearest(q)
    assert np.all((h.state == UNKNOWN) | (h.state == truth))
    assert np.all((h.membership == UNKNOWN) | (h.membership == inside))
    assert np.all((h.surface_lower2 <= d * d) & (d * d <= h.surface_upper2))
    assert np.all(h.weights >= 0) and np.all(h.weights.sum(1) == 1.0)
    tri = u.asset.x[u.asset.t[h.face]].astype(float) @ u.pose[:, :3].astype(float).T
    recon = np.einsum("ij,ijk->ik", h.weights, tri) + u.pose[:, 3]
    np.testing.assert_allclose(h.point, recon, atol=1.0e-14, rtol=1.0e-14)
    if len(ids):
        assert np.all(h.ambiguous[ids] | (h.face[ids] == rows[:, 6]))
    direct = u.classify(q)
    assert np.all((direct.state == UNKNOWN) | (direct.state == truth))
    if np.any(direct.state == UNKNOWN):
        np.testing.assert_array_equal(u.classify(q, exact_budget=len(q)).state, truth)
    print(
        "source",
        len(q),
        "hits",
        truth.sum(),
        "unknown",
        sum(direct.state == UNKNOWN),
        "witness ambiguity",
        h.ambiguous.sum(),
        "members",
        inside.sum(),
        "reference exact",
        len(ids),
        "mean nodes/leaves decision and nearest",
        np.round([direct.nodes.mean(), direct.leaves.mean(), h.nodes.mean(), h.leaves.mean()], 2),
    )
    return truth, d


def _time(start):
    return (now() - start) * 1e3


def _stats(samples):
    return np.percentile(samples, [50, 99], axis=0).round(4).tolist()


def split(u, q, repeats):
    # Explicit sync points for attribution only. The ordinary methods below
    # take NumPy inputs/outputs and have no extra timing fences.
    arg = ti.ndarray(ti.f32, shape=q.shape)
    out = ti.ndarray(ti.f64, shape=(len(q), 3))
    samples = []
    for i in range(repeats + 1):
        t0 = now()
        arg.from_numpy(q)
        ti.sync()
        t1 = now()
        _walk(
            u._vertices, u.asset._faces, u.asset._leaf, u._boxes, u.pose[:, 3].astype(float), u._extent, arg, out, False
        )
        ti.sync()
        t2 = now()
        d = out.to_numpy()
        samples.append(np.diff([t0, t1, t2, now()]) * 1.0e3)
    np.testing.assert_array_equal(d[:, 0], u.classify(q).state)
    print("separate upload / walk / read ms", _stats(samples[1:]))


def compare(u, builder, result, q, truth, repeats, workers):
    start = now()
    plan = builder.bind(u, result, len(q), workers=workers)
    ti.sync()
    print("bind ms", round(_time(start), 3), "extra device bytes", plan.payload_bytes)
    proxy, token = plan.measure(q)
    base = plan.classify(q, reuse=token)
    local = plan.classify(q, reuse=token, local=True)
    for z in (base, local):
        assert z.used_proxy
        for state in (z.state, z.global_state):
            assert np.all((state == UNKNOWN) | (state == truth))
    print(
        "global clear / hit / review",
        sum(base.global_state == 0),
        sum(base.global_state == 1),
        base.reviewed.sum(),
        "local hits / tests / review",
        local.local_hits.sum(),
        local.local_tests.sum(),
        local.reviewed.sum(),
        "total leaves",
        base.leaves.sum(),
        local.leaves.sum(),
        "unknown",
        sum(base.state == UNKNOWN),
        sum(local.state == UNKNOWN),
    )
    diff = np.flatnonzero((proxy.state != UNKNOWN) & (proxy.state != truth))
    print(
        "proxy", sum(proxy.state == 1), "unresolved", sum(proxy.state == UNKNOWN), "differences", len(diff), diff[:24]
    )
    if len(diff):
        rows = exact(u, q, diff)
        np.testing.assert_array_equal(rows[:, 0], truth[diff])
    samples = []
    for i in range(repeats):
        t0 = now()
        u.classify(q)
        t1 = now()
        u.nearest(q)
        t2 = now()
        plan.classify(q, reuse=token, review_budget=0)
        t3 = now()
        plan.classify(q, reuse=token)
        t4 = now()
        plan.classify(q, reuse=token, local=True)
        t5 = now()
        _, token = plan.measure(q)
        t6 = now()
        plan.classify(q, reuse=token)
        samples.append(np.diff([t0, t1, t2, t3, t4, t5, t6, now()]) * 1.0e3)
    s = np.array(samples)
    print(
        "ms direct / nearest / screen only / reuse / local / proxy / fresh global",
        _stats(np.column_stack((s[:, :6], s[:, 5:].sum(1)))),
    )
    if (base.state == UNKNOWN).any():
        times = []
        for _ in range(min(10, repeats)):
            start = now()
            clean = plan.classify(q, reuse=token, exact_budget=len(q))
            times.append(_time(start))
            np.testing.assert_array_equal(clean.state, truth)
        print("resolved", sum(clean.refined), "full with CPU", len(times), _stats(times))
    split(u, q, repeats)


def run(name, repeats, workers):
    pcs, q, x, t = guide(name)
    start = now()
    asset = Solid(x, t)
    u = asset.place()
    ti.sync()
    print(
        name,
        "rows",
        len(q),
        "source prep ms",
        round(_time(start), 3),
        "device bytes",
        asset.payload_bytes + u.payload_bytes,
    )
    start = now()
    u.classify(q)
    print("first decision ms", round(_time(start), 3))
    start = now()
    u.nearest(q)
    print("first nearest ms", round(_time(start), 3))
    start = now()
    b = CertifiedSections(ti.geometry.SurfaceTopology(len(x), t), x, max_error=35.0e-6)
    spec = seat()[2] if name == "seat" else fit_case(40 if name == "A" else 48)
    r = choose(b, spec, len(pcs), policy="move").result
    assert len(pcs) == len(r.pieces)
    assert all(
        np.array_equal(p.vertices, a.vertices) and np.array_equal(p.triangles, a.triangles)
        for a, p in zip(r.pieces, pcs)
    )
    print("rebuild sections ms", round(_time(start), 3), "bound", max(p.error_bound for p in r.pieces))
    truth, d = audit(u, q)
    compare(u, b, r, q, truth, repeats, workers)
    if name == "seat":
        tiny = q[[0, 13, 1000, 1024, 2090, 2597, 3000, 4099]].copy()
        critical = q[::131].copy()
        critical[:, 3] = d[::131]
        hard = np.tile(critical, (3, 1))
        n = len(critical)
        for a, target in ((hard[:n], 0.0), (hard[-n:], np.inf)):
            a[:, 3] = np.nextafter(a[:, 3], np.float32(target))
        hard = np.vstack((hard, np.pad(x[:8], ((0, 0), (0, 2)))))
        for batch in (tiny, hard):
            truth, _ = audit(u, batch, force=True)
            compare(u, b, r, batch, truth, repeats, workers)


def holdout(seed):
    # An elliptic, rippled aperture with variable wall thickness. No proxy assumptions.
    rng = np.random.default_rng(seed)
    x, t, _ = seat(3, 9, True)
    angle = np.arctan2(x[:, 1], x[:, 0]).astype(float)
    phase = rng.uniform(-np.pi, np.pi)
    x[:, :2] *= (1.0 + 0.024 * np.cos(3 * angle + phase))[:, None] * [1.17, 0.89]
    asset = Solid(x, t, face_order=rng.permutation(len(t)), vertex_map=rng.permutation(len(x)))
    q = np.zeros((192, 5), "f")
    q[:, :3] = rng.uniform([-0.01, -0.01, -0.004], [0.01, 0.01, 0.004], (len(q), 3))
    for scale in (0.125, 1.75):
        pose = np.array([[0.8, -0.6, 0, 0.25], [0.6, 0.8, 0, -0.125], [0, 0, 1, 0.25]], "f")
        pose[:, :3] *= scale
        u = asset.place(pose)
        z = q.copy()
        z[:, :3] = q[:, :3].astype(float) @ pose[:, :3].T + pose[:, 3]
        dist, _ = reference(x, t, pose, z)
        z[::2, 3] = dist[::2]
        z[1::2, 3] = rng.uniform(0.0, 0.0002 * scale, len(z) // 2)
        print("holdout", seed, scale)
        audit(u, z, force=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    p.add_argument("--asset", choices=("A", "B", "seat"), nargs="+", default=["A", "B", "seat"])
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int)
    args = p.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, fast_math=False, offline_cache=False, enable_fallback=False)
    assert ti.cfg.arch == arch
    print(identity(arch), "samples", args.repeats)
    for asset in args.asset:
        run(asset, args.repeats, args.workers)
    if args.seed is not None:
        holdout(args.seed)


if __name__ == "__main__":
    main()
