"""Self-contained collision proxy checks, dimensions in mm."""

import json
import sys
import tracemalloc
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.features.surface_moments import inertia, integrate
from taichi_forge.geometry._processing.simplify import Simplifier, audit
from taichi_forge.geometry._collision.solid import Solid
from taichi_forge.geometry._collision.sweep import sweep

from benchmarks.geometry_ray_precision import identity


def bands(rings):
    n = len(rings[0])
    t = []
    for k in range(len(rings)):
        for i in range(n):
            a, b = k * n + i, k * n + (i + 1) % n
            c, d = (b + n) % (len(rings) * n), (a + n) % (len(rings) * n)
            t.extend(((a, b, c), (a, c, d)))
    return np.vstack(rings).astype("f"), np.array(t, "i")


def plate(n=16, refine=True):
    angle = np.arange(n) * 2 * np.pi / n
    inner = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    outer = inner / np.max(abs(inner), axis=1)[:, None] * 50
    outer[np.isclose(abs(outer), 50)] = np.sign(outer[np.isclose(abs(outer), 50)]) * 50
    x, t = bands(
        [
            np.column_stack((xy, np.full(n, z)))
            for xy, z in ((inner, -2), (outer, -2), (outer, 2), (inner, 2))
        ]
    )
    if not refine:
        return x, t
    # Subdivide only the caps so rounding cannot perturb a tilted wall.
    cap = np.ptp(x[t, 2], axis=1) == 0
    ids = np.arange(len(x), len(x) + sum(cap), dtype="i")
    return np.vstack((x, x[t[cap]].mean(1))), np.vstack(
        [t[~cap]]
        + [np.column_stack((t[cap, i], t[cap, (i + 1) % 3], ids)) for i in range(3)]
    )


def flange(n=24):
    angle = np.arange(n) * 2 * np.pi / n
    xy = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    profile = [
        (1, -2),
        (5, -2),
        (5.3, -1),
        (5.4, 0),
        (5.3, 1),
        (5, 2),
        (1.06, 2),
        (1.06, 2.5),
        (1, 2.5),
    ]
    return bands([np.column_stack((xy * r, np.full(n, z))) for r, z in profile])


def clearance(x, t, center, radius):
    """Extruded plate, axis inside the convex through-hole.

    Project each vertical wall onto the end plane. For a flat-ended
    cylinder the closest segment determines clearance throughout overlap.
    """
    tri = x[t].astype(float)
    walls = tri[np.ptp(tri[:, :, 2], axis=1) > 0, :, :2]
    a, b = walls.reshape(-1, 2), np.roll(walls, 1, axis=1).reshape(-1, 2)
    ab = b - a
    den = np.sum(ab**2, axis=1)
    u = np.clip(np.sum(ab * (center - a), axis=1) / np.where(den, den, 1), 0, 1)
    return np.linalg.norm(a + u[:, None] * ab - center, axis=1).min() - radius


def properties(x, t):
    m = integrate(ti.geometry.SurfaceTopology(len(x), t), x)
    center, cov = m.central()
    return m.volume, center, inertia(cov)


def compare(source, trial):
    def sample(a, b):
        x, t = a
        v = x[t].astype(float)
        samples = np.vstack(
            [
                x,
                v.mean(1),
                (v[:, 0] + v[:, 1]) / 2,
                (v[:, 1] + v[:, 2]) / 2,
                (v[:, 2] + v[:, 0]) / 2,
            ]
        )
        q = np.unique(samples.astype("f"), axis=0)
        # The nearest queries use rounded sample locations. Include the
        # displacement from the intended point in each distance interval.
        error = np.max(
            np.linalg.norm(samples - samples.astype("f"), axis=1)
        ) + 32 * np.finfo(float).eps * np.max(abs(v))
        rows = np.column_stack((q, np.zeros((len(q), 2), "f")))
        h = Solid(*b).place().nearest(rows, exact_budget=len(q))
        known = h.membership >= 0
        return dict(
            samples=len(q),
            unknown=int(sum(~known)),
            retries=int(sum(h.refined)),
            max_lower=max(0.0, float(np.sqrt(h.surface_lower2[known].max()) - error)),
            max_upper=float(np.sqrt(h.surface_upper2[known].max()) + error),
            outside=int(sum((h.membership == 0) & (h.surface_lower2 > error**2))),
        )

    vol, c, j = properties(*source)
    other, d, k = properties(*trial)
    return dict(
        status=audit(*source, *trial),
        source_to_trial=sample(source, trial),
        trial_to_source=sample(trial, source),
        bbox=float(
            max(
                np.max(abs(op(source[0], axis=0) - op(trial[0], axis=0)))
                for op in (np.min, np.max)
            )
        ),
        volume_delta=other - vol,
        centroid_delta=float(np.linalg.norm(c - d)),
        relative_inertia=float(np.linalg.norm(k - j) / np.linalg.norm(j)),
    )


def check_pin(x, t):
    # Independent flat end and rounded nose tests. The nose center travels
    # from z=-5 to z=5. Contact with the lower rim precedes cap crossing.
    mesh = Solid(x, t).place()
    q = np.array(
        [
            [offset, 0, -5, offset, 0, 5, r, 0]
            for offset, r in (
                (0, 0.95),
                (0, 0.99),
                (0.05, 0.95),
                (0.02, 0.95),
                (0, 0.9),
            )
        ],
        "f",
    )
    h = sweep(mesh, q, steps=36, exact_budget=len(q))
    gaps = np.array([clearance(x, t, row[:2], float(row[6])) for row in q])
    hit = gaps <= 0
    r = q[:, 6].astype(float)
    first = np.where(
        hit, (3 - np.sqrt(np.maximum(0, r * r - (gaps + r) ** 2))) / 10, 1.0
    )
    assert np.array_equal(h.state, hit.astype(int))
    assert np.all((h.lower <= first + 1e-14) & (h.upper >= first - 1e-14))
    return dict(
        gaps=gaps.tolist(),
        flat_first=np.where(hit, 0.3, 1.0).tolist(),
        sphere_first=h.upper.tolist(),
        state=h.state.tolist(),
        retry=int(h.refined.sum()),
    )


def timed(func):
    start = perf_counter()
    result = func()
    ti.sync()
    return result, (perf_counter() - start) * 1000


def profile(x, t, queries, target, mode="planar", reps=24):
    def build():
        b = Simplifier(x, t)
        return b, b.build(target, mode=mode)

    (b, r), cold = timed(build)
    if r.status != "exact":
        raise ValueError(r.status)
    tracemalloc.start()
    build()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    start = perf_counter()
    for _ in range(1000):
        assert b.build(target, mode=mode) is r
    reuse = (perf_counter() - start) * 1000
    meshes = []
    builds = []
    sizes = []
    for s in (r.source, r.mesh):
        m, cost = timed(lambda: Solid(s.x, s.t).place())
        meshes.append(m)
        builds.append(cost)
        sizes.append(m.asset.payload_bytes)

    def run(i):
        return meshes[i].nearest(queries, exact_budget=len(queries))

    a, h = run(0), run(1)
    assert (a.state >= 0).all() and np.array_equal(a.state, h.state)
    assert (a.membership >= 0).all() and np.array_equal(a.membership, h.membership)
    assert (a.surface_lower2 <= h.surface_upper2).all() and (
        h.surface_lower2 <= a.surface_upper2
    ).all()

    def lookup(hit):
        return [r.resolve(int(j), w) for j, w in zip(hit.face, hit.weights)]

    rows = lookup(h)
    assert all(rows)

    def with_sources():
        return lookup(run(1))

    timings = {k: [] for k in ("original", "proxy", "proxy_and_source")}
    funcs = [lambda: run(0), lambda: run(1), with_sources]
    for j in range(reps):
        for k in np.roll(np.arange(3), j % 3):
            _, dt = timed(funcs[k])
            timings[list(timings)[k]].append(dt)
    return dict(
        faces=[len(t), len(r.mesh.t)],
        mode=mode,
        cold_ms=cold,
        hit_us=reuse,
        host_peak=peak,
        bvh_build_ms=builds,
        asset_bytes=sizes,
        batch=len(queries),
        reps=reps,
        ambiguous=sum(len(row) > 1 for row in rows),
        leaves=[int(a.leaves.sum()), int(h.leaves.sum())],
        retry=[int(a.refined.sum()), int(h.refined.sum())],
        ms={k: np.percentile(v, [50, 99]).tolist() for k, v in timings.items()},
    )


def main():
    arch = getattr(ti, sys.argv[1])
    ti.init(arch=arch, enable_fallback=False, fast_math=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    src = plate()
    b = Simplifier(*src)
    r = b.build(32)
    assert r.status == "exact"
    proxy = r.mesh.x, r.mesh.t
    bad = plate(8, False)
    for label, mesh in (("source", src), ("planar", proxy), ("injected", bad)):
        print(label, len(mesh[1]), json.dumps(check_pin(*mesh)))
    assert audit(*src, *bad) == "coverage"
    print("octagon", json.dumps(compare(src, bad)))
    print("planar", json.dumps(compare(src, proxy)))
    curved = flange()
    c = Simplifier(*curved)
    for mode in ("planar", "quadric"):
        s = c.build(240, mode=mode)
        print("flange", mode, len(curved[1]), len(s.trial.t), s.status)
        if s.status == "coverage":
            print("curved trial", json.dumps(compare(curved, (s.trial.x, s.trial.t))))
            assert s.mesh is s.source
    rng = np.random.default_rng(28)
    q = np.zeros((32, 5), "f")
    q[:, :2] = rng.uniform(-0.4, 0.4, (32, 2))
    q[:, 2] = rng.uniform(-1.8, 1.8, 32)
    q[:, 3] = 0.75
    for mode, target in [("planar", 192), ("quadric", 192), ("planar", 32)]:
        print("profile", json.dumps(profile(*src, q, target, mode)))


if __name__ == "__main__":
    main()
