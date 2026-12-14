"""Independent sampled solid and surface audit in float64. Never used for acceptance."""

from time import perf_counter

import numpy as np
from scipy.spatial import ConvexHull

from benchmarks.geometry_acd_sections import (
    build,
    exterior,
    jaw,
    sleeve,
    throat,
    witnesses,
)


def _sample(tri):
    return np.unique(np.vstack((tri[:, 0], tri.mean(1), (tri[:, 0] + tri[:, 1]) / 2)), axis=0)


def _distance(tri, points):
    """Signed f64 distance via closest surface point and solid angle winding."""
    a, b, c = tri.transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1)[:, None]

    def dot(x, y):
        return np.einsum("...i,...i->...", x, y)

    out = []
    for start in range(0, len(points), 128):
        q = points[start : start + 128, None, :]
        inside = np.ones((len(q), len(a)), bool)
        d2 = np.full(inside.shape, np.inf)
        for u, v in ((a, b), (b, c), (c, a)):
            h = v - u
            p = q - u
            inside &= dot(p, np.cross(n, h)) >= 0
            s = np.clip(dot(p, h) / dot(h, h), 0, 1)
            r = p - s[:, :, None] * h
            d2 = np.minimum(d2, dot(r, r))
        d = np.sqrt(np.where(inside, dot(q - a, n) ** 2, d2).min(axis=1))
        u, v, w = a - q, b - q, c - q
        la, lb, lc = [np.linalg.norm(row, axis=2) for row in (u, v, w)]
        omega = np.arctan2(dot(u, np.cross(v, w)), la * lb * lc + dot(u, v) * lc + dot(v, w) * la + dot(w, u) * lb)
        out.extend(np.where(abs(omega.sum(1)) > np.pi, -d, d))
    return np.array(out)


def _moments(tri):
    a, b, c = tri.transpose(1, 0, 2)
    vol = (a * np.cross(b, c)).sum(1) / 6
    s = tri.sum(1)
    center = vol @ s / (4 * vol.sum())
    raw = np.einsum("i,ij,ik->jk", vol, s, s) + np.einsum("i,iaj,iak->jk", vol, tri, tri)
    second = raw / 20 - vol.sum() * np.outer(center, center)
    return vol.sum(), center, np.eye(3) * np.trace(second) - second


def audit(x, t, pieces):
    src = x.astype(float)[t]
    dst = exterior(pieces)
    v, c, j = _moments(src)
    w, d, k = _moments(dst)
    print(
        "V mm3",
        v * 1e9,
        w * 1e9,
        "relative mass",
        w / v - 1,
        "COM um",
        np.linalg.norm(d - c) * 1e6,
        "relative inertia",
        np.linalg.norm(j - k) / np.linalg.norm(j),
    )
    for a, b in [(src, dst), (dst, src)]:
        dist = _distance(b, _sample(a)) * 1.0e6
        print("samples", len(dist), "outside um", dist.max(initial=0.0), "surface um", abs(dist).max())
    if len(t) == 640:
        print("witness signed um", _distance(dst, witnesses()) * 1e6)
        for off, slope in [(0, 0), (40.0e-6, 0), (0, 0.015)]:
            print("axis", off, slope, "radii um", [throat(row, off, slope) * 1.0e6 for row in (src, dst)])


def hull_report(x, t, parts):
    # Sampled disproof also works with overlapping external hulls and
    # does not treat their interior seams as part of the outer surface.
    src = x.astype(float)[t]
    q = _sample(src)
    gap = np.full(len(q), np.inf)
    points = []
    radii = []
    for p in parts:
        y = np.asarray(p, float)
        hull = ConvexHull(y)
        tri = y[hull.simplices]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        flip = (n * hull.equations[:, :3]).sum(1) < 0
        tri[flip] = tri[flip, ::-1]
        gap = np.minimum(gap, _distance(tri, q))
        points.append(_sample(tri))
        radii.append(throat(tri))
    back = _distance(src, np.vstack(points))
    print(
        "hulls",
        len(parts),
        "miss um",
        gap.max(initial=0.0) * 1.0e6,
        "fill um",
        back.max(initial=0.0) * 1.0e6,
        "axis um",
        min(radii) * 1.0e6,
    )


def external(profile):
    """Run one opt-in search. Native search can take minutes on a tight budget."""
    from importlib.metadata import version

    import coacd

    if version("coacd") != "1.0.14":
        raise RuntimeError("the comparison uses coacd==1.0.14")
    x, t = sleeve()
    scale = 0.02
    threshold, resolution, nodes, iterations, depth = {
        "physical": (35.0e-6 / scale, 2000, 20, 100, 3),
        "limited": (35.0e-6 / scale, 1000, 6, 12, 2),
        "count": (0.009, 1000, 3, 3, 1),
        "loose": (0.02, 1000, 6, 12, 2),
    }[profile]
    coacd.set_log_level("error")
    start = perf_counter()
    parts = coacd.run_coacd(
        coacd.Mesh(x.astype(float) / scale, t),
        threshold=threshold,
        max_convex_hull=32,
        preprocess_mode="off",
        resolution=resolution,
        mcts_nodes=nodes,
        mcts_iterations=iterations,
        mcts_max_depth=depth,
        merge=True,
        decimate=False,
        seed=0,
        real_metric=True,
    )
    print("CoACD", profile, "seconds", perf_counter() - start, flush=True)
    if not parts:
        raise ValueError("empty CoACD result")
    hull_report(x, t, [(v * scale).astype(np.float32) for v, _ in parts])


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--coacd", choices=["physical", "limited", "count", "loose"])
    args = ap.parse_args()
    if args.coacd:
        external(args.coacd)
        return
    for data, limit in [(sleeve(), 32), (jaw(16, True), 10)]:
        x, t = data
        result = build(x, t, pieces=limit)
        audit(x, t, result.pieces)
        if len(t) == 640:
            start = perf_counter()
            hull = ConvexHull(x)
            print("single hull ms", 1e3 * (perf_counter() - start))
            hull_report(x, t, [x[hull.vertices]])
        for mode in ("prism", "cost"):
            start = perf_counter()
            r = build(x, t, strategy=mode, pieces=limit)
            print(mode, r.reason, r.nodes, 1e3 * (perf_counter() - start))


if __name__ == "__main__":
    main()
