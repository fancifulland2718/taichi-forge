"""Independent checks and synchronized timings for static convex contact regions.

Run from the source root, e.g. python -m benchmarks.geometry_contact_patch cpu.
SciPy is used only by this offline reference.
"""

import argparse
import tracemalloc
from time import perf_counter

import numpy as np
import taichi_forge as ti
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from taichi_forge.geometry._processing.acd import Piece
from taichi_forge.geometry._collision.compound import Compound
from taichi_forge.geometry._collision.compound_exact import source_witness
from taichi_forge.geometry._collision.contact_patch import contact_regions
from taichi_forge.geometry._collision.convex_pairs import clearance

from benchmarks.geometry_compound import guide
from benchmarks.geometry_convex_pairs import (
    axial,
    identity_maps,
    plate,
    prism,
    regular,
    square,
)
from benchmarks.geometry_pair_reference import distance
from benchmarks.geometry_ray_precision import identity


def box(x, y, z):
    return prism(np.array([[-x, -y], [x, -y], [x, y], [-x, y]]), z)


def world(piece, p):
    return piece.vertices.astype(float) @ p[:, :3].T + p[:, 3]


def pairs(n):
    return np.column_stack([np.zeros(n, "i"), np.arange(n)])


def minkowski(x, y, patch):
    # The origin lies inside A-B. Its nearest facet plane also bounds
    # the largest centered ball. Check the reported ray on *all* facets.
    h = ConvexHull((x[:, None] - y).reshape(-1, 3)).equations
    ref = -h[:, 3].max()
    assert ref > 0 and abs(patch.depth - ref) < 2.0e-11
    moved = h[:, :3] @ patch.translation
    residual = np.max(moved[None, :] * np.array([[0.999999], [1.0], [1.000001]]) + h[:, 3], axis=1)
    assert residual[0] < 0 < residual[2] and abs(residual[1]) < 2.0e-11
    assert np.max(h[:, :3] @ patch.normal) > 1.0 - 1.0e-10
    return abs(patch.depth - ref)


def spatial():
    # Independent random rotations and offsets. Both boxes enclose a
    # neighborhood of the origin, so every row needs a depth.
    rng = np.random.default_rng(57293)
    n = 96
    p, q = identity_maps(n), identity_maps(n)
    for m in p, q:
        m[:, :, :3] = Rotation.random(n, random_state=rng).as_matrix()
        m[:, :, 3] = rng.uniform(-0.12, 0.12, (n, 3))
    a, b = box(1, 0.45, 0.31), box(0.9, 0.38, 0.28)
    idx = np.repeat(np.arange(n)[:, None], 2, axis=1)
    _, rows = contact_regions(Compound([a], 1, p), Compound([b], 1, q), idx, patch_budget=n)
    errors = []
    crosses = 0
    for i, row in enumerate(rows):
        (patch,) = row.patches
        x, y = world(a, p[i]), world(b, q[i])
        errors.append(minkowski(x, y, patch))
        crosses += len(patch.a.support) == len(patch.b.support) == 2
        for vertices, piece, feature in ((x, a, patch.a), (y, b, patch.b)):
            tri = vertices[piece.triangles[feature.triangles]]
            anchors = np.einsum("ij,ijk->ik", feature.weights, tri)
            np.testing.assert_allclose(anchors, feature.world, atol=2.0e-14, rtol=0)
        np.testing.assert_allclose(patch.b.world + patch.translation, patch.a.world, atol=2.0e-14, rtol=0)
    assert crosses > 0
    print("spatial rows, edge-edge, max depth error", n, crosses, max(errors))
    # A triangular prism meeting the base along its lower ridge.
    wedge = prism(np.array([[-1, -1], [1, -1], [1, 1]]), 0.875)
    m = identity_maps(1)
    m[0, :, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    m[0, 2, 3] = 1.875
    base = box(2, 2, 1)
    _, rows = contact_regions(Compound([base], 1), Compound([wedge], 1, m), [[0, 0]], patch_budget=1)
    (patch,) = rows[0].patches
    minkowski(base.vertices.astype(float), world(wedge, m[0]), patch)
    assert patch.depth == 0.125 and len(patch.gaps) == 2


def planar_reference(a, b):
    # Independent 2D intersection from contained corners and segment pairs.
    points = []
    for x, y in ((a, b), (b, a)):
        h = ConvexHull(y).equations
        points.extend(x[(x @ h[:, :2].T + h[:, 2]).max(1) <= 1.0e-13])
    for p, u in zip(a, np.roll(a, -1, axis=0) - a):
        for q, v in zip(b, np.roll(b, -1, axis=0) - b):
            m = np.column_stack([u, -v])
            if abs(np.linalg.det(m)) > 1.0e-14:
                t, s = np.linalg.solve(m, q - p)
                if 0 < t < 1 and 0 < s < 1:
                    points.append(p + t * u)
    return np.array(points)[ConvexHull(points).vertices]


def moments(v):
    w = np.roll(v, -1, axis=0)
    c = v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0]
    assert c.sum() > 0
    return c.sum() / 2, c @ (w + v) / (3 * c.sum())


def support(a, b):
    # Extrema of h_A-h_B occur at a fan boundary or parallel to a
    # difference of extreme points. Include both signs.
    dirs = []
    for x in a, b:
        e = np.roll(x, 1, axis=0) - x
        dirs.extend(np.column_stack([e[:, 1], -e[:, 0]]))
    dirs.extend((a[:, None] - b).reshape(-1, 2))
    d = np.array(dirs)
    d = d[np.linalg.norm(d, axis=1) > 0]
    d /= np.linalg.norm(d, axis=1)[:, None]
    d = np.vstack([d, -d])
    err = (a @ d.T).max(0) - (b @ d.T).max(0)
    return np.maximum([err.max(), -err.min()], 0)


def planar():
    a, b = box(0.91, 0.75, 1), box(0.75, 0.75, 1)
    n = 64
    p = axial(np.linspace(0.125, 89.7, n), np.linspace(-0.56, 0.8, n), 1.995)
    p[:, 1, 3] = np.linspace(0.33, -0.14, n)
    _, rows = contact_regions(Compound([a], 1), Compound([b], 1, p), pairs(n), patch_budget=n)
    errs = []
    for m, row in zip(p, rows):
        (patch,) = row.patches
        xy = patch.a.world[:, :2]
        ref = planar_reference(a.vertices[:4, :2].astype(float), world(b, m)[:4, :2])
        assert len(xy) == len(ref)
        area, center = moments(xy)
        expected, c = moments(ref)
        errs.append(
            [
                abs(area - expected),
                np.linalg.norm(center - c),
                *support(xy, ref),
                np.linalg.norm(xy[:, None] - ref, axis=2).min(1).max(),
            ]
        )
    print("planar rows, max area/centroid/over/under/corners", n, np.max(errs, axis=0))
    assert np.max(errs) < 1.0e-12


def pressure():
    a, b = box(5, 5, 5), box(0.75, 0.75, 0.75)
    angles = np.array([0.0, 30.0, 45.0, 47.0])
    p = axial(angles, 0, 5.745)
    _, rows = contact_regions(Compound([a], 1), Compound([b], 1, p), pairs(len(p)), patch_budget=len(p))
    for angle, m, row in zip(angles, p, rows):
        xy = row.patches[0].a.world[:, :2]
        ref = world(b, m)[:4, :2]
        u = ref.max(0)
        diamond = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]]) * u
        print("angle, midpoint excess/deficit mm, clipped", angle, support(diamond, ref), support(xy, ref))
        if angle == 30:
            loads = np.array([[0, 0], [0.94, 0], [0.247, 0.922]])
            for name, points in [("actual", ref), ("midpoints", diamond), ("clipped", xy)]:
                h = ConvexHull(points).equations
                feasible = (loads @ h[:, :2].T + h[:, 2]).max(1) <= 0
                print("nonnegative pressure", name, feasible)
                assert feasible.tolist() == ([True, True, False] if name == "midpoints" else [True, False, True])


def seams():
    # An internal cut is exposed by separating one tile, even though
    # its neighbor covers it. A compound MTD cannot use this local exit.
    tile = box(1, 1, 1)
    parts = [Piece((tile.vertices + [i, 0, 0]).astype("f"), tile.triangles, (), ()) for i in (-1, 1)]
    probe = box(0.25, 0.25, 0.25)
    _, rows = contact_regions(Compound(parts, 1), Compound([probe], 1), [[0, 0]], patch_budget=1)
    l, r = rows[0].patches
    assert np.array_equal(l.normal, -r.normal) and l.depth == r.depth == 0.25
    assert (l.a.world[:, 0] == 0).all()
    print("internal seam local opposing translations", l.translation, r.translation)
    parts, _, x, t = guide("A")
    pin = prism(regular(8, 0.00491), 0.001)
    src = Piece(x.astype("f"), t, (), ())
    p = axial(np.array([0.0]), 0.00009, 0)
    h, rows = contact_regions(Compound([pin], 1, p), Compound(parts, 1), [[0, 0]], patch_budget=1, distance_budget=1)
    reach = p[0].copy()
    reach[2, 3] = -0.006
    gap = distance(pin, src, reach, identity_maps(1)[0], np.array([0.0, 0.0, 0.012]), surface=True)
    assert h.intersect[0] and rows[0].patches and gap > 0
    print(
        "source sweep gap um, proxy blocks and nearest source distances um",
        1e6 * gap,
        [
            (v.b.block, [1e6 * np.sqrt(source_witness(src.vertices, t, w)[3]) for w in v.b.world])
            for v in rows[0].patches
        ],
    )


def timed(fn, reps):
    r = []
    for _ in range(reps + 2):
        ti.sync()
        t = perf_counter()
        fn()
        ti.sync()
        r.append(1.0e3 * (perf_counter() - t))
    return np.percentile(r[2:], [50, 99])


def measure(reps):
    for name, pin, parts, p in [
        ("pad", box(0.00075, 0.00075, 0.00075), [box(0.005, 0.005, 0.005)], axial(np.array([30.0]), 0, 0.005745)),
        ("slot", square(), plate(), axial(np.arange(32) * 2.8125, np.tile([0, 0.00015], 16), 0)),
    ]:
        n = len(p)
        ix = pairs(n)[:, ::-1].copy()
        q = np.zeros((n, 4), "f")

        def build():
            return Compound([pin], 1, p), Compound(parts, 1)

        a, b = build()

        def check():
            return contact_regions(a, b, ix, patch_budget=n, distance_budget=n)

        raw = clearance(a, b, ix, q)
        h, rows = check()
        assert all(r.status in ("separated", "contact") for r in rows)
        assert np.array_equal(h.intersect, [bool(r.patches) for r in rows])
        tracemalloc.start()
        snapshot = check()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        del snapshot
        print(
            name,
            "rows, visited, raw pending, retries, SAT candidates, patches, unresolved distance, bytes device/host peak",
            n,
            raw.work[:, 1].sum(),
            sum(raw.state < 0),
            sum(h.refined),
            sum(r.candidates for r in rows),
            sum(len(r.patches) for r in rows),
            sum(h.state < 0),
            a.payload_bytes + b.payload_bytes,
            peak,
        )
        for label, fn in [
            ("build", build),
            ("update", lambda: a.update(p)),
            ("device+return", lambda: clearance(a, b, ix, q)),
            ("regions", check),
            ("update+regions", lambda: (a.update(p), check())),
        ]:
            print(name, label, "p50/p99 ms", timed(fn, reps))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=["cpu", "cuda", "vulkan"])
    parser.add_argument("--reps", type=int, default=32)
    args = parser.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, enable_fallback=False, fast_math=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    spatial()
    planar()
    pressure()
    seams()
    measure(args.reps)
