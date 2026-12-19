"""Synthetic assembly clearance and cost checks in metres."""

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._processing.acd import partition


def windows(n=2):
    """A connected plate with n separate square through channels."""
    xs = np.arange(2 * n + 2) * 0.01
    xy = [(x, y) for y in (-0.02, -0.005, 0.005, 0.02) for x in xs]
    caps = []
    for j in range(3):
        for i in range(len(xs) - 1):
            if j == 1 and i % 2:
                continue
            a = j * len(xs) + i
            caps.append((a, a + 1, a + 1 + len(xs), a + len(xs)))
    return extrude(xy, caps, 0.003)


def extrude(xy, caps, half):
    n = len(xy)
    v = np.array([(x, y, z) for z in (-half, half) for x, y in xy], dtype=float)
    edges = set()
    faces = []
    for quad in caps:
        for a, b in zip(quad, quad[1:] + quad[:1]):
            if (b, a) in edges:
                edges.remove((b, a))
            else:
                edges.add((a, b))
        a, b, c, d = quad
        for f in [(a, b, c), (a, c, d)]:
            faces.extend((f[::-1], tuple(i + n for i in f)))
    for a, b in sorted(edges):
        faces.extend(((a, b, b + n), (a, b + n, a + n)))
    return v, np.array(faces, dtype=np.int32)


def fixture(kind="hole"):
    # A through channel and an open notch use different cap triangulations.
    if kind in ("hole", "skew", "shallow"):
        xy = [(-50, -50), (50, -50), (50, 50), (-50, 50), (-1, -1), (1, -1), (1, 1), (-1, 1)]
        caps = [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)]
    elif kind == "slot":
        xy = [(-50, -50), (50, -50), (50, 50), (1, 50), (1, -1), (-1, -1), (-1, 50), (-50, 50)]
        caps = [(0, 1, 4, 5), (1, 2, 3, 4), (0, 5, 6, 7)]
    else:
        raise ValueError(kind)
    v, faces = extrude(xy, caps, 3)
    if kind == "skew":
        v[:, 0] += 0.375 * v[:, 1]
    if kind == "shallow":
        v[4:8, :2] *= 0.05
        v[12:16, :2] *= 0.05
    return v * 0.001, faces


def build(kind, strategy="cost", limit=8, error=1e-10):
    v, f = fixture(kind)
    top = ti.geometry.SurfaceTopology(len(v), f)
    return partition(top, v, max_pieces=limit, strategy=strategy, max_error=error)


def sweep(kind):
    """Independent distance to material for two lines strictly inside the opening."""
    z = np.arange(-200, 201) * 0.025e-3
    shear = 0.375 if kind == "skew" else 0.0
    for x, y in [(0.0, 0.0), (0.32e-3, -0.16e-3)]:
        width = (0.001 - abs(x - shear * y)) / np.hypot(1.0, shear)
        wall = min(width, 0.001 + y if kind == "slot" else 0.001 - abs(y))
        assert wall > 0
        yield np.column_stack((np.full_like(z, x), np.full_like(z, y), z)), np.hypot(
            wall, np.maximum(abs(z) - 0.003, 0)
        )


def host_distance(pieces, probes):
    """Independent vectorized edge and face projection on the CPU."""
    best = np.full(len(probes), np.inf)
    for piece in pieces:
        outside = np.zeros(len(probes), bool)
        for a, b, c in piece.vertices[piece.triangles]:
            n = np.cross(b - a, c - a)
            n /= np.linalg.norm(n)
            d = np.sum((probes - a) * n, axis=1)
            outside |= d > 0
            inside = np.ones(len(probes), bool)
            for x, y in ((a, b), (b, c), (c, a)):
                h = y - x
                offset = probes - x
                inside &= np.sum(offset * np.cross(n, h), axis=1) >= 0
                s = np.clip(np.sum(offset * h, axis=1) / np.dot(h, h), 0, 1)
                best = np.minimum(best, np.linalg.norm(offset - s[:, None] * h, axis=1))
            best[inside] = np.minimum(best[inside], abs(d[inside]))
        best[~outside] = 0
    return best


def pin_sweep(kind, pieces, offset=(0.0, 0.0), radius=0.00075, margin=0.0):
    """Flat 4 mm pin along z, against the extruded benchmark cells only.

    For Cartesian products of a footprint with a height interval, squared
    occupied-set separation is radial separation squared plus axial separation
    squared. Use integer micrometres for travel samples and the closed end faces.
    """
    from scipy.spatial import ConvexHull

    x, y = offset
    shear = 0.375 if kind == "skew" else 0.0
    ref = min((0.001 - abs(x - shear * y)) / np.hypot(1.0, shear), 0.001 + y if kind == "slot" else 0.001 - abs(y))
    if ref <= 0:
        raise ValueError("pin axis must lie inside the fixture opening")
    p = np.array([x, y])
    widths = []
    for piece in pieces:
        v = piece.vertices
        lo, hi = [np.unique(v[v[:, 2] == z, :2], axis=0) for z in (-0.003, 0.003)]
        if len(v) != len(lo) + len(hi) or not np.array_equal(lo, hi):
            raise ValueError("expected the fixed-height prismatic fixture")
        hull = ConvexHull(lo)
        boundary = lo[hull.vertices]
        edges = np.roll(boundary, -1, axis=0) - boundary
        rel = p - boundary
        step = np.clip((rel * edges).sum(1) / (edges * edges).sum(1), 0, 1)
        dist = np.min(np.linalg.norm(rel - step[:, None] * edges, axis=1))
        widths.append(0.0 if np.max(hull.equations[:, :2] @ p + hull.equations[:, 2]) <= 0 else dist)
    z_um = np.arange(-9000, 9001, 25)

    def mask(width):
        radial = max(0.0, width - radius)
        return np.hypot(radial * 1.0e6, np.maximum(abs(z_um) - 5000, 0)) <= margin * 1.0e6

    measured, expected = mask(min(widths)), mask(ref)
    return dict(
        radial_m=min(widths) - radius,
        expected_m=ref - radius,
        first_um=int(z_um[measured][0]) if measured.any() else None,
        false_hits=int(np.count_nonzero(measured & ~expected)),
        misses=int(np.count_nonzero(~measured & expected)),
    )


def timing(fn, n, sync=False):
    from time import perf_counter

    samples = []
    for _ in range(n):
        start = perf_counter()
        fn()
        if sync:
            ti.sync()
        samples.append(1000 * (perf_counter() - start))
    return np.percentile(samples, [50, 99]).round(5).tolist()


def profile(arch, *, bounded=False):
    from benchmarks.geometry_ray_precision import identity
    from taichi_forge.geometry._processing.acd_search import (
        CutSearch,
        OccupiedDistanceQuery,
        bounded_occupied_distances,
        occupied_distances,
        prepare_occupied,
    )
    from time import perf_counter
    import tracemalloc

    ti.init(arch=arch, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print("device", identity(arch))

    class MeasuredSearch(CutSearch):
        def upload(self, *args):
            self.inputs = args
            super().upload(*args)

        def dispatch(self, *args):
            self.shape = args
            super().dispatch(*args)

    for kind in ("hole", "slot", "skew", "windows", "transposed"):
        if kind in ("windows", "transposed"):
            x, t = windows(8)
            if kind == "transposed":
                x = x[:, [1, 0, 2]]
                t = t[:, ::-1]
        else:
            x, t = fixture(kind)

        def make(mode, search=None):
            return partition(
                ti.geometry.SurfaceTopology(len(x), t),
                x,
                max_pieces=40,
                max_error=1.0e-10,
                strategy=mode,
                search=search,
            )

        start = perf_counter()
        cpu = make("cost")
        print(kind, "host first ms", 1000 * (perf_counter() - start))
        assert cpu.status == "accepted", cpu.reason
        start = perf_counter()
        ws = MeasuredSearch(len(t), 18 if kind in ("windows", "transposed") else 4, depth=6)
        dev = make("cost", ws)
        print(kind, "planned first ms", 1000 * (perf_counter() - start), "array bytes", ws.bytes)
        assert dev.status == "accepted", dev.reason
        simple = make("first")
        assert simple.status == "accepted"
        print(
            kind,
            "first/cost/planned count",
            len(simple.pieces),
            len(cpu.pieces),
            len(dev.pieces),
            "planned/fallback",
            dev.planned,
            dev.fallback,
        )
        for name, fn in [
            ("first", lambda: make("first")),
            ("cost", lambda: make("cost")),
            ("planned", lambda: make("cost", ws)),
        ]:
            print(kind, name, "ms", timing(fn, 11))
        print(
            kind,
            "plan ms upload/resident/read",
            timing(lambda: ws.upload(*ws.inputs), 31, True),
            timing(lambda: ws.dispatch(*ws.shape), 51, True),
            timing(ws.winner.to_numpy, 31, True),
        )
        tracemalloc.start()
        make("cost", ws)
        print(kind, "peak traced host bytes", tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
        if kind in ("windows", "transposed"):
            continue
        for radius in (0.00075, 0.0011):
            print(kind, "flat pin", radius, pin_sweep(kind, dev.pieces, radius=radius))
        trajectory = list(sweep(kind))
        q = np.vstack([row[0] for row in trajectory]).astype("f")
        oracle = np.hstack([row[1] for row in trajectory])
        pieces = dev.pieces
        hs = host_distance(pieces, q)
        np.testing.assert_allclose(hs, oracle, rtol=0, atol=5e-10)
        if bounded:
            tri, ends, boxes = prepare_occupied(pieces)
            bounds = ti.Vector.ndarray(3, ti.f32, boxes.shape[:2])
        else:
            tri = np.vstack([p.vertices[p.triangles] for p in pieces]).astype("f")
            ends = np.cumsum([0] + [len(p.triangles) for p in pieces]).astype("i")
        triangles = ti.Vector.ndarray(3, ti.f32, tri.shape[:2])
        offsets = ti.ndarray(ti.i32, ends.shape)
        queries = ti.Vector.ndarray(3, ti.f32, len(q))
        output = ti.ndarray(ti.f32, len(q))

        def upload():
            triangles.from_numpy(tri)
            offsets.from_numpy(ends)
            if bounded:
                bounds.from_numpy(boxes)
            queries.from_numpy(q)

        def query():
            if bounded:
                bounded_occupied_distances(triangles, offsets, bounds, queries, output)
            else:
                occupied_distances(triangles, offsets, queries, output)

        upload()
        print(kind, "first query ms", timing(query, 1, True)[0])
        ds = output.to_numpy()
        np.testing.assert_allclose(ds, oracle, rtol=0, atol=2e-8)
        if bounded:
            resident = OccupiedDistanceQuery(pieces)

            def batch():
                resident.submit(q.reshape(2, -1, 3))
                return resident.wait()

            np.testing.assert_array_equal(batch().ravel(), ds)
            print(kind, "resident batch including upload and read ms", timing(batch, 31))
        print(kind, "distance max m", abs(ds - oracle).max(), "queries", len(q))
        for radius in [0.00075, 0.0011]:
            for margin in [0.0, 0.00005]:
                hit = ds <= radius + margin
                np.testing.assert_array_equal(hit, oracle <= radius + margin)
                print(
                    kind,
                    radius,
                    margin,
                    "first z m",
                    [float(q[i, 2]) if any(row) else None for row in np.split(hit, 2) for i in [np.argmax(row)]],
                )
        print(
            kind,
            "ms numpy/upload/resident/read",
            timing(lambda: host_distance(pieces, q), 7),
            timing(upload, 31, True),
            timing(query, 101, True),
            timing(output.to_numpy, 31, True),
            flush=True,
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=["cpu", "cuda", "vulkan"], default="cpu")
    parser.add_argument("--bounded", action="store_true", help="Prune distance queries using packed hull bounds")
    args = parser.parse_args()
    profile(getattr(ti, args.arch), bounded=args.bounded)
