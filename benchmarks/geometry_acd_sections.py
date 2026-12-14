"""Reproduce local-section construction, assembly clearance and the device validation batch."""

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._processing.acd import partition


def sleeve(n=64, flip=False):
    angles = np.arange(n) * (2 * np.pi / n)
    bore = 5 / np.cos(np.pi / n)
    rings = [(10, -3), (10, 3), (bore + 1, 3), (bore, 1), (bore, -3)]
    x = [[r * np.cos(a), r * np.sin(a), z] for r, z in rings for a in angles]
    faces = []
    for i in range(len(rings)):
        for j in range(n):
            a = i * n + j
            b = i * n + (j + 1) % n
            c, d = (b + n) % len(x), (a + n) % len(x)
            if flip and (i + j) % 2:
                faces.extend(((a, b, d), (d, b, c)))
            else:
                faces.extend(((a, b, c), (a, c, d)))
    return (np.asarray(x) * 1e-3).astype(np.float32), np.array(faces, np.int32)


def build(x, t, strategy="sections", pieces=32, error=35e-6, nodes=127):
    top = ti.geometry.SurfaceTopology(len(x), t)
    return partition(
        top,
        x,
        max_pieces=pieces,
        max_error=error,
        max_nodes=nodes,
        output_dtype=np.float32,
        strategy=strategy,
    )


def jaw(divisions=1, flip=False, mouth=2.0, web=0.4):
    """An asymmetric edge notch and a second recess from the top, in mm."""
    stations = [
        -10,
        -5,
        -mouth / 2 - 0.5,
        -mouth / 2,
        mouth / 2,
        mouth / 2 + 0.5,
        3,
        3.5,
        5,
        6,
        10,
    ]
    left = [-5, -5, -5, 5 - web, 5 - web, -5, -5, -5, -5, -5, -5]
    top = [4, 4.5, 4.5, 4.5, 4.5, 4.5, 4.5, 1, 1, 4, 4]
    rows = np.linspace(0, len(stations) - 1, (len(stations) - 1) * divisions + 1)
    x = []
    for a, lo, hi in zip(*(np.interp(rows, np.arange(len(v)), v) for v in (stations, left, top))):
        x.extend(((a, lo, -3), (a, 5, -3), (a, 5, hi), (a, lo, hi)))
    t = [(0, 2, 1), (2, 0, 3)]
    for i in range(len(x) - 4):
        j = i - i % 4 + (i + 1) % 4
        if flip and i % 3:
            t.extend(((i, j, i + 4), (j, j + 4, i + 4)))
        else:
            t.extend(((i, j, j + 4), (i, j + 4, i + 4)))
    a = len(x) - 4
    t.extend(((a, a + 1, a + 2), (a + 2, a + 3, a)))
    return (np.asarray(x) * 1.0e-3).astype(np.float32), np.asarray(t, np.int32)


def throat(tris, offset=0.0, slope=0.0):
    """Distance from a clear infinite pin axis to the surface, in metres.

    The projection of each triangle onto the normal plane is convex. In
    these bored fixtures the projected origin is outside each triangle.
    """
    a = np.asarray(tris, float) - [offset, 0, 0]
    p = np.stack(((a[..., 0] - slope * a[..., 2]) / np.hypot(1, slope), a[..., 1]), axis=-1)
    q = np.roll(p, -1, axis=1)
    h = q - p
    den = (h * h).sum(axis=2)
    u = np.divide(-(p * h).sum(axis=2), den, out=np.zeros_like(den), where=den != 0)
    turn = p[:, :, 0] * q[:, :, 1] - p[:, :, 1] * q[:, :, 0]
    if ((turn > 0).all(1) | (turn < 0).all(1)).any():
        return 0.0
    return np.linalg.norm(p + h * np.clip(u, 0, 1)[:, :, None], axis=2).min()


def exterior(pieces):
    # Remove both copies of every section by the shared vertices, without
    # assuming that the two output hulls chose the same fan diagonal.
    result = []
    for i, p in enumerate(pieces):
        shared = [set(map(tuple, p.vertices)) & set(map(tuple, pieces[j].vertices)) for j, _ in p.interfaces]
        for tri in p.vertices[p.triangles]:
            if not any(set(map(tuple, tri)) <= wall for wall in shared):
                result.append(tri)
    return np.asarray(result, float)


def witnesses():
    a = np.arange(16) * np.pi / 8
    return np.column_stack((np.cos(a), np.sin(a), np.zeros_like(a))) * 0.00501


def candidates():
    # Infinite plane, two neighboring half-planes and two opposing walls.
    s = np.arange(-400, 401, 5)
    for gap in (-20, 0):
        for m in (0, 50):
            d = np.hypot(s, 750 + gap) - 750
            yield gap, m, int(np.sum(d <= m))


def sample_queries(x, t):
    path = np.zeros((2049, 3))
    path[:, 2] = np.linspace(-0.008, 0.008, len(path))
    return np.vstack([path, witnesses(), x, x[t].astype(float).mean(1)]).astype(np.float32)


def validate_device(arch, x, t, pieces, repeat):
    from dataclasses import replace
    from time import perf_counter

    from taichi_forge.geometry._processing.acd_search import occupied_distances

    from benchmarks.geometry_convex_partition import host_distance
    from benchmarks.geometry_ray_precision import identity

    ti.init(arch=arch, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    tri = np.vstack([p.vertices[p.triangles] for p in pieces])
    ends = np.cumsum([0] + [len(p.triangles) for p in pieces], dtype=np.int32)
    q = sample_queries(x, t)
    arrays = [
        ti.Vector.ndarray(3, ti.f32, shape=tri.shape[:2]),
        ti.ndarray(ti.i32, len(ends)),
        ti.Vector.ndarray(3, ti.f32, shape=len(q)),
    ]
    out = ti.ndarray(ti.f32, len(q))

    def run():
        start = perf_counter()
        for arr, data in zip(arrays, [tri, ends, q]):
            arr.from_numpy(data)
        ti.sync()
        a = perf_counter()
        occupied_distances(*arrays, out)
        ti.sync()
        b = perf_counter()
        dist = out.to_numpy()
        c = perf_counter()
        return dist, np.diff([start, a, b, c]) * 1.0e3

    actual, cold = run()
    samples = np.array([run()[1] for _ in range(repeat)])
    start = perf_counter()
    expected = host_distance([replace(p, vertices=p.vertices.astype(float)) for p in pieces], q.astype(float))
    host = (perf_counter() - start) * 1.0e3
    err = np.abs(expected - actual)
    print(
        "queries",
        len(q),
        "upload/kernel/read ms cold",
        cold,
        "p50/p99",
        np.percentile(samples, [50, 99], axis=0),
        "array bytes",
        tri.nbytes + ends.nbytes + q.nbytes + actual.nbytes,
        "host ms",
        host,
        "max um",
        err.max() * 1.0e6,
    )
    assert np.isfinite(actual).all() and err.max() < 5.0e-8
    assert np.all(actual[2049:2065] < 1.0e-8)
    for r in (0.00495, 0.00505):
        for m in (0.0, 20.0e-6, 50.0e-6):
            assert np.array_equal(actual[:2049] <= r + m, expected[:2049] <= r + m)
            print(
                "radius/margin um",
                r * 1e6,
                m * 1e6,
                "samples blocked",
                (actual[:2049] <= r + m).sum(),
            )


def main():
    import argparse
    import tracemalloc
    from functools import lru_cache
    from time import perf_counter

    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["cpu", "cuda", "vulkan"])
    ap.add_argument("--repeat", type=int, default=20)
    args = ap.parse_args()
    x, t = sleeve()
    if args.arch:
        validate_device(getattr(ti, args.arch), x, t, build(x, t).pieces, args.repeat)
        return
    for label, (x, t), pieces in (("sleeve", sleeve(), 32), ("jaw", jaw(16, True), 10)):
        times = []
        for _ in range(args.repeat + 1):
            start = perf_counter()
            r = build(x, t, pieces=pieces)
            times.append((perf_counter() - start) * 1000)
            assert r.pieces, r.reason
        tracemalloc.start()
        build(x, t, pieces=pieces)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()

        @lru_cache(maxsize=1)
        def cached(xbytes, tbytes, limit, error, strategy):
            return build(
                np.frombuffer(xbytes, np.float32).reshape(-1, 3),
                np.frombuffer(tbytes, np.int32).reshape(-1, 3),
                strategy,
                limit,
                error,
            )

        item = cached(x.tobytes(), t.tobytes(), pieces, 35e-6, "sections")
        start = perf_counter()
        for _ in range(1000):
            assert item is cached(x.tobytes(), t.tobytes(), pieces, 35e-6, "sections")
        print(
            label,
            len(t),
            r.planned,
            "to",
            r.nodes,
            "bound um",
            max(p.error_bound for p in r.pieces) * 1e6,
            "cold ms",
            times[0],
            "hot p50/p99",
            np.percentile(times[1:], [50, 99]),
            "Python bytes",
            peak,
            "cached us",
            (perf_counter() - start) * 1e3,
        )
        if label == "sleeve":
            packed = exterior(r.pieces)
            for dx, k in [(0, 0), (40e-6, 0), (0, 0.015)]:
                print(
                    "clearance um with 4.95 mm gauge",
                    dx,
                    k,
                    [(throat(tris, dx, k) - 0.00495) * 1e6 for tris in (x[t], packed)],
                )
    print("seam", list(candidates()))


if __name__ == "__main__":
    main()
