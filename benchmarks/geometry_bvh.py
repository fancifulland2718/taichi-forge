"""End-to-end, synchronized wall-clock costs for portable mesh proximity.

Example: python benchmarks/geometry_bvh.py --arch cuda --output cuda.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import taichi_forge as ti


def elapsed(fn):
    start = time.perf_counter_ns()
    fn()
    ti.sync()
    return (time.perf_counter_ns() - start) / 1e6


def distribution(values):
    return dict(
        n=len(values),
        median=float(np.median(values)),
        p99=float(np.percentile(values, 99)) if len(values) >= 100 else None,
    )


def timed(fn, n):
    elapsed(fn)
    return distribution([elapsed(fn) for _ in range(n)])


def scene(n):
    side = int(np.sqrt(n))
    grid = np.arange(n)
    xy = np.column_stack((grid % side, grid // side))
    base = np.column_stack((xy, 0.25 * np.sin(xy[:, 0] * 0.3) * np.cos(xy[:, 1] * 0.2)))
    tri = base[:, None, :] + np.array([[0, 0, 0], [0.85, 0.08, 0.035], [0.07, 0.83, -0.04]])
    return tri.astype(np.float32), np.arange(3 * n, dtype=np.int32).reshape(-1, 3)


def boundary_cost(n):
    # Isolated tetrahedra, four boundary faces each. Include the hidden
    # cached host tables even though only the compact boundary is requested.
    x = np.zeros((n, 3), np.float32)
    x[:] = np.tile(np.eye(4, 3, dtype=np.float32), (n // 4, 1))
    x[:, 0] += 2 * np.repeat(np.arange(n // 4), 4)
    t = np.arange(n, dtype=np.int32).reshape(-1, 4)
    start = time.perf_counter_ns()
    m = ti.Mesh(x, t)
    ti.sync()
    init = (time.perf_counter_ns() - start) / 1e6
    boundary = elapsed(lambda: m.boundary)
    tables = m._topology._tet_faces
    assert m.boundary.count == n
    return dict(
        tet_mesh_ms=init,
        boundary_ms=boundary,
        cached_host_bytes=[a.nbytes for a in tables],
        host_cells_bytes=m._topology.elements.nbytes,
        device_boundary_bytes=20 * n,
    )


def audit_boxes(tree, pos, points, hits):
    """Outside timing. f64 reference on quantized positions, ignoring the tree."""
    tri = pos.to_numpy().reshape(-1, 3, 3).astype(np.float64)
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    boxes = tree._lo.to_numpy()[1 : len(tri)].astype(np.float64)
    tops = tree._hi.to_numpy()[1 : len(tri)].astype(np.float64)
    counts, errors = [], []
    for p, hit in zip(points.astype(np.float64), hits):
        # Any vertex provides an upper bound. Use all triangle AABBs,
        # independent of the device order, refit and pruning code.
        bound = np.min(np.sum((tri[:, 0] - p) ** 2, axis=1))
        lower = np.maximum(np.maximum(lo - p, p - hi), 0.0)
        choices = []
        for face in np.flatnonzero(np.sum(lower**2, axis=1) <= bound):
            t = tri[face]
            uv = np.linalg.lstsq((t[1:] - t[0]).T, p - t[0], rcond=None)[0]
            w = np.r_[1 - uv.sum(), uv]
            if w.min() >= 0:
                choices.append((np.linalg.norm(p - w @ t), face, w))
            for i, j in ((0, 1), (1, 2), (2, 0)):
                e = t[j] - t[i]
                u = np.clip((p - t[i]) @ e / (e @ e), 0.0, 1.0)
                w = np.zeros(3)
                w[i], w[j] = 1 - u, u
                choices.append((np.linalg.norm(p - w @ t), face, w))
        distance, face, w = min(choices, key=lambda x: x[:2])
        assert hit[1] == face, (hit, p, face)
        errors.append(
            [abs(np.sqrt(float(hit[2])) - distance), np.linalg.norm(hit[3:6] - w @ tri[face]), np.max(abs(hit[6:] - w))]
        )
        # Internal boxes intersecting the final closed distance ball give
        # a lower bound on nodes that a nearest-first walk has to inspect.
        d = np.maximum(np.maximum(boxes - p, p - tops), 0.0)
        counts.append(np.count_nonzero(np.sum(d * d, axis=1) <= distance**2))
    return dict(
        samples=len(points),
        mean_intersecting=float(np.mean(counts)),
        max_distance_point_weight=np.max(errors, axis=0).tolist(),
    )


def run(arch, n, counts, frames, audit=False):
    start = time.perf_counter_ns()
    ti.init(arch=arch, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    stats = ti.runtime.stats()
    runtime = ti.lang.impl.get_runtime()
    device = stats.backend
    if arch == ti.cuda:
        device = runtime.prog._cuda_device_identity()
    if arch == ti.vulkan:
        device = json.loads(runtime.prog._vulkan_runtime_diagnostics()["device_json"])["device_name"]
    cold = dict(init_ms=(time.perf_counter_ns() - start) / 1e6, device=device, build=ti._lib.core.get_commit_hash())
    rng = np.random.default_rng(145)
    tri, faces = scene(n)
    start = time.perf_counter_ns()
    pos = ti.Vector.ndarray(3, ti.f32, shape=n * 3)
    pos.from_numpy(tri.reshape(-1, 3))
    mesh = ti.Mesh(pos, faces)
    s = mesh.faces
    ti.sync()
    cold["upload_surface_ms"] = (time.perf_counter_ns() - start) / 1e6
    start = time.perf_counter_ns()
    tree = s.build_bvh(pos)
    ti.sync()
    cold["build_including_first_refit_ms"] = (time.perf_counter_ns() - start) / 1e6
    cold["tet"] = boundary_cost(n)
    cold.update(
        depth=tree.depth,
        bvh_bytes=n * 52,
        positions_bytes=n * 36,
        surface_bytes=n * 20,
        host_connectivity_bytes=mesh._topology.elements.nbytes,
    )
    vec = ti.types.ndarray(ti.math.vec3, 1)
    scalar = ti.types.ndarray(ti.f32, 1)
    hits_type = ti.types.ndarray(ti.f32, 2)
    color = ti.ndarray(ti.f32, shape=3 * n)
    color.from_numpy(rng.random(n * 3).astype(np.float32))

    @ti.func
    def closest(x: ti.template(), p, accelerated: ti.template()):
        if ti.static(accelerated):
            return tree.closest_point(p, x)
        return s.closest_point(p, x)

    @ti.kernel
    def query(x: vec, p: vec, dst: hits_type, accelerated: ti.template()):
        for i in range(p.shape[0]):
            hit = closest(x, p[i], accelerated)
            dst[i, 0], dst[i, 1], dst[i, 2] = hit.index, hit.face, hit.distance_squared
            for j in ti.static(range(3)):
                dst[i, 3 + j], dst[i, 6 + j] = hit.point[j], hit.weights[j]

    @ti.kernel
    def interpolate(src: hits_type, attrs: scalar, dst: scalar):
        for i in range(dst.shape[0]):
            q = ti.Struct(index=ti.cast(src[i, 0], ti.i32), weights=ti.math.vec3(src[i, 6], src[i, 7], src[i, 8]))
            dst[i] = s.interpolate(q, attrs)

    @ti.kernel
    def wiggle(x: vec, sign: ti.f32):
        for i in range(x.shape[0]):
            x[i][2] += sign * 0.015625 * ti.sin(x[i][0] * 0.3)

    def batch(p):
        q = ti.Vector.ndarray(3, ti.f32, shape=len(p))
        q.from_numpy(np.ascontiguousarray(p))
        hits = ti.ndarray(ti.f32, shape=(len(p), 9))
        out = ti.ndarray(ti.f32, shape=len(p))
        return q, hits, out

    def sample(pool, count):
        ids = rng.choice(pool, size=count)
        p = tri[ids].mean(1)
        p[:, :2] += rng.uniform(-0.17, 0.17, (count, 2))
        p[:, 2] += rng.uniform(-0.38, 0.38, count)
        return p

    def check(p):
        q, hits, out = batch(p)
        query(pos, q, hits, False)
        interpolate(hits, color, out)
        baseline, values = hits.to_numpy(), out.to_numpy()
        query(pos, q, hits, True)
        interpolate(hits, color, out)
        actual = hits.to_numpy()
        np.testing.assert_array_equal(actual[:, :2], baseline[:, :2])
        np.testing.assert_allclose(actual[:, 2:], baseline[:, 2:], rtol=1e-5, atol=2e-6)
        np.testing.assert_allclose(out.to_numpy(), values, atol=2e-6)
        return float(abs(actual[:, 2:] - baseline[:, 2:]).max())

    warm = batch(sample(n, 1))
    cold["first_query_ms"] = elapsed(lambda: query(pos, warm[0], warm[1], True))
    cold["first_scan_ms"] = elapsed(lambda: query(pos, warm[0], warm[1], False))
    cold["first_interpolate_ms"] = elapsed(lambda: interpolate(warm[1], color, warm[2]))
    cold["first_download_ms"] = elapsed(warm[2].to_numpy)
    cold["warm_rebuild_ms"] = timed(lambda: tree.rebuild(pos), 5)
    cold["refit_ms"] = timed(lambda: tree.refit(pos), min(31, frames))
    # Separate leaf update / reduction from compilation and readback.
    before = ti.runtime.stats()
    num = runtime.get_num_compiled_functions()
    tree.refit(pos)
    after = ti.runtime.stats()
    cold["refit_counters"] = dict(
        compiled=runtime.get_num_compiled_functions() - num,
        program_syncs=after.synchronization.program_syncs - before.synchronization.program_syncs,
        transfer_changed=after.transfer != before.transfer,
    )
    ti.sync()
    # Moving a contiguous sixteenth of the tiles within the same region
    # disrupts spatial order without making individual triangles larger.
    size = max(1, n // 16)
    distorted = tri.copy()
    distorted[:size] = tri[rng.permutation(size)]
    local = sample(size, max(counts))
    uniform = sample(n, max(counts))
    concentrated = sample(min(n, 4), max(counts))
    rows = []
    cases = ("static", "light") if n < 1024 else ("static", "light", "cluster", "local", "rebuilt")
    if audit:
        cases = ("local", "rebuilt")
    for case in cases:
        dynamic = case in ("light", "local", "rebuilt")
        shape = distorted if case in ("local", "rebuilt") else tri
        pos.from_numpy(shape.reshape(-1, 3))
        if case == "rebuilt":
            cold["local_rebuild_ms"] = timed(lambda: tree.rebuild(pos), 5)
        else:
            tree.refit(pos)
        points = dict(cluster=concentrated, local=local, rebuilt=local).get(case, uniform)
        if dynamic:
            wiggle(pos, 1.0)
            tree.refit(pos)
        if audit:
            subset = points[:64]
            q, hits, _ = batch(subset)
            query(pos, q, hits, True)
            report = audit_boxes(tree, pos, subset, hits.to_numpy())
            print(n, case, report, flush=True)
            rows.append(dict(case=case, **report))
            continue
        samples = len(points) if n <= 1024 or arch != ti.cpu else min(len(points), 64)
        err = check(points[:samples])
        for count in counts:
            q, hits, out = batch(points[:count])

            def lookup():
                query(pos, q, hits, True)

            def gather():
                interpolate(hits, color, out)

            sign = -1.0

            def frame(use_tree):
                nonlocal sign
                if dynamic:
                    wiggle(pos, sign)
                    sign = -sign
                    if use_tree:
                        tree.refit(pos)
                query(pos, q, hits, use_tree)
                gather()
                out.to_numpy()

            reps = min(31, frames)
            row = dict(case=case, q=count, checked=samples, max_abs=err)
            row["query"] = timed(lookup, reps)
            row["interpolate"] = timed(gather, reps)
            row["download"] = timed(out.to_numpy, reps)
            # An even number of updates restores the initial positions.
            row["frame"] = timed(lambda: frame(True), frames)
            if dynamic and frames % 2 == 0:
                frame(True)
            if case != "rebuilt" and not (arch == ti.cpu and n * count > 8_000_000):
                work = n * count
                scans = min(frames, 5 if work > 1e7 else 11 if work > 1e6 or n >= 16384 else 31)
                row["scan"] = timed(lambda: query(pos, q, hits, False), scans)
                total = frames if n <= 1024 and (arch != ti.cpu or n * count <= 1_000_000) else scans
                row["scan_frame"] = timed(lambda: frame(False), total)
                if dynamic and total % 2 == 0:
                    frame(False)
                if dynamic:
                    tree.refit(pos)
            rows.append(row)
            print(
                n,
                case,
                count,
                *[round(row[k]["median"], 4) for k in ("query", "frame", "scan", "scan_frame") if k in row],
                flush=True,
            )
    ti.reset()
    return dict(audit=rows) if audit else dict(cold=cold, ms=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arch", choices=["cpu", "cuda", "vulkan"], required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[16, 64, 256, 1024, 16384, 65536])
    parser.add_argument("--counts", type=int, nargs="+", default=[1, 256, 4096])
    parser.add_argument("--frames", type=int, default=101)
    parser.add_argument(
        "--audit",
        action="store_true",
        help="check the large deformation against f64 and count overlapping boxes outside timing",
    )
    args = parser.parse_args()
    results = {}
    for size in args.sizes:
        results[size] = run(getattr(ti, args.arch), size, args.counts, args.frames, args.audit)
        args.output.write_text(json.dumps(results, indent=2) + "\n")
