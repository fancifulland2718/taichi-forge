"""Controlled external-box crossover. Run python -m benchmarks.geometry_box_index cpu out.json."""

import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.features.box_candidates import pose_boxes, trace
from taichi_forge.examples.features.mesh_instances import Copies, rigid_poses, update_boxes, upload
from taichi_forge.geometry._index.box_index import _BoxIndex

from benchmarks.geometry_ray_precision import identity


def layout(n, kind):
    i = np.arange(n)
    a = np.repeat(np.eye(3, 4, dtype="f")[None], n, 0)
    a[:, 0, 3] = 2.375 * (i % 32)
    a[:, 1, 3] = 2.375 * (i // 32)
    if kind == "drift":
        a[:, 2, 3] = 0.052 * np.cos(0.37 * i)
    if kind == "shuffle":
        a = a[np.random.default_rng(774).permutation(n)]
    if kind == "dense":
        a[:, :, 3] = 0.0
        a[:, 2, 3] = 0.014 * i
    return a


def rays_for(n, count, dense):
    i = np.arange(count)
    origin = layout(n, "dense" if dense else "base")[i % n, :, 3].copy()
    theta = i * 1.213 + 0.224
    radius = np.array([0.62, 0, 0.73, 1.12, 0.5, 0.83, 0.7, 0.6])[i // n % 8]
    origin[:, 0] += radius * np.cos(theta)
    origin[:, 1] += radius * np.sin(theta)
    origin[:, 2] = 1.35
    rays = np.zeros((count, 9), "f")
    rays[:, :3] = origin
    rays[:, 5:9] = [-1.5, 0.0, 1.5, 0.24]
    rays[1::2, 8] = 1.2
    return rays


@ti.kernel
def counts(index: ti.template(), rays: ti.types.ndarray(ti.f32, 2), out: ti.types.ndarray(ti.i32, 2)):
    for i in range(rays.shape[0]):
        p = ti.Vector([rays[i, k] for k in ti.static(range(3))])
        d = ti.Vector([rays[i, k + 3] for k in ti.static(range(3))])
        cursor, n, z = 1, 0, 0
        while cursor:
            item = index.next_ray(cursor, p, d, rays[i, 6], rays[i, 7])
            cursor = item.cursor
            n += ti.cast(item.row >= 0, ti.i32)
            z += item.visited
        out[i, 0], out[i, 1] = n, z


def ms(fn):
    start = perf_counter()
    fn()
    ti.sync()
    return (perf_counter() - start) * 1e3


def timed(functions, frames=32):
    runs = {k: [] for k in functions}
    for fn in functions.values():
        for _ in range(6):
            ms(fn)
    for step in (1, -1, -1, 1):
        for key in list(functions)[::step]:
            runs[key].extend(ms(functions[key]) for _ in range(frames))
    return {k: np.percentile(samples, [50, 99]).tolist() for k, samples in runs.items()}


def measure(asset, n, count, kind):
    original = rigid_poses(layout(n, "base"))
    current = rigid_poses(layout(n, kind))
    rays = upload(rays_for(n, count, kind == "dense"))
    flat = ti.Vector.ndarray(3, ti.f32, 2 * n)
    linear = ti.ndarray(ti.f32, (n, 2, 3))
    ids = ti.ndarray(ti.i32, (count, 4))
    value = ti.ndarray(ti.f32, (count, 12))
    probes = ti.ndarray(ti.i32, (count, 2))
    cold_write = ms(lambda: pose_boxes(original, asset.local, flat))
    start = perf_counter()
    tree = _BoxIndex(flat, np.arange(n))
    ti.sync()
    build_ms = (perf_counter() - start) * 1e3
    first_sort = ms(lambda: tree.reorder(flat))

    def scan():
        asset.trace(current, linear, rays, ids, value)

    def indexed():
        trace(asset, tree, current, rays, ids, value)

    def update():
        pose_boxes(current, asset.local, flat)

    def refit():
        tree.refit(flat)

    def sort():
        tree.reorder(flat)

    def full_scan():
        update_boxes(current, asset.local, linear, 0, n)
        scan()

    def full_tree():
        update()
        refit()
        indexed()

    cold = [ms(full_scan)]
    expected = ids.to_numpy(), value.to_numpy()
    cold.append(ms(full_tree))

    def check():
        indexed()
        np.testing.assert_array_equal(ids.to_numpy(), expected[0])
        np.testing.assert_allclose(value.to_numpy(), expected[1], rtol=0, atol=1e-5)
        counts(tree, rays, probes)
        rows = probes.to_numpy()
        np.testing.assert_array_equal(rows[:, 0], expected[0][:, 3])
        return rows.sum(0).tolist()

    before = check()
    methods = dict(scan=scan, index=indexed, full_scan=full_scan, full_index=full_tree)
    steady = timed(methods)
    old = tree._order.to_numpy()
    sort()
    after = check()
    changed = int((old != tree._order.to_numpy()).sum())
    sorted_times = timed(dict(index=indexed, full_index=full_tree))
    phases = timed(dict(write=update, refit=refit, sort=sort, read=lambda: (ids.to_numpy(), value.to_numpy())), 16)
    workspace = int(tree._sort_workspace.workspace_bytes_peak)

    def reset():
        pose_boxes(original, asset.local, flat)
        sort()
        ti.sync()

    def group(rebuild):
        update()
        if rebuild:
            sort()
        else:
            refit()
        for _ in range(8):
            indexed()

    totals = [[], []]
    for j in (0, 1, 1, 0) * 8:
        reset()
        totals[j].append(ms(lambda: group(j)))
    return dict(
        n=n,
        q=count,
        kind=kind,
        before=before,
        after=after,
        changed=changed,
        sort_workspace=workspace,
        setup_ms=[cold_write, build_ms, first_sort, *cold],
        phases=phases,
        steady=steady,
        reordered=sorted_times,
        eight_ms=np.percentile(totals, [50, 99], axis=1).T.tolist(),
        hits=int((expected[0][:, 0] >= 0).sum()),
        blocked=int(expected[0][:, 2].sum()),
    )


def main():
    arch = getattr(ti, sys.argv[1])
    ti.init(arch=arch, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    data = ti.geometry.SurfaceData.washer(0.39, 0.97, 0.125, 16)
    start = perf_counter()
    asset = Copies(data)
    ti.sync()
    out = dict(device=identity(arch), asset_ms=(perf_counter() - start) * 1e3, cases=[])
    for n, q, kind in [
        (8, 256, "base"),
        (64, 256, "drift"),
        (64, 256, "shuffle"),
        (512, 4096, "base"),
        (512, 4096, "drift"),
        (512, 4096, "shuffle"),
        (32, 256, "dense"),
    ]:
        row = measure(asset, n, q, kind)
        print(n, q, kind, row["before"], row["after"], flush=True)
        out["cases"].append(row)
        Path(sys.argv[2]).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
