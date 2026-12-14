"""Extract and pick an XYZ contour. Host assembly, device scan and Mesh queries."""

import argparse
import json
import tracemalloc

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._processing.isosurface import CellScan, extract

from benchmarks.geometry_chain import once, timed
from benchmarks.geometry_ray_precision import identity


def integrals(contour):
    """Algebraic integral only on complete closed oriented manifold components."""
    topology = contour.topology()
    if topology is None or contour.invalid_count or len(contour.unresolved):
        return None
    m = topology.measure(contour.positions)
    if any(v is None for v in m.signed_volumes):
        return None
    center = contour.positions.mean(0, dtype=float)
    a, b, c = (contour.positions[contour.faces] - center).transpose(1, 0, 2)
    six = np.einsum("ij,ij->i", a, np.cross(b, c))
    total = six.sum()
    if total == 0:
        return None
    return total / 6, center + six @ (a + b + c) / (4 * total)


@ti.kernel
def pick(
    tree: ti.template(),
    x: ti.template(),
    rays: ti.types.ndarray(ti.f32, 2),
    out: ti.types.ndarray(ti.f32, 2),
):
    for i in range(rays.shape[0]):
        o = ti.Vector([rays[i, k] for k in ti.static(range(3))])
        d = ti.Vector([rays[i, k + 3] for k in ti.static(range(3))])
        hit = tree.ray_cast(o, d, x, 0.0, 3.0)
        out[i, 0] = hit.t
        out[i, 1] = ti.cast(hit.index, ti.f32)
        for j in ti.static(range(3)):
            out[i, 2 + j] = hit.weights[j]


def measure(values, first, spacing, level, rays, reps=12):
    grid = np.ascontiguousarray(values, dtype="f")
    work, cold_scan = once(lambda: CellScan(grid.shape))

    def update(**kw):
        return extract(grid, first, spacing, level, **kw)

    ref, cold_host = once(update)
    scan, cold_device = once(lambda: update(scan=work))
    blocks = update(block_size=8)
    for other in (scan, blocks):
        for name in (
            "cells",
            "tetrahedra",
            "positions",
            "nodes",
            "faces",
            "unresolved",
        ):
            np.testing.assert_array_equal(getattr(ref, name), getattr(other, name))
    mesh, cold_mesh = once(ref.mesh)
    x = mesh.positions
    tree, cold_tree = once(lambda: mesh.faces.build_bvh(x))
    out = np.empty((len(rays), 5), "f")

    def render():
        pick(tree, x, rays, out)

    _, cold_pick = once(render)
    first_result = out.copy()

    def rebuild(m):
        # Same-sized replay only. Replace every row before rebuilding the tree.
        if m.positions.shape != ref.positions.shape or m.faces.shape != ref.faces.shape:
            raise ValueError("allocate a new Mesh for changed counts")
        x.from_numpy(m.positions)
        mesh.faces.vertices.from_numpy(m.faces)
        tree.rebuild(x)

    def view(n):
        for _ in range(n):
            render()

    def frame(n, **kw):
        rebuild(update(**kw))
        view(n)

    tracemalloc.start()
    frame(1)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    hot = timed(
        reps,
        host=update,
        blocks=lambda: update(block_size=8),
        scan=lambda: update(scan=work),
        upload_tree=lambda: rebuild(ref),
        one_view=render,
        eight_views=lambda: view(8),
        one=lambda: frame(1),
        eight=lambda: frame(8),
        blocked=lambda: frame(1, block_size=8),
        scanned=lambda: frame(1, scan=work),
    )
    np.testing.assert_array_equal(first_result[:, 1], out[:, 1])
    return (
        dict(
            cells=ref.visited,
            block_cells=blocks.visited,
            crossing=len(np.unique(ref.cells, axis=0)),
            vertices=len(ref.positions),
            faces=len(ref.faces),
            unresolved=len(ref.unresolved),
            peak=peak,
            reps=reps,
            cold=[cold_scan, cold_host, cold_device, cold_mesh, cold_tree, cold_pick],
            hot=hot,
        ),
        out,
    )


def fixture(n):
    h = np.float32(1 / n)
    grid = (0.301 - np.linalg.norm(np.indices((n + 1,) * 3) * h - 0.5, axis=0)).astype(
        "f"
    )
    xy = np.indices((20, 20)).reshape(2, -1).T / 25 + 0.11
    rays = np.column_stack(
        (xy, np.full(len(xy), -1.0), np.tile([0.0, 0.0, 1.0], (len(xy), 1)))
    ).astype("f")
    return grid, 0.0, h, 0.0, rays


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=["cpu", "cuda", "vulkan"])
    parser.add_argument("--reps", type=int, default=12)
    args = parser.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, enable_fallback=False, fast_math=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    for n in (16, 32):
        sample = fixture(n)
        result, depth = measure(*sample, reps=args.reps)
        v, c = integrals(extract(*sample[:4]))
        print(
            json.dumps(
                dict(
                    n=n,
                    volume=float(v),
                    center=c.tolist(),
                    hits=int(sum(depth[:, 1] >= 0)),
                    **result,
                )
            ),
            flush=True,
        )
