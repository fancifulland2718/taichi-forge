"""Inspect masked quadratic transfers on the three face lattices of a box.

Run with cpu, cuda or vulkan (native f64 localization required). The device
gathers and scatters. NumPy diagnoses the retained support of each query.
"""

import sys
from types import SimpleNamespace

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._queries.grid import quadratic_node, quadratic_stencil


@ti.kernel
def _transfer(
    points: ti.types.ndarray(ti.math.vec3, 1),
    first: ti.math.vec3,
    spacing: ti.math.vec3,
    mask: ti.types.ndarray(ti.i32, 3),
    values: ti.types.ndarray(ti.f32, 3),
    loads: ti.types.ndarray(ti.math.vec4, 1),
    normalize: ti.i32,
    indices: ti.types.ndarray(ti.math.ivec3, 2),
    rows: ti.types.ndarray(ti.math.vec4, 2),
    counts: ti.types.ndarray(ti.math.ivec3, 1),
    totals: ti.types.ndarray(ti.math.vec4, 1),
    samples: ti.types.ndarray(ti.math.vec4, 1),
    scatter: ti.types.ndarray(ti.f32, 3),
):
    for i in range(points.shape[0]):
        s = quadratic_stencil(points[i], first, spacing, ti.math.ivec3(mask.shape))
        total = ti.math.vec4(0)
        kept, outside, masked = 0, 0, 0
        if s.valid:
            for a, b, c in ti.ndrange(3, 3, 3):
                node = quadratic_node(s, ti.math.ivec3(a, b, c))
                if not node.in_bounds:
                    outside += 1
                elif mask[node.index] == 0:
                    masked += 1
                elif node.weight > 0.0:
                    row = ti.math.vec4(node.weight, node.gradient)
                    indices[i, kept] = node.index
                    rows[i, kept] = row
                    kept += 1
                    total += row
        counts[i] = ti.math.ivec3(s.valid, outside, masked)
        totals[i] = total

        # Replay only the packed rows, without relocating or reading the mask.
        result = ti.math.vec4(0)
        for j in range(kept):
            idx, row = indices[i, j], rows[i, j]
            if normalize != 0:
                # Fixed mask: d(w/W) = (dw - (w/W) dW) / W.
                ratio = row.x / total.x
                row = ti.math.vec4(ratio, (row.yzw - ratio * total.yzw) / total.x)
            result += row * values[idx]
            ti.atomic_add(scatter[idx], row.dot(loads[i]))
        samples[i] = result


def transfer(points, first, spacing, mask, values, loads, *, normalize):
    """Apply a scalar face field and its transpose at fixed points and mask.

    Use XYZ storage, first at sample (0, 0, 0) and a binary mask. Only
    in-bounds, enabled nodes with positive f32 weights contribute.
    Samples and loads have columns (value, dx, dy, dz) in world units.
    totals always contains (W, dW) before normalization. center and moment
    use weights divided by W in either mode. rank uses grid units.
    Rebuild on every call, including after in-place changes to points or mask.
    Empty rows have supported=False, rank zero and NaN moments. They return
    zero samples and contribute nothing to scatter.
    """
    points, first, spacing, values, loads = (
        np.ascontiguousarray(x, np.float32) for x in (points, first, spacing, values, loads)
    )
    mask = np.ascontiguousarray(mask, np.int32)
    n = len(points)
    if not n or points.shape != (n, 3) or loads.shape != (n, 4):
        raise ValueError("expected nonempty XYZ points and one four-component load per point")
    if mask.ndim != 3 or 0 in mask.shape or mask.shape != values.shape or first.shape != (3,) or spacing.shape != (3,):
        raise ValueError("expected matching 3D grids and XYZ first and spacing")
    indices = np.zeros((n, 27, 3), np.int32)
    rows = np.zeros((n, 27, 4), np.float32)
    counts = np.empty((n, 3), np.int32)
    totals = np.empty((n, 4), np.float32)
    samples = np.empty_like(totals)
    scatter = np.zeros_like(values)
    _transfer(points, first, spacing, mask, values, loads, normalize, indices, rows, counts, totals, samples, scatter)
    if not counts[:, 0].all():
        raise ValueError("invalid quadratic stencil")

    # Accumulate the normalized central moment in grid units first. This
    # keeps the diagnostic rank independent of units and the world origin.
    weights = rows[:, :, 0].astype(float)
    supported = totals[:, 0] > 0
    weights /= np.where(supported, weights.sum(1), 1)[:, None]
    mean = np.einsum("ij,ija->ia", weights, indices)
    delta = indices - mean[:, None, :]
    moment = np.einsum("ij,ija,ijb->iab", weights, delta, delta)
    rank = np.linalg.matrix_rank(moment, tol=1e-12)
    center = first + mean * spacing
    moment *= np.outer(spacing.astype(float), spacing)
    center[~supported] = np.nan
    moment[~supported] = np.nan
    return SimpleNamespace(
        outside=counts[:, 1],
        masked=counts[:, 2],
        totals=totals,
        supported=supported,
        center=center,
        moment=moment,
        rank=rank,
        samples=samples,
        scatter=scatter,
    )


def face(axis):
    """One component of an 8 x 8 x 8 box with its lower corner at zero."""
    h = np.array([0.25, 0.5, 1], np.float32)
    normal = np.eye(3, dtype=np.int32)[axis]
    first = 0.5 * h * (1 - normal.astype("f"))
    ijk = np.moveaxis(np.indices(8 + normal), 0, -1)
    return first, h, ijk


def run():
    # Each column of errors compares a normalized sample to the field at p.
    omega = np.array([1, 2, 3])
    affine = np.array([[2, -1, 3], [1, 4, -2], [-3, 2, 1]])
    print("face case outside masked W rank center moment(xx yy zz xy xz yz) errors(const rot affine)")
    for axis in range(3):
        first, h, ijk = face(axis)
        xyz = first + ijk * h
        fields = (np.ones(xyz.shape[:-1]), np.cross(omega, xyz)[..., axis], 1 + xyz @ affine[axis])
        p = 3.25 * h
        edge = p.copy()
        edge[axis] = 0.2 * h[axis]
        t = ijk[..., (axis + 1) % 3]
        full = np.ones(t.shape, bool)
        for name, point, mask in (
            ("full", p, full),
            ("one-sided", p, t >= 3),
            ("plane", p, t == 3),
            ("empty", p, ~full),
            ("edge", edge, full),
            ("both", edge, t >= 3),
        ):
            exact = [1, np.cross(omega, point)[axis], 1 + point @ affine[axis]]
            errors = []
            for values, target in zip(fields, exact):
                r = transfer([point], first, h, mask, values, [[1, 0, 0, 0]], normalize=True)
                errors.append(r.samples[0, 0] - target if r.supported[0] else np.nan)
            m = r.moment[0]
            entries = m[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
            print(
                "xyz"[axis],
                name,
                r.outside[0],
                r.masked[0],
                r.totals[0, 0],
                r.rank[0],
                r.center[0].round(6),
                entries.round(6),
                np.round(errors, 6),
            )

        # Mixed truncation. Pair the affine value and all three derivatives
        # with a load, then compare with the work on the original grid.
        load = np.array([[1, 0.5, -1, 0.25]])
        for normalize in (False, True):
            r = transfer([edge], first, h, t >= 3, fields[2], load, normalize=normalize)
            error = np.vdot(load, r.samples) - np.vdot(fields[2], r.scatter)
            mode = "normalized" if normalize else "raw"
            print("xyz"[axis], mode, "affine (value, gradient)", r.samples[0], "pair error", f"{error:.3g}")


if __name__ == "__main__":
    arch = getattr(ti, sys.argv[1] if len(sys.argv) > 1 else "cpu")
    ti.init(arch=arch, enable_fallback=False, fast_math=False, offline_cache=False)
    assert ti.cfg.arch == arch
    run()
