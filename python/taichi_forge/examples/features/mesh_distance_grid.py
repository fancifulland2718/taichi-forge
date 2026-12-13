"""A reusable local mesh grid with explicit, whole-configuration rebuilds."""

import math
import sys

import numpy as np
import taichi_forge as ti

from taichi_forge.examples.features.surface_side import orientation, side


@ti.func
def node_position(first, h, index):
    return first + ti.max(0.0, ti.cast(index, ti.f32) * h)


@ti.func
def unravel(i, n):
    return ti.math.ivec3(i // (n[1] * n[2]), i // n[2] % n[1], i % n[2])


@ti.kernel
def measure(
    tree: ti.template(),
    attrs: ti.template(),
    x: ti.types.ndarray(ti.math.vec3, 1),
    first: ti.math.vec3,
    h: ti.math.vec3,
    start: ti.i32,
    count: ti.i32,
    outward: ti.i32,
    values: ti.types.ndarray(ti.f32, 3),
    local: ti.types.ndarray(ti.i32, 3),
):
    for offset in range(count):
        index = unravel(start + offset, ti.math.ivec3(values.shape))
        p = node_position(first, h, index)
        hit = tree.closest_point(p, x)
        r = side(p, hit, attrs, x, outward)
        # Preserve unsigned distance even when a sign is unavailable.
        values[index] = ti.select(r.valid, r.distance, ti.math.inf)
        local[index] = r.local_side


@ti.kernel
def verify(
    surface: ti.template(),
    x: ti.types.ndarray(ti.math.vec3, 1),
    first: ti.math.vec3,
    h: ti.math.vec3,
    start: ti.i32,
    count: ti.i32,
    outward: ti.i32,
    values: ti.types.ndarray(ti.f32, 3),
    local: ti.types.ndarray(ti.i32, 3),
    mask: ti.types.ndarray(ti.i32, 3),
    clearance: ti.types.ndarray(ti.f32, 3),
):
    for offset in range(count):
        index = unravel(start + offset, ti.math.ivec3(values.shape))
        p = node_position(first, h, index)
        sense = local[index] * outward
        mask[index] = 0
        clearance[index] = 0.0
        if sense != 0:
            angle = 0.0
            lower = ti.math.inf
            # Check all triangles independently of the closest-hit walk.
            # A winning triangle alone cannot supply a lower bound.
            for row in range(surface.count):
                ids = surface.indices(row)
                a, b, c = x[ids[0]], x[ids[1]], x[ids[2]]
                gap = ti.max(ti.min(a, b, c) - p, p - ti.max(a, b, c), 0.0)
                lower = ti.min(lower, gap.max())
                u, v, w = a - p, b - p, c - p
                lu, lv, lw = u.norm(), v.norm(), w.norm()
                denominator = lu * lv * lw + u.dot(v) * lw + v.dot(w) * lu + w.dot(u) * lv
                angle += ti.atan2(u.dot(v.cross(w)), denominator)
            expected = ti.select(sense < 0, 2.0 * math.pi, 0.0)
            if ti.abs(ti.abs(angle) - expected) < 0.01:
                mask[index] = 1
                values[index] *= sense
                # Round a positive normal f32 gap down one representable step.
                if 0.0 < lower < ti.math.inf:
                    clearance[index] = ti.bit_cast(ti.bit_cast(lower, ti.i32) - 1, ti.f32)


@ti.func
def inside_ball(p, first, h, values: ti.template(), mask: ti.template(), clearance: ti.template()):
    """Return -1 inside, +1 outside, 0 when exact classification is required."""
    s = ti.geometry.grid_stencil(p, first, h, ti.math.ivec3(values.shape))
    negative, positive = False, False
    if s.covered:
        for i, j, k in ti.static(ti.ndrange(2, 2, 2)):
            index = s.base + ti.math.ivec3(i, j, k)
            if mask[index] != 0:
                center = node_position(first, h, index)
                r = (p - center).norm()
                guard = 16.0 * 2.0**-23 * (ti.abs(p).max() + ti.abs(center).max() + h.max())
                if r + guard < clearance[index]:
                    negative = negative or values[index] < 0
                    positive = positive or values[index] > 0
    return ti.cast(positive, ti.i32) - ti.cast(negative, ti.i32)


@ti.kernel
def query(
    points: ti.types.ndarray(ti.math.vec3, 1),
    first: ti.math.vec3,
    h: ti.math.vec3,
    values: ti.types.ndarray(ti.f32, 3),
    mask: ti.types.ndarray(ti.i32, 3),
    clearance: ti.types.ndarray(ti.f32, 3),
    out: ti.types.ndarray(ti.i32, 1),
):
    for i in range(points.shape[0]):
        out[i] = inside_ball(points[i], first, h, values, mask, clearance)


class ShellGrid:
    """One topology and layout. Version tokens belong to the caller.

    first is node zero, or lower + 0.5*h for cell centers. A different
    topology, storage permutation or layout needs another instance.
    """

    def __init__(self, data, shape, first, h, *, vertex_map=None, face_order=None, chunk=32768):
        self.data = data
        self.shape = tuple(shape)
        self.size = math.prod(int(n) for n in self.shape)
        self.first = np.array(first, dtype="f", copy=True)
        self.h = np.array(h, dtype="f", copy=True)
        if (
            len(self.shape) != 3
            or any(not isinstance(n, (int, np.integer)) or not 2 <= n <= 2**24 for n in self.shape)
            or self.size > 2**31 - 1
            or not isinstance(chunk, int)
            or chunk < 1
        ):
            raise ValueError("expected three grid extents and a positive chunk size in the i32 range")
        for a in (self.first, self.h):
            if a.shape != (3,) or not np.isfinite(a).all():
                raise ValueError("expected finite xyz vectors")
            a.flags.writeable = False
        for n, start, step in zip(self.shape, self.first, self.h):
            nodes = start + np.arange(n, dtype="f") * step
            if not np.isfinite(nodes).all() or np.any(np.diff(nodes) <= 0):
                raise ValueError("grid nodes must be distinct and increasing in local f32 coordinates")
        self.chunk = min(chunk, self.size)
        self.mesh = data.mesh(vertex_map=vertex_map, face_order=face_order)
        self.rows = np.arange(len(data.positions)) if vertex_map is None else np.argsort(vertex_map)
        self.tree = self.mesh.faces.build_bvh(self.mesh.positions)
        self.attrs = data.corners(self.mesh, features=True)
        self.x = ti.Vector.ndarray(3, ti.f32, len(self.rows))
        self.values = ti.ndarray(ti.f32, self.shape)
        self.local = ti.ndarray(ti.i32, self.shape)
        self.mask = ti.ndarray(ti.i32, self.shape)
        self.clearance = ti.ndarray(ti.f32, self.shape)
        self.revision = None

    def rebuild(self, logical, revision, *, embedded=False):
        """Build all arrays from one f32 position snapshot, including on in-place edits."""
        self.revision = None
        x = np.asarray(logical, dtype="f")
        if revision is None or x.shape != self.data.positions.shape or not np.isfinite(x).all():
            raise ValueError("expected a revision and finite logical positions")
        outward = orientation(self.data, x, embedded=embedded)
        self.x.from_numpy(x[self.rows])
        self.attrs.refresh(self.x)
        self.tree.refit(self.x)
        for start in range(0, self.size, self.chunk):
            args = (
                self.x,
                self.first,
                self.h,
                start,
                min(self.chunk, self.size - start),
                outward,
                self.values,
                self.local,
            )
            measure(self.tree, self.attrs, *args)
            verify(self.mesh.faces, *args, self.mask, self.clearance)
        self.revision = revision

    def classify(self, points, out, revision):
        if self.revision is None or self.revision != revision:
            raise ValueError("rebuild the grid for this revision")
        n = points.shape[0]
        expected = (n, 3) if isinstance(points, np.ndarray) else (n,)
        if n > 2**31 - 1 or points.shape != expected or out.shape != (n,):
            raise ValueError("expected one output per vec3 query in the i32 range")
        query(points, self.first, self.h, self.values, self.mask, self.clearance, out)


def example():
    shell = ti.geometry.SurfaceData.washer(0.31, 0.77, 0.18, 20)
    volume = ShellGrid(shell, (17, 17, 17), [-1] * 3, [0.125] * 3)
    volume.rebuild(shell.positions, 1, embedded=True)
    points = ti.Vector.ndarray(3, ti.f32, 3)
    out = ti.ndarray(ti.i32, 3)
    for shift in [0.0, 0.005]:
        points.from_numpy(np.array([[0, 0, 0.02], [0.5, 0, shift], [0.77, 0, 0]], "f"))
        volume.classify(points, out, 1)
        print("outside +1, inside -1, needs fallback 0", out.to_numpy())


if __name__ == "__main__":
    arch = getattr(ti, sys.argv[1] if len(sys.argv) > 1 else "cpu")
    ti.init(arch=arch, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    example()
