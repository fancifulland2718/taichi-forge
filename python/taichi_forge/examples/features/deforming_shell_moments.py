"""Raw f32 moments for small closed shells with fixed connectivity.

Run with cpu, cuda or vulkan. Keep positions and results on the device
between updates. For signs or normalization, use reference() on the same
configuration, even when the raw moments are finite and all faces pass.
"""

import sys

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._core.storage import _field, _vector_table
from taichi_forge.geometry._differential.tet4 import signed_tet_moments, volume_moments


_AREA_REL = 8.0 * 2.0**-23  # Eight f32 epsilons for the edge differences and cross product.
_Raw = ti.types.struct(
    origin=ti.math.vec3, volume=ti.f32, first=ti.math.vec3, second=ti.math.mat3, finite=ti.i32, faces_ok=ti.i32
)


@ti.data_oriented
class ShellMoments:
    """Borrow a zero-based vec3f Field in logical vertex order.

    After each position edit, call update() before reading raw[i] in
    diagnostics.components order. Use the moments only if both flags are
    set. faces_ok screens for unresolved triangle areas, including zero
    area. Call reference() to resolve flagged rows. A flat shell can pass
    both checks. Keep products through degree five in the normal f32
    range. Self-intersection is unchecked.
    """

    def __init__(self, topology, positions):
        _vector_table(positions)
        if not isinstance(positions, ti.Field) or positions.shape != (topology.vertex_count,):
            raise ValueError("expected one vec3f Field entry per logical vertex")
        parts = topology.diagnostics.components
        if not all(part.volume_applicable for part in parts):
            raise ValueError("expected consistently wound closed manifold components")

        # Group once, preserving winding and the host reference's apex ID.
        faces = topology.triangles[np.concatenate([part.faces for part in parts])]
        counts = np.array([len(part.faces) for part in parts])
        ends = counts.cumsum()
        starts = ends - counts
        apex = np.minimum.reduceat(faces.min(axis=1), starts)
        self.ranges = _field(np.column_stack((starts, ends, apex)))
        self.faces = _field(faces)
        self.topology = topology
        self.x = positions
        self.raw = _Raw.field(shape=len(parts))

    @ti.kernel
    def update(self):
        # One worker per small shell. Overwrite every row, including failures.
        for i in self.ranges:
            start, end, apex = self.ranges[i]
            o = self.x[apex]
            v, p, q = 0.0, ti.math.vec3(0.0), ti.math.mat3(0.0)
            finite, faces_ok = True, True
            for j in range(start, end):
                ia, ib, ic = self.faces[j]
                a, b, c = self.x[ia], self.x[ib], self.x[ic]
                # A rounded cross product can be nonzero even for collinear
                # points. Flag uncertain faces without dropping their terms.
                e, f = b - a, c - a
                n = e.cross(f)
                scale = ti.abs(e).max() * ti.abs(f).max()
                faces_ok = faces_ok & (ti.abs(n).max() > _AREA_REL * scale)
                t = signed_tet_moments(o, a, b, c)
                finite = finite & t.valid & (ti.abs(n) < ti.math.inf).all()
                v += t.volume
                p += t.first
                q += t.second

            # The reduction can overflow even if every contribution fits.
            finite = finite & (ti.abs(v) < ti.math.inf) & (ti.abs(p) < ti.math.inf).all()
            finite = finite & (ti.abs(q) < ti.math.inf).all()
            self.raw[i] = _Raw(origin=o, volume=v, first=p, second=q, finite=finite, faces_ok=faces_ok)

    def reference(self):
        """Read current positions for host admission, orientation and centroids."""
        return volume_moments(self.topology, self.x.to_numpy())


@ti.kernel
def moments_about(raw: ti.template(), point: ti.math.vec3, out: ti.template()):
    # Example consumer. Integrate [x - point, 1] times its transpose so
    # one readback covers all three moments, without dividing by volume.
    for i in raw:
        m = raw[i]
        block = ti.math.mat4(ti.math.nan)
        if m.finite and m.faces_ok:
            d = m.origin - point
            dp = d.outer_product(m.first)
            block[:3, :3] = m.second + dp + dp.transpose() + m.volume * d.outer_product(d)
            block[:3, 3] = m.first + m.volume * d
            block[3, :3] = block[:3, 3]
            block[3, 3] = m.volume
        out[i] = block


def two_boxes():
    box = ti.geometry.SurfaceData.box([1, 2, 3])
    t = box.triangles
    faces = np.stack((t, 8 + t[:, ::-1]), axis=1).reshape(-1, 3)
    x = np.tile(box.positions, (2, 1))
    x[8:, 0] += 16
    return ti.geometry.SurfaceTopology(len(x), faces), x


@ti.kernel
def deform(x: ti.template(), rest: ti.template(), t: ti.f32):
    for i in range(8, 16):
        a = rest[i]
        x[i] = a + t * ti.math.vec3(2.0 + a.y * 0.25, -3.0, 4.0 + a.z * 0.5)


if __name__ == "__main__":
    arch = {"cpu": ti.cpu, "cuda": ti.cuda, "vulkan": ti.vulkan}[sys.argv[1] if len(sys.argv) > 1 else "cpu"]
    ti.init(arch=arch, enable_fallback=False, offline_cache=False)
    top, points = two_boxes()
    x = ti.Vector.field(3, ti.f32, shape=len(points))
    rest = ti.Vector.field(3, ti.f32, shape=len(points))
    x.from_numpy(points)
    rest.from_numpy(points)
    shells = ShellMoments(top, x)
    out = ti.Matrix.field(4, 4, ti.f32, shape=shells.raw.shape)
    point = ti.math.vec3(2, -3, 4)
    for t in (0.0, 0.5, 1.0, 0.0):
        deform(x, rest, t)
        shells.update()
        moments_about(shells.raw, point, out)
        blocks = out.to_numpy()
        assert np.isfinite(blocks).all()
        print(t, blocks)
