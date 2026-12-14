"""Private position differentials of oriented triangles and two-face hinges."""

import numpy as np

import taichi_forge as ti

from .._core.storage import _field
from .._core.topology import SurfaceTopology
from .tri3 import _area_normal

__all__ = [
    "BOUNDARY",
    "COLLAPSED",
    "HingeTable",
    "NONMANIFOLD",
    "OK",
    "SINGULAR",
    "WINDING",
    "cross_vjp",
    "face",
    "face_jvp",
    "face_vjp",
    "hinge",
    "hinge_jvp",
    "hinge_vjp",
    "scatter_hinge",
]

OK, BOUNDARY, WINDING, NONMANIFOLD, COLLAPSED, SINGULAR = range(6)


class HingeTable:
    """Compact valid rows with directed physical IDs and original face IDs.

    Build once after fixing surface order and vertex permutation. The face
    with the smaller source ID defines the orientation of the shared edge.
    Inspect status in topology.incidence edge order for excluded rows.
    """

    def __init__(self, surface):
        tri = surface.vertices.to_numpy()
        sources = surface.source_face.to_numpy()
        if len(np.unique(sources)) != len(sources):
            raise ValueError("expected distinct source faces")
        self.topology = SurfaceTopology(surface._vertex_count, tri)
        inc = self.topology.incidence
        offsets, corners = inc.edge_corners
        status = np.zeros(len(inc.edges), "i")
        status[inc.boundary] = BOUNDARY
        status[inc.nonmanifold] = NONMANIFOLD
        status[inc.winding] = WINDING
        edges = np.flatnonzero(status == OK)
        pairs = corners[offsets[edges, None] + np.arange(2)]
        flip = sources[pairs[:, 0] // 3] > sources[pairs[:, 1] // 3]
        pairs[flip] = pairs[flip, ::-1]
        rows = pairs // 3
        k = pairs % 3
        f = rows[:, 0]
        ids = np.column_stack(
            (tri[f, (k[:, 0] + 1) % 3], tri[f, (k[:, 0] + 2) % 3], tri[f, k[:, 0]], tri[rows[:, 1], k[:, 1]])
        )
        if surface._mapped:
            ids = surface._map.to_numpy()[ids]
        bad = np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0, axis=1)
        status[edges[bad]] = COLLAPSED
        self.status = status
        self.edge_rows = edges[~bad]
        self.rows = rows[~bad]
        self.faces = sources[self.rows]
        self.vertices = ids[~bad]
        self.count = len(self.vertices)
        self.ids = _field(self.vertices) if self.count else None


@ti.func
def face(a, b, c):
    e, f = b - a, c - a
    twice, n = _area_normal(e, f)
    scale = ti.max(e.norm_sqr(), f.norm_sqr(), (e - f).norm_sqr())
    status = OK
    if twice == 0.0:
        status = COLLAPSED
    elif not (twice < ti.math.inf and twice > 2.0**-18 * scale):
        status = SINGULAR
    return ti.Struct(area=0.5 * twice, normal=n, status=status)


@ti.func
def face_jvp(a, b, c, da, db, dc):
    m = face(a, b, c)
    area = 0.0
    n = ti.math.vec3(0.0)
    if m.status == OK:
        dr = (db - da).cross(c - a) + (b - a).cross(dc - da)
        area = 0.5 * m.normal.dot(dr)
        n = (dr - 2.0 * area * m.normal) / (2.0 * m.area)
    return ti.Struct(area=area, normal=n, status=m.status)


@ti.func
def cross_vjp(a, b, c, seed):
    # Adjoint of (b-a) cross (c-a).
    y = (c - a).cross(seed)
    z = seed.cross(b - a)
    return -y - z, y, z


@ti.func
def face_vjp(a, b, c, area_seed, normal_seed):
    m = face(a, b, c)
    s = ti.math.vec3(0.0)
    if m.status == OK:
        tangent = normal_seed - m.normal.dot(normal_seed) * m.normal
        s = 0.5 * area_seed * m.normal + tangent / (2.0 * m.area)
    return cross_vjp(a, b, c, s)


@ti.func
def _from_faces(a, b, c, d, left, right, rest):
    """Faces follow (a,b,c), (b,a,d). Rest is a fixed angle in radians."""
    g0, g1, g2, g3 = ti.math.vec3(0.0), ti.math.vec3(0.0), ti.math.vec3(0.0), ti.math.vec3(0.0)
    status = ti.max(left.status, right.status)
    sine, cosine, raw, relative = 0.0, 0.0, 0.0, 0.0
    raw_ok, relative_ok = 0, 0
    if status == OK:
        edge = b - a
        length = edge.norm()
        axis = edge / length
        sine = axis.dot(left.normal.cross(right.normal))
        cosine = left.normal.dot(right.normal)
        raw = ti.atan2(sine, cosine)
        relative = ti.atan2(sine * ti.cos(rest) - cosine * ti.sin(rest), cosine * ti.cos(rest) + sine * ti.sin(rest))
        # Separate cut guards. The circle-valued differential survives both.
        raw_ok = ti.cast(ti.abs(raw) < ti.math.pi - 1.0e-4, ti.i32)
        relative_ok = ti.cast(ti.abs(relative) < ti.math.pi - 1.0e-4, ti.i32)
        # Each opposite point rotates about its projected point on the edge.
        g2 = -(0.5 * length / left.area) * left.normal
        g3 = -(0.5 * length / right.area) * right.normal
        g1 = -((c - a).dot(axis) * g2 + (d - a).dot(axis) * g3) / length
        g0 = -(g1 + g2 + g3)
    return ti.Struct(
        status=status,
        sine=sine,
        cosine=cosine,
        raw=raw,
        relative=relative,
        raw_ok=raw_ok,
        relative_ok=relative_ok,
        g0=g0,
        g1=g1,
        g2=g2,
        g3=g3,
    )


@ti.func
def hinge(a, b, c, d, rest):
    return _from_faces(a, b, c, d, face(a, b, c), face(b, a, d), rest)


@ti.func
def hinge_jvp(h, da, db, dc, dd):
    rate = h.g0.dot(da) + h.g1.dot(db) + h.g2.dot(dc) + h.g3.dot(dd)
    return ti.Struct(sine=h.cosine * rate, cosine=-h.sine * rate, raw=h.raw_ok * rate, relative=h.relative_ok * rate)


@ti.func
def hinge_vjp(h, sine_seed, cosine_seed, raw_seed, relative_seed):
    """Invalid angle channels have zero contribution. Inspect the flags first."""
    scale = sine_seed * h.cosine - cosine_seed * h.sine + raw_seed * h.raw_ok + relative_seed * h.relative_ok
    return scale * h.g0, scale * h.g1, scale * h.g2, scale * h.g3


@ti.func
def scatter_hinge(dst: ti.template(), ids, h, sine_seed, cosine_seed, raw_seed, relative_seed):
    a, b, c, d = hinge_vjp(h, sine_seed, cosine_seed, raw_seed, relative_seed)
    dst[ids[0]] += a
    dst[ids[1]] += b
    dst[ids[2]] += c
    dst[ids[3]] += d
