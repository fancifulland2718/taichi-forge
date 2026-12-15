"""Local position differentials for oriented faces, hinges and open chains."""

from typing import Final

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
    "dihedral_angle",
    "face",
    "face_jvp",
    "face_vjp",
    "hinge",
    "hinge_jvp",
    "hinge_vjp",
    "scatter_hinge",
]

OK: Final[int] = 0
BOUNDARY: Final[int] = 1
WINDING: Final[int] = 2
NONMANIFOLD: Final[int] = 3
COLLAPSED: Final[int] = 4
SINGULAR: Final[int] = 5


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
def _dihedral(a, b, c, d, rest, orientation, min_quality, min_edge_squared, min_normal_squared):
    """Reversing one face shifts the angle by pi but preserves its rate."""
    edge = b - a
    ac, bd = c - a, d - b
    left, right = edge.cross(ac), (-edge).cross(bd)
    edge_squared = edge.norm_sqr()
    l2, r2 = left.norm_sqr(), right.norm_sqr()
    status = OK
    if l2 == 0.0 or r2 == 0.0 or edge_squared == 0.0:
        status = COLLAPSED
    elif not (
        0.0 <= min_edge_squared < edge_squared < ti.math.inf
        and 0.0 <= min_normal_squared < l2 < ti.math.inf
        and min_normal_squared < r2 < ti.math.inf
        and min_quality >= 0.0
    ):
        status = SINGULAR
    elif min_quality > 0.0:
        lscale = ti.max(edge_squared, ac.norm_sqr(), (c - b).norm_sqr())
        rscale = ti.max(edge_squared, bd.norm_sqr(), (d - a).norm_sqr())
        if not (ti.sqrt(l2) > min_quality * lscale and ti.sqrt(r2) > min_quality * rscale):
            status = SINGULAR

    g0, g1, g2, g3 = ti.math.vec3(0.0), ti.math.vec3(0.0), ti.math.vec3(0.0), ti.math.vec3(0.0)
    sine, cosine, raw, relative = 0.0, 0.0, 0.0, 0.0
    raw_ok, relative_ok = 0, 0
    if status == OK:
        length = ti.sqrt(edge_squared)
        axis = edge / length
        n0, n1 = left / ti.sqrt(l2), right / ti.sqrt(r2)
        sine = orientation * axis.dot(n0.cross(n1))
        cosine = orientation * n0.dot(n1)
        raw = ti.atan2(sine, cosine)
        # Separate cut guards. The circle-valued differential survives both.
        raw_ok = ti.cast(ti.abs(raw) < ti.math.pi - 1.0e-4, ti.i32)
        if rest == 0.0:
            relative = raw
            relative_ok = raw_ok
        elif ti.abs(rest) < ti.math.inf:
            relative = ti.atan2(sine * ti.cos(rest) - cosine * ti.sin(rest), cosine * ti.cos(rest) + sine * ti.sin(rest))
            relative_ok = ti.cast(ti.abs(relative) < ti.math.pi - 1.0e-4, ti.i32)
        # Each opposite point rotates about its projected point on the edge.
        g2 = -(length / ti.sqrt(l2)) * n0
        g3 = -(length / ti.sqrt(r2)) * n1
        g1 = -(ac.dot(axis) * g2 + (d - a).dot(axis) * g3) / length
        g0 = -(g1 + g2 + g3)
    return ti.Struct(
        status=status,
        edge_squared=edge_squared,
        left_squared=l2,
        right_squared=r2,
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
def hinge(a, b, c, d, rest, min_quality=2.0**-18):
    """Signed angle from (a,b,c) to (b,a,d) about b-a, in radians.

    The dimensionless quality is twice the face area divided by the square of
    its longest edge. Both faces must exceed min_quality. Zero disables this
    relative threshold for callers applying their own edge and area bounds.
    edge_squared is the squared shared length. left_squared and right_squared
    are the squared norms of the unnormalized face normals.

    With status == 0, g0 through g3 differentiate the local rotation in input
    order. Check raw_ok and relative_ok separately before differentiating the
    principal angles raw and relative (relative to the fixed rest angle).
    The sine and cosine remain differentiable across either angle cut.
    """
    return _dihedral(a, b, c, d, rest, 1.0, min_quality, 0.0, 0.0)


@ti.func
def dihedral_angle(p0, p1, p2, p3, rest, min_edge_squared=1.0e-20, min_normal_squared=1.0e-20):
    """Signed rotation from (p0,p1,p2) to (p1,p2,p3) around p2-p1.

    The shared edge and both cross products must exceed their respective
    squared-norm thresholds. Same angle flags as hinge, with g0 through g3
    in chain order. Inputs are f32 positions and a fixed rest angle in radians.
    """
    h = _dihedral(p1, p2, p0, p3, rest, -1.0, 0.0, min_edge_squared, min_normal_squared)
    return ti.Struct(
        status=h.status, edge_squared=h.edge_squared, left_squared=h.left_squared, right_squared=h.right_squared,
        sine=h.sine, cosine=h.cosine, raw=h.raw, relative=h.relative, raw_ok=h.raw_ok, relative_ok=h.relative_ok,
        g0=h.g2, g1=h.g0, g2=h.g1, g3=h.g3,
    )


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
