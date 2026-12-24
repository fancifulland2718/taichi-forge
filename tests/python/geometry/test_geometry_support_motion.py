from fractions import Fraction

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._differential.support_motion import Packet, SupportMotion, linearize, packet, support_jvp, support_vjp
from taichi_forge.geometry._material.world_surface import WorldSurface

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS

FACES = np.array([[0, 1, 2], [1, 0, 3]])
FOLD = np.array([[0, 0, 0], [1, 0, 0], [0, 1, -1], [0, -1, -1]], "f")
TAG = (0, 1, 0, 0)


def test_feature_boundaries():
    p = np.array([0.5, 0.25, 1.0])
    for order in ([0, 1], [1, 0]):
        f = FACES[order, ::-1]
        m = SupportMotion(4, f, sources=order, corners=f)
        h = m.resolve(FOLD, p, TAG)
        assert h.nodes == (0, 1) and h.sources == (0, 1) and h.corner_ok
        assert h.weights == (Fraction(1, 2),) * 2
        assert h.residual == (0, Fraction(-1, 4), -1)
        with pytest.raises(ValueError, match="stale"):
            h.check((0, 2, 0, 0))
        y = FOLD.copy()
        y[1, 0] = 1.25
        r = m.resolve(y, p, TAG)
        assert r.sliding_ok and r.weights == (Fraction(3, 5), Fraction(2, 5))
        proof = m.trace(FOLD, p, y - FOLD, np.zeros(3), np.float32(1))
        assert proof.status == "stable"
        assert m._subset(proof.rows).resolve(y, p, TAG) == r
        v = np.array([0.0, 1.0, 0.0])
        assert m.trace(FOLD, p, np.zeros_like(y), v, 0.75).status == "stable"
        assert m.resolve(y, p + 0.75 * v, TAG).reason == "feature boundary"
        assert m.trace(FOLD, p, np.zeros_like(y), v, 1).status == "changed"
        assert m.resolve(y, p + v, TAG).nodes == (0, 1, 2)
    # Equal coordinates do not identify a degree of freedom.
    m = SupportMotion(6, np.arange(6).reshape(2, 3))
    y = FOLD[FACES].reshape(-1, 3)
    assert m.resolve(y, p, TAG).reason == "different dofs"
    y[3:] += np.array([0.0, 0.0, 2.0])
    y[5, 2] = 3
    assert m.resolve(y, p, TAG).reason == "different points"
    # No adjacent-face-only shortcut.
    m = SupportMotion(7, np.vstack([FACES, [4, 5, 6]]))
    tri = FOLD[:3].copy()
    y = np.vstack([FOLD, tri])
    assert not m.resolve(y, p, TAG).gap_ok
    y[4:, 2] += 0.01
    assert m.resolve(y, p, TAG).sources == (2,)


def test_flat_seam_and_layers():
    y = FOLD.copy()
    y[:, 2] = 0
    m = SupportMotion(4, FACES)
    p = np.array([0.5, 0.0, 1.0])
    h = m.resolve(y, p, TAG)
    assert h.gap_ok and not h.sliding_ok and not h.corner_ok
    for sign in [-1, 1]:
        q = p + [0.0, sign * 2**-12, 0.0]
        hit = m.resolve(y, q, TAG)
        weights = np.array(hit.weights, float)
        val = weights @ np.array([0.0, 0.0, 1.0, 2.0])[list(hit.nodes)]
        assert val / (q[1] - p[1]) == (1 if sign > 0 else -2)
        assert hit.sources == (int(sign < 0),)
    assert m.resolve(y, p - [0.0, 0.0, 1.0], TAG).reason == "zero distance"
    assert m.resolve(y * 0, p, TAG).reason == "degenerate"
    layers = SupportMotion(6, np.arange(6).reshape(2, 3), sources=[9, 0])
    x = np.tile(y[:3], (2, 1))
    x[3:, 2] = -(2.0**-28)
    assert np.float32(1 + 2.0**-28) == 1
    assert layers.resolve(x, p, TAG).sources == (9,)


def test_hidden_switch_and_grazing():
    m = SupportMotion(6, np.arange(6).reshape(2, 3))
    x = np.array(
        [[-2, -1, 1], [2, -1, 1], [0, 2, 1], [-4, -1, 0.5], [-4, 1, 0.5], [-3, 0, 0.5]],
        float,
    )
    v = np.zeros_like(x)
    v[3:, 0] = 16
    p = np.zeros(3)
    for t in (0, 0.5, 1):
        assert m.resolve(x + t * v, p, TAG).sources == (0,)
    # Exterior squared residuals at the two crossing parameters are
    # (s+1)^2+1/4 and s^2+1/4. At equality the squared horizontal
    # component is exactly 3/4. Bracket both irrational roots.
    for edge, sign in ((3 - np.sqrt(3) / 2, 1), (4 + np.sqrt(3) / 2, -1)):
        for side in (1, -1):
            y = x + v * ((edge + side * 2**-32) / 16)
            assert m.resolve(y, p, TAG).sources == (int(sign == side),)
    assert m.trace(x, p, v, p, 1, budget=1).status == "unknown"
    t = m.trace(x, p, v, p, 1)
    assert t.status == "changed" and t.witness == Fraction(1, 4)
    # Grazing only at the competitor's tip. Never certify an isolated tie.
    x[3:] = [[-1, 1, 1], [-1, 2, 1], [-1, 0, 1]]
    x[3, 0] = -2
    v[3:, 0] = 2
    assert m.resolve(x + 0.5 * v, p, TAG).sources == (0, 1)
    r = m.trace(x, p, v, p, 1, budget=10)
    assert r.status == "unknown" and 0 < r.prefix < Fraction(1, 2)
    x[3:, 2] += 1
    assert m.trace(x, p, v, p, 1).status == "stable"


@test_utils.test(arch=ARCHS, fast_math=False)
def test_gap_only_and_strict_edge():
    mapping = np.array([2, 0, 3, 1])
    pos = np.empty_like(FOLD)
    pos[mapping] = FOLD
    mesh = ti.Mesh(pos, FACES, vertex_map=mapping)
    x, v, out = [ti.Vector.field(3, ti.f32, shape=4) for _ in range(3)]
    view = WorldSurface(mesh.faces, 1, x, v, out, rows=[1, 0])
    motion = SupportMotion.from_world(view)
    data = Packet.field(shape=())

    @ti.kernel
    def check() -> ti.types.vector(8, ti.f32):
        rec = data[None]
        stamp = ti.Vector([0, view.version[0], 0, 0])
        m = linearize(view, rec, stamp)
        z = ti.math.vec3(0.0)
        e = ti.Vector([0.0, 0.0, 1.0])
        dx = ti.Matrix.rows([e, e, e])
        j = support_jvp(m, stamp, dx, z, 0.0)
        g = support_vjp(m, stamp, z, e, z, 1.0)
        for i in ti.static(range(3)):
            out[rec.ids[i]] += ti.Vector([g.x[i, k] for k in ti.static(range(3))])
        return ti.Vector(
            [
                ti.cast(j.gap_ok, ti.f32),
                ti.cast(j.sliding_ok, ti.f32),
                ti.cast(j.corner_ok, ti.f32),
                j.gap,
                j.point.z,
                (dx * g.x).sum(),
                g.center.z,
                g.radius,
            ]
        )

    for step in range(2):
        if step:
            pos[:, 2] = 0
        x.from_numpy(pos)
        view.update_all()
        if step:
            np.testing.assert_array_equal(check(), np.zeros(8))
        out.fill(0.0)
        h = motion.resolve(pos, np.array([0.5, 0.0, 1.0]), (0, step + 1, 0, 0))
        data[None] = packet(h)
        np.testing.assert_allclose(
            check(), [1, 1 - step, 0, -1, 1 - step, -step, 1, -1]
        )
        np.testing.assert_allclose(
            out.to_numpy()[mapping, 2], [-step * 0.5, -step * 0.5, 0, 0]
        )

    # An exact positive inactive slack below the f32 exclusion band.
    # The edge gradients still exist. At the boundary only distance remains.
    pos[mapping] = FOLD
    x.from_numpy(pos)
    view.update_all()
    for j, off in enumerate((2.0**-18, 0.0)):
        h = motion.resolve(pos, np.array([0.5, 1.0 - off, 1.0]), (0, 3, 0, 0))
        data[None] = packet(h)
        ans = np.array(check())
        assert ans[0] == 1 and ans[1] == 1 - j
        assert abs(ans[3] + 1 / np.hypot(1, 1 - off)) < 2e-7
