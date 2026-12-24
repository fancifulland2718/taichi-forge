from decimal import Decimal as D
from decimal import localcontext
from fractions import Fraction as F

import numpy as np
import pytest
from taichi_forge.geometry._terrain.heightfield import Heightfield, _split
from taichi_forge.geometry._terrain.heightfield_sweep import sweep
from taichi_forge.geometry._collision.sweep import CLEAR, CONTACT, INITIAL, UNKNOWN
from taichi_forge.geometry._collision.sweep_exact import _features

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_earlier_tangent_and_rounded_endpoint():
    heights = np.zeros((3, 17), "f")
    heights[:, 10] = 1 / 8
    f = Heightfield(heights, (-1, 1), (-1, 1))
    q = np.tile(np.array([-0.5, 0, 3 / 16, 0.5, 0, 3 / 16, 5 / 64], "f"), (3, 1))
    q[1:, 6] = np.nextafter(q[0, 6], np.array([0, 1], "f"))
    old = sweep(f, q[:1])
    assert old.check()[0].lower == 45 / 64
    heights[:, 6] = 7 / 64
    f = f.replace(heights, (-1, 1), (-1, 1))
    with pytest.raises(ValueError, match="stale"):
        old.check()
    out = sweep(f, q).check()
    for row, ridge, vertical, z in zip(q, [0.25, 0.75, 0.25], [5, 4, 5], out):
        t = D(ridge) - (D(float(row[6])) ** 2 - (D(vertical) / 64) ** 2).sqrt()
        assert z.state == CONTACT and D(z.lower) <= t <= D(z.upper)
        assert 0 < z.safe32 < z.lower and not z.normal
        assert D(float(z.position32[0])) + D(".5") < t
    assert out[0].proof.interval == (F(1, 4),) * 2
    # Merely rounding time down would store the exact tangent point.
    naive = np.nextafter(np.float32(0.25), np.float32(0))
    assert np.float32(float(naive) - 0.5) == -0.25
    assert out[0].safe32 < naive
    # Make the early crest a single knot. A later planar hit is known,
    # but no contracted triangle can prove this isolated bilinear touch.
    heights[0, 6] = heights[2, 6] = 0
    f = f.replace(heights, (-1, 1), (-1, 1))
    pending = sweep(f, q[:1], budget=96).check()[0]
    assert pending.state == UNKNOWN and not pending.safe32 and pending.patches <= 96


@test_utils.test(arch=ARCHS, fast_math=False)
def test_closed_graph_and_initial_side():
    f = Heightfield(np.zeros((2, 2), "f"), (0, 1), (0, 1))
    q = np.array(
        [
            [0, 0, 0.25, 1, 1, 1, 0.25],
            [0, 0, 0.5, 0, 1, 0.25, 0.25],
            [1, 1, 0.5, 1, 1, 0.5, 0.25],
            [1, 0, 0.125, 1, 0, 0.125, 0.25],
            [0, 0.5, 0.75, 1, 0.5, -0.25, 0.25],
            [0, 0, -0.25, 0, 1, 0.5, 0.25],
            [0, 0, 0.5, 1.01, 1, 0.25, 0.25],
        ],
        "f",
    )
    z = sweep(f, q).check()
    assert [a.state for a in z] == [
        INITIAL,
        CONTACT,
        CLEAR,
        INITIAL,
        CONTACT,
        UNKNOWN,
        UNKNOWN,
    ]
    assert z[1].lower == z[1].upper == z[2].safe32 == 1
    assert z[4].lower == z[4].upper == 0.5 and z[4].normal == (0, 0, 1)
    assert z[4].position32[2] > 0.25
    assert [a.reason for a in z[-2:]] == ["below", "outside"]
    assert all(a.safe32 == 0 for a in (z[0], z[3], *z[-2:]))
    assert sweep(f, q[4:5], -1 / 16).check()[0].lower == 9 / 16
    assert sweep(f, q[4:5], 1 / 16).check()[0].upper == 7 / 16
    with pytest.raises(ValueError):
        sweep(f, q, -0.5)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_saddle_entry_and_contracted_certificate():
    f = Heightfield(np.array([[0, 0], [0, 1]], "f"), (0, 1), (0, 1))
    q = np.array([[0.5, 0.5, 1, 0.5, 0.5, -1, 1 / 16]], "f")
    unresolved = sweep(f, q, budget=1).check()[0]
    assert (
        unresolved.state == UNKNOWN and not unresolved.safe32 and not unresolved.proof
    )
    z = sweep(f, q).check()[0]
    mesh = sweep(f, q, linear=True).check()[0]
    assert z.state == mesh.state == CONTACT
    # Highest sphere center touching z=xy. At fixed distance from
    # (.5,.5), xy is maximal in the positive diagonal direction.
    with localcontext() as ctx:
        ctx.prec = 60
        a, b = D(".5"), D(".6")
        for _ in range(160):
            u = (a + b) / 2
            if (u - D(".5")) ** 2 * (2 + 1 / u**2) < D(1) / 256:
                a = u
            else:
                b = u
        first = (1 - u * u - (u - D(".5")) / u) / 2
        display = (1 - D(3).sqrt() / 16) / 2
        assert (
            D(z.lower)
            <= first
            <= D(z.upper)
            < D(mesh.lower)
            <= display
            <= D(mesh.upper)
        )
        assert D(float(z.position32[2])) > 1 - 2 * first
    assert 0 < z.upper - z.lower <= 5e-7
    cert = z.proof
    points = tuple(f.nodes)
    for child in cert.path:
        points = _split(points)[child]
    k = f.unit * 4 ** len(cert.path)
    a, b, c, d = points
    tri = ((a, b, c), (d, c, b))[cert.half]
    assert cert.contraction == F(abs(a[2] - b[2] - c[2] + d[2]), 4 * k) > 0
    # Use the same integer scale for the 112-bit root isolation.
    tri = [tuple(4 * x for x in v) for v in tri]
    k *= 4
    spans = _features(
        (k // 2, k // 2, k), (0, 0, -2 * k), k // 16 - int(k * cert.contraction), tri
    )
    assert any(span == cert.interval for span, _ in spans)
    assert cert.interval[1] <= z.upper
