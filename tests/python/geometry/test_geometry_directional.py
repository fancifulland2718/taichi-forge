import numpy as np
import pytest
from taichi_forge.geometry._collision.compound import Compound
from taichi_forge.geometry._collision.contact_patch import contact_regions
from taichi_forge.geometry._collision.directional import directional
from taichi_forge.geometry._collision.solid import Solid

from benchmarks.geometry_convex_pairs import identity_maps, prism
from tests import test_utils
from tests.python.geometry.test_geometry_convex_pairs import ARCHS, box

Z = (0, 0, 1)


def area(r):
    assert r.status == "ok"
    return sum(f.area for f in r.fragments)


def wedge(roll=0):
    xy = np.roll(np.array([[-768, -768], [768, -768], [768, 768], [-768, 768]]), roll, axis=0)
    p = prism(xy, 767)
    p.vertices[:4, 2] = p.vertices[:4, 0] / 128 - 2
    p.vertices[4:, 2] = 1534
    return p


def top(lo, hi):
    return box(((hi - lo) / 2, 900, 800), ((lo + hi) / 2, 0, -800))


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_current_surface_split_and_slot():
    p = top(-900, 900)
    a = Compound([p], 1)
    b = Compound([wedge()], 1)
    (patch,) = contact_regions(a, b, [[0, 0]], patch_budget=1)[1][0].patches
    assert patch.depth == 8 and len(patch.gaps) == 2
    for j in (0, 1):
        part = wedge(j)
        b = Compound([part], 1)
        blocks = [top(-900, 0), top(0, 900)]
        for base in [a, Compound(blocks[:: 1 - 2 * j], 1), Solid(p.vertices, p.triangles).place()]:
            for m, width in [(0, 1024), (2, 1280), (4, 1536)]:
                r = directional(base, b, Z, margin=m)
                assert area(r) == pytest.approx(width * 1536, abs=1.0e-8, rel=0)
                for f in r.fragments:
                    np.testing.assert_allclose(f.gap, f.xy @ f.gap_plane[:2] + f.gap_plane[2], atol=1e-12, rtol=0)
                    np.testing.assert_allclose(f.gap, f.a.world[:, 0] / 128 - 2, atol=1e-12, rtol=0)
                    np.testing.assert_allclose(f.a.world + f.gap[:, None] * Z, f.b.world, atol=1e-12)
                    np.testing.assert_allclose(
                        f.b.weights @ part.vertices[part.triangles[f.b.triangle]], f.b.world, atol=1e-12
                    )
    gap = Compound([top(-900, -128), top(128, 900)], 1)
    r = directional(gap, b, Z)
    assert area(r) == pytest.approx(768 * 1536)
    for f in r.fragments:
        x = f.a.world[:, 0]
        assert x.max() <= -128 or x.min() >= 128
    assert area(directional(b, a, -np.array(Z))) == pytest.approx(1024 * 1536)
    assert area(directional(b, a, Z)) == 0


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_visible_layers_cancel_cuts_and_deduplicate():
    # A occupies [-2,0] and [2,4]. Its first interval is split at -1.
    def slab(lo, hi):
        return box((1, 1, (hi - lo) / 2), (0, 0, (lo + hi) / 2))

    a = Compound([slab(-2, -1), slab(-1, 0), slab(2, 4)], 1)
    b = Compound([slab(0.5, 1), slab(4.5, 5)], 1)
    r = directional(a, b, Z, margin=8)
    assert area(r) == 8 and {(f.a.block, f.b.block) for f in r.fragments} == {(1, 0), (2, 1)}
    assert all((f.gap == 0.5).all() for f in r.fragments)
    assert not directional(a, b, Z, pairs=[(0, 0)], margin=8).fragments
    duplicate = Compound([slab(-2, 0), slab(-2, 0)], 1)
    assert area(directional(duplicate, b, Z, margin=0.5)) == 4
    assert area(directional(duplicate, b, Z, margin=np.nextafter(0.5, 0.0))) == 0
    nested = directional(duplicate, Compound([slab(-1.75, -1)], 1), Z)
    assert nested.status == "partial" and not nested.fragments and nested.uncertain
    assert area(directional(a, Compound([slab(0, 1)], 1), Z)) == 4


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_transform_small_slope_and_failure_contracts():
    p = wedge()
    p.vertices[:4, 2] = p.vertices[:4, 0] * 2.0**-24
    a, b = Compound([top(-900, 900)], 1), Compound([p], 1)
    for side in (False, True):
        if side:
            pose = identity_maps(1)
            pose[0, :, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
            pose[0, :, 3] = [128, -16, 2]
            a.update(pose)
            b.update(pose)
        n = (1, 0, 0) if side else Z
        assert area(directional(a, b, n)) == pytest.approx(768 * 1536)
        assert area(directional(a, b, n, max_depth=2.0**-16)) == pytest.approx(256 * 1536)
        for key in ("budget", "capacity"):
            r = directional(a, b, n, **{key: 1})
            assert r.status == key and not r.fragments and not r.uncertain
    with pytest.raises(ValueError):
        directional(a, b, [0, 0, 0])
    with pytest.raises(ValueError):
        directional(a, b, Z, pairs=[(0, 8)])


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_crossing_roofs_and_oblique_cut():
    # The exterior roof of the union changes inside a triangle.
    roofs = [top(-900, 900), top(-900, 900)]
    for k, f in enumerate(roofs):
        mask = f.vertices[:, 2] == 0
        f.vertices[mask, 2] = (-1) ** k * f.vertices[mask, 0] / 4
    cover = Compound([box((512, 512, 800), (0, 0, 864))], 1)
    a = Compound(roofs, 1)
    r = directional(a, cover, Z)
    assert area(r) == pytest.approx(512 * 1024)
    for v in r.fragments:
        assert np.all(abs(v.a.world[:, 0]) >= 256)
        np.testing.assert_allclose(v.gap, 64 - abs(v.a.world[:, 0]) / 4, atol=1.0e-12)
    assert area(directional(a, cover, Z, pairs=[(1, 0)])) == pytest.approx(256 * 1024)
    flat = Compound([top(-900, 900)], 1)
    d = np.array([1.0, 0.0, 1.0]) / np.sqrt(2)
    assert directional(flat, Compound([wedge()], 1), d, margin=2.0).status == "irrational_cut"
    assert directional(flat, cover, d).status == "ok"
    # A positive-area grazing side cannot silently disappear.
    g = directional(Compound([box()], 1), Compound([box(center=(1, 0, 1))], 1), [2.0**-40, 0.0, 1.0])
    assert g.status == "grazing" and not g.fragments
