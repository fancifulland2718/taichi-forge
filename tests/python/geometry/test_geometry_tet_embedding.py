import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._material.tet_embedding import TetIndex

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


def pair():
    return (
        np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [1, 0, 0]], "f"),
        np.array([[0, 2, 1, 3], [0, 1, 2, 4]], "i"),
        np.array([[[-0.5, 0.125, 0], [0.5, 0.125, 0], [0, 0.625, 0]]], "f"),
    )


@test_utils.test(arch=ARCHS, fast_math=False)
def test_hidden_work_error_and_transpose():
    x, t, q = pair()
    for order in ([0, 1, 2, 3], [3, 1, 2, 0]):
        perm = np.array([3, 2, 0, 1, 4])
        physical = np.empty_like(x)
        physical[perm] = x
        m = ti.Mesh(physical, t[:, order], vertex_map=perm)
        tree = TetIndex(m)
        fine = tree.split(q)
        coarse = tree.locate(q[0])
        w = np.zeros_like(x)
        w[:, 2] = abs(physical[:, 0])
        assert len(fine.cells) == 6 and (fine.boundary_face >= 0).all()
        np.testing.assert_array_equal(fine.gather(physical), fine.source_weights @ q[0])
        np.testing.assert_array_equal(fine.gather(w)[:, 2], abs(fine.gather(physical)[:, 0]))
        assert coarse.gather(w)[:2, 2].mean() == 0.5
        assert tree.locate(q[0, :2].mean(0, keepdims=True)).gather(w)[0, 2] == 0
        for b, loads, work in [
            (fine, fine.reference_load([[0, 0, 1]]), 1 / 6),
            (coarse, np.tile([0, 0, 1 / 3], (3, 1)), 1 / 3),
        ]:
            f = b.transpose(loads)
            np.testing.assert_allclose(f.sum(0), [0, 0, 1])
            np.testing.assert_allclose(np.cross(physical, f).sum(0), [7 / 24, 0, 0], atol=1.0e-15)
            assert (w * f).sum() == pytest.approx(work)
            assert (b.gather(w) * loads).sum() == pytest.approx(work)
        dev = ti.Vector.ndarray(3, ti.f32, shape=6)
        nodes = ti.Vector.ndarray(3, ti.f32, shape=5)
        fine.interpolate(m, m.positions, dev)
        np.testing.assert_allclose(dev.to_numpy(), fine.gather(physical))
        nodes.from_numpy(w)
        fine.interpolate(m, nodes, dev)
        np.testing.assert_allclose(dev.to_numpy(), fine.gather(w))
        nodes.fill(0)
        loads0 = fine.reference_load([[0, 0, 1]]).astype("f")
        dev.from_numpy(loads0)
        fine.scatter_add(m, dev, nodes)
        np.testing.assert_allclose(nodes.to_numpy(), fine.transpose(loads0), atol=1e-7)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_shared_incidence_and_ambiguous_ownership():
    x, t, q = pair()
    tree = TetIndex(ti.Mesh(x, t))
    assert tree.locate(x[:3]).cells.tolist() == [0] * 3
    shared = tree.split(x[None, :3])
    assert len(shared.cells) == 3 and (shared.cells == 0).all() and (shared.boundary_face == -1).all()
    with pytest.raises(ValueError, match="candidate capacity"):
        tree.locate(x[:1], capacity=1)
    with pytest.raises(ValueError, match="piece capacity"):
        tree.split(q, max_pieces=1)
    with pytest.raises(ValueError, match="outside"):
        tree.locate(np.ones((1, 3), "f"))
    with pytest.raises(ValueError, match="degenerate triangle"):
        tree.split(np.zeros((1, 3, 3), "f"))
    for shift in (0, 3):
        a = x[:4]
        u = TetIndex(ti.Mesh(np.vstack([a, a + np.array([shift, 0, 0], "f")]), np.array([[0, 1, 2, 3], [4, 5, 6, 7]])))
        if shift == 0:
            with pytest.raises(ValueError, match="overlap"):
                u.locate(a[:1])
            with pytest.raises(ValueError, match="overlap"):
                u.split(a[None, :3])
        else:
            with pytest.raises(ValueError, match="incomplete"):
                u.split(np.array([[a[1], a[3], [3, 0, 0]]], "f"))


@test_utils.test(arch=ARCHS, fast_math=False)
def test_material_binding_and_generation():
    x, t, q = pair()
    x[:, 2] *= 2.0**-26
    mesh = ti.Mesh(x, t)
    tree = TetIndex(mesh)
    p = x[t[0]].mean(0, keepdims=True)
    fixed = tree.locate(p)
    np.testing.assert_array_equal(fixed.weights, [[0.25] * 4])
    moved = x.copy()
    moved[3, 0] *= 0.5
    other = mesh.with_positions(moved)
    fixed.validate(other)
    tree.refit(other)
    assert tree.locate(p).weights[0, 3] == 0.5
    assert fixed.gather(moved)[0, 0] == -0.125
    with pytest.raises(ValueError, match="stale"):
        fixed.validate(ti.Mesh(x, t[::-1]))
    for val, reason in [(0, "degenerate"), (1, "inverted")]:
        moved[3, 0] = val
        with pytest.raises(ValueError, match=reason):
            fixed.validate(mesh.with_positions(moved))


@test_utils.test(arch=ARCHS, fast_math=False)
def test_separate_corner_seams_and_affine_controls():
    x, t, q = pair()
    tree = TetIndex(ti.Mesh(x, t))
    # Coincident render faces have different source attributes. Each carries
    # exactly its own integrated total, including across the cell interface.
    b = tree.split(np.concatenate([q, q]))
    for i in range(2):
        mask = b.source == i
        assert b.fraction[mask].sum() == pytest.approx(3)
        attr = np.array([[0, 1, 2], [10, 11, 12]])
        assert np.all(b.source_weights[mask] @ attr[i] >= 10 * i)
    totals = np.array([[1.0, -2, 3], [2, 4, -1]])
    f = b.transpose(b.reference_load(totals))
    np.testing.assert_allclose(f.sum(0), totals.sum(0))
    single = x[t[0, :3]][None] * 0.25 + x[t[0, 3]] * 0.25
    for tri in (q, single):
        fine = tree.split(tri)
        coarse = tree.locate(tri[0])
        field = x @ np.array([[1.0, 2.0, -1.0], [3.0, 2.0, 4.0], [0.0, -1.0, 7.0]]) + [0.1, 0.3, 0.4]
        np.testing.assert_allclose(fine.gather(field), fine.source_weights @ coarse.gather(field), atol=1.0e-14)
        if tri is single:
            assert len(fine.cells) == 3
            np.testing.assert_allclose(
                fine.transpose(fine.reference_load(totals[:1])), coarse.transpose(np.repeat(totals[:1] / 3, 3, axis=0))
            )
    # Same force and moment, distinct prescribed distributions.
    pts = np.array([[-0.25, 0.125, 0], [0.25, 0.125, 0], [0, 0.125, 0]], "f")
    weights = tree.locate(pts)
    v = weights.gather(abs(x[:, 0]))
    assert v @ [0.5, 0.5, 0] == 0.25 and v @ [0, 0, 1] == 0
    np.testing.assert_array_equal(pts[:2].mean(0), pts[2])
