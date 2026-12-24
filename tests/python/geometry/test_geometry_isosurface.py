import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._processing.isosurface import CellScan, extract, face_segments

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


def test_xyz_shared_edges_and_budget():
    shape = (5, 6, 7)
    first = np.array([-1.0, 0.25, -2.0])
    step = np.array([0.5, 0.25, 0.125])
    x = first + np.moveaxis(np.indices(shape), 0, -1) * step
    n = np.array([0.75, -0.25, 1.0])
    grid = x @ n
    reference = extract(grid, first, step, -1.125 + 1 / 64)
    other = extract(grid, first, step, -1.125 + 1 / 64, block_size=2, reverse=True)
    for attr in ("positions", "cells", "faces", "nodes", "fraction", "tetrahedra"):
        np.testing.assert_array_equal(getattr(reference, attr), getattr(other, attr))
    a, b, c = other.positions[other.faces].transpose(1, 0, 2)
    assert np.all(np.cross(b - a, c - a) @ n < 0)
    assert len(np.unique(other.nodes, axis=0)) == len(other.positions)
    np.testing.assert_allclose(other.interpolate(x), other.positions, atol=2e-7)
    np.testing.assert_allclose(other.interpolate(grid), -1.125 + 1 / 64)
    top = other.topology()
    assert not len(top.incidence.nonmanifold) and not len(top.incidence.winding)
    for edge in top.incidence.edges[top.incidence.boundary]:
        p = other.positions[edge]
        assert np.any((p == first).all(0) | (p == x[-1, -1, -1]).all(0))
    for cap in ((len(a) * 10, len(a) - 1), (len(other.positions) - 1, len(a))):
        with pytest.raises(OverflowError):
            extract(grid, first, step, -1.125 + 1 / 64, capacity=cap)
    with pytest.raises(ValueError):
        extract(grid, 1.0e9, 1.0)


def test_knots_unknown_and_band():
    z = np.full((3, 3, 3), -1.0, "f")
    z[1, 1, 1] = 1
    z[0, 1, 1] = 0
    a = extract(z, 0, 1)
    assert (a.nodes[:, 0] == a.nodes[:, 1]).sum() == 1
    assert len(a.topology().incidence.boundary) == 0
    assert a.topology().diagnostics.components[0].euler == 2
    mask = np.ones_like(z, dtype="i")
    mask[0, 0, 0] = 0
    band = extract(z, 0, 1, mask=mask)
    assert band.invalid_count == 1 and len(band.topology().incidence.boundary)
    z[0, 0, 1] = 0
    partial = extract(z, 0, 1)
    assert len(partial.unresolved) == 2
    with pytest.raises(ValueError, match="unresolved"):
        partial.mesh()
    full = extract(np.zeros_like(z), 0, 1)
    assert len(full.unresolved) == 8 and not len(full.faces)
    # The same two end samples cannot distinguish a hidden layer.
    thin = lambda x: 0.1 - np.abs(x - 0.5)
    assert not len(extract(thin(np.indices((2, 2, 2))[0]), 0, 1).faces)
    layers = extract(thin(np.indices((5, 2, 2))[0] / 4), 0, [0.25, 1, 1])
    assert len(layers.topology().diagnostics.components) == 2


def test_face_decider_and_diagonal():
    assert face_segments([2, -1, 2, -1]) == ((0, 1), (2, 3))
    assert face_segments([-1, 2, -1, 2]) == ((3, 0), (1, 2))
    assert face_segments([1, -1, 1, -1]) is None
    grid = np.full((3, 2, 2), -2.0, "f")
    grid[1] = [[1, -2], [-2, 1]]
    m = extract(grid, 0, 1, block_size=1)
    e = m.topology().incidence
    assert not len(e.nonmanifold)
    assert not np.any((m.positions[e.edges[e.boundary], 0] == 1).all(1))
    # The fixed 00-11 diagonal connects positives. The bilinear saddle
    # connects negatives, despite the crack-free PL trace.
    assert face_segments([1, -2, 1, -2]) == ((3, 0), (1, 2))
    values = np.array([7, 29, 3, 25], "f")[np.indices((2,) * 3).sum(0)] / 32
    c = extract(values, 0, 1, 0.5)
    q = c.positions[(c.nodes == [0, 7]).all(1)]
    np.testing.assert_array_equal(q, [[0.5, 0.5, 0.5]])
    # Independent Bernstein expansion of the trilinear restriction.
    coeff = np.array([7, 29, 3, 25]) / 32 - 0.5
    poly = sum(
        float(a * b) * np.poly1d([1.0, 0.0]) ** i * np.poly1d([-1.0, 1.0]) ** (3 - i)
        for i, (a, b) in enumerate(zip(coeff, [1, 3, 3, 1]))
    )
    np.testing.assert_allclose(sorted(np.roots(poly)), [0.25, 0.5, 0.75])
    assert np.sign(np.polyval(poly, [0, 0.375, 0.625, 1])).tolist() == [-1, 1, -1, 1]


@test_utils.test(arch=ARCHS, fast_math=False)
def test_reuse_scan_and_mesh():
    scan = CellScan((7, 7, 7))
    d = np.indices(scan.shape).astype("f")
    for center in (2.0, 4.0):
        grid = 1.25 - np.linalg.norm(d - center, axis=0)
        a = extract(grid, 0, 1, scan=scan)
        b = extract(grid, 0, 1, inside_high=False)
        np.testing.assert_array_equal(a.faces, b.faces[:, ::-1])
        t = a.topology()
        assert t.diagnostics.components[0].volume_applicable
        assert t.measure(a.positions).signed_volumes[0] > 0
        mesh = a.mesh()
        x = mesh.positions
        tree = mesh.faces.build_bvh(x)

        @ti.kernel
        def depth(c: ti.f32) -> ti.f32:
            return tree.ray_cast(
                ti.Vector([c, c, 0.0]), ti.Vector([0.0, 0.0, 1.0]), x, 0.0, 6.0
            ).t

        np.testing.assert_allclose(depth(center), center - 1.25, atol=1.0e-6)
        mask = np.ones(scan.shape, "i")
        mask[2, 2, 2] = 0
        assert extract(grid, 0, 1, scan=scan, mask=mask).invalid_count == 8
        with pytest.raises(OverflowError):
            extract(grid, 0, 1, scan=scan, capacity=(0, 0))
        assert extract(np.ones_like(grid), 0, 1, scan=scan).mesh() is None


def test_large_global_edge_keys():
    # Each node ID fits in i32, but the packed pair overflows it.
    g = np.full((41, 41, 41), -1.0, "f")
    g[-2, -2, -2] = 1.0
    m = extract(g, 0, 1, block_size=8)
    assert m.nodes.min() > 60000
    np.testing.assert_array_equal(m.interpolate(g), np.zeros(len(m.nodes)))
    assert m.topology().diagnostics.components[0].volume_applicable


def test_interior_saddle_and_finite_feature_counts():
    # On [-1,1]^3, xy+yz+zx has zero value and zero gradient at the
    # center. Opposite high corners are joined by the PL diagonal.
    x, y, z = 2 * np.indices((2,) * 3) - 1
    g = (x * y + y * z + z * x).astype("f")
    assert g.mean() == 0 and g[0, 0, 0] == g[1, 1, 1] == 3
    m = extract(g, 0, 1)
    assert len(m.faces) > 0
    assert not ((m.nodes == [0, 7]).all(1)).any()
    # Enumerate each reference simplex via ordered coordinate steps.
    from itertools import permutations

    for bits in range(256):
        val = np.array([1 if (bits >> i) & 1 else -1 for i in range(8)], "f")
        expected = set()
        count = 0
        for order in permutations((4, 2, 1)):
            tet = np.cumsum((0,) + order)
            edges = {(i, j) for i in tet for j in tet if i < j and val[i] != val[j]}
            expected.update(edges)
            count += max(0, len(edges) - 2)
        a = extract(val.reshape(2, 2, 2), 0, 1)
        assert set(map(tuple, a.nodes)) == expected and len(a.faces) == count


@test_utils.test(arch=ARCHS, fast_math=False)
def test_grid_vs_mesh_diagonal():
    grid = np.array([7, 29, 3, 25], "f")[np.indices((2,) * 3).sum(0)] / 32
    mesh = extract(grid, 0, 1, 0.5).mesh()
    x = mesh.positions
    tree = mesh.faces.build_bvh(x)
    values = ti.field(ti.f32, shape=(2, 2, 2))
    values.from_numpy(grid)

    @ti.kernel
    def sample(t: ti.f32) -> ti.math.vec2:
        o, d = ti.math.vec3(0.0), ti.math.vec3(1.0)
        st = ti.geometry.grid_stencil(t * d, o, d, ti.math.ivec3(2))
        a = ti.geometry.sample_grid(values, st)
        h = tree.ray_cast(o, d, x, 0.0, 1.0)
        return ti.Vector([a.value, h.t])

    for t in (0.25, 0.5, 0.75):
        np.testing.assert_allclose(sample(t), [0.5, 0.5], atol=1e-6)
