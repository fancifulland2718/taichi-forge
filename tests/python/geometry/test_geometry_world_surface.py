import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry.experimental import SphereBlocks, WorldSurface

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_independent_couples_and_material_velocity():
    # Both contacts lie on the same triangle. Their resultants vanish.
    x = np.array([[0, 0, 0], [0.02, 0, 0], [0, 0.02, 0]], "f")
    mapping = np.array([2, 0, 1])
    physical = np.empty_like(x)
    physical[mapping] = x
    mesh = ti.Mesh(physical, np.array([[0, 1, 2]]), vertex_map=mapping)
    for layout in ("flat", "columns"):
        shape = (6,) if layout == "flat" else (3, 2)
        p, v, f = [ti.Vector.field(3, ti.f32, shape=shape) for _ in range(3)]
        m = WorldSurface(mesh.faces, 2, p, v, f, layout=layout)

        def pack(a):
            return a.reshape(-1, 3) if layout == "flat" else a.transpose(1, 0, 2).copy()

        xs = np.stack([physical, physical])
        vs = np.zeros_like(xs)
        vs[:, :, 1] = xs[:, :, 0] * np.array([[1.0], [-1.0]])
        p.from_numpy(pack(xs))
        v.from_numpy(pack(vs))
        m.update_all()
        work = ti.field(ti.f32, shape=(2, 2))

        @ti.kernel
        def apply():
            for k in range(4):
                w = 1 - k // 2
                j = k % 2
                center = ti.Vector([0.002 + 0.012 * j, 0.001, 0.005])
                h = m.sphere(w, center, 0.006)
                impulse = ti.Vector([0.0, (2 * j - 1) * (1.0 - 3.0 * w), 0.0])
                work[w, j] = m.velocity(h).dot(impulse) * m.scatter_add(h, impulse)

        apply()
        loads = f.to_numpy().reshape(2, 3, 3) if layout == "flat" else f.to_numpy().transpose(1, 0, 2)
        np.testing.assert_allclose(loads.sum(1), 0, atol=2e-7)
        torque = np.cross(xs - [0.013, -0.031, 0.017], loads).sum(1)
        np.testing.assert_allclose(torque, [[0, 0, 0.012], [0, 0, -0.024]], atol=1e-8)
        np.testing.assert_allclose((vs * loads).sum((1, 2)), work.to_numpy().sum(1), atol=1e-8)
        np.testing.assert_allclose(work.to_numpy().sum(1), [0.012, 0.024], atol=1e-8)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_incidence_zero_distance_and_retired_hits():
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], "f")
    mesh = ti.Mesh(x, np.array([[0, 1, 2], [1, 3, 2]]))
    fields = [ti.Vector.field(3, ti.f32, shape=8) for _ in range(3)]
    fields[0].from_numpy(np.tile(x, (2, 1)))
    m = WorldSurface(mesh.faces, 2, *fields, rows=[1, 0])
    other = WorldSurface(mesh.faces, 2, *fields)
    m.update_all()
    other.update_all()
    with pytest.raises(ValueError, match="layout"):
        WorldSurface(mesh.faces, 1, *fields)
    with pytest.raises(ValueError, match="aliased"):
        WorldSurface(mesh.faces, 2, fields[0], fields[1], fields[0])
    centers = ti.Vector.field(3, ti.f32, shape=(2, 1))
    centers.from_numpy(np.array([[[0.5, 0.5, 1.0]], [[0.5, 0.5, 1.0]]], "f"))
    with pytest.raises(ValueError, match="capacity"):
        SphereBlocks(m, centers, 0.5, block=1, capacity=3)
    blocks = SphereBlocks(m, centers, 0.5, block=1, capacity=4)
    blocks.prepare()
    info = ti.field(ti.i32, shape=18)
    reference = ti.Vector.field(3, ti.f32, shape=())

    @ti.kernel
    def probe():
        p = centers[0, 0]
        h = m.sphere(0, p, 0.5)
        old = m.sphere(1, p, 0.5)
        z = m.sphere(0, ti.Vector([0.5, 0.5, 0.0]), 0.5)
        u = blocks.sphere(0, 0)
        info[0], info[1], info[2] = h.face, h.shared, h.normal_valid
        info[3], info[4], info[5] = z.valid, z.normal_valid, z.ambiguous
        info[6], info[7] = u.face, u.shared
        reference[None] = m.material_point(h, mesh.positions)
        info[8] = other.scatter_add(h, p)
        info[9] = m.sphere(-1, p, 0.5).valid
        info[10] = m.sphere(2, p, 0.5).valid
        info[11] = m.pick(0, p, ti.Vector([0.0, 0.0, -1.0]), 1.0, 1.0).face
        m.update(1, 0)
        info[12] = m.scatter_add(old, p)
        info[13] = m.scatter_add(h, p)
        m.update(1, 1)
        info[14] = m.scatter_add(old, p)
        info[15] = blocks.sphere(1, 0).valid
        info[16] = blocks.sphere(0, 1).valid
        info[17] = m.sphere(0, p, 0.0).valid

    probe()
    np.testing.assert_array_equal(reference.to_numpy(), [0.5, 0.5, 0])
    np.testing.assert_array_equal(info.to_numpy(), [0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(fields[2].to_numpy()[4:], 0)
    np.testing.assert_array_equal(fields[2].to_numpy()[:4].sum(0), [0.5, 0.5, 1.0])
    moved = np.tile(x, (2, 1))
    moved[4:, 2] = 0.5
    fields[0].from_numpy(moved)
    m.update_all()
    np.testing.assert_array_equal(m.lo.to_numpy()[:, 2], [0, 0.5])


@test_utils.test(arch=ARCHS, fast_math=False)
def test_unrelated_ties_and_tet_provenance():
    tri = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], "f")
    x = np.vstack((tri, tri + [0, 0, 2])).astype("f")
    mesh = ti.Mesh(x, np.array([[0, 1, 2], [3, 4, 5]]))
    fields = [ti.Vector.field(3, ti.f32, shape=6) for _ in range(2)]
    m = WorldSurface(mesh.faces, 1, mesh.positions, *fields)
    m.update_all()

    @ti.kernel
    def check() -> ti.math.ivec4:
        h = m.sphere(0, ti.Vector([0.25, 0.25, 1.0]), 0.5)
        return ti.Vector([h.face, h.ambiguous, h.shared, h.normal_valid])

    np.testing.assert_array_equal(check(), [0, 1, 0, 0])
    tet = ti.Mesh(np.vstack((tri, [[0, 0, 1], [0, 0, -1]])).astype("f"), np.array([[0, 1, 2, 3], [0, 2, 1, 4]]))
    fields = [ti.Vector.field(3, ti.f32, shape=5) for _ in range(2)]
    b = WorldSurface(tet.boundary, 1, tet.positions, *fields, precise=True)
    b.update_all()

    @ti.kernel
    def origin() -> ti.math.ivec3:
        h = b.sphere(0, ti.Vector([0.125, -0.5, 0.25]), 0.25)
        return ti.Vector([h.index, h.face, h.cell])

    i, face, cell = origin()
    assert i != face and face == tet.boundary.source_face.to_numpy()[i]
    assert cell == tet.boundary.source_cell.to_numpy()[i] == 0


@test_utils.test(arch=ARCHS, fast_math=False)
def test_distinct_depths_round_to_same_f32_distance():
    # The two layers are representable, but subtracting the center in f32
    # loses the separation. Preserve the pre-subtraction inputs for review.
    tri = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], "f")
    x = np.tile(tri, (2, 1))
    x[3:, 2] = 2.0**-27
    mesh = ti.Mesh(x, np.array([[0, 1, 2], [3, 4, 5]]))
    v, f = [ti.Vector.field(3, ti.f32, shape=6) for _ in range(2)]
    scan = WorldSurface(mesh.faces, 1, mesh.positions, v, f)
    wide = WorldSurface(mesh.faces, 1, mesh.positions, v, f, precise=True)
    scan.update_all()
    wide.update_all()

    @ti.kernel
    def compare() -> ti.math.ivec4:
        center = ti.Vector([0.25, 0.25, 1.0])
        a = scan.sphere(0, center, 0.5)
        b = wide.sphere(0, center, 0.5)
        return ti.Vector([a.face, a.ambiguous, b.face, b.normal_valid])

    np.testing.assert_array_equal(compare(), [0, 1, 1, 1])


@test_utils.test(arch=ARCHS, fast_math=False)
def test_mixed_ties_are_not_unambiguous_shared_features():
    # A covers the query on its own. Two other equidistant triangles
    # meet along a diagonal. A distant triangle separates the two blocks.
    x = np.array(
        [[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 5], [2, 0, 5], [0, 2, 5], [0, 0, 2], [1, 0, 2], [0, 1, 2], [1, 1, 2]],
        "f",
    )
    mesh = ti.Mesh(x, np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8], [7, 9, 8]]))
    v, f = [ti.Vector.field(3, ti.f32, shape=len(x)) for _ in range(2)]
    centers = ti.Vector.field(3, ti.f32, shape=(1, 1))
    centers[0, 0] = [0.5, 0.5, 1.0]
    for rows in ([0, 1, 2, 3], [2, 3, 0, 1], [2, 0, 3, 1]):
        view = WorldSurface(mesh.faces, 1, mesh.positions, v, f, rows=rows)
        blocks = SphereBlocks(view, centers, 0.5, block=2, capacity=2)
        view.update_all()
        blocks.prepare()

        @ti.kernel
        def flags() -> ti.math.ivec4:
            a = view.sphere(0, centers[0, 0], 0.5)
            b = blocks.sphere(0, 0)
            return ti.Vector(
                [a.face + b.face, a.shared + b.shared, a.ambiguous + b.ambiguous, a.normal_valid + b.normal_valid]
            )

        np.testing.assert_array_equal(flags(), [0, 0, 2, 0])


@test_utils.test(arch=ARCHS, fast_math=False)
def test_exhausted_epoch_retires_only_one_world():
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], "f")
    mesh = ti.Mesh(x, [[0, 1, 2]])
    fields = [ti.Vector.field(3, ti.f32, shape=6) for _ in range(3)]
    fields[0].from_numpy(np.tile(x, (2, 1)))
    view = WorldSurface(mesh.faces, 2, *fields)
    view.version[0] = 2**31 - 2
    view.update_all()

    @ti.kernel
    def probe() -> ti.math.ivec4:
        h = view.pick_material(0, ti.math.vec3(0.25, 0.25, 1.0), ti.math.vec3(0.0, 0.0, -1.0), 0.0, 2.0)
        before = view.current(h)
        ok = view.update(0, 1)
        return ti.Vector([before, ok, view.current(h), view.active(1)])

    np.testing.assert_array_equal(probe(), [1, 0, 0, 1])
    assert view.version[0] == 2**31 - 1
