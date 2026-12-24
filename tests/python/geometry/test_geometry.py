import json
from pathlib import Path

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._mesh.operations import _Surface as _geo_Surface

from tests import test_utils

ELL = (Path(__file__).parents[1] / "assets/ell.json")
ARCHS = [ti.cpu, ti.cuda, ti.vulkan]


def test_mesh_alias():
    assert ti.geometry.Mesh is ti.Mesh is ti.lang.mesh.Mesh
    assert ti.Mesh()._create_instance is ti.Mesh._create_instance


@test_utils.test(arch=ARCHS)
def test_storage_and_topology():
    x = np.eye(5, 3, dtype=np.float32)
    cells = np.array([[0, 1, 2, 3]])
    m = ti.geometry.Mesh(x, cells)
    x.fill(4)
    cells[0, 3] = 4
    assert m.positions.to_numpy()[0, 0] == 1

    @ti.kernel
    def last_corner() -> ti.i32:
        return m.cells[0][3]

    assert last_corner() == 3
    np.testing.assert_array_equal(m.cells.to_numpy(), [[0, 1, 2, 3]])
    offsets, incident = m.vertex_cells
    np.testing.assert_array_equal(offsets.to_numpy(), [0, 1, 2, 3, 4, 4])
    np.testing.assert_array_equal(incident.to_numpy(), [0, 0, 0, 0])
    assert m.vertex_field(ti.f32).shape == (5,)
    field = m.vertex_field(ti.math.vec3)
    array = ti.Vector.ndarray(3, ti.f32, shape=5)
    for storage in (field, array):
        other = m.with_positions(storage)
        assert other.positions is storage
        assert other.cells is m.cells and other.vertex_cells is m.vertex_cells
    changed = ti.geometry.Mesh(field, cells)
    assert changed.boundary is not m.boundary
    assert 4 in changed.boundary.vertices.to_numpy()
    assert 4 not in m.boundary.vertices.to_numpy()
    assert changed.cells is not m.cells
    np.testing.assert_array_equal(changed.cells.to_numpy(), cells)
    with pytest.raises(ValueError, match="vertex count"):
        m.with_positions(x[:4])
    with pytest.raises(ValueError, match="permutation"):
        ti.Mesh(field, cells, vertex_map=[0, 1, 2, 3, 3])
    with pytest.raises(ValueError, match="integer vertex"):
        ti.Mesh(field, [[0, 1, 2, -1]])
    with pytest.raises(TypeError, match="vec3f"):
        m.with_positions(ti.ndarray(ti.f32, (5, 3)))
    with pytest.raises(ValueError, match="zero-based"):
        m.with_positions(ti.Vector.field(3, ti.f32, shape=5, offset=1))


@test_utils.test(arch=ARCHS)
def test_borrowed_field_live_binding():
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    pos = ti.Vector.field(3, ti.f32, shape=3, layout=ti.Layout.SOA)
    pos.from_numpy(x)
    mesh = ti.geometry.Mesh(pos, [[0, 1, 2]])
    faces = mesh.faces
    assert mesh.positions is pos

    @ti.kernel
    def distance() -> ti.f32:
        hit = faces.closest_point(ti.math.vec3(0.25, 0.25, -1.0), mesh.positions)
        return ti.sqrt(hit.distance_squared)

    assert distance() == pytest.approx(1.0)
    pos.from_numpy(x + np.array([0, 0, 4], np.float32))
    assert distance() == pytest.approx(5.0)


def _ell():
    data = json.loads(ELL.read_text())
    # The fixture has just one patch and identity maps. Only the reference
    # fixture reader can treat its patch-local connectivity as global IDs.
    for e in data["elements"]:
        np.testing.assert_array_equal(e["l2g_mapping"], np.arange(e["num"]))
        np.testing.assert_array_equal(e["g2r_mapping"], np.arange(e["num"]))
    relations = {(r["from_order"], r["to_order"]): r["value"] for r in data["relations"]}
    return (
        np.array(data["attrs"]["x"], dtype=np.float32).reshape(-1, 3),
        np.array(relations[3, 0]).reshape(-1, 4),
        np.array(relations[2, 0]).reshape(-1, 3),
    )


@test_utils.test(arch=ARCHS)
def test_triangle_projection():
    result = ti.Vector.field(8, ti.f32, shape=4)

    @ti.kernel
    def project(i: ti.i32, p: ti.math.vec3, b: ti.math.vec3, c: ti.math.vec3):
        q = ti.geometry.closest_point_triangle(p, ti.math.vec3(0.0), b, c)
        w, x = q.weights, q.point
        attr = w.dot(ti.math.vec3(0.0, 1.0, 0.0))
        result[i] = ti.Vector([ti.sqrt(q.distance_squared), x.x, x.y, x.z, w.x, w.y, w.z, attr])

    for i, h in enumerate((3e-4, 1e-4)):
        project(i, [0.75, h / 4, 1e-5], [1, 0, 0], [1, h, 0])
    project(2, [0.5, 1, 0], [1, 0, 0], [2, 0, 0])
    project(3, [0, 0, 2], [0, 0, 0], [0, 0, 0])
    rows = result.to_numpy()
    for row, h in zip(rows, (3e-4, 1e-4)):
        assert row[0] == pytest.approx(1e-5, abs=1e-9)
        np.testing.assert_allclose(row[1:4], [0.75, h / 4, 0], atol=1e-9, rtol=1e-6)
        np.testing.assert_allclose(row[4:7], [0.25, 0.5, 0.25], atol=1e-6)
        assert row[7] == pytest.approx(0.5, abs=1e-6)
    np.testing.assert_allclose(rows[2], [1, 0.5, 0, 0, 0.5, 0.5, 0, 0.5])
    np.testing.assert_allclose(rows[3], [2, 0, 0, 0, 1, 0, 0, 0])


@test_utils.test(arch=ARCHS)
def test_boundary_and_contact():
    x, cells, faces = _ell()
    m = ti.Mesh(x, cells)
    surface, all_faces = m.boundary, m.faces
    assert (len(cells), all_faces.count, surface.count) == (24, 66, 36)
    logical = surface.vertices.to_numpy()
    source = surface.source_face.to_numpy()
    np.testing.assert_array_equal(all_faces.vertices.to_numpy()[source], logical)
    np.testing.assert_array_equal(
        np.sort(all_faces.vertices.to_numpy(), axis=1), np.unique(np.sort(faces, axis=1), axis=0)
    )
    a, b, c = x[logical].transpose(1, 0, 2)
    interior = x[cells[surface.source_cell.to_numpy()]].mean(axis=1)
    assert np.all((np.cross(b - a, c - a) * (interior - a)).sum(axis=1) < 0)

    velocity = ti.Vector.field(3, ti.f32, shape=len(x))
    color = m.vertex_field(ti.f32)
    forces = m.vertex_field(ti.math.vec3)
    velocity.from_numpy(2 * x + 1)
    color.from_numpy(x @ np.array([2, 3, -1], np.float32))
    applied = ti.math.vec3(2, -3, 4)
    result = ti.Vector.field(3, ti.f32, shape=3)

    @ti.kernel
    def contact():
        p = ti.math.vec3(1, 2, 1) / 3.0
        hit = surface.closest_point(p, m.positions)
        internal = all_faces.closest_point(p, m.positions)
        result[0] = hit.point
        result[1] = surface.interpolate(hit, velocity)
        result[2] = ti.math.vec3(
            ti.sqrt(internal.distance_squared), ti.sqrt(hit.distance_squared), surface.interpolate(hit, color)
        )
        surface.scatter_add(hit, applied, forces)

    contact()
    point, speed, metrics = result.to_numpy()
    np.testing.assert_allclose(metrics[:2], [0, 1 / 3], atol=1e-6)
    np.testing.assert_allclose(speed, 2 * point + 1, atol=1e-6)
    assert metrics[2] == pytest.approx(point @ [2, 3, -1], abs=1e-6)
    distributed = forces.to_numpy()
    origin = np.array([-0.41, 2.13, 0.72])
    np.testing.assert_allclose(distributed.sum(axis=0), applied.to_numpy(), atol=1e-6)
    np.testing.assert_allclose(
        np.cross(x - origin, distributed).sum(axis=0), np.cross(point - origin, applied.to_numpy()), atol=2e-6
    )


def _check_volumes(mesh, x, cells):
    np.testing.assert_array_equal(mesh.cells.to_numpy(), cells)
    out = ti.field(ti.f32, shape=len(cells))

    @ti.kernel
    def volumes():
        for i in mesh.cells:
            ids = mesh.cell_indices(i)
            a = mesh.positions[ids[0]]
            b, c, d = mesh.positions[ids[1]], mesh.positions[ids[2]], mesh.positions[ids[3]]
            out[i] = (b - a).cross(c - a).dot(d - a) / 6.0

    volumes()
    xyz = x[cells].astype(np.float64)
    actual = out.to_numpy()
    np.testing.assert_allclose(actual, np.linalg.det(xyz[:, 1:] - xyz[:, :1]) / 6, atol=1e-7)
    assert actual.astype(np.float64).sum() == pytest.approx(5.0, abs=3e-7)


def _reference(p, triangles):
    # Independent double-precision least squares on each affine hull. The
    # constrained minimum is either feasible there or on a closed segment.
    choices = []
    for face, tri in enumerate(triangles.astype(np.float64)):
        uv = np.linalg.lstsq((tri[1:] - tri[0]).T, p - tri[0], rcond=None)[0]
        w = np.r_[1 - uv.sum(), uv]
        if w.min() >= 0:
            choices.append((face, w, w @ tri))
        for i, j in ((0, 1), (1, 2), (2, 0)):
            delta = tri[j] - tri[i]
            t = np.clip((p - tri[i]) @ delta / (delta @ delta), 0, 1)
            w = np.zeros(3)
            w[i], w[j] = 1 - t, t
            choices.append((face, w, w @ tri))
    return min(choices, key=lambda item: np.linalg.norm(p - item[2]))


@test_utils.test(arch=ARCHS)
@pytest.mark.parametrize("cycle", [False, True])
def test_reordered_vertices_and_query_order(cycle):
    x, cells, _ = _ell()
    perm = np.arange(len(x))
    if cycle:
        perm[[4, 16, 7]] = [16, 7, 4]
    else:
        perm[[4, 16]] = [16, 4]
    inverse = np.argsort(perm)
    stored = np.empty_like(x)
    stored[perm] = x
    mesh = ti.Mesh(stored, cells, vertex_map=perm)
    faces = mesh.faces
    logical = faces.vertices.to_numpy()
    expected = x[logical].mean(axis=1)
    if not cycle:
        assert np.count_nonzero(np.any(stored[logical].mean(axis=1) != expected, axis=1)) == 18
    _check_volumes(mesh, x, cells)
    centers = ti.Vector.field(3, ti.f32, shape=faces.count)

    @ti.kernel
    def centroids():
        for i in range(faces.count):
            v = faces.indices(i)
            centers[i] = (mesh.positions[v[0]] + mesh.positions[v[1]] + mesh.positions[v[2]]) / 3.0

    centroids()
    np.testing.assert_allclose(centers.to_numpy(), expected, atol=1e-6)
    s = mesh.boundary
    # Deliberately reverse the compact table, keeping the logical IDs.
    reverse = _geo_Surface(
        mesh._topology, s.vertices.to_numpy()[::-1], s.source_face.to_numpy()[::-1], s.source_cell.to_numpy()[::-1]
    )
    attribute = mesh.vertex_field(ti.f32)
    attribute.from_numpy((inverse**2).astype(np.float32))
    forces = mesh.vertex_field(ti.math.vec3)

    @ti.kernel
    def query(p: ti.math.vec3, surface: ti.template()) -> ti.types.vector(9, ti.f32):
        hit = surface.closest_point(p, mesh.positions)
        q, w = hit.point, hit.weights
        surface.scatter_add(hit, ti.math.vec3(1, 2, 3), forces)
        return ti.Vector(
            [hit.face, hit.distance_squared, q.x, q.y, q.z, w.x, w.y, w.z, surface.interpolate(hit, attribute)]
        )

    triangles = x[s.vertices.to_numpy()]
    for p in ([1.21, 0.32, -0.07], [1.17, 1.41, 2.83], [0.21, 0.49, 0.04], [0.5, 0.5, 0.5]):
        forces.fill(0)
        forward = query(p, s).to_numpy()
        force = forces.to_numpy()[perm]
        backward = query(p, reverse).to_numpy()
        np.testing.assert_allclose(forward, backward, atol=1e-6)
        i, w, point = _reference(np.array(p), triangles)
        assert forward[1] == pytest.approx(np.linalg.norm(point - p) ** 2, abs=1e-6)
        ids = logical[int(forward[0])]
        np.testing.assert_allclose(forward[2:5], forward[5:8] @ x[ids], atol=1e-6)
        assert forward[8] == pytest.approx(forward[5:8] @ (ids**2), abs=3e-5)
        np.testing.assert_allclose(force[ids], np.outer(forward[5:8], [1, 2, 3]), atol=1e-6)
        if p == [0.5, 0.5, 0.5]:
            assert forward[0] == s.source_face[i]  # exact multi-face tie
        else:
            np.testing.assert_allclose(forward[2:5], point, atol=1e-6)
            if np.min(w) > 1e-5:
                assert forward[0] == s.source_face[i]
                np.testing.assert_allclose(forward[5:8], w, atol=1e-6)


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_replay_and_live_ndarrays():
    x, cells, _ = _ell()
    moved = x + np.array([0, 0, 4], np.float32)
    a, b, velocities, forces = [ti.Vector.ndarray(3, ti.f32, shape=len(x)) for _ in range(4)]
    a.from_numpy(x)
    b.from_numpy(moved)
    velocities.from_numpy(x + 2)
    color = ti.ndarray(ti.f32, shape=len(x))
    color.from_numpy(x[:, 1].copy())
    mesh = ti.geometry.Mesh(a, cells)
    other = mesh.with_positions(b)
    surface, cv = mesh.boundary, mesh.cells
    assert surface is other.boundary and cv is other.cells
    volumes = ti.ndarray(ti.f32, shape=(3, len(cells)))
    result = ti.Vector.ndarray(4, ti.f32, shape=3)
    vec = ti.types.ndarray(ti.math.vec3, ndim=1)

    @ti.kernel
    def cell_volumes(pos: vec, volume: ti.types.ndarray(ti.f32, 2), slot: ti.i32):
        for i in cv:
            v = cv[i]
            origin = pos[v[0]]
            volume[slot, i] = (pos[v[1]] - origin).cross(pos[v[2]] - origin).dot(pos[v[3]] - origin) / 6.0

    @ti.kernel
    def contact(
        pos: vec,
        vel: vec,
        attr: ti.types.ndarray(ti.f32, 1),
        force: vec,
        out: ti.types.ndarray(ti.math.vec4, 1),
        slot: ti.i32,
    ):
        p = ti.math.vec3(1, 2, 1) / 3.0
        q = surface.closest_point(p, pos)
        speed = surface.interpolate(q, vel)
        out[slot] = ti.math.vec4(ti.sqrt(q.distance_squared), speed.y, surface.interpolate(q, attr), q.point.y)
        surface.scatter_add(q, ti.math.vec3(1, 2, 3), force)

    args = dict(vel=velocities, attr=color, force=forces, volume=volumes, out=result)
    configs = (mesh, other, mesh)

    def check():
        values = result.to_numpy()
        np.testing.assert_allclose(values[:, 0], [1 / 3, 11 / 3, 1 / 3], atol=2e-6)
        np.testing.assert_allclose(values[:, 1], values[:, 3] + 2, atol=1e-6)
        np.testing.assert_allclose(values[:, 2], values[:, 3], atol=1e-6)
        np.testing.assert_allclose(forces.to_numpy().sum(axis=0), [3, 6, 9], atol=2e-6)
        xyz = x[cells].astype(np.float64)
        expected = np.linalg.det(xyz[:, 1:] - xyz[:, :1]) / 6.0
        np.testing.assert_allclose(volumes.to_numpy(), np.tile(expected, (3, 1)), atol=1e-6)

    def step(pos, slot):
        cell_volumes(pos, volumes, slot)
        contact(pos, velocities, color, forces, result, slot)

    step(a, 0)
    forces.fill(0)
    runtime = ti.lang.impl.get_runtime()
    compiled = runtime.get_num_compiled_functions()
    before = ti.runtime.stats()
    for slot, state in enumerate(configs):
        step(state.positions, slot)
    after = ti.runtime.stats()
    assert runtime.get_num_compiled_functions() == compiled
    assert before.transfer == after.transfer
    assert before.synchronization.program_syncs == after.synchronization.program_syncs
    check()

    def array(name, dtype, ndim=1):
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, dtype, ndim=ndim)

    builder = ti.graph.GraphBuilder()
    # One dispatch alone is below the Vulkan backend's replay threshold.
    pos_arg = array("pos", ti.math.vec3)
    slot_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "slot", ti.i32)
    builder.dispatch(cell_volumes, pos_arg, array("volume", ti.f32, 2), slot_arg)
    builder.dispatch(
        contact,
        pos_arg,
        array("vel", ti.math.vec3),
        array("attr", ti.f32),
        array("force", ti.math.vec3),
        array("out", ti.math.vec4),
        slot_arg,
    )
    graph = builder.compile()
    forces.fill(0)
    result.fill(0)
    volumes.fill(0)
    before = ti.runtime.stats()
    for slot, state in enumerate(configs):
        graph.run(dict(args, pos=state.positions, slot=slot))
    after = ti.runtime.stats()
    assert after.submission.graph_submissions - before.submission.graph_submissions == 3
    check()
    # Reuse the first binding after completion. Observe actual native
    # replays separately from successful Graph.run calls.
    fixed = dict(args, pos=a, slot=0)
    if ti.cfg.arch == ti.vulkan:
        for _ in range(8):
            graph.run(fixed)
        ti.sync()
    a.from_numpy(moved)
    graph.run(fixed)
    if ti.cfg.arch in (ti.cuda, ti.vulkan):
        assert ti.runtime.stats().graph.replays > before.graph.replays
    assert result.to_numpy()[0, 0] == pytest.approx(11 / 3, abs=2e-6)


@test_utils.test(arch=[ti.cpu, ti.cuda], require=ti.extension.mesh)
@pytest.mark.parametrize("cycle", [False, True])
def test_meshtaichi_reordered_bridge(cycle):
    data = json.loads(ELL.read_text())
    x, cells, faces = _ell()
    perm = np.arange(len(x))
    if cycle:
        perm[[4, 16, 7]] = [16, 7, 4]
    else:
        perm[[4, 16]] = [16, 4]
    inverse = np.argsort(perm)
    vertex = next(e for e in data["elements"] if e["order"] == 0)
    # A one-patch MeshTaichi layout stores owned vertices in local order.
    # Relabel the local rows and both incoming relations, preserving global IDs.
    vertex["g2r_mapping"] = perm.tolist()
    vertex["l2g_mapping"] = np.argsort(perm).tolist()
    data["relations"] = [r for r in data["relations"] if r["from_order"] in (2, 3) and r["to_order"] == 0]
    for relation in data["relations"]:
        relation["value"] = perm[relation["value"]].tolist()
    model = ti.Mesh._create_instance(ti.geometry.Mesh.generate_meta(data))
    assert isinstance(model, ti.MeshInstance)
    model.verts.place({"position": ti.math.vec3, "value": ti.f32}, reorder=True)
    raw = model.verts.get_member_field("position")
    model.verts.position.from_numpy(x)
    model.verts.value.from_numpy(np.arange(len(x), dtype=np.float32) ** 2)
    np.testing.assert_array_equal(raw.to_numpy(), x[inverse])
    np.testing.assert_array_equal(model.verts.get_member_field("value").to_numpy(), inverse**2)
    np.testing.assert_array_equal(model.verts.position.to_numpy(), x)
    np.testing.assert_array_equal(model.verts.value.to_numpy(), np.arange(len(x)) ** 2)
    plain = ti.field(ti.f32, shape=len(x))
    plain.copy_from(model.verts.value)
    np.testing.assert_array_equal(plain.to_numpy(), np.arange(len(x)) ** 2)
    model.verts.value.copy_from(plain)
    np.testing.assert_array_equal(model.verts.get_member_field("value").to_numpy(), inverse**2)
    m = ti.geometry.Mesh.from_mesh_instance(model, model.verts.position)
    assert m.positions is model.verts.position
    _check_volumes(m, x, cells)
    np.testing.assert_array_equal(m.cells.to_numpy(), cells)
    surface = m.boundary
    centers = ti.Vector.field(3, ti.f32, shape=len(model.faces))
    values = ti.field(ti.f32, shape=len(model.faces))

    @ti.kernel
    def legacy():
        ti.mesh_local(model.verts.value)
        for f in model.faces:
            for j in range(f.verts.size):
                centers[f.id] += f.verts[j].position / 3.0
                values[f.id] += f.verts[j].value

    @ti.kernel
    def distance() -> ti.f32:
        q = surface.closest_point(ti.math.vec3(1, 2, 1) / 3.0, m.positions)
        return ti.sqrt(q.distance_squared)

    legacy()
    np.testing.assert_allclose(centers.to_numpy(), x[faces].mean(axis=1), atol=1e-6)
    np.testing.assert_array_equal(values.to_numpy(), (faces**2).sum(axis=1))
    assert distance() == pytest.approx(1 / 3, abs=1e-6)
    raw.from_numpy(x[inverse] + np.array([0, 0, 4], np.float32))
    assert distance() == pytest.approx(11 / 3, abs=1e-6)

    # Triangle-only metadata with no cell table uses FV in input face order.
    data["elements"] = [e for e in data["elements"] if e["order"] != 3]
    data["relations"] = [r for r in data["relations"] if r["from_order"] == 2]
    triangle_model = ti.Mesh._create_instance(ti.Mesh.generate_meta(data))
    triangle_mesh = ti.Mesh.from_mesh_instance(triangle_model)
    np.testing.assert_array_equal(triangle_mesh.faces.vertices.to_numpy(), faces)
    np.testing.assert_array_equal(triangle_mesh.positions.to_numpy(), x)
    with pytest.raises(ValueError, match="tetrahedra"):
        _ = triangle_mesh.boundary
