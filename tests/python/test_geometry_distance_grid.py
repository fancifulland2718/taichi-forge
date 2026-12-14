import array

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge.examples.features.mesh_distance_grid import ShellGrid, inside_ball, orientation
from tests import test_utils


D = ti.geometry.SurfaceData
ARCHS = [ti.cpu, ti.cuda, ti.vulkan]


def soup(v, t):
    slots = np.arange(np.size(t)).reshape(-1, 3)
    return D(v, t, np.zeros((slots.size, 2)), slots, slots)


def test_grid_sign_admission():
    cube = D.box([0.6] * 3)
    x, t = cube.positions, cube.triangles
    swapped = t.copy()
    swapped[2] = swapped[2, ::-1]
    for faces in [t[1:], swapped, np.vstack((t, t[:, ::-1]))]:
        assert orientation(soup(x, faces), x, embedded=True) == 0
    assert orientation(cube, x) == 0
    assert orientation(cube, x.astype(float) + [2**27, 0, 0], embedded=True) == 0
    # Coincident shells with independent IDs are still two components.
    both = soup(np.vstack((x, x)), np.vstack((t, t + len(x))))
    assert orientation(both, both.positions, embedded=True) == 0
    with pytest.raises(ValueError, match="distinct"):
        ShellGrid(cube, (5, 5, 5), [2**26, 0, 0], [0.25] * 3)


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_grid_revisions_and_frame_rays():
    shell = D.washer(0.19, 0.71, 0.023, 12)
    order = np.arange(len(shell.triangles))[::-1].copy()
    mapping = np.roll(np.arange(len(shell.positions)), 7)
    g = ShellGrid(
        shell, (11, 11, 7), [-0.8, -0.8, -0.3], [0.16, 0.16, 0.1], vertex_map=mapping, face_order=order, chunk=113
    )
    q = np.array([[0.48, 0, 0], [0.48, 0, 0.1], [0, 0, 0]], "f")
    out = np.empty(len(q), "i")
    hits = ti.Vector.field(6, ti.f32, shape=2)
    tree = g.tree

    @ti.kernel
    def rays(x: ti.types.ndarray(ti.math.vec3, 1)):
        for i in hits:
            origin = ti.math.vec3(0.47 * i, 0.027, 0.5)
            direction = ti.math.vec3(0, 0, -2)
            hit = tree.ray_cast(origin, direction, x, 0.0, 0.5)
            err, uv = -1.0, ti.math.vec2(0)
            if hit.index >= 0:
                point = tree.surface.interpolate(hit, x)
                err = (point - origin - hit.t * direction).norm()
                uv = g.attrs.texcoord(hit)
            hits[i] = ti.Vector([ti.cast(hit.index, ti.f32), ti.cast(hit.face, ti.f32), hit.t, err, uv.x, uv.y])

    a = shell.positions.copy()
    b = a.copy()
    b[:, 2] += 0.1
    g.rebuild(a, 0)
    assert not g.mask.to_numpy().any()
    assert np.max(g.values.to_numpy()) > 0
    assert not g.clearance.to_numpy().any()
    for revision, positions, expected, height in [
        (1, a, [-1, 1, 1], 0.023),
        (2, b, [1, -1, 1], 0.123),
        (3, a, [-1, 1, 1], 0.023),
    ]:
        g.rebuild(positions, revision, embedded=True)
        g.classify(q, out, revision)
        np.testing.assert_array_equal(out, expected)
        rays(g.x)
        hole, wall = hits.to_numpy()
        assert hole[0] == -1 and wall[0] >= 0 and wall[1] == order[int(wall[0])]
        assert abs(wall[2] - (0.5 - height) / 2) < 1e-6 and wall[3] < 1e-6
        assert np.all((wall[4:] >= 0) & (wall[4:] <= 1))
        if revision == 1:
            rest = [v.to_numpy() for v in (g.values, g.mask, g.local, g.clearance)]
        if revision == 3:
            for old, v in zip(rest, (g.values, g.mask, g.local, g.clearance)):
                np.testing.assert_allclose(v.to_numpy(), old, atol=2e-7)
    # Deliberately change the same input buffer without refreshing any grid.
    a[:] = b
    g.x.from_numpy(a[np.argsort(mapping)])
    g.classify(q, out, 3)
    assert out[0] == -1
    with pytest.raises(ValueError, match="revision"):
        g.classify(q, out, 4)
    g.rebuild(a, 4, embedded=True)
    g.classify(q, out, 4)
    assert out[0] == 1
    # A distinct layout misses the entire thin wall. Unknown must survive.
    other = ShellGrid(shell, (10, 10, 6), [-0.72, -0.72, -0.25], [0.16, 0.16, 0.1])
    other.rebuild(shell.positions, 1, embedded=True)
    assert (other.values.to_numpy() > 0).all()
    other.classify(q, out, 1)
    assert out[0] == 0


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_grid_evidence_graph_and_archive(tmp_path):
    @ti.kernel
    def decide(
        v: ti.types.ndarray(ti.f32, 3),
        m: ti.types.ndarray(ti.i32, 3),
        r: ti.types.ndarray(ti.f32, 3),
        y: ti.types.ndarray(ti.i32, 1),
    ):
        for i in range(3):
            p = ti.math.vec3(0.25 * i, 0, 0)
            y[i] = inside_ball(p, ti.math.vec3(0), ti.math.vec3(1), v, m, r)

    def arg(name, dtype, dim=3):
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, dtype, ndim=dim)

    builder = ti.graph.GraphBuilder()
    builder.dispatch(decide, arg("v", ti.f32), arg("m", ti.i32), arg("r", ti.f32), arg("y", ti.i32, 1))
    graph = builder.compile()
    shape = (2, 2, 2)
    out = ti.ndarray(ti.i32, 3)

    def buffers(sign, radius):
        result = dict(v=ti.ndarray(ti.f32, shape), m=ti.ndarray(ti.i32, shape), r=ti.ndarray(ti.f32, shape), y=out)
        result["v"].fill(sign)
        result["m"].fill(1)
        result["r"].fill(radius)
        return result

    for replay in [False, True]:
        a, b = buffers(-1, 0.25), buffers(1, 0.4)

        def check(bindings, expected):
            if replay:
                graph.run(bindings)
            else:
                decide(**bindings)
            np.testing.assert_array_equal(out.to_numpy(), expected)

        check(a, [-1, 0, 0])
        check(b, [1, 1, 0])
        check(a, [-1, 0, 0])
        a["m"].fill(0)
        check(a, [0, 0, 0])
        a["m"].fill(1)
        a["r"].fill(0.61)
        signs = np.ones(shape, "f")
        signs[0] = -1
        a["v"].from_numpy(signs)
        check(a, [-1, -1, 0])  # Opposing anchors cover the midpoint.
    module = (
        ti.aot.Module()
        if ti.cfg.arch == ti.vulkan
        else ti.aot.Module(artifact_format="ptx" if ti.cfg.arch == ti.cuda else "bc")
    )
    module.add_execution_plan("ball", graph)
    artifact = tmp_path / "ball.tcm"
    module.archive(str(artifact))
    with ti.aot.borrow_runtime() as rt, rt.load_module(str(artifact)) as loaded:
        data = dict(
            v=rt.ndarray("f32", shape), m=rt.ndarray("i32", shape), r=rt.ndarray("f32", shape), y=rt.ndarray("i32", 3)
        )
        for name, dtype, x in [("v", "f", -1), ("m", "i", 1), ("r", "f", 0.25)]:
            data[name].write(array.array(dtype, [x] * 8))
        with loaded.prepare_execution("ball", data) as call:
            call()
            assert list(array.array("i", data["y"].read())) == [-1, 0, 0]
