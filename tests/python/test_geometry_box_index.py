import array

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge.geometry import BoxIndex
from tests import test_utils

ARCHS = [ti.cpu, ti.cuda, ti.vulkan]


def storage(x):
    a = ti.Vector.ndarray(3, ti.f32, 2 * len(x))
    a.from_numpy(x.reshape(-1, 3))
    return a


def hierarchy(tree, x):
    n = len(x)
    ids = tree._order.to_numpy()
    np.testing.assert_array_equal(np.sort(ids), np.arange(n))
    lo, hi = tree._lo.to_numpy(), tree._hi.to_numpy()
    for i, (a, b) in enumerate(x[ids], n):
        if np.isfinite([a, b]).all() and (a <= b).all():
            np.testing.assert_array_equal([lo[i], hi[i]], [a, b])
        else:
            assert np.all(lo[i] > hi[i])
    for i in range(1, n):
        np.testing.assert_array_equal(lo[i], np.minimum(lo[2 * i], lo[2 * i + 1]))
        np.testing.assert_array_equal(hi[i], np.maximum(hi[2 * i], hi[2 * i + 1]))


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_all_matches():
    @ti.kernel
    def gather(index: ti.template(), out: ti.types.ndarray(ti.i32, 3)):
        for i in range(9):
            p = ti.math.vec3(i - 4, 0, 0)
            for k in ti.static(range(2)):
                cursor, total = 1, 0
                while cursor:
                    source = -1
                    if ti.static(k == 0):
                        hit = index.next_overlap(cursor, p, p + ti.math.vec3(0.5, 1, 1))
                        cursor, source = hit.cursor, hit.source
                    else:
                        hit = index.next_ray(cursor, p + ti.math.vec3(0, 0, 2), ti.math.vec3(0, 0, -2), 0.5, 1.0)
                        cursor, source = hit.cursor, hit.source
                    if source >= 0:
                        if total + 1 < out.shape[2]:
                            out[i, k, total + 1] = source
                        total += 1
                out[i, k, 0] = total

    rng = np.random.default_rng(481)
    # Include a deeper, incomplete heap with long runs of right edges.
    for n in (1, 3, 5, 15, 16, 17, 63, 64, 65, 513):
        x = np.zeros((n, 2, 3), "f")
        x[:, :, 0] = rng.integers(-4, 5, (n, 1))
        x[:, 1, 0] += 0.5
        x[::3] = 0
        if n > 4:
            x[1, 0, 1] = np.inf
            x[2, 0, 1] = np.nan
            x[4, 0, 1] = 3
        sources = (rng.permutation(n) * 31 + 23).astype("i")
        boxes = storage(x)
        tree = BoxIndex(boxes, sources, order=rng.permutation(n))
        expected = []
        for i in range(-4, 5):
            for a, b in (([i, 0, 0], [i + 0.5, 1, 1]), ([i, 0, 0], [i, 0, 1])):
                live = np.isfinite(x).all((1, 2)) & (x[:, 0] <= x[:, 1]).all(1)
                take = live & (x[:, 0] <= b).all(1) & (a <= x[:, 1]).all(1)
                expected.append(sorted(sources[take]))
        for reorder in (False, True):
            if reorder:
                tree.reorder(boxes)
            hierarchy(tree, x)
            z = np.zeros((9, 2, n + 1), "i")
            gather(tree, z)
            for row, want in zip(z.reshape(18, -1), expected):
                assert row[0] == len(want) and sorted(row[1 : 1 + row[0]]) == want
        if n == 65:
            small = np.zeros((9, 2, 3), "i")
            gather(tree, small)
            assert small[4, 0, 0] > 2
            assert small[4, 0, 0] == z[4, 0, 0]
    for ids in ([], [1, 1], [-1], [2**32]):
        with pytest.raises(ValueError):
            BoxIndex(boxes, ids)
    with pytest.raises(ValueError):
        BoxIndex(boxes, sources, order=[0] * n)


@test_utils.test(arch=ARCHS, offline_cache=False)
@pytest.mark.parametrize("n", [3, 37])
def test_box_snapshot(tmp_path, n):
    a = np.zeros((n, 2, 3), "f")
    a[:, :, 0] = np.arange(n)[:, None]
    b = a[::-1].copy()
    x, y = storage(a), storage(b)
    sources = np.arange(n, dtype=np.int32) + 100
    sources[0], sources[-1] = 19, 8
    tree = BoxIndex(x, sources)
    z = ti.ndarray(ti.i32, 1)

    @ti.kernel
    def probe(result: ti.types.ndarray(ti.i32, 1)):
        h = tree.next_ray(1, ti.math.vec3(-(2.0**-26), 0, 4), ti.math.vec3(2.0**-28, 0, -1), 4.0, 4.0)
        result[0] = h.source

    builder = ti.graph.GraphBuilder()
    tree.append_refit(builder, ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.math.vec3, ndim=1))
    builder.dispatch(probe, ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "z", ti.i32, ndim=1))
    g = builder.compile()
    for graph in (False, True):

        def evaluate(u, expected):
            if graph:
                g.run(dict(x=u, z=z))
            else:
                tree.refit(u)
                probe(z)
            assert z.to_numpy()[0] == expected

        x.from_numpy(a.reshape(-1, 3))
        evaluate(x, 19)
        evaluate(y, 8)
        evaluate(x, 19)
        x.from_numpy(b.reshape(-1, 3))
        probe(z)
        assert z.to_numpy()[0] == 19
        evaluate(x, 8)
        tree.reorder(x)
        evaluate(x, 8)
        x.from_numpy(a.reshape(-1, 3))
        evaluate(x, 19)
    field = ti.Vector.field(3, ti.f32, 2 * n)
    field.from_numpy(b.reshape(-1, 3))
    fixed = ti.graph.GraphBuilder()
    tree.append_refit(fixed, field)
    fixed.compile().run({})
    probe(z)
    assert z.to_numpy()[0] == 8
    arch = ti.cfg.arch
    mod = ti.aot.Module() if arch == ti.vulkan else ti.aot.Module(artifact_format="ptx" if arch == ti.cuda else "bc")
    mod.add_execution_plan("boxes", g, snapshot_state=True)
    path = tmp_path / "boxes.tcm"
    mod.archive(str(path))
    with ti.aot.borrow_runtime() as rt, rt.load_module(str(path)) as package:
        inp = rt.ndarray("f32", 2 * n, element_shape=(3,))
        dst = rt.ndarray("i32", 1)
        with package.prepare_execution("boxes", dict(x=inp, z=dst)) as step:
            for p, v in ((a, 19), (b, 8), (a, 19)):
                inp.write(array.array("f", p.ravel()))
                step()
                assert array.array("i", dst.read())[0] == v


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_random_segments_and_inactive_tree():
    rng = np.random.default_rng(9054)
    n = 65
    x = np.sort(rng.uniform(-1, 1, (n, 2, 3)).astype("f"), axis=1)
    rays = rng.uniform(-2, 2, (192, 6)).astype("f")
    rays[::4, 4] = 0
    rays[0, 3:] = 0
    a = storage(x)
    sources = rng.permutation(n).astype("i") + 900
    index = BoxIndex(a, sources, order=rng.permutation(n))
    out = np.empty((len(rays), n + 1), "i")

    @ti.kernel
    def query(r: ti.types.ndarray(ti.f32, 2), y: ti.types.ndarray(ti.i32, 2)):
        for i in range(r.shape[0]):
            o = ti.Vector([r[i, j] for j in ti.static(range(3))])
            d = ti.Vector([r[i, j + 3] for j in ti.static(range(3))])
            cursor, count = 1, 0
            while cursor:
                item = index.next_ray(cursor, o, d, -0.25, 1.5)
                cursor = item.cursor
                if item.row >= 0:
                    count += 1
                    if count < y.shape[1]:
                        y[i, count] = item.source
            y[i, 0] = count

    for reorder in (False, True):
        if reorder:
            index.reorder(a)
        query(rays, out)
        for (o, d), row in zip(rays.astype(float).reshape(-1, 2, 3), out):
            u, v = ((x - o) / np.where(d == 0, 1, d)).transpose(1, 0, 2)
            keep = ~(((u > 0) | (v < 0)) & (d == 0)).any(1) & (d != 0).any()
            first = np.where(d == 0, -np.inf, np.minimum(u, v)).max(1)
            last = np.where(d == 0, np.inf, np.maximum(u, v)).min(1)
            ids = sources[keep & (np.maximum(-0.25, first) <= np.minimum(1.5, last))]
            assert row[0] == len(ids) and sorted(row[1 : row[0] + 1]) == sorted(ids)
    a.fill(np.nan)
    index.reorder(a)
    query(rays, out)
    assert not out[:, 0].any()
    a.from_numpy(x.reshape(-1, 3))
    index.refit(a)
    hierarchy(index, x)


@test_utils.test(arch=ARCHS)
def test_box_identity_and_finished_cursor():
    x = storage(np.array([[[0, 0, 0], [1, 1, 1]]], "f"))
    tree = BoxIndex(x)

    @ti.kernel
    def query(cursor: ti.i32) -> ti.math.ivec3:
        h = tree.next_overlap(cursor, ti.math.vec3(0), ti.math.vec3(0))
        return ti.math.ivec3(h.cursor, h.row, h.source)

    assert list(query(1)) == [0, 0, 0]
    for cursor in (0, -1, 2):
        assert list(query(cursor)) == [0, -1, -1]
    with pytest.raises(ValueError, match="low/high"):
        BoxIndex(ti.Vector.ndarray(3, ti.f32, 3))
