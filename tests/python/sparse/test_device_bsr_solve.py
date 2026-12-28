"""BSR solve guards, retained graph identity and reuse after device failures."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.graph import device_bsr_solve as ex
from tests import test_utils


def arguments(a, unique):
    return dict(
        row_offsets=a["offsets"], column_indices=a["columns"], values=a["blocks"],
        b=a["rhs"], x=a["x"], residual=a["residual"], workspace=a["work"],
        limit=a["limit"], status=a["status"], iterations=a["iterations"], extent=unique,
        preconditioner="block_jacobi", initial=a.get("initial"), upstream_status=a["updated"],
    )


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_bsr_contracts():
    a, (_, unique) = ex.buffers(2)
    args = arguments(a, unique)
    for key in ("x", "work", "status", "iterations", "residual"):
        a[key].fill(7)
    frozen = ti.graph.GraphBuilder().device_bsr_solve(**args).freeze()
    before = {k: v.to_numpy().tobytes() for k, v in a.items()}
    for override, error in (
        (dict(extent=ti.DeviceExtent(4)), ValueError),
        (dict(values=ti.Matrix.ndarray(2, 3, ti.f32, 5)), ValueError),
        (dict(b=ti.Vector.ndarray(3, ti.f32, 2)), ValueError),
        (dict(initial=ti.Vector.ndarray(2, ti.f64, 2)), TypeError),
        (dict(row_offsets=ti.ndarray(ti.i32, 2)), ValueError),
        (dict(workspace=a["plain_work"]), ValueError),
        (dict(limit=a["columns"]), ValueError),
        (dict(status=a["updated"]), ValueError),
        (dict(x=a["rhs"]), ValueError),
        (dict(initial=a["residual"]), ValueError),
        (dict(preconditioner="jacobi"), ValueError),
        (dict(rtol=-0.01), ValueError),
        (dict(atol=2.0**-130), ValueError),
    ):
        for api in (ti.linalg, ti.graph.GraphBuilder()):
            with pytest.raises(error):
                api.device_bsr_solve(**dict(args, **override))
            assert before == {k: v.to_numpy().tobytes() for k, v in a.items()}
    ti.reset()
    ti.init(arch=ti.cpu, offline_cache=False)
    with pytest.raises(RuntimeError, match="reset|runtime"):
        frozen.compile()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_bsr_recipe_identity():
    def recipe(d=2, dtype=ti.f32, plain=False, **options):
        a, (_, unique) = ex.buffers(d, dtype)
        args = arguments(a, unique)
        if plain:
            args.update(preconditioner=None, workspace=a["plain_work"])
        graph = ti.graph.GraphBuilder().device_bsr_solve(**dict(args, **options))
        return graph.freeze().baseline_recipe.planned_physical_id

    assert recipe() == recipe()
    assert len({recipe(), recipe(3), recipe(dtype=ti.f64), recipe(plain=True), recipe(atol=0),
                recipe(rtol=0.1), recipe(initial=ti.Vector.ndarray(2, ti.f32, 2)), recipe(upstream_status=None)}) == 8


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_bsr_failures_and_reuse():
    a, extents = ex.buffers(2)
    ex.coordinates(a)
    ex.record(a, extents, "build")
    ex.coefficients(a)
    ex.record(a, extents, "solve")
    assert a["plain_status"][0] == 1 and a["status"][0] == 0
    other = {k: v.to_numpy().tobytes() for k, v in a.items() if k.startswith("plain_")}
    args = arguments(a, extents[1])
    seed = ti.Vector.ndarray(2, ti.f32, 2)
    seed.fill(0)
    args.update(initial=seed, atol=0.0)
    a["rhs"].fill(0)
    blocks = a["blocks"].to_numpy()
    blocks[4] = np.nan
    a["blocks"].from_numpy(blocks)
    inputs = ("offsets", "columns", "unique", "blocks", "rhs", "limit", "updated")
    with closing(ti.graph.GraphBuilder().device_bsr_solve(**args).compile()) as graph:
        bound = graph.bind({})

        def run(code):
            for key in ("x", "residual", "iterations"):
                a[key].fill(7)
            before = {k: a[k].to_numpy().tobytes() for k in inputs}
            graph.submit(bound).wait()
            assert a["status"][0] == code and a["iterations"][0] == 0
            assert before == {k: a[k].to_numpy().tobytes() for k in inputs}
            if code >= 2:
                assert not a["x"].to_numpy().any() and not a["residual"].to_numpy().any()

        run(0)
        for key, index, value, code in (
            ("offsets", 1, 2**31-1, 2), ("columns", 1, 0, 2), ("columns", 0, -1, 2),
            ("columns", 3, 2, 2), ("limit", 0, -1, 2), ("unique", 0, 6, 4),
            ("unique", 1, 1, 4), ("updated", 0, 3, 5),
        ):
            saved = a[key][index]
            a[key][index] = value
            run(code)
            a[key][index] = saved

        # Valid counts with a missing diagonal, no blocks or unsorted columns.
        for offsets, cols in (([0, 1, 3], [1, 0, 1]), ([0, 0, 0], []), ([0, 2, 4], [1, 0, 0, 1])):
            extents[1].set(len(cols))
            a["offsets"].from_numpy(np.array(offsets, np.int32))
            a["columns"].from_numpy(np.array(cols + [-1]*(5-len(cols)), np.int32))
            run(2)
        ex.record(a, extents, "build")
        for diag in ([[np.inf, 0], [0, 1]], [[4, 1], [2, 2]], [[1, 2], [2, 1]]):
            bad = blocks.copy()
            bad[0] = diag
            a["blocks"].from_numpy(bad)
            run(2)

        bad = blocks.copy()
        bad.view(np.uint32)[0, 0, 0] = 1
        a["blocks"].from_numpy(bad)
        assert a["blocks"].to_numpy().view(np.uint32)[0, 0, 0] == 1
        run(3)
        print("MINBIT", ti.cfg.arch.name, "0x00000001", a["status"][0])
        a["blocks"].from_numpy(blocks)
        run(0)

        # Scaled norm distinguishes a tiny, normal residual from zero. Its
        # squared magnitude is not representable in a subsequent dot product.
        a["rhs"].fill(2.0**-100)
        a["limit"].fill(0)
        run(1)
        assert (a["residual"].to_numpy() == 2.0**-100).all()
        a["limit"].fill(1)
        run(3)
        a["rhs"].fill(2.0**100)
        run(3)
        ex.coefficients(a)
        bad = blocks.copy()
        bad[0] = bad[3] = np.eye(2)
        bad[1] = bad[2] = 2*np.eye(2)
        a["blocks"].from_numpy(bad)
        run(3)
        a["blocks"].from_numpy(blocks)
        seed.fill(1)
        a["limit"].fill(0)
        run(1)
        assert (a["x"].to_numpy() == 1).all()
        assert a["residual"].to_numpy().tolist() == [[9, 7], [-15, -11]]
        seed.from_numpy(np.array([[1, 2], [-1, -2]], np.float32))
        run(0)
        assert not a["residual"].to_numpy().any()
    assert other == {k: a[k].to_numpy().tobytes() for k in other}
    seed.fill(0)
    ti.linalg.device_bsr_solve(**args, rtol=1.0)
    assert a["status"][0] == 0 and a["iterations"][0] == 0
    np.testing.assert_array_equal(a["residual"].to_numpy(), a["rhs"].to_numpy())
