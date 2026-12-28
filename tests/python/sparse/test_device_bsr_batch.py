"""Shared-pattern batch contracts and separation of structural and numerical errors."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.graph import device_bsr_batch as ex
from tests import test_utils


def arguments(a, extents):
    source, unique = extents
    update = dict(
        values=a["values"], row_offsets=a["offsets"], columns=a["columns"], targets=a["targets"],
        pattern_status=a["built"], output_values=a["blocks"], status=a["updated"], active=a["active"],
        extent=source, pattern_extent=unique, ncols=2, upstream_status=a["prior"],
    )
    matrix = dict(
        row_offsets=a["offsets"], column_indices=a["columns"], values=a["blocks"], extent=unique,
        active=a["active"], x=a["x"],
    )
    solve = dict(
        **matrix, b=a["rhs"], residual=a["residual"], workspace=a["work"], limit=a["limit"],
        status=a["status"], iterations=a["iterations"], preconditioner="block_jacobi",
        initial=a.get("initial"), upstream_status=a["updated"],
    )
    multiply = dict(**matrix, out=a["ax"], status=a["checked"], upstream_status=a["status"])
    return update, solve, multiply


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_batch_bindings():
    a, extents = ex.buffers(2, 3)
    update, solve, multiply = arguments(a, extents)
    for v in a.values():
        v.fill(7)
    before = {k: v.to_numpy().tobytes() for k, v in a.items()}
    for op, args, overrides in (
        ("device_bsr_batch_update", update, (
            (dict(active=None), TypeError),
            (dict(output_values=a["values"]), ValueError),
            (dict(pattern_status=a["updated"]), ValueError),
            (dict(pattern_extent=ti.DeviceExtent(4)), ValueError),
            (dict(ncols=3), ValueError),
            (dict(values=ti.Matrix.ndarray(2, 3, ti.f32, 18)), TypeError),
        )),
        ("device_bsr_batch_solve", solve, (
            (dict(initial=a["x"]), ValueError),
            (dict(b=ti.Vector.ndarray(2, ti.f32, 2)), ValueError),
            (dict(values=ti.Matrix.ndarray(2, 2, ti.f32, 5)), ValueError),
            (dict(workspace=ti.ndarray(ti.f32, 41)), ValueError),
            (dict(limit=ti.ndarray(ti.i32, 1)), ValueError),
            (dict(upstream_status=a["status"]), ValueError),
            (dict(active=a["limit"]), ValueError),
            (dict(atol=2.0**-130), ValueError),
        )),
        ("device_bsr_batch_matvec", multiply, (
            (dict(out=a["x"]), ValueError),
            (dict(out=ti.Vector.ndarray(3, ti.f32, 6)), ValueError),
            (dict(x=ti.Vector.ndarray(2, ti.f64, 6)), TypeError),
            (dict(active=ti.ndarray(ti.i32, 2)), ValueError),
            (dict(status=ti.ndarray(ti.i32, 1)), ValueError),
        )),
    ):
        for override, error in overrides:
            for api in (ti.linalg, ti.graph.GraphBuilder()):
                with pytest.raises(error):
                    getattr(api, op)(**dict(args, **override))
                assert before == {k: v.to_numpy().tobytes() for k, v in a.items()}


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_batch_recipe_identity():
    def ids(slots=3, d=2, dtype=ti.f32, **opts):
        a, extents = ex.buffers(d, slots, dtype)
        update, solve, multiply = arguments(a, extents)
        builders = (
            ti.graph.GraphBuilder().device_bsr_batch_update(**update),
            ti.graph.GraphBuilder().device_bsr_batch_solve(**dict(solve, **opts)),
            ti.graph.GraphBuilder().device_bsr_batch_matvec(**multiply),
        )
        return tuple(g.freeze().baseline_recipe.planned_physical_id for g in builders)

    base = ids()
    assert ids() == base
    assert len(set(base + ids(5) + ids(d=3) + ids(dtype=ti.f64))) == 12
    assert ids(rtol=0.1)[1] != base[1] != ids(upstream_status=None)[1]


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_batch_slot_guards():
    a, extents = ex.buffers(2, 3)
    update, solve, multiply = arguments(a, extents)
    ex.coordinates(a)
    ex.record(a, extents, "build")
    ex.coefficients(a)
    saved = a["values"].to_numpy()
    builder = ti.graph.GraphBuilder()
    ex.record(a, extents, "solve", builder)
    with closing(builder.compile()) as graph:
        bound = graph.bind({})

        def run(status, updated=(0, 0, 0)):
            names = ("prior", "active", "rhs", "values", "offsets", "columns", "targets", "unique", "source")
            before = {key: a[key].to_numpy().tobytes() for key in names}
            graph.submit(bound).wait()
            assert before == {key: a[key].to_numpy().tobytes() for key in names}
            assert a["updated"].to_numpy().tolist() == list(updated)
            assert a["status"].to_numpy().tolist() == status
            assert a["checked"].to_numpy().tolist() == [6 if s == 6 else 5 if s else 0 for s in status]
            for slot, code in enumerate(status):
                rows = slice(2*slot, 2*slot+2)
                if code >= 2:
                    for key in ("x", "residual", "ax"):
                        assert not a[key].to_numpy()[rows].any()
                if updated[slot]:
                    assert not a["blocks"].to_numpy()[5*slot:5*slot+5].any()

        run([0]*3)
        solution = a["x"].to_numpy()
        a["active"][2] = 0
        for key, i, value, error in (
            ("offsets", 1, 2**31-1, 2), ("columns", 3, -1, 2), ("targets", 4, 4, 2),
            ("targets", 0, 0, 2), ("source", 0, 4, 2), ("source", 0, 7, 4),
            ("unique", 1, 1, 4), ("built", 0, 1, 5),
        ):
            old = a[key][i]
            a[key][i] = value
            run([5, 5, 6], [error, error, 6])
            a[key][i] = old
        a["active"].fill(1)
        a["limit"][0] = 0
        a["limit"][1] = -1
        a["rhs"].from_numpy(np.vstack([np.zeros((2, 2), np.float32), a["rhs"].to_numpy()[2:]]))
        run([0, 2, 0])
        assert a["iterations"].to_numpy().tolist() == [0, 0, 1]
        ex.coefficients(a)

        subnormal = saved.copy()
        subnormal.view(np.uint32)[6, 0, 0] = 1
        a["values"].from_numpy(subnormal)
        assert a["values"].to_numpy().view(np.uint32)[6, 0, 0] == 1
        run([0, 5, 0], [0, 3, 0])
        np.testing.assert_array_equal(a["x"].to_numpy()[[0, 1, 4, 5]], solution[[0, 1, 4, 5]])
        bad = saved.copy()
        bad[7, 0, 0] = bad[10, 0, 0] = np.finfo(np.float32).max
        a["values"].from_numpy(bad)
        run([0, 5, 0], [0, 3, 0])
        ex.coefficients(a)
        rhs = a["rhs"].to_numpy()
        rhs[2:4] = 2.0**100
        a["rhs"].from_numpy(rhs)
        run([0, 3, 0])
        ex.coefficients(a)
        run([0]*3)
        np.testing.assert_array_equal(a["x"].to_numpy(), solution)

    # Exercise unchained solve and product directly on a poisoned middle slot.
    blocks = a["blocks"].to_numpy()
    blocks[4] = np.nan
    blocks.view(np.uint32)[5, 0, 0] = 1
    a["blocks"].from_numpy(blocks)
    ti.linalg.device_bsr_batch_solve(**dict(solve, upstream_status=None))
    assert a["status"].to_numpy().tolist() == [0, 3, 0]
    ti.linalg.device_bsr_batch_matvec(**dict(multiply, upstream_status=None))
    assert a["checked"].to_numpy().tolist() == [0, 3, 0]
    assert not a["ax"].to_numpy()[2:4].any()
    print("MINBIT", ti.cfg.arch.name, "0x00000001", a["status"].to_numpy().tolist())

    # Duplicate values arrive as large, small, negative large. Reducing in
    # source order cancels to zero without dropping the compressed position.
    a["request"].fill(6)
    a["rows"][5] = a["cols"][5] = 0
    ex.record(a, extents, "build")
    values = np.zeros_like(saved)
    values[1], values[4], values[5] = 2.0**26, 1, -(2.0**26)
    values[7], values[10], values[11] = 2.0**26, -(2.0**26), 1
    a["values"].from_numpy(values)
    ti.linalg.device_bsr_batch_update(**dict(update, upstream_status=None))
    assert a["updated"].to_numpy().tolist() == [0]*3
    assert a["unique"][0] == 4
    assert not a["blocks"].to_numpy()[0].any()
    assert (a["blocks"].to_numpy()[5] == 1).all()
