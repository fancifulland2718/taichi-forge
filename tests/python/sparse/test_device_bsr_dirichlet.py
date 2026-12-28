"""Boundary data, free-space stopping tests and fault isolation on shared BSR."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.graph import device_bsr_dirichlet as ex
from tests import test_utils


def arguments(a, extents):
    return dict(
        row_offsets=a["offsets"], column_indices=a["columns"], values=a["blocks"],
        b=a["rhs"], x=a["x"], residual=a["residual"], workspace=a["work"],
        limit=a["limit"], status=a["status"], iterations=a["iterations"], extent=extents[1],
        active=a["active"], preconditioner="block_jacobi", initial=a["initial"], upstream_status=a["updated"],
        fixed=a["fixed"], prescribed=a["prescribed"], reaction=a["reaction"],
    )


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_boundary_bindings():
    a, extents = ex.buffers(2, 3)
    args = arguments(a, extents)
    for v in a.values():
        v.fill(7)
    before = {k: v.to_numpy().tobytes() for k, v in a.items()}
    for override, error in (
        (dict(active=None), TypeError),
        (dict(fixed=None), TypeError),
        (dict(fixed=ti.Vector.ndarray(2, ti.f32, 6)), TypeError),
        (dict(fixed=ti.Vector.ndarray(3, ti.i32, 6)), ValueError),
        (dict(prescribed=ti.Vector.ndarray(2, ti.f32, 2)), ValueError),
        (dict(reaction=ti.Vector.ndarray(2, ti.f64, 6)), TypeError),
        (dict(reaction=a["prescribed"]), ValueError),
        (dict(reaction=a["rhs"]), ValueError),
        (dict(reaction=a["residual"]), ValueError),
        (dict(fixed=a["active"]), TypeError),
        (dict(workspace=ti.ndarray(ti.f32, 41)), ValueError),
        (dict(rtol=-1), ValueError),
    ):
        for api in (ti.linalg, ti.graph.GraphBuilder()):
            with pytest.raises(error):
                api.device_bsr_batch_dirichlet(**dict(args, **override))
            assert before == {k: v.to_numpy().tobytes() for k, v in a.items()}

    def identity(**options):
        b = ti.graph.GraphBuilder().device_bsr_batch_dirichlet(**dict(args, **options))
        return b.freeze().baseline_recipe.planned_physical_id

    base = identity()
    a["fixed"].fill(0)
    assert identity() == base
    legacy = {k: v for k, v in args.items() if k not in ("fixed", "prescribed", "reaction")}
    old = ti.graph.GraphBuilder().device_bsr_batch_solve(**legacy).freeze().baseline_recipe.planned_physical_id
    assert len({base, old, identity(rtol=0.1), identity(initial=None), identity(upstream_status=None)}) == 5


def prepare(d, slots):
    a, extents = ex.buffers(d, slots)
    ex.coordinates(a)
    ex.record(a, extents, "build")
    ex.coefficients(a)
    ex.record(a, extents, "solve")
    return a, arguments(a, extents)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_eliminated_rhs_tolerance():
    a, args = prepare(2, 1)
    a["limit"].fill(0)
    args.update(atol=0, rtol=0.75, upstream_status=None)
    # ||h||=10. Scaling by b or b_F would accept this zero free seed.
    ti.linalg.device_bsr_batch_dirichlet(**dict(args, initial=None))
    assert a["status"][0] == 1 and a["iterations"][0] == 0
    assert a["residual"].to_numpy().ravel().tolist() == [0, 6, -8, 0]
    assert a["x"].to_numpy().ravel().tolist() == [1, 0, 0, -1]
    # b=0 but h=(-4,6). A half-solution on F must pass the relative test.
    a["rhs"].fill(0)
    a["initial"].from_numpy(np.array([[9, -0.5], [0.5, 9]], np.float32))
    ti.linalg.device_bsr_batch_dirichlet(**args)
    assert a["status"][0] == a["iterations"][0] == 0
    assert a["residual"].to_numpy().ravel().tolist() == [0, -2, 3, 0]
    assert a["x"].to_numpy().ravel().tolist() == [1, -0.5, 0.5, -1]


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_replay_and_isolation():
    a, args = prepare(2, 3)
    saved = {k: a[k].to_numpy() for k in (
        "offsets", "columns", "unique", "blocks", "rhs", "fixed", "prescribed", "initial", "limit", "active", "updated",
    )}
    outputs = ("x", "residual", "reaction")
    expected = {k: a[k].to_numpy() for k in outputs}
    with closing(ti.graph.GraphBuilder().device_bsr_batch_dirichlet(**args).compile()) as graph:
        bound = graph.bind({})

        def run(codes):
            for key in outputs:
                a[key].fill(42)
            before = {k: a[k].to_numpy().tobytes() for k in saved}
            graph.submit(bound).wait()
            assert a["status"].to_numpy().tolist() == codes
            assert before == {k: a[k].to_numpy().tobytes() for k in saved}
            for i, code in enumerate(codes):
                sl = slice(2*i, 2*i+2)
                for k in outputs:
                    actual = a[k].to_numpy()[sl]
                    if code:
                        assert not np.any(actual)
                    else:
                        np.testing.assert_allclose(actual, expected[k][sl], atol=1e-5)

        run([0, 0, 0])
        g = saved["prescribed"].copy()
        g.view(np.uint32)[0, 0] = 1
        a["prescribed"].from_numpy(g)
        assert a["prescribed"].to_numpy().view(np.uint32)[0, 0] == 1
        run([3, 0, 0])
        g[0, 0] = np.inf
        a["prescribed"].from_numpy(g)
        run([2, 0, 0])
        a["updated"][0] = 1
        a["active"][2] = 0
        run([5, 0, 6])
        for k in ("updated", "active", "prescribed"):
            a[k].from_numpy(saved[k])
        a["offsets"][1] = 1000
        run([2, 2, 2])
        a["offsets"].from_numpy(saved["offsets"])
        a["unique"][0] = 1000
        run([4, 4, 4])
        a["unique"].from_numpy(saved["unique"])
        run([0, 0, 0])

    # Slot 1 is free throughout. Cross-check against the unconstrained entry.
    old = {k: v for k, v in args.items() if k not in ("fixed", "prescribed", "reaction")}
    ti.linalg.device_bsr_batch_solve(**old)
    for key in ("x", "residual"):
        np.testing.assert_allclose(a[key].to_numpy()[2:4], expected[key][2:4], atol=1e-5)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_current_free_diagonal_even_for_exact_seed():
    a, args = prepare(3, 1)
    for k in ("rhs", "initial", "prescribed"):
        a[k].fill(0)
    diag = a["blocks"].to_numpy()
    diag[0, 1, 1] = -1
    a["blocks"].from_numpy(diag)
    ti.linalg.device_bsr_batch_dirichlet(**args)
    assert a["status"][0] == 2 and not np.any(a["reaction"].to_numpy())
    # Fixing this direction removes the bad pivot. Only the last DOF remains free.
    a["fixed"].from_numpy(np.array([[1, 1, 0]], np.int32))
    ti.linalg.device_bsr_batch_dirichlet(**args)
    assert a["status"][0] == a["iterations"][0] == 0
    a["fixed"].fill(1)
    a["rhs"].fill(7)
    a["limit"].fill(0)
    ti.linalg.device_bsr_batch_dirichlet(**args)
    assert a["status"][0] == a["iterations"][0] == 0
    assert a["reaction"].to_numpy().tolist() == [[-7, -7, -7]]
