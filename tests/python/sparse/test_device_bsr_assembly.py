"""Validation, arithmetic order and unmerged block expansion."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.graph import device_bsr_assembly as ex
from tests import test_utils


def arguments(a, extents):
    common = dict(ncols=3, status=a["assembly"])
    source, unique, scalar = extents
    assemble = dict(
        **common, row_indices=a["rows"], column_indices=a["cols"], values=a["values"],
        row_offsets=a["offsets"], bsr_columns=a["columns"], bsr_values=a["blocks"],
        extent=source, output_extent=unique,
    )
    expand = dict(
        **common, row_offsets=a["offsets"], column_indices=a["columns"], values=a["blocks"],
        csr_offsets=a["ptr"], csr_columns=a["indices"], csr_values=a["entries"],
        extent=unique, output_extent=scalar,
    )
    return assemble, expand


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_block_contracts():
    a, extents = ex.buffers()
    ex.load_frame(a, "base")
    extents[0].set(5)
    assemble, expand = arguments(a, extents)
    expand["status"] = a["expansion"]
    a["entries"].fill(42)
    a["assembly"].fill(7)
    a["expansion"].fill(8)
    b = ti.graph.GraphBuilder()
    b.device_coo_to_bsr(**assemble).device_bsr_to_csr(**expand)
    frozen = b.freeze()
    with closing(frozen.compile()) as graph:
        bound = graph.bind({})
        before = [x.to_numpy().tobytes() for x in a.values()]
        for op, args, changes in (
            ("device_coo_to_bsr", assemble, (
                (dict(bsr_values=ti.Matrix.ndarray(3, 2, ti.f32, 4)), TypeError),
                (dict(bsr_values=ti.Matrix.ndarray(2, 3, ti.f64, 4)), TypeError),
                (dict(output_extent=extents[0]), ValueError),
                (dict(bsr_values=a["values"]), ValueError),
                (dict(extent=ti.DeviceExtent(5)), ValueError),
            )),
            ("device_bsr_to_csr", expand, (
                (dict(ncols=2**31//3+1), ValueError),
                (dict(csr_offsets=ti.ndarray(ti.i32, 8)), ValueError),
                (dict(csr_values=ti.ndarray(ti.f64, 24)), TypeError),
                (dict(csr_columns=a["columns"]), ValueError),
                (dict(output_extent=ti.DeviceExtent(23)), ValueError),
            )),
        ):
            for override, error in changes:
                for owner in (ti.linalg, ti.graph.GraphBuilder()):
                    with pytest.raises(error):
                        getattr(owner, op)(**dict(args, **override))
                assert before == [x.to_numpy().tobytes() for x in a.values()]
        graph.submit(bound).wait()
        assert a["assembly"][0] == a["expansion"][0] == 0
        assert a["scalar"].to_numpy().tolist() == [24, 0]
    ti.reset()
    ti.init(arch=ti.cpu, offline_cache=False)
    with pytest.raises(RuntimeError, match="reset|runtime"):
        frozen.compile()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_unmerged_rows_and_scalar_capacity():
    a, extents = ex.buffers(scalar_capacity=18)
    _, args = arguments(a, extents)
    a["columns"].from_numpy(np.array([2, 0, 2, -1], np.int32))
    values = np.arange(24, dtype=np.float32).reshape(4, 2, 3)
    values[-1].fill(np.inf)
    a["blocks"].from_numpy(values)
    with closing(ti.graph.GraphBuilder().device_bsr_to_csr(**args).compile()) as graph:
        bound = graph.bind({})
        for count, end, last, error in (
            (3, 3, -1, 0), (4, 4, -1, 2), (4, 4, 1, 3),
            (3, 2**31-1, 1, 2), (3, 3, 1, 0),
        ):
            extents[1].set(count)
            a["offsets"].from_numpy(np.array([0, end, end, end], np.int32))
            a["columns"][3] = last
            graph.submit(bound).wait()
            assert a["assembly"][0] == error
            assert a["scalar"].to_numpy().tolist() == ([0, 1] if error else [18, 0])
            expected = values[:3].transpose(1, 0, 2).ravel() if not error else np.zeros(18)
            np.testing.assert_array_equal(a["entries"].to_numpy(), expected)
            assert a["indices"].to_numpy().tolist() == ([-1]*18 if error else [6, 7, 8, 0, 1, 2, 6, 7, 8]*2)
        values[3].fill(0)
        a["blocks"].from_numpy(values)
        extents[1].set(4)
        a["offsets"].from_numpy(np.array([0, 3, 3, 4], np.int32))
        ti.linalg.device_bsr_to_csr(**args)
        assert a["assembly"][0] == 1 and a["scalar"].to_numpy().tolist() == [0, 1]
        assert not a["ptr"].to_numpy().any() and not a["entries"].to_numpy().any()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_block_precision():
    for dtype, fp, step in ((ti.f32, np.float32, 2**-25), (ti.f64, np.float64, 2**-33)):
        if dtype == ti.f64 and ti.cfg.arch == ti.vulkan:
            caps = ti.lang.impl.get_runtime().prog.get_device_caps()
            if not (caps.get("spirv_has_float64") and caps.get("spirv_has_int64")):
                continue
        a, extents = ex.buffers(dtype=dtype)
        assemble, expand = arguments(a, extents)
        expand.update(status=a["expansion"], upstream_status=a["assembly"])
        a["rows"].fill(0)
        a["cols"].from_numpy(np.array([1, 0, 1, 0, 1, -1], np.int32))
        extents[0].set(5)
        values = np.zeros((6, 2, 3), fp)
        values[:, 1, 2] = [1, 4, step, -4, -1, np.nan]
        a["values"].from_numpy(values)
        graph = ti.graph.GraphBuilder().device_coo_to_bsr(**assemble).device_bsr_to_csr(**expand).compile()
        with closing(graph):
            graph.run({})
            assert a["assembly"][0] == a["expansion"][0] == 0
            assert a["unique"][0] == 2 and a["scalar"][0] == 12
            assert not a["blocks"].to_numpy()[0].any()
            expected = 0.0 if dtype == ti.f32 else step
            assert a["entries"][11] == a["blocks"].to_numpy()[1, 1, 2] == expected
            print("ROUND", ti.cfg.arch.name, dtype, expected)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_plan_identity_and_upstream():
    def ids(p=2, q=3, dtype=ti.f32, capacity=4, ncols=3):
        a, extents = ex.buffers(dtype=dtype)
        assembly, expansion = arguments(a, extents)
        blocks = ti.Matrix.ndarray(p, q, dtype, capacity)
        cols, unique = ti.ndarray(ti.i32, capacity), ti.DeviceExtent(capacity)
        assembly.update(values=ti.Matrix.ndarray(p, q, dtype, 6), ncols=ncols,
                        bsr_values=blocks, bsr_columns=cols, output_extent=unique)
        expansion.update(values=blocks, column_indices=cols, extent=unique,
                         ncols=ncols, csr_offsets=ti.ndarray(ti.i32, 3*p+1))
        left = ti.graph.GraphBuilder().device_coo_to_bsr(**assembly)
        right = ti.graph.GraphBuilder().device_bsr_to_csr(**expansion)
        return tuple(g.freeze().baseline_recipe.planned_physical_id for g in (left, right))

    plans = [ids(), ids(3, 2), ids(dtype=ti.f64), ids(capacity=5), ids(ncols=4)]
    assert ids() == plans[0] and len(set(x for pair in plans for x in pair)) == 2*len(plans)
    a, extents = ex.buffers()
    assembly, _ = arguments(a, extents)
    assembly["upstream_status"] = a["expansion"]
    ex.load_frame(a, "base")
    extents[0].set(5)
    with closing(ti.graph.GraphBuilder().device_coo_to_bsr(**assembly).compile()) as graph:
        bound = graph.bind({})
        for prior in (0, 7, 0):
            a["expansion"].fill(prior)
            graph.submit(bound).wait()
            assert a["assembly"][0] == (5 if prior else 0)
            assert a["unique"].to_numpy().tolist() == ([0, 1] if prior else [4, 0])
            if prior:
                assert not a["offsets"].to_numpy().any() and not a["blocks"].to_numpy().any()
                assert a["columns"].to_numpy().tolist() == [-1]*4
