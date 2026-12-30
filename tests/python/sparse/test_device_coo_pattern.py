"""Static and device-side guards for the two halves of fixed-pattern assembly."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.graph import device_coo_pattern as ex
from tests import test_utils


def arguments(a, extents):
    common = dict(
        row_offsets=a["offsets"], columns=a["columns"], targets=a["targets"],
        ncols=3, extent=extents[0],
    )
    build = dict(
        **common, row_indices=a["rows"], column_indices=a["cols"], status=a["built"], output_extent=extents[1],
    )
    update = dict(
        **common, values=a["values"], pattern_status=a["built"], output_values=a["compressed"],
        status=a["updated"], pattern_extent=extents[1],
    )
    return build, update


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_pattern_contracts():
    a, extents = ex.buffers("block")
    build, update = arguments(a, extents)
    for k in ("compressed", "targets", "built", "updated"):
        a[k].fill(7)
    frozen = ti.graph.GraphBuilder().device_coo_pattern(**build).device_coo_update(**update).freeze()
    before = {k: v.to_numpy().tobytes() for k, v in a.items()}
    for op, args, changes in (
        ("device_coo_pattern", build, (
            (dict(targets=a["rows"]), ValueError),
            (dict(columns=ti.ndarray(ti.i32, 3)), ValueError),
            (dict(output_extent=extents[0]), ValueError),
            (dict(ncols=2**31), ValueError),
            (dict(row_offsets=ti.ndarray(ti.i32, 1)), ValueError),
            (dict(targets=ti.ndarray(ti.f32, 6)), TypeError),
        )),
        ("device_coo_update", update, (
            (dict(output_values=ti.Matrix.ndarray(3, 2, ti.f32, 4)), TypeError),
            (dict(output_values=ti.Matrix.ndarray(2, 3, ti.f64, 4)), TypeError),
            (dict(output_values=a["values"]), ValueError),
            (dict(status=a["built"]), ValueError),
            (dict(targets=ti.ndarray(ti.i32, 5)), ValueError),
            (dict(pattern_extent=ti.DeviceExtent(5)), ValueError),
            (dict(upstream_status=a["built"]), ValueError),
        )),
    ):
        for override, error in changes:
            for api in (ti.linalg, ti.graph.GraphBuilder()):
                with pytest.raises(error):
                    getattr(api, op)(**dict(args, **override))
                assert before == {k: v.to_numpy().tobytes() for k, v in a.items()}
    ti.reset()
    ti.init(arch=ti.cpu, offline_cache=False)
    with pytest.raises(RuntimeError, match="reset|runtime"):
        frozen.compile()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_pattern_validation_and_recovery():
    a, extents = ex.buffers("block")
    ex.coordinates(a, "block")
    ex.coefficients(a, "block", False)
    extents[0].set(5)
    build, update = arguments(a, extents)
    prior = ti.ndarray(ti.i32, 1)
    prior.fill(0)
    build["upstream_status"] = update["upstream_status"] = prior
    ti.linalg.device_coo_pattern(**build)
    assert a["built"][0] == 0
    with closing(ti.graph.GraphBuilder().device_coo_update(**update).compile()) as graph:
        bound = graph.bind({})

        def run(error):
            before = {k: a[k].to_numpy().tobytes() for k in ex.SHARED}
            graph.submit(bound).wait()
            assert a["updated"][0] == error
            assert before == {k: a[k].to_numpy().tobytes() for k in ex.SHARED}
            if error:
                assert not a["compressed"].to_numpy().any()
            else:
                assert (a["compressed"].to_numpy()[1] == 1).all()

        run(0)
        for key, index, value, code in (
            ("offsets", 1, 2**31-1, 2), ("offsets", 0, -1, 2), ("offsets", 3, 3, 2),
            ("columns", 1, 0, 2), ("columns", 2, 3, 2), ("columns", 0, -1, 2),
            ("targets", 0, 2**31-1, 2), ("targets", 3, -1, 2), ("targets", 0, 1, 2),
            ("source", 0, 4, 2), ("source", 0, 7, 4), ("source", 1, 1, 4),
            ("unique", 0, -1, 4), ("unique", 0, 5, 4), ("unique", 1, 1, 4),
        ):
            saved = a[key][index]
            a[key][index] = value
            run(code)
            a[key][index] = saved
        run(0)
        values = a["values"].to_numpy()
        small = np.finfo(np.float32).tiny
        values[3, 0, 0], values[4, 0, 0] = np.nextafter(small, np.float32(1)), -small
        a["values"].from_numpy(values)
        run(3)
        ex.coefficients(a, "block", False)
        prior.fill(7)
        run(5)
        ti.linalg.device_coo_pattern(**build)
        assert a["built"][0] == 5 and a["unique"].to_numpy().tolist() == [0, 1]
        assert not a["offsets"].to_numpy().any() and (a["targets"].to_numpy() == -1).all()
        prior.fill(0)
        run(5)
        ti.linalg.device_coo_pattern(**build)
        run(0)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_coo_pattern_row_orders():
    # Every other row is empty. Three sources share each output position.
    row_ids = np.repeat(np.arange(1, 128, 2, dtype=np.int32), 15)
    col_ids = np.tile(np.repeat(np.arange(5, dtype=np.int32), 3), 64)
    n, capacity = row_ids.size, 64 * 5
    source, unique = ti.DeviceExtent(n + 1).set(n), ti.DeviceExtent(capacity)
    rr, cc, targets = (ti.ndarray(ti.i32, n + 1) for _ in range(3))
    offsets, columns = ti.ndarray(ti.i32, 130), ti.ndarray(ti.i32, capacity)
    built, updated = ti.ndarray(ti.i32, 1), ti.ndarray(ti.i32, 1)
    values, sums = ti.ndarray(ti.f32, n + 1), ti.ndarray(ti.f32, capacity)
    payload = np.arange(n, dtype=np.float32) % 17 - 8
    values.from_numpy(np.r_[payload, np.float32(np.nan)])
    args = offsets, columns, targets, built
    order = np.arange(n)
    for indices in (order, order.reshape(-1, 15).T.flatten(), order[::-1], np.random.default_rng(13).permutation(n)):
        rows, cols = row_ids[indices], col_ids[indices]
        rr.from_numpy(np.append(rows, np.int32(-1)))
        cc.from_numpy(np.append(cols, np.int32(-1)))
        ti.linalg.device_coo_pattern(rr, cc, *args, extent=source, output_extent=unique, ncols=5)
        assert built[0] == 0
        np.testing.assert_array_equal(unique.state.to_numpy(), [capacity, 0])
        np.testing.assert_array_equal(offsets.to_numpy(), np.arange(130) // 2 * 5)
        np.testing.assert_array_equal(columns.to_numpy(), np.tile(np.arange(5), 64))
        expected = (rows // 2) * 5 + cols
        np.testing.assert_array_equal(targets.to_numpy(), np.r_[expected, -1])
        ti.linalg.device_coo_update(values, *args, sums, updated, extent=source, pattern_extent=unique, ncols=5)
        assert updated[0] == 0
        np.testing.assert_array_equal(sums.to_numpy(), np.bincount(expected, weights=payload))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_pattern_recipe_identity():
    def ids(p=2, q=3, ncols=3, capacity=4, dtype=ti.f32):
        a, extents = ex.buffers("block", dtype)
        a["columns"] = ti.ndarray(ti.i32, capacity)
        a["values"] = ti.Matrix.ndarray(p, q, dtype, 6)
        a["compressed"] = ti.Matrix.ndarray(p, q, dtype, capacity)
        build, update = arguments(a, (extents[0], ti.DeviceExtent(capacity)))
        build["ncols"] = update["ncols"] = ncols
        left = ti.graph.GraphBuilder().device_coo_pattern(**build)
        right = ti.graph.GraphBuilder().device_coo_update(**update)
        return tuple(g.freeze().baseline_recipe.planned_physical_id for g in (left, right))

    base, swapped, wide, columns, larger = ids(), ids(3, 2), ids(dtype=ti.f64), ids(ncols=4), ids(capacity=5)
    assert ids() == base and base[0] == swapped[0] == wide[0]
    assert len(set(base + swapped + wide + columns + larger)) == 8
