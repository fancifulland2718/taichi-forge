"""Record identity, validation before writes, component order and precision."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


def options(op, src, dst):
    indices = ti.ndarray(ti.i32, 3)
    indices.fill(1)
    records, domain = ti.DeviceExtent(3), ti.DeviceExtent(3)
    records.set(3)
    domain.set(2)
    args = dict(values=src, indices=indices, output=dst, output_extent=ti.DeviceExtent(3), status=ti.ndarray(ti.i32, 1))
    if op == "device_gather":
        return dict(args, source_extent=domain, index_extent=records)
    return dict(args, contribution_extent=records, target_extent=domain)


@pytest.mark.parametrize("op", ("device_gather", "device_scatter_sum"))
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_record_contract(op):
    def plans(dtype):
        src, dst = (ti.ndarray(dtype, 3) for _ in range(2))
        builder = getattr(ti.graph.GraphBuilder(), op)(**options(op, src, dst))
        return builder.freeze().baseline_recipe.planned_physical_id

    types = (ti.types.vector(4, ti.f32), ti.types.matrix(2, 2, ti.f32),
             ti.types.matrix(2, 3, ti.f32), ti.types.matrix(3, 2, ti.f32))
    assert len({plans(dtype) for dtype in types}) == len(types)
    assert plans(types[1]) == plans(types[1])

    x, y = ti.ndarray(ti.i32, 3), ti.ndarray(ti.i32, 3)
    src, dst = (ti.Matrix.ndarray(2, 2, ti.f32, 3) for _ in range(2))
    args = options(op, (x, src), (y, dst))
    src.fill(6)
    y.fill(-5)
    dst.fill(42)
    args["status"].fill(7)
    args["output_extent"].set(2)
    tracked = (x, y, src, dst, args["status"], args["output_extent"].state)

    def snapshot():
        return [a.to_numpy().tobytes() for a in tracked]

    before = snapshot()
    with closing(getattr(ti.graph.GraphBuilder(), op)(**args).compile()) as legal:
        bound = legal.bind({})
        for bad, error in ((ti.Vector.ndarray(4, ti.f32, 3), TypeError),
                           (ti.Matrix.ndarray(2, 2, ti.i32, 3), TypeError), (src, ValueError)):
            invalid = dict(args, output=(y, bad))
            with pytest.raises(error, match="src1.*dst1"):
                getattr(ti.algorithms, op)(**invalid)
            with pytest.raises(error, match="src1.*dst1"):
                getattr(ti.graph.GraphBuilder(), op)(**invalid).compile()
            assert snapshot() == before
        legal.submit(bound).wait()
        assert args["status"][0] == 0
        expected = [6, 6, 6] if op == "device_gather" else [0, 18, 0]
        np.testing.assert_array_equal(dst.to_numpy(), np.broadcast_to(np.array(expected)[:, None, None], (3, 2, 2)))


@pytest.mark.parametrize("op", ("device_gather", "device_scatter_sum", "device_scatter_min", "device_scatter_max"))
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, fast_math=False)
def test_large_indexed_frames(op):
    n = 16384
    gather = op == "device_gather"
    src, dst = (ti.ndarray(ti.f32, n) for _ in range(2))
    indices, status = ti.ndarray(ti.i32, n), ti.ndarray(ti.i32, 1)
    domain, records, result = (ti.DeviceExtent(n) for _ in range(3))
    domain.set(n - 1)
    extents = dict(source_extent=domain, index_extent=records) if gather else dict(
        target_extent=domain, contribution_extent=records
    )
    # Reordering even the first three contributions can change the sum.
    values = np.ones(n, np.float32)
    values[:3] = [2**24, 1, -(2**24)]
    src.from_numpy(values)
    targets = np.arange(n, dtype=np.int32) % 31
    targets[:3] = 0
    args = src, indices, dst, result, status

    def replay(run):
        for count, last, flag, error in (
            (n, 0, 0, 0),
            (n, n - 1, 0, 2),
            (n, -1, 0, 2),
            (n, -1, 1, 1),
            (n + 1, -1, 0, 1),
            (3, -1, 0, 0),
            (0, -1, 0, 0),
            (n, 0, 0, 0),
        ):
            targets[-1] = last
            indices.from_numpy(targets)
            records.state.from_numpy(np.array([count, flag], np.int32))
            dst.fill(77)
            run()
            assert status[0] == error
            size = count if gather else n - 1
            np.testing.assert_array_equal(result.state.to_numpy(), [0, 1] if error else [size, 0])
            expected = np.zeros(n, np.float32)
            if not error:
                if gather:
                    expected[:count] = values[targets[:count]]
                elif op == "device_scatter_sum":
                    np.add.at(expected, targets[:count], values[:count])
                else:
                    expected[:size] = np.nan
                    combine = np.fmin if op == "device_scatter_min" else np.fmax
                    combine.at(expected, targets[:count], values[:count])
            np.testing.assert_array_equal(dst.to_numpy(), expected)

    replay(lambda: getattr(ti.algorithms, op)(*args, **extents))
    if gather or op == "device_scatter_sum":
        with closing(getattr(ti.graph.GraphBuilder(), op)(*args, **extents).compile()) as graph:
            bound = graph.bind({})
            replay(lambda: graph.submit(bound).wait())


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, fast_math=False)
def test_ordered_vector_sums():
    cases = [(ti.f32, np.float32, [2**24, 1, -(2**24)], 0), (ti.u32, np.uint32, [2**32-3, 1, 1], 2**32-1)]
    caps = ti.lang.impl.get_runtime().prog.get_device_caps()
    if ti.cfg.arch != ti.vulkan or caps.get("spirv_has_int64"):
        cases.extend(((ti.i64, np.int64, [-(2**63)+2, -1, -1], -(2**63)),
                      (ti.u64, np.uint64, [2**64-3, 1, 1], 2**64-1)))
        if ti.cfg.arch != ti.vulkan or caps.get("spirv_has_float64"):
            cases.append((ti.f64, np.float64, [1, 2**-33, -1], 2**-33))
    for dtype, host, data, total in cases:
        src, dst = (ti.Vector.ndarray(2, dtype, 3) for _ in range(2))
        src.from_numpy(np.array(list(zip(data, (1, 2, 4))), host))
        args = options("device_scatter_sum", src, dst)
        with closing(ti.graph.GraphBuilder().device_scatter_sum(**args).compile()) as graph:
            for eager in (True, False):
                if eager:
                    ti.algorithms.device_scatter_sum(**args)
                else:
                    graph.run({})
                np.testing.assert_array_equal(dst.to_numpy(), np.array([[0, 0], [total, 7], [0, 0]], host))
        print("ORDER", ti.cfg.arch.name, dtype, dst.to_numpy()[1].tolist())
