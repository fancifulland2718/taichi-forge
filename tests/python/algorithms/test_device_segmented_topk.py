"""Fresh device boundaries, stable top-k ordering and failure recovery."""

from contextlib import closing
import math

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


def _reference(data, offsets, k, largest):
    indices = []
    groups = [0]

    def key(i):
        # Python considers the two zeros equal. Split them before stable sorting.
        return data[i], math.copysign(1, data[i])

    for start, end in zip(offsets, offsets[1:]):
        candidates = [i for i in range(start, end) if not math.isnan(data[i])]
        indices.extend(sorted(candidates, key=key, reverse=largest)[:k])
        groups.append(len(indices))
    return indices, groups


@pytest.mark.parametrize(
    "dtype,host", [(ti.f32, np.float32), (ti.i32, np.int32), (ti.u32, np.uint32)], ids=["f32", "i32", "u32"]
)
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_segmented_topk(dtype, host):
    scores = ti.ndarray(dtype, 13)
    offsets, indices, output_offsets, status = (ti.ndarray(ti.i32, n) for n in (5, 9, 5, 1))
    extent, target = ti.DeviceExtent(13), ti.DeviceExtent(9)
    args = scores, offsets, indices, output_offsets, target, status
    full = [0, 3, 9, 13, 13]
    values = [3, 1, 1, 5, 2, 2, 1, 7, 4, 9, 8, 6, 6]
    if dtype == ti.f32:
        values[7] = math.nan
        values[9:] = [math.nan] * 4
        tiny = 2.0**-149
        special = [0.0, -0.0, 0.0, math.inf, -math.inf, math.nan, 1, 1, -math.inf, tiny, -tiny, 0.0, -0.0]
    else:
        lo, hi = np.iinfo(host).min, np.iinfo(host).max
        special = [hi, lo, hi, hi, hi - 1, lo, lo, hi, 1, hi, lo, lo, hi]
    plans = set()
    for k, largest in ((2, False), (2, True), (0, False), (1, True), (3, False), (2**31 - 1, False)):
        kwargs = dict(extent=extent, k=k, largest=largest)
        builder = ti.graph.GraphBuilder().device_segmented_topk(*args, **kwargs)
        with closing(builder.compile()) as graph:
            plans.add(graph._spec.nodes[0].executable.graph_physical_plan_id)
            bound = graph.bind({})
            for state, ends, data, error in (
                ([13, 0], full, values, 0),
                ([13, 0], full, special, 0),
                ([13, 0], [0, 13, 13, 13, 13], special, 0),
                ([7, 0], [0, 0, 1, 6, 7], special, 0),
                ([0, 0], [0] * 5, values, 0),
                ([13, 1], full, values, 1),
                ([-1, 0], full, values, 1),
                ([14, 0], [0, 3, 9, 13, 14], values, 1),
                ([13, 0], [1, 3, 9, 13, 13], values, 2),
                ([13, 0], [0, -1, 3, 9, 13], values, 2),
                ([13, 0], [0, 4, 3, 9, 13], values, 2),
                ([13, 0], [0, 3, 2**31 - 1, 9, 13], values, 2),
                ([12, 0], full, values, 2),
                ([13, 0], full, values, 0),
            ):
                original = np.array(data, host)
                if dtype == ti.f32 and data is special:
                    # Host float conversion may flush subnormals to zero.
                    original.view(np.uint32)[9:11] = [1, 0x80000001]
                scores.from_numpy(original)
                extent.state.from_numpy(np.array(state, np.int32))
                offsets.from_numpy(np.array(ends, np.int32))
                if error == 0:
                    expected, groups = _reference(data, ends, k, largest)
                    if len(expected) > target.capacity:
                        error = 3
                if error:
                    expected, groups = [], [0] * 5
                for eager in (True, False):
                    for array in (indices, output_offsets, target.state, status):
                        array.fill(87)
                    if eager:
                        ti.algorithms.device_segmented_topk(*args, **kwargs)
                    else:
                        graph.submit(bound).wait()
                    assert status.to_numpy().tolist() == [error]
                    assert target.state.to_numpy().tolist() == [len(expected), int(error != 0)]
                    assert indices.to_numpy().tolist() == expected + [-1] * (9 - len(expected))
                    assert output_offsets.to_numpy().tolist() == groups
                    assert offsets.to_numpy().tolist() == ends
                    assert extent.state.to_numpy().tolist() == state
                    assert scores.to_numpy().tobytes() == original.tobytes()
    assert len(plans) == 6


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_segmented_topk_contract():
    extent, target = ti.DeviceExtent(2), ti.DeviceExtent(2)
    scores, offsets, indices, out, status = (ti.ndarray(ti.i32, n) for n in (2, 3, 2, 3, 1))
    args = dict(
        scores=scores,
        offsets=offsets,
        indices=indices,
        output_offsets=out,
        output_extent=target,
        status=status,
        extent=extent,
        k=1,
    )
    for select in (ti.algorithms.device_segmented_topk, ti.graph.GraphBuilder().device_segmented_topk):
        for bad in (
            dict(indices=scores),
            dict(output_offsets=offsets),
            dict(indices=extent.state),
            dict(scores=target.state),
            dict(output_extent=extent),
        ):
            with pytest.raises(ValueError, match="alias"):
                select(**dict(args, **bad))
        for bad in (True, 1.0, None):
            with pytest.raises(TypeError, match="k must"):
                select(**dict(args, k=bad))
        for bad in (-1, 2**31):
            with pytest.raises(ValueError, match="k must"):
                select(**dict(args, k=bad))
        with pytest.raises(TypeError, match="largest"):
            select(**args, largest=1)
        for name in ("extent", "output_extent"):
            with pytest.raises(TypeError, match="DeviceExtent"):
                select(**dict(args, **{name: extent.state}))
            with pytest.raises(ValueError, match="capacity"):
                select(**dict(args, **{name: ti.DeviceExtent(1)}))
        for name in ("scores", "indices", "offsets", "output_offsets", "status"):
            invalid = ti.i16 if name == "scores" else ti.f64
            with pytest.raises(TypeError, match="dtype"):
                select(**dict(args, **{name: ti.ndarray(invalid, 2)}))
            with pytest.raises(ValueError, match="capacity|length"):
                select(**dict(args, **{name: ti.ndarray(ti.i32, 4)}))
        with pytest.raises(TypeError, match="one-dimensional"):
            select(**dict(args, scores=ti.ndarray(ti.f32, (2, 1))))
    frozen = ti.graph.GraphBuilder().device_segmented_topk(**args).freeze()
    ti.reset()
    ti.init(arch=ti.cpu, offline_cache=False)
    with pytest.raises(RuntimeError, match="reset|runtime"):
        frozen.compile()
    with pytest.raises(RuntimeError, match="reset|runtime"):
        ti.algorithms.device_segmented_topk(**args)
