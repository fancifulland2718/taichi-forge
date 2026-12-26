"""Device counts, ordered repeated keys and independent output bindings."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


def _check(keys, offsets, indices, source, target, raw, request, total):
    n = min(max(request, 0), len(raw))
    valid = [i for i in range(n) if 0 <= raw[i] < offsets.shape[0] - 1]
    order = sorted(valid, key=lambda i: raw[i])
    expected = np.bincount(raw[order], minlength=offsets.shape[0] - 1).cumsum()
    np.testing.assert_array_equal(keys.to_numpy(), raw)
    np.testing.assert_array_equal(source.state.to_numpy(), [n, int(n != request)])
    np.testing.assert_array_equal(target.state.to_numpy(), [len(order), int(n != request)])
    np.testing.assert_array_equal(offsets.to_numpy(), np.r_[0, expected])
    np.testing.assert_array_equal(indices.to_numpy(), order + [777] * (len(raw) - len(order)))
    np.testing.assert_array_equal(total.to_numpy(), [sum(order)])


@pytest.mark.parametrize("mode", ["ordinary", "sequence", "legacy_sequence"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_prefix_chains_only_valid_indices(mode, monkeypatch):
    capacity = 131
    keys, offsets, indices, total = (ti.ndarray(ti.i32, n) for n in (capacity, 6, capacity, 1))
    source, target = ti.DeviceExtent(capacity), ti.DeviceExtent(capacity)
    bindings = dict(keys=keys, offsets=offsets, indices=indices, total=total, source=source, target=target)
    graph = None
    if mode != "ordinary":
        monkeypatch.setenv("TI_DEBUG_NATIVE_SEQUENCE_LEGACY_REPLAY", "1" if mode == "legacy_sequence" else "0")
        args = {k: ti.graph.Arg(ti.graph.ArgKind.NDARRAY, k, ti.i32, ndim=1) for k in bindings}
        seq = ti.algorithms.DevicePrefixSequence(capacity)
        prefix = seq.input(args["keys"], args["source"])
        result = prefix.stable_bucket_indices(args["offsets"], args["indices"], args["target"])
        assert result.extent_arg is args["target"]
        result.reduce(args["total"])
        builder = ti.graph.GraphBuilder()
        builder.append_native(seq)
        graph = builder.compile()
    else:
        prefix = ti.algorithms.device_prefix(keys, source)
    raw = (np.arange(capacity, dtype=np.int32) * 7) % 9 - 2
    raw[:7] = [1, 0, 1, 2, 0, -1, 5]
    try:
        for request in (capacity, 4, 0, capacity + 1, -1, 3, capacity):
            if request == 4:
                raw[:4] = [3, -1, 3, 2]
            if request == 3:
                raw[:3] = [-1, 5, 2**31 - 1]
            keys.from_numpy(raw)
            indices.fill(777)
            source.set(request)
            if graph:
                graph.run(bindings)
            else:
                result = prefix.stable_bucket_indices(offsets, indices, target)
                assert result.extent is target and result.values is indices
                result.reduce(total)
            _check(keys, offsets, indices, source, target, raw, request, total)
    finally:
        if graph:
            graph.close()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_fixed_and_bounded_bucket_replay():
    keys, offsets, indices = (ti.ndarray(ti.i32, n) for n in (7, 5, 7))
    target, source = ti.DeviceExtent(7), ti.DeviceExtent(7)
    plans = set()
    for extent in (None, source):
        builder = ti.graph.GraphBuilder()
        builder.stable_bucket_indices(keys, offsets, indices, target, extent=extent)
        with closing(builder.compile()) as graph:
            plans.add(graph._spec.nodes[0].executable.graph_physical_plan_id)
            for raw, order in (
                ([1, 0, 1, 2, 0, -1, 4], [1, 4, 0, 2, 3]),
                ([3, 3, 3, 3, 3, 3, 3], list(range(7))),
                ([-1] * 7, []),
            ):
                keys.from_numpy(np.array(raw, np.int32))
                source.set(7)
                for ordinary in (True, False):
                    indices.fill(777)
                    if ordinary:
                        result = ti.algorithms.stable_bucket_indices(keys, offsets, indices, target, extent=extent)
                        assert result.extent is target
                    else:
                        graph.run({})
                    np.testing.assert_array_equal(indices.to_numpy(), order + [777] * (7 - len(order)))
                    np.testing.assert_array_equal(target.state.to_numpy(), [len(order), 0])
                    np.testing.assert_array_equal(
                        offsets.to_numpy(), np.r_[0, np.cumsum([raw.count(i) for i in range(4)])]
                    )
    assert len(plans) == 2


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_stable_bucket_binding_checks():
    keys, offsets, indices = (ti.ndarray(ti.i32, 2) for _ in range(3))
    target, source = ti.DeviceExtent(2), ti.DeviceExtent(2)
    for group in (ti.algorithms.stable_bucket_indices, ti.graph.GraphBuilder().stable_bucket_indices):
        for alias in (keys, offsets, target.state, source.state):
            with pytest.raises(ValueError, match="alias"):
                group(keys, offsets, alias, target, extent=source)
        with pytest.raises(ValueError, match="alias"):
            group(keys, offsets, indices, source, extent=source)
        for wrong in (ti.ndarray(ti.u32, 2), ti.ndarray(ti.i32, (2, 1))):
            with pytest.raises(TypeError, match="i32"):
                group(wrong, offsets, indices, target)
        with pytest.raises(ValueError, match="capacity"):
            group(keys, offsets, ti.ndarray(ti.i32, 1), target)
        with pytest.raises(ValueError, match="capacity"):
            group(keys, offsets, indices, ti.DeviceExtent(3))
        with pytest.raises(ValueError, match="capacity"):
            group(keys, offsets, indices, target, extent=ti.DeviceExtent(1))
        with pytest.raises(TypeError, match="DeviceExtent"):
            group(keys, offsets, indices, source.state)
        with pytest.raises(ValueError, match="offsets"):
            group(keys, ti.ndarray(ti.i32, 1), indices, target)
    frozen = ti.graph.GraphBuilder().stable_bucket_indices(keys, offsets, indices, target, extent=source).freeze()
    ti.reset()
    ti.init(arch=ti.cpu, offline_cache=False)
    with pytest.raises(RuntimeError, match="reset|runtime"):
        frozen.compile()
