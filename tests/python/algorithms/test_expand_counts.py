"""Stable item-to-record ranges, reverse lookup and whole-frame rejection."""

from contextlib import closing
from itertools import accumulate

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_expand_counts():
    extent, records = ti.DeviceExtent(7), ti.DeviceExtent(13)
    counts, offsets, status, sources, ordinals = (ti.ndarray(ti.i32, n) for n in (7, 8, 1, 13, 13))
    args = counts, offsets, records, status
    high = 2**31 - 1
    full = [1, 2, 2, 3, 4, -1, high]
    modes = set()
    for mapped in (True, False):
        kwargs = dict(extent=extent)
        if mapped:
            kwargs.update(sources=sources, ordinals=ordinals)
        with closing(ti.graph.GraphBuilder().expand_counts(*args, **kwargs).compile()) as graph:
            modes.add(graph._spec.nodes[0].executable.graph_physical_plan_id)
            bound = graph.bind({})
            for state, data, error in (
                ([5, 0], full, 0),
                ([5, 0], [1, 2, 3, 3, 4, -1, -1], 0),
                ([5, 0], [1, 2, 4, 3, 4, 0, 0], 3),
                ([3, 0], [4, 2, 3, high, -1, 0, 0], 0),
                ([0, 0], full, 0),
                ([7, 0], [0] * 7, 0),
                ([7, 0], [0, 2, 0, 0, 1, 0, 0], 0),
                ([6, 0], full, 2),
                ([2, 0], [1, high, 0, 0, 0, 0, 0], 3),
                ([1, 0], [-(2**31), 0, 0, 0, 0, 0, 0], 2),
                ([5, 1], full, 1),
                ([5, -1], full, 1),
                ([8, 0], full, 1),
                ([-1, 0], full, 1),
                ([5, 0], full, 0),
            ):
                counts.from_numpy(np.array(data, np.int32))
                extent.state.from_numpy(np.array(state, np.int32))
                valid = [] if error else data[: state[0]]
                expected = list(accumulate(valid + [0] * (7 - len(valid)), initial=0))
                pairs = [(i, j) for i, d in enumerate(valid) for j in range(d)]
                tail = [-1] * (13 - len(pairs))
                for eager in (True, False):
                    for a in (offsets, records.state, status, sources, ordinals):
                        a.fill(87)
                    if eager:
                        ti.algorithms.expand_counts(*args, **kwargs)
                    else:
                        graph.submit(bound).wait()
                    assert status.to_numpy().tolist() == [error]
                    assert records.state.to_numpy().tolist() == [len(pairs), int(error != 0)]
                    assert offsets.to_numpy().tolist() == expected
                    assert counts.to_numpy().tolist() == data
                    assert extent.state.to_numpy().tolist() == state
                    if mapped:
                        assert sources.to_numpy().tolist() == [i for i, _ in pairs] + tail
                        assert ordinals.to_numpy().tolist() == [j for _, j in pairs] + tail
                    else:
                        assert sources.to_numpy().tolist() == ordinals.to_numpy().tolist() == [87] * 13
    assert len(modes) == 2


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_expand_counts_range_limits():
    # No backing record array is needed for the ranges-only path.
    extent = ti.DeviceExtent(2).set(2)
    counts, offsets, status = (ti.ndarray(ti.i32, n) for n in (2, 3, 1))
    modes = set()
    for limit in (0, 2**31 - 1):
        target = ti.DeviceExtent(limit)
        builder = ti.graph.GraphBuilder().expand_counts(counts, offsets, target, status, extent=extent)
        with closing(builder.compile()) as graph:
            modes.add(graph._spec.nodes[0].executable.graph_physical_plan_id)
            for extra in (0, 1, 0):
                counts.from_numpy(np.array([limit, extra], np.int32))
                graph.run({})
                assert status.to_numpy().tolist() == [3 if extra else 0]
                assert target.state.to_numpy().tolist() == [0 if extra else limit, extra]
                assert offsets.to_numpy().tolist() == ([0] * 3 if extra else [0, limit, limit])
    assert len(modes) == 2


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_expand_counts_contract():
    source, target = ti.DeviceExtent(2), ti.DeviceExtent(2)
    counts, offsets, status, a, b = (ti.ndarray(ti.i32, n) for n in (2, 3, 1, 2, 2))
    args = dict(
        counts=counts, offsets=offsets, output_extent=target, status=status, extent=source, sources=a, ordinals=b
    )
    for expand in (ti.algorithms.expand_counts, ti.graph.GraphBuilder().expand_counts):
        for alias in (counts, b, source.state, target.state):
            with pytest.raises(ValueError, match="alias"):
                expand(**dict(args, sources=alias))
        with pytest.raises(ValueError, match="alias"):
            expand(**dict(args, output_extent=source))
        for name in ("extent", "output_extent"):
            with pytest.raises(TypeError, match="DeviceExtent"):
                expand(**dict(args, **{name: source.state}))
        for name in ("sources", "ordinals"):
            with pytest.raises(ValueError, match="both"):
                expand(**dict(args, **{name: None}))
        for name in ("counts", "offsets", "status", "sources", "ordinals"):
            with pytest.raises(TypeError, match="i32"):
                expand(**dict(args, **{name: ti.ndarray(ti.u32, 2)}))
            with pytest.raises(ValueError, match="length"):
                expand(**dict(args, **{name: ti.ndarray(ti.i32, 4)}))
        with pytest.raises(TypeError, match="one-dimensional"):
            expand(**dict(args, counts=ti.ndarray(ti.i32, (2, 1))))
    frozen = ti.graph.GraphBuilder().expand_counts(**args).freeze()
    ti.reset()
    ti.init(arch=ti.cpu, offline_cache=False)
    with pytest.raises(RuntimeError, match="reset|runtime"):
        frozen.compile()
    with pytest.raises(RuntimeError, match="reset|runtime"):
        ti.algorithms.expand_counts(**args)
