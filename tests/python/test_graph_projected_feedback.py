"""Exact projection decisions must survive sparse display consumption."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


def feedback_bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import graph_projected_feedback_bench

    return graph_projected_feedback_bench


def test_completed_choices_require_exact_window(monkeypatch):
    bench = feedback_bench(monkeypatch)
    packet = dict(step=37, decisions=0b10110)
    assert bench.completed_choices(packet, 33, 4, 4) == [False, True, True, False]
    for first, count, lanes in ((32, 4, 4), (34, 4, 4), (37, 0, 4), (33, 4, 3), (5, 32, 32)):
        with pytest.raises(ValueError, match="feedback range"):
            bench.completed_choices(packet, first, count, lanes)
    with pytest.raises(ValueError, match="feedback range"):
        bench.completed_choices(dict(packet, step=3), -1, 4, 4)
    for word in (-1, 1 << 31):
        with pytest.raises(ValueError, match="invalid decision"):
            bench.completed_choices(dict(packet, decisions=word), 33, 4, 4)


@pytest.mark.parametrize("mode", ["adaptive_ordered", "guarded_ordered"])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_projection_feedback_wraps_with_an_unread_display(monkeypatch, mode):
    bench = feedback_bench(monkeypatch)
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "1")
    widths = (31, 3, 1, 7, 29, 2, 5)
    steps = sum(widths)
    # The first accepted outcome fills bit 30. Invalid input and an
    # exhausted solve are both rejected but keep distinct event stamps.
    loads = np.resize(np.array([1, -4, 4096, 0, 32, 0.25], np.float32), 32)
    options = SimpleNamespace(size=256, budget=6, reader="rejected", entry=True, trial=True,
                              fixed_thresholds=True, joint=True, ratio=True, active_change=True,
                              metric="delta", decision_history=True)
    expected, counts, events, field, final = bench.trajectory(options.size, steps, loads, decisions=True)
    assert min(events) > 0 and expected[30]["done"]["decisions"] & (1 << 30)
    case = bench.Case(options, mode, loads, steps)
    graph, data = case.g, case.data
    with pytest.raises(ValueError, match="batch must fit"):
        bench.update_inputs(case, 0, [True] * 32, steps, "batch")
    held = []
    first = 0
    for batch, count in enumerate(widths):
        for _ in range(count - 1):
            graph.submit(case.bound, observations=False)
        assert graph.request_observation()
        if batch == 1:
            # Retry only the missing tail, never the already executed prefix.
            before = graph.latest_observation_stats()
            with pytest.raises(RuntimeError, match="loads"):
                graph.submit({}, observations="exact_and_requested")
            assert graph.latest_observation_stats() == before
        ticket = graph.submit(case.bound, observations="exact_and_requested")
        packet = ticket.observations()
        last = first + count - 1
        assert packet == expected[last]
        choices = bench.completed_choices(packet["done"], first, count, len(loads))
        assert choices == [expected[i]["read"]["version"] == i for i in range(first, last + 1)]
        bench.update_inputs(case, first, choices, steps, "batch")
        held.append((ticket, last))
        assert graph.latest_observation_stats()["pending"] == 1
        if batch in (4, 6):
            assert graph.poll_observations().values == expected[last]
        first += count

    stats = graph.latest_observation_stats()
    assert stats["delivered"] == 2 and stats["superseded"] == len(widths) - 2 and not stats["pending"]
    np.testing.assert_array_equal(data["loads"].to_numpy(), final)
    np.testing.assert_array_equal(data["field"].to_numpy(), field)
    np.testing.assert_array_equal(data["counts"].to_numpy(), counts)
    np.testing.assert_array_equal(data["events"].to_numpy(), events)
    np.testing.assert_array_equal(data["history"].to_numpy(), [item["read"]["version"] for item in expected])
    np.testing.assert_array_equal(data["metrics"].to_numpy(), [item["after"]["delta"] for item in expected])
    assert graph.execution_stats().memory.observation_host_readback_bytes == 52 * len(widths)
    graph.close()
    for ticket, index in reversed(held):
        assert ticket.observations() == expected[index]
