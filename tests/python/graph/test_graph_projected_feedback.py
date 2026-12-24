"""Exact projection decisions must survive sparse display consumption."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


def feedback_bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "benchmarks"))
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


class _Pending:
    waited = False

    def done(self):
        return self.waited

    def wait(self):
        self.waited = True


@pytest.mark.parametrize("mode", ["ordered", "guarded_ordered"])
@pytest.mark.parametrize("metric", ["share", "delta"])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_projection_feedback_keeps_rejection_state_across_scratch_slots(monkeypatch, metric, mode):
    bench = feedback_bench(monkeypatch)
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "3")
    loads = np.array([1, -4, 4096, 0, 32, 0.25], np.float32)
    steps = 19
    options = SimpleNamespace(size=256, budget=6, reader="rejected", entry=True, trial=True,
                              fixed_thresholds=True, joint=True, ratio=True, active_change=True,
                              metric=metric, device_feedback=True)
    expected, counts, events, field, final = bench.trajectory(options.size, steps, loads)
    assert min(events) > 0 and any(n > 0 for n in counts)
    case = bench.Case(options, mode, loads, steps)
    graph, data = case.g, case.data
    assert graph._slot_local_probes and graph._reuse_idle_probes
    assert set(graph._rotating_probes) == {"share", "delta"}
    assert "above" not in graph._spec._fresh_snapshot_outputs
    instance = graph._instance
    prior = instance._fixed_runtime_args["above"]
    pending = instance._exclusive_internal_completion = _Pending()
    held = []
    for i in range(steps):
        if i == 1:
            assert graph.request_observation()
            with pytest.raises(RuntimeError, match="loads"):
                graph.submit({}, observations="exact_and_requested")
            assert graph.latest_observation_stats()["request_pending"]
        mode = "exact_and_requested" if i == 1 else i % 3 != 2
        ticket = graph.submit(case.bound, observations=mode, workspace_lane=0 if i == 5 else None)
        if mode:
            held.append((ticket, i))
        if i == 1:
            ticket.wait()  # The packed results stay unread while scratch is borrowed.
        if i == 2:
            ticket.wait()
            slots = instance._observation_arena._slots
            assert sum(slot.get("probe_reuses", 0) for slot in slots) == 1
            assert all(set(slot["probe"]) == {"share", "delta"} for slot in slots)
            assert not pending.waited and instance._exclusive_internal_completion is pending
        if i == 5:
            assert pending.waited
    ticket.wait()
    assert prior is instance._fixed_runtime_args["above"]
    assert graph.poll_observations().values == expected[1]
    np.testing.assert_array_equal(data["loads"].to_numpy(), final)
    np.testing.assert_array_equal(data["counts"].to_numpy(), counts)
    np.testing.assert_array_equal(data["events"].to_numpy(), events)
    np.testing.assert_array_equal(data["metrics"].to_numpy(), [item["after"][metric] for item in expected])
    np.testing.assert_array_equal(data["field"].to_numpy(), field)
    graph.close()
    for ticket, index in reversed(held):
        assert ticket.observations() == expected[index]


@pytest.mark.parametrize("capture", ["ready", "busy", "never"])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_projection_feedback_before_first_capture(monkeypatch, capture):
    bench = feedback_bench(monkeypatch)
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")
    loads = np.array([1, -4, 4096], np.float32)
    options = SimpleNamespace(size=256, budget=6, reader="rejected", entry=True, trial=True,
                              fixed_thresholds=True, joint=True, ratio=True, active_change=True,
                              metric="delta", device_feedback=True)
    expected, counts, _, _, _ = bench.trajectory(options.size, 3, loads)
    case = bench.Case(options, "ordered", loads, 3)
    g, instance = case.g, case.g._instance
    arena = instance._observation_arena
    g.submit(case.bound, observations=False).wait()
    canonical = instance._exclusive_internal_completion = _Pending()
    with pytest.raises(RuntimeError, match="loads"):
        g.submit({}, observations=False)
    assert not arena._next_probe and not canonical.waited
    g.submit(case.bound, observations="requested").wait()
    assert not canonical.waited
    scratch = arena._next_probe["probe"]
    assert set(scratch) == {"share", "delta"}
    memory = g.execution_stats().memory
    assert memory.observation_arena_slots == memory.observation_host_readback_bytes == 0
    assert memory.persistent_observation_bytes == 8
    np.testing.assert_array_equal(case.data["counts"].to_numpy()[:2], counts[:2])

    # Simulate an idle submission still using this frame. Closing must
    # drain it even if a display never creates any readback buffers.
    if capture != "ready":
        busy = arena._next_probe["probe_use"] = _Pending()
    if capture == "never":
        g.close()
        assert busy.waited
        return
    ticket = g.submit(case.bound)
    assert ticket.observations() == expected[2]
    assert not arena._next_probe and arena._slots[0]["probe"] is scratch
    assert canonical.waited == (capture == "busy")
    assert arena._slots[0]["probe_captures"] == int(capture == "ready")
    assert g.execution_stats().memory.persistent_observation_bytes == 56
    np.testing.assert_array_equal(case.data["metrics"].to_numpy(), [item["after"]["delta"] for item in expected])
    g.close()
    if capture == "busy":
        assert busy.waited


@pytest.mark.parametrize("capacity", [2, 3, 4])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_projection_feedback_reorders_free_slots_only(monkeypatch, capacity):
    bench = feedback_bench(monkeypatch)
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", str(capacity))
    loads = np.array([1, -4, 4096, 0, 32, 0.25], np.float32)
    steps = 3 * capacity + 4
    options = SimpleNamespace(size=256, budget=6, reader="rejected", entry=True, trial=True,
                              fixed_thresholds=True, joint=True, ratio=True, active_change=True,
                              metric="delta", device_feedback=True)
    expected, counts, events, field, final = bench.trajectory(options.size, steps, loads)
    case = bench.Case(options, "ordered", loads, steps)
    graph, data = case.g, case.data
    targets = [ti.ndarray(ti.i32, steps + i) for i in range(capacity)]
    written = [np.full(steps + i, -10000, np.int32) for i in range(capacity)]
    for array in targets:
        array.fill(-10000)
    bindings = [graph.bind(dict(data, metrics=array)) for array in targets]
    assert all(b.fast_path_qualified and b.revision == 1 for b in bindings)
    arena = graph._instance._observation_arena
    pending = []

    def submit(i, index, slot, *, shared=False):
        if shared:
            assert graph.request_observation()
        ticket = graph.submit(bindings[index], observations="exact_and_requested" if shared else True)
        assert ticket._observation._slot["index"] == slot
        pending.append((i, ticket))
        written[index][i] = expected[i]["after"]["delta"]

    def check_batch():
        for i, ticket in reversed(pending):
            assert ticket.observations() == expected[i]
        pending.clear()

    for i in range(capacity):
        submit(i, i, i)
    check_batch()
    for i in reversed(range(capacity)):
        submit(2 * capacity - 1 - i, i, i, shared=i == capacity - 1)
    check_batch()
    assert graph.poll_observations().values == expected[capacity]
    # An earlier idle replay can still use scratch in a free slot.
    last = capacity - 1
    busy = arena._slots[last]["probe_use"] = _Pending()
    with arena._lock:
        assert arena._free_slot(bindings[last]._version) is arena._slots[0]
    assert not busy.waited
    busy.wait()
    del arena._slots[last]["probe_use"]
    # Even a completed exact ticket owns its slot until read or displaced.
    submit(2 * capacity, last, last)
    pending[-1][1].wait()
    for i in range(last):
        submit(2 * capacity + 1 + i, last, i)
    assert arena.stats["materializations"] == 2 * capacity
    check_batch()
    # A new version does not inherit its predecessor's placement. Write
    # through an alias of the history. The later version stamp must win.
    ti.sync()
    bindings[last].update(metrics=ti.experimental.ndarray_view(data["history"]))
    assert bindings[last].statistics()["live_retired_versions"] == 0
    for i in range(3 * capacity, steps):
        ticket = graph.submit(bindings[last])
        assert ticket._observation._slot["index"] == 0
        assert ticket.observations() == expected[i]
    for actual, want in zip(targets, written):
        np.testing.assert_array_equal(actual.to_numpy(), want)
    np.testing.assert_array_equal(data["history"].to_numpy(), [packet["read"]["version"] for packet in expected])
    np.testing.assert_array_equal(data["counts"].to_numpy(), counts)
    np.testing.assert_array_equal(data["events"].to_numpy(), events)
    np.testing.assert_array_equal(data["field"].to_numpy(), field)
    np.testing.assert_array_equal(data["loads"].to_numpy(), final)
    graph.close()


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_projection_domains_keep_independent_feedback(monkeypatch):
    bench = feedback_bench(monkeypatch)
    import graph_projected_domains_bench as domains

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "3")
    sizes = (1, 64, 513)
    steps = 27
    loads = [np.roll(np.array([1, 0, -4, 4096, 32, 8, 0.25], np.float32), i) for i in range(3)]
    expected = [bench.trajectory(n, steps, initial, trial=False) for n, initial in zip(sizes, loads)]
    # Without neighbors the singleton converges within budget for every valid load.
    assert expected[0][2][1] == 0
    assert all(min(events) > 0 for _, _, events, _, _ in expected[1:])
    case = domains.Ensemble("direct", sizes, loads, steps)
    graph, = case.graphs
    for step in range(steps):
        order = [(step + i) % 3 for i in range(3)]
        case.advance(step, order, 1 if step < 18 else 2, expected)
        if step < 18:
            slots = graph._instance._observation_arena._slots
            assert len(slots) == 3
            for slot, (_, binding) in zip(slots, case.bindings):
                assert slot["capture_version"]() is binding._version
    row = case.report(expected)
    assert row["packets"] == 18 * 3 + 5 * 2 + 4
    assert row["slots"] == 3
