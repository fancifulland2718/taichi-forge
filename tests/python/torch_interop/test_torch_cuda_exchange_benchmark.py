"""Distinguish a completed period, a continuous window and a device marker gap."""

from contextlib import closing, nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge._lib import core
from tests import test_utils


@pytest.fixture
def bench():
    pytest.importorskip("torch")
    from benchmarks import torch_cuda_exchange

    return torch_cuda_exchange


def test_control_period_timings_include_the_matching_drain(bench, monkeypatch):
    now = 0
    durations = iter([1, 2, 3, 1, 2, 3])

    def cycle():
        nonlocal now
        now += next(durations)

    def drain():
        nonlocal now
        now += 10

    monkeypatch.setattr(bench, "perf_counter_ns", lambda: now * 1_000_000)
    assert bench._measure_window(cycle, drain, 3, single=True) == ([11, 12, 13], [10, 10, 10])
    assert bench._measure_window(cycle, drain, 3, single=False) == ([16], [10])


def test_summary_only_advances_after_full_period(bench):
    results = iter([False, False, True, False, True])
    retries = [0]
    finish = bench._finish_period(lambda: next(results), retries)
    reductions = []
    summary = SimpleNamespace(index=0, every=2, stream=None, reduce=lambda: reductions.append(retries[0]))
    cycle = bench._Summaries.wrap(summary, finish, lambda _: nullcontext())
    cycle()
    assert retries == [2] and summary.index == 1 and not reductions
    cycle()
    assert retries == [3] and summary.index == 2 and reductions == [3]


def test_diagnostic_marks_the_last_stream_without_per_period_sync(bench, monkeypatch):
    # Owner completes last only on period two. Taking just the owner would
    # report 7 and 1 instead of the two gaps between complete periods.
    completed = [(1, 4), (8, 5), (9, 14)]
    issued = []
    waits = []

    class Stream:
        def __init__(self, index):
            self.index = index

        def synchronize(self):
            waits.append(len(issued))

    class Marker:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self, stream):
            self.at = completed[len(issued) - 1][stream.index] if issued else 0

        def synchronize(self):
            waits.append(len(issued))

        def elapsed_time(self, other):
            return other.at - self.at

    monkeypatch.setattr(bench.torch.cuda, "Event", Marker)
    gaps = bench._completion_gaps(
        lambda: issued.append(1), lambda: waits.append(len(issued)), 3, [Stream(0), Stream(1)]
    )
    assert gaps == [4, 6] and set(waits) == {0, 3}


@pytest.mark.skipif(not hasattr(core, "_borrow_aot_runtime"), reason="requires split runtime with C API")
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_frozen_statistics_with_bounded_physics(bench):
    if not bench.torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    q, v, u = (ti.field(ti.f32, (4, 2)) for _ in range(3))
    total = ti.field(ti.f32, (2, 4))

    @ti.kernel
    def step():
        for i, j in u:
            v[i, j] += 0.01 * u[i, j]
            q[i, j] += 0.01 * v[i, j]

    def reset():
        q.fill(0.25)
        v.fill(0)
        u.fill(0)

    def snapshot():
        return np.stack([x.to_numpy() for x in (q, v, u)])

    reset()
    total.fill(0)
    prog = ti.lang.impl.get_runtime().prog
    trees = prog.get_snode_tree_size()
    builder = ti.graph.GraphBuilder()
    builder.dispatch(step)
    options = dict(observations=dict(qpos=(q, 2), qvel=(v, 2)), commands=dict(force=(u, 2)), worlds=(3, 1))
    samples = {}
    with closing(builder.compile()) as graph, ti.graph.execution_domain(capacity=1) as domain:
        with graph.prepare({}, execution_domain=domain) as execution:
            results = bench.measure(
                options,
                reset,
                step,
                snapshot,
                delay=2,
                periods=4,
                windows=2,
                map_size=8,
                extra_reader=True,
                forge_reader=True,
                stats_field=total,
                summary_every=2,
                execution=execution,
                diagnose=True,
                samples=samples,
            )
            # Two periods of first use, four for validation, four for
            # diagnostics and two pairs of single and continuous windows.
            assert execution.info["launches"] == len(results) * 4 * (2 + 4 + 4 + 2 * 2 * 4)
    assert prog.get_snode_tree_size() == trees
    assert np.isfinite(total.to_numpy()).all() and total.to_numpy().any()
    for name, (_, _, windows, singles) in results.items():
        trace = samples[name]
        assert len(windows) == len(trace["window_drain_ms"]) == 2
        assert len(singles) == len(trace["single_drain_ms"]) == 8
        assert len(trace["completion_gap_ms"]) == 3
        assert (np.asarray(singles) >= trace["single_drain_ms"]).all()
        assert (np.asarray(windows) * 4 >= trace["window_drain_ms"]).all()
    with pytest.raises(ValueError, match="separate statistics"):
        bench.measure(options, reset, step, snapshot, delay=0, periods=2, windows=1, forge_reader=True, stats_field=q)
    with pytest.raises(ValueError, match="four columns"):
        bench._joint_stats(4, total)
