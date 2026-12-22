"""Device BFS with one binding across changes in display demand and polling.

Sample Graph-owned storage at batch boundaries. This diagnostic run includes
statistics queries, so use graph_frontier_policy_bench.py for throughput.
The last poll of each phase follows a batch wait. Its cost excludes that wait.
"""
import argparse
import json
import os
from time import perf_counter_ns

import numpy as np
import taichi_forge as ti
from graph_frontier_bench import batch, build, check_entry, kernels, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cuda", "vulkan"), default="cuda")
    parser.add_argument("--entry", action="store_true", help="Pair incoming and final frontiers across slow polling")
    parser.add_argument("--reader", action="store_true", help="Also save the exact coverage on every step")
    parser.add_argument("--samples", type=int, default=48, help="Batches per phase")
    parser.add_argument("--early-history", action="store_true", help="Mix mandatory and sampled work in one segment")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("expected a positive number of batches")
    os.environ.setdefault("TI_GRAPH_OBSERVATION_SLOTS", "3")
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, offline_cache=False)
    side, budget, length = 128, 16, 16
    schedule = list(range(7))
    refs = [reference(side, budget, kind) for kind in schedule]
    # A stopped display still requests every step in the middle phase.
    phases = [(0, False), (8, True), (1, False), (8, True), (0, False)]
    steps = args.samples * length * len(phases)
    mode = "reader" if args.reader else "probe"
    case = build(mode, kernels(side), side, budget, schedule, steps, maskable=True,
                 early_history=args.early_history, entry=args.entry)
    graph, _, data = case

    def probe_count(key):
        return sum(slot.get(key, 0) for slot in graph._instance._observation_arena._slots)

    rows = []
    index = 0
    previous = -1
    for period, drain in phases:
        start = graph.latest_observation_stats()
        memory = graph.execution_stats().memory
        acquisitions = memory.workspace_lane_acquisitions
        waits = memory.internal_storage_waits
        local = probe_count("probe_captures")
        scratch = probe_count("probe_reuses")
        policy = graph._control_policy
        masked = policy.masked_batches if policy else None
        peaks = {}
        initial_generation = previous
        for i in range(args.samples):
            marked = []
            batch(case, index, length, period, marked)
            index += length
            memory = graph.execution_stats().memory
            stats = graph.latest_observation_stats()
            assert stats["pending"] <= memory.observation_arena_slots <= memory.observation_arena_capacity
            for name in ("persistent_bytes", "persistent_observation_bytes", "observation_arena_slots"):
                peaks[name] = max(peaks.get(name, 0), getattr(memory, name))
            peaks["pending"] = max(peaks.get("pending", 0), stats["pending"])
            if drain or i == args.samples - 1:
                begin = perf_counter_ns()
                sample = graph.poll_observations()
                poll_us = (perf_counter_ns() - begin) / 1000
                if sample is None:
                    assert not period and not start["request_pending"]
                    continue
                # A missed final request stays armed into a quiet phase.
                if not period:
                    assert start["request_pending"]
                # Capacity skips can leave a complete older sample. Validate
                # the actual generation, including its overflow flag.
                display = sample.values["display"]
                n = display["generation"]
                assert previous < n < index and sample.index == n + 1
                if args.entry:
                    check_entry(sample.values, mode, side, schedule[n % len(schedule)])
                assert tuple(display[k] for k in ("depth", "active", "status", "total")) == refs[n % len(refs)][0]
                if marked and stats["skipped"] == start["skipped"]:
                    assert (n, sample.sequence) == marked[-1]
                previous = n

        end = graph.latest_observation_stats()
        assert end["pending"] == 0
        delta = {k: end[k] - start[k] for k in ("delivered", "superseded", "skipped")}
        used = memory.workspace_lane_acquisitions - acquisitions
        rotated = probe_count("probe_captures") - local
        reused = probe_count("probe_reuses") - scratch
        assert rotated <= delta["delivered"] + delta["superseded"]
        captures = delta["delivered"] + delta["superseded"]
        assert used + rotated + reused == (length * args.samples if args.reader else captures)
        assert reused <= length * args.samples - captures
        if not args.reader or args.arch == "cuda":
            assert not reused
        memory = graph.execution_stats().memory
        assert memory.observation_host_readback_bytes == end["delivered"] * (24 if args.entry else 20)
        assert memory.observation_arena_waits == 0
        rows.append(dict(period=period, poll_each_batch=drain, peak=peaks, acquisitions=used,
                         local_captures=rotated, scratch=reused, workspace_waits=memory.internal_storage_waits - waits,
                         host=memory.observation_host_readback_bytes, pending_request=end["request_pending"],
                         last_generation=previous if previous != initial_generation else None, final_poll_us=poll_us,
                         masked_batches=policy.masked_batches - masked if policy else None, **delta))

    expected = np.array([refs[i % len(refs)][0] for i in range(steps)])
    if not args.reader:
        expected[:, 3] = -1
    assert data["generation"][None] == steps
    np.testing.assert_array_equal(data["history"].to_numpy().reshape(-1, 4), expected)
    np.testing.assert_array_equal(data["distance"].to_numpy(), refs[(steps - 1) % len(refs)][1])
    print(json.dumps(dict(arch=args.arch, mode=mode, steps=steps, phases=rows, totals=graph.latest_observation_stats()), indent=2))
    graph.close()


if __name__ == "__main__":
    main()
