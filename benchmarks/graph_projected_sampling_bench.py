"""Compare a single sampled solve with manually selected graph pairs.

Observe the same threshold on the persistent field before and after a
conditional commit. Reuse a single count scalar. --reader requires one
of these counts in device history even when no display was requested.
With --ratio display the high count as a fraction of the active count in
basis points (zero for an empty field). The device reader still needs the
raw high count. Fused is a guarded pair with a single traversal per count pair.
With --fixed-thresholds bind cutoffs as immutable Graph scalars instead
of compiling a kernel per threshold. The fused control keeps its literals.
With --active-change retain distinct denominators to compare activity
across publication while reusing the high count. --entry also checks
the prior cleanup before any command of the next step.
The accepted/rejected readers save the pre-commit count only in matching
arms after publication. The split mode gives the post-commit scan a new
counter so the branch never sees its destination (requires --ratio).
With --trial compare the tentative solution with the committed field after
the decision. The selected arm reads the previous publication's high count
before the trial scan reuses it. The last scan supplies the next decision.
The segmented modes retain elision without combining segments. The idle
modes combine the unsampled tail only. Tail modes keep the original
segments before the branch.
Public leaves the last high count in a caller-owned scalar on every step.
The ordered modes opt only raw counts out of exclusive submission on this
single ordered stream. With ordered_high only the high count opts out,
so a joint scan still writes an exclusive active count.
Pass multiple modes for randomly interleaved steady-state measurements.
The _single modes keep the same hand kernels in one graph with private scratch.
The _wait controls keep identical kernels and require the canonical
workspace on unsampled steps. Use one mode per fresh process when comparing setup and first use.
"""
import argparse
import json
import random
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import taichi_forge as ti
from graph_projected_commit_bench import build
from graph_projected_solve_bench import DISPLAY_THRESHOLD, THRESHOLD, reference
from taichi_forge.graph import _graph


class Case:
    def __init__(self, a, label, loads, steps):
        self.label = label
        conditional = label.startswith("conditional_")
        loop_only = label.startswith("looponly_")
        separate = label.startswith("separate_")
        full_cycle = label.startswith("fullcycle_")
        split_choice = label.startswith("splitchoice_")
        adaptive = loop_only or separate or full_cycle or split_choice or label.startswith("adaptive_")
        if conditional or adaptive:
            label = label.split("_", 1)[1]
        tail_only = label.startswith("tail_")
        if tail_only:
            label = label[len("tail_"):]
        self.idle = None
        manual = label in ("pair", "hand", "guarded", "block", "fused")
        mode = "guarded" if label == "fused" else label.removesuffix("_single").removesuffix("_wait")
        ordered = {"ordered": "raw", "ordered_high": "high", "segmented_ordered": "raw",
                   "idle_ordered": "raw", "guarded_ordered": "raw", "hand_ordered": "raw", "branch_ordered": "raw"}
        mode = mode.removesuffix("_ordered")
        if label == "branch_public":
            mode = "branch"
        if mode not in ("hand", "guarded", "block", "branch"):
            mode = "direct"
        params = (mode, a.size, loads, steps, a.budget)
        public = label in ("public", "segmented_public", "branch_public")
        options = dict(reader=a.reader, public_count=public or (manual and bool(a.reader)),
                       ratio=a.ratio, joint=a.joint, fused=label == "fused",
                       fixed_thresholds=a.fixed_thresholds and label != "fused",
                       active_change=a.active_change, entry=a.entry, split_count=label == "split",
                       ordered_counts=ordered.get(label), trial=a.trial, maskable=conditional or adaptive)
        start = perf_counter_ns()
        if conditional:
            with patch.object(_graph, "_control_policy_for_submission", return_value=None):
                self.g, self.bound, self.data = build(*params, coverage=True, **options)
        elif full_cycle:
            # Retain the same joined recording but always measure twelve cycles.
            with patch.object(_graph, "_RotatingChoicePolicy", _graph._ObservedControlPolicy):
                self.g, self.bound, self.data = build(*params, coverage=True, **options)
        elif loop_only or separate:
            # Same policy, bindings and arms. Disable only the combined idle graph.
            with patch.object(_graph, "_masked_idle_choice", return_value=None):
                self.g, self.bound, self.data = build(*params, coverage=True, **options)
        elif label in ("segmented", "segmented_ordered", "segmented_public"):
            with patch.object(_graph, "_decision_runs", return_value=()):
                self.g, self.bound, self.data = build(*params, coverage=True, **options)
        elif tail_only:
            runs = _graph._decision_runs
            with patch.object(_graph, "_decision_runs", lambda nodes: _graph._decision_suffix(nodes, runs(nodes))):
                self.g, self.bound, self.data = build(*params, coverage=True, **options)
        elif label in ("idle", "idle_ordered"):
            with patch.object(_graph._OrderedCapture, "try_create", return_value=None):
                self.g, self.bound, self.data = build(*params, coverage=True, **options)
        elif label == "retained":
            with patch.object(_graph, "_optional_control_segments", return_value={}):
                self.g, self.bound, self.data = build(*params, coverage=True, **options)
        else:
            self.g, self.bound, self.data = build(*params, coverage=True, **options)
        if (split_choice or full_cycle) and self.g._control_policy is not None:
            # Prior recording: join only the masked WHILE, keep the
            # conditional WHILE and its terminal choice separate.
            joined = self.g._instance._executable._masked_idle_region
            if joined is not None:
                joined.join_conditional = False
        if loop_only and self.g._control_policy is not None:
            self.g._instance._executable._trial_decision = None
        if label == "late":
            self.g._start_idle_probe = False
        if label.endswith("_wait"):
            self.g._reuse_idle_probes = False
        if manual:
            # Share the application state, including caller-owned counter
            # storage if the unsampled graph also computes a count.
            self.idle, self.plain, _ = build(*params, shared=self.data, **options)
        self.build_ms = (perf_counter_ns() - start) / 1e6
        self.costs = []

    def submit(self, sample):
        if sample:
            if not self.g.request_observation():
                raise AssertionError("unconsumed display request")
        elif self.idle is not None:
            return self.idle.submit(self.plain, observations=False)
        return self.g.submit(self.bound, observations="requested")

    def batch(self, rounds, position):
        start = perf_counter_ns()
        for i in range(rounds):
            ticket = self.submit(i == position)
        sent = perf_counter_ns()
        ticket.wait()
        done = perf_counter_ns()
        snap = self.g.poll_observations() if position >= 0 else None
        end = perf_counter_ns()
        self.costs.append(((sent - start) / rounds, done - sent, end - done, (end - start) / rounds))
        return snap

    def verify(self, a, timed, refs, fields, expected, events, counts):
        graphs = [self.g] if self.idle is None else [self.g, self.idle]
        memory = [g.execution_stats().memory for g in graphs]
        stats = self.g.latest_observation_stats()
        assert not (stats["pending"] or stats["request_pending"] or stats["skipped"])
        assert stats["delivered"] == (0 if a.off else a.samples + 1)
        captures = getattr(self.g._instance._executable, "captures", ())
        host = sum(m.observation_host_readback_bytes for m in memory)
        assert host == (32 + 4 * a.active_change + 12 * a.entry) * stats["delivered"]
        np.testing.assert_array_equal(self.data["field"].to_numpy(), fields[timed - 1])
        policy = self.g._control_policy
        # Inspect caches only after the last timed wait. A prepared trial
        # need not be the schedule selected for subsequent batches.
        arm_trial = any(getattr(n, "_trial_arm_cache", None) is not None for n in self.g._spec.structured_control_nodes)
        idle_choice = any(
            "terminal" in n._trial_masked_caches
            and n._trial_masked_caches["terminal"]._debug_graph_stats(False)["last_path"].startswith("cuda_masked_")
            for n in self.g._spec.structured_control_nodes if isinstance(n, _graph._CompiledWhileGraphNode)
        )
        joined_conditional = any(
            "terminal" in n._native_region_caches
            and n._native_region_caches["terminal"]._debug_graph_stats(False)["last_path"]
            in ("cuda_capture", "cuda_exact_replay", "cuda_patched_replay")
            for n in self.g._spec.structured_control_nodes if isinstance(n, _graph._CompiledWhileGraphNode)
        )
        comparison = dict(eligible=policy is not None, arm_trial=arm_trial or idle_choice, idle_choice=idle_choice,
                          joined_conditional=joined_conditional,
                          masked_batches=policy.masked_batches if policy else 0,
                          decisions=policy.decisions if policy else 0, disabled=bool(policy and policy.disabled),
                          period=len(policy._pattern) if policy else 0)
        counters = []
        with patch.object(_graph, "_control_scalar_values", wraps=_graph._control_scalar_values) as reads:
            for i in range(timed, len(fields)):
                before = ti.runtime.stats()
                q = _graph._queue_submission_snapshot()
                ticket = self.submit(False)
                after = ti.runtime.stats()
                r = _graph._queue_submission_snapshot()
                ticket.wait()
                counters.append((after.submission.graph_backend_submissions - before.submission.graph_backend_submissions,
                                 after.synchronization.backend_waits - before.synchronization.backend_waits,
                                 None if not q else r["queue_submit_calls"] - q["queue_submit_calls"],
                                 None if not q else r["submitted_command_buffers"] - q["submitted_command_buffers"]))
                np.testing.assert_array_equal(self.data["field"].to_numpy(), fields[i])
                np.testing.assert_array_equal(self.data["x"].to_numpy(), refs[i % len(refs)][1])
                count, _, pending = refs[i % len(refs)][0]
                assert self.data["predicate"][None] == pending
                if self.label.startswith(("conditional_", "adaptive_", "looponly_", "separate_", "fullcycle_", "splitchoice_")):
                    assert self.data["count"][None] == count
                if self.label in ("public", "segmented_public", "branch_public"):
                    assert self.data["above"][None] == np.count_nonzero(fields[i] > np.float32(DISPLAY_THRESHOLD))
            assert not reads.call_count
        assert self.data["step"][None] == len(fields)
        assert self.data["version"][None] == -3 and self.data["sample"][None] == -2.0
        np.testing.assert_array_equal(self.data["events"].to_numpy(), events)
        np.testing.assert_array_equal(self.data["history"].to_numpy(), [v["read"]["version"] for v in expected])
        np.testing.assert_array_equal(self.data["readings"].to_numpy(), [v["read"]["sample"] for v in expected])
        if a.reader:
            np.testing.assert_array_equal(self.data["counts"].to_numpy(), counts)
        probe = self.g if self.idle is None else self.idle
        omitted = sum(s.get("snapshot_producer_skips", 0) for s in probe._graph_stats if isinstance(s, dict))
        first = self.costs[0][-1] / 1000
        submit, tail, poll, whole = np.asarray(self.costs[1:]).T / 1000
        print(json.dumps(dict(config=vars(a), label=self.label, build_ms=self.build_ms, first_us=first,
                              comparison=comparison, mean_us=float(whole.mean()), worst_us=float(whole.max()),
                              reference_sweeps=[int(row[0]) for row, _ in refs],
                              submit_us=float(np.median(submit)), tail_us=float(np.median(tail)),
                              poll_us=float(np.median(poll)), p50_us=float(np.median(whole)),
                              p95_us=float(np.percentile(whole, 95)), host=host, counters=counters,
                              inclusive_us=(self.build_ms * 1000 + first + whole.sum() * a.rounds) / timed,
                              storage_waits=sum(m.internal_storage_waits for m in memory),
                              acquisitions=sum(m.workspace_lane_acquisitions for m in memory),
                              known=sum(m.persistent_bytes for m in memory), omitted=omitted, events=events,
                              joined=len(probe._spec._idle_tail[0]),
                              capture_runs=sum(len(c.members) for c in captures),
                              idle_reuses=sum(slot.get("probe_reuses", 0) for g in graphs
                                              for slot in g._instance._observation_arena._slots))))
        for graph in graphs:
            graph.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=("vulkan", "cuda"), default="vulkan")
    p.add_argument("--modes", nargs="+", default=["direct"],
                   choices=("direct", "split", "retained", "late", "pair", "hand", "guarded", "block",
                            "hand_single", "guarded_single", "block_single", "fused",
                            "branch_ordered", "branch_single", "branch_public",
                            "ordered", "ordered_high", "guarded_ordered", "hand_ordered",
                            "guarded_wait", "block_wait", "segmented", "segmented_ordered", "idle", "idle_ordered",
                            "tail_direct", "tail_ordered", "public", "segmented_public",
                            "conditional_direct", "adaptive_direct", "conditional_ordered", "adaptive_ordered",
                            "splitchoice_ordered", "splitchoice_direct",
                            "fullcycle_ordered", "fullcycle_direct",
                            "looponly_ordered", "separate_ordered", "separate_direct"))
    p.add_argument("--load-profile", choices=("mixed", "short", "long", "alternating", "reversed"), default="mixed",
                   help="Change early-exit frequency without changing the sweep budget or display cadence")
    p.add_argument("--fixed-thresholds", action="store_true", help="Use Graph private scalar thresholds")
    p.add_argument("--active-change", action="store_true", help="Show the change in active count and both ratios")
    p.add_argument("--entry", action="store_true", help="Observe step and cleanup markers before any work")
    p.add_argument("--ratio", action="store_true", help="Display the high fraction of active components")
    p.add_argument("--joint", action="store_true", help="Compute both ratio inputs in one range loop")
    p.add_argument("--trial", action="store_true", help="Compare trial and published fields, carry the last count")
    p.add_argument("--reader", choices=("before", "after", "accepted", "rejected"))
    p.add_argument("--size", type=int, default=4096)
    p.add_argument("--budget", type=int, default=6)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--samples", type=int, default=96)
    cadence = p.add_mutually_exclusive_group()
    cadence.add_argument("--fixed", action="store_true", help="Request on the first step of every batch")
    cadence.add_argument("--off", action="store_true")
    a = p.parse_args()
    a.ratio = a.ratio or a.joint or a.active_change
    if min(a.size, a.budget, a.samples, a.rounds) <= 0 or a.size % 2:
        p.error("use an even size and positive counts")
    if {"block", "block_single", "block_wait"}.intersection(a.modes) and (a.arch != "cuda" or a.size not in (64, 128, 256, 512)):
        p.error("block requires a single full CUDA block")
    if a.trial and a.reader not in ("accepted", "rejected"):
        p.error("--trial requires a conditional --reader")
    if "split" in a.modes and not a.ratio:
        p.error("split requires --ratio")
    if "fused" in a.modes and not a.ratio:
        p.error("fused requires --ratio")
    if a.ratio and a.size > np.iinfo(np.int32).max // 10000:
        p.error("basis-point conversion must fit in int32")
    ti.init(arch=getattr(ti, a.arch), enable_fallback=False, offline_cache=False)
    profiles = {
        "mixed": [-1, 1, 4096, 2.0 ** -10, 0, 2048, 0.5],
        "short": [-1, 0, 2.0 ** -10, 0, 0, 0, 0],
        "long": [4096, 2048, 4096, 2048, 4096, 2048, 4096],
    }
    if a.load_profile in ("alternating", "reversed"):
        # The first step is timed separately. Switch work every eight
        # batches thereafter without rebinding or changing display cadence.
        first, second = (0, 4096) if a.load_profile == "alternating" else (4096, 0)
        block = 8 * a.rounds
        profiles[a.load_profile] = [second] + [first] * block + [second] * (block - 1)
    loads = np.array(profiles[a.load_profile], np.float32)
    # Repeated loads share immutable reference fields, including at large sizes.
    solutions = {load: reference(load, a.size, a.budget) for load in np.unique(loads)}
    refs = [solutions[load] for load in loads]
    totals = [int(np.count_nonzero(x > np.float32(DISPLAY_THRESHOLD))) for _, x in refs]
    timed = 1 + a.samples * a.rounds
    steps = timed + len(refs)
    active = [int(np.count_nonzero(x > np.float32(THRESHOLD))) for _, x in refs]
    previous, total, share = np.full(a.size, -9, np.float32), 0, 0
    active_count = 0
    counts = []
    events = [0, 0, 0]
    fields, expected = [], []
    for i in range(steps):
        j = i % len(refs)
        row, x = refs[j]
        code = 2 if loads[j] < 0 else row[2]
        events[code] += 1
        old, old_share, old_active = total, share, active_count
        if not code:
            previous, total = x, totals[j]
            active_count = active[j]
            share = (10000 * total) // max(1, active_count)
        if a.reader in ("accepted", "rejected"):
            counts.append(old if (code == 0) == (a.reader == "accepted") else -1)
        else:
            counts.append(old if a.reader == "before" else total)
        fields.append(previous)
        read = dict(step=i, version=-code if code else i, sample=-1.0 if code else float(x[i % a.size]))
        before = dict(step=i, share=old_share) if a.ratio else dict(step=i, above=old)
        after = dict(step=i, share=share) if a.ratio else dict(step=i, above=total)
        if a.trial:
            trial_share = (10000 * totals[j]) // max(1, active[j])
            before = dict(step=i, share=trial_share) if a.ratio else dict(step=i, above=totals[j])
        if a.active_change:
            after["delta"] = active_count - (active[j] if a.trial else old_active)
        expected.append(dict(after=after, read=read, done=dict(step=i + 1)))
        expected[-1]["trial" if a.trial else "before"] = before
        if a.entry:
            expected[-1]["entry"] = dict(step=i, version=-3, sample=-2.0)

    cases = []
    for mode in a.modes:
        case = Case(a, mode, loads, steps)
        snap = case.batch(1, -1 if a.off else 0)
        if not a.off:
            assert snap.values == expected[0]
        cases.append(case)
    rng = random.Random(390)
    for batch in range(a.samples):
        pos = -1 if a.off else 0 if a.fixed else batch % a.rounds
        for case in rng.sample(cases, len(cases)):
            snap = case.batch(a.rounds, pos)
            if not a.off:
                assert snap.values == expected[1 + batch * a.rounds + pos]
    for case in cases:
        case.verify(a, timed, refs, fields, expected, events, counts)


if __name__ == "__main__":
    main()
