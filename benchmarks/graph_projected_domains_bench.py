"""Replay projected solves for independent domains in changing arrival order.

Each domain owns its field, controls, feedback lanes and history. A batch
advances every domain once. Read exact packets in reverse order, after
the last submit completes. The ordinary and first-free cases differ only
in free slot selection. Separate builds the same dynamic graph per domain.
Guarded uses handwritten sweep and publication guards in one graph.
"""

import argparse
import json
import random
from time import perf_counter_ns

import numpy as np
import taichi_forge as ti

from graph_loop_choice_controls import scratch_stats
from graph_projected_commit_bench import build
from graph_projected_feedback_bench import trajectory


def domain(size, loads, steps):
    shapes = dict(x=size, field=size, loads=len(loads), events=3, counts=steps,
                  history=steps, readings=steps, metrics=steps)
    data = {}
    for name in (*shapes, "step", "predicate", "changed", "version", "sample"):
        dtype = ti.f32 if name in ("x", "field", "loads", "sample", "readings") else ti.i32
        data[name] = ti.ndarray(dtype, shape=shapes.get(name, ()))
    data["loads"].from_numpy(loads)
    for name, value in dict(field=-9, step=0, events=0, version=-3, sample=-2, counts=-1).items():
        data[name].fill(value)
    return data


class Ensemble:
    def __init__(self, mode, sizes, loads, steps):
        self.mode = mode
        self.graphs = []
        self.bindings = []
        self.data = []
        self.costs = []
        self.packets = 0
        start = perf_counter_ns()
        for size, initial in zip(sizes, loads):
            data = domain(size, initial, steps)
            if not self.graphs or mode == "separate":
                graph, binding, _ = build(
                    "guarded" if mode == "guarded" else "direct", 0, initial, steps, 6,
                    shared=data, coverage=True, reader="rejected", entry=True, fixed_thresholds=True,
                    joint=True, ratio=True, active_change=True, metric="delta", device_feedback=True,
                )
                if mode == "first":
                    graph._prefer_capture_slot = False
                self.graphs.append(graph)
            else:
                graph = self.graphs[0]
                binding = graph.bind(data)
            self.bindings.append((graph, binding))
            self.data.append(data)
        ti.sync()
        self.build_ms = (perf_counter_ns() - start) / 1e6

    def advance(self, step, order, stride, expected):
        tickets = []
        start = perf_counter_ns()
        for position, index in enumerate(order):
            graph, binding = self.bindings[index]
            exact = (position + step) % stride == 0
            ticket = graph.submit(binding, observations=exact)
            if exact:
                tickets.append((index, ticket))
        sent = perf_counter_ns()
        ticket.wait()
        done = perf_counter_ns()
        packets = [(index, t.observations()) for index, t in reversed(tickets)]
        end = perf_counter_ns()
        self.costs.append(np.array([sent - start, done - sent, end - done, end - start]) / (1000 * len(order)))
        for index, packet in packets:
            assert packet == expected[index][0][step], (self.mode, index, step, packet)
        self.packets += len(packets)

    def report(self, expected):
        for data, (snapshots, counts, events, field, final) in zip(self.data, expected):
            arrays = dict(history=[s["read"]["version"] for s in snapshots],
                          readings=[s["read"]["sample"] for s in snapshots],
                          metrics=[s["after"]["delta"] for s in snapshots],
                          counts=counts, events=events, field=field, loads=final)
            for name, want in arrays.items():
                np.testing.assert_array_equal(data[name].to_numpy(), want, err_msg=f"{self.mode} {name}")
            assert data["step"][None] == len(snapshots)
            assert data["version"][None] == -3 and data["sample"][None] == -2
        memory = [graph.execution_stats().memory for graph in self.graphs]
        read = sum(m.observation_host_readback_bytes for m in memory)
        assert read == self.packets * 48
        samples = np.array(self.costs[1:])
        submit, wait, collect, mean = samples.mean(axis=0)
        complete = samples[:, -1]
        row = dict(mode=self.mode, graphs=len(self.graphs), packets=self.packets, read_bytes=read,
                   setup_ms=self.build_ms, first_us=self.costs[0][-1], submit_us=submit,
                   wait_us=wait, collect_us=collect, mean_us=mean, p95_us=np.percentile(complete, 95),
                   max_us=complete.max(), internal_waits=sum(m.internal_storage_waits for m in memory),
                   arena_waits=sum(m.observation_arena_waits for m in memory),
                   slots=sum(m.observation_arena_slots for m in memory),
                   **scratch_stats(self.graphs, memory))
        for graph in self.graphs:
            graph.close()
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[509, 1018, 1527, 2036])
    parser.add_argument("--samples", type=int, default=192, help="Batches after the first")
    parser.add_argument("--stride", type=int, default=1, help="Rotate exact requests at this interval")
    parser.add_argument("--fixed-order", action="store_true")
    parser.add_argument("--modes", nargs="+", choices=("direct", "first", "separate", "guarded"),
                        default=["direct", "first", "separate", "guarded"])
    args = parser.parse_args()
    if min(args.sizes) < 1 or max(args.sizes) > 214748 or args.samples < 1 or args.stride < 1:
        parser.error("use positive samples and stride and sizes in [1, 214748] for i32 basis points")
    ti.init(arch=ti.vulkan, offline_cache=False, enable_fallback=False)
    steps = args.samples + 1
    order = list(range(len(args.sizes)))
    initial = np.array([1, -4, 4096, 0, 32, 0.25, 8], np.float32)
    loads = [np.roll(initial, i) for i in order]
    expected = [trajectory(n, steps, values, trial=False) for n, values in zip(args.sizes, loads)]
    cases = [Ensemble(mode, args.sizes, loads, steps) for mode in args.modes]
    arrivals, schedule = random.Random(5001), random.Random(17)
    for step in range(steps):
        if not args.fixed_order:
            arrivals.shuffle(order)
        for case in schedule.sample(cases, len(cases)):
            case.advance(step, order, args.stride, expected)
    for case in cases:
        print(json.dumps(dict(config=vars(args), **case.report(expected))), flush=True)


if __name__ == "__main__":
    main()
