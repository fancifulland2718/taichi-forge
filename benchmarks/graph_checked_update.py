"""Timings for repeated checked updates with equal amounts of accepted work.

A trial changes every row. A negative or nonfinite candidate invalidates the
entire trial. Only these pointwise writes are reversible using a fused save.
Read dependencies between rows would require a separate snapshot or output.
"""

import argparse
import json
from time import perf_counter_ns

import numpy as np
import taichi_forge as ti


vector = ti.types.ndarray(ti.f32, 1)
history = ti.types.ndarray(ti.i32, 1)
flag = ti.types.ndarray(ti.i32, 0)


@ti.func
def try_row(x: ti.template(), commands: ti.template(), counts: ti.template(), rejected: ti.template(), i):
    change = ti.select(i == x.shape[0] - 1, commands[counts[0]], 1.0)
    after = x[i] + change
    x[i], _ = ti.math.checked_update(x[i], after, 0., ti.math.inf, rejected)


@ti.func
def publish(counts: ti.template(), rejected: ti.template()):
    # Every modified row has been restored before publishing a rejection.
    counts[0] += 1
    if rejected[None]:
        counts[2] += 1
        if counts[2] == 1:
            counts[3] = counts[0]
    else:
        counts[1] += 1


@ti.kernel
def host_attempt(x: vector, commands: vector, counts: history, rejected: flag):
    rejected[None] = 0
    for i in x:
        try_row(x, commands, counts, rejected, i)


@ti.kernel
def range_step(x: vector, saved: vector, commands: vector, counts: history, rejected: flag):
    rejected[None] = 0
    for i in x:
        saved[i] = x[i]
        try_row(x, commands, counts, rejected, i)
    for i in range(ti.select(rejected[None] != 0, x.shape[0], 0)):
        x[i] = saved[i]
    publish(counts, rejected)


@ti.kernel
def clear(rejected: flag):
    rejected[None] = 0


@ti.kernel
def attempt(x: vector, saved: vector, commands: vector, counts: history, rejected: flag):
    for i in x:
        saved[i] = x[i]
        try_row(x, commands, counts, rejected, i)


@ti.kernel
def recover(x: vector, saved: vector):
    for i in x:
        x[i] = saved[i]


@ti.kernel
def finish(counts: history, rejected: flag):
    publish(counts, rejected)


def build_graph(*, guarded_range=False):
    # A separate dispatch for each phase also allows Vulkan indirect branches.
    builder = ti.graph.GraphBuilder()
    arg = ti.graph.ArgKind.NDARRAY
    x = ti.graph.Arg(arg, "x", ti.f32, ndim=1)
    saved = ti.graph.Arg(arg, "saved", ti.f32, ndim=1)
    commands = ti.graph.Arg(arg, "commands", ti.f32, ndim=1)
    counts = ti.graph.Arg(arg, "counts", ti.i32, ndim=1)
    rejected = ti.graph.Arg(arg, "rejected", ti.i32, ndim=0)
    if guarded_range:
        # Only the recovery range is conditional. A single graph dispatch
        # can keep the predicate on device and the save next to its write.
        builder.dispatch(range_step, x, saved, commands, counts, rejected)
        return builder.compile(), ti.cfg.arch in (ti.cuda, ti.vulkan)
    condition, rollback = builder.create_sequential(), builder.create_sequential()
    condition.dispatch(clear, rejected)
    condition.dispatch(attempt, x, saved, commands, counts, rejected)
    rollback.dispatch(recover, x, saved)
    native = ti.graph.structured_control_capabilities()["device_control"]["if"]
    builder.if_then_else(condition, rollback, predicate=rejected,
                         lowering_mode="native_required" if native else "auto")
    builder.dispatch(finish, counts, rejected)
    return builder.compile(), native


def workload(steps, every):
    changes = []
    for i in range(1, steps + 1):
        if every and i % every == 0:
            changes.extend((-float(steps + 1), np.nan))
        changes.append(1.0)
    return np.array(changes, dtype=np.float32)


def measure(size, commands, mode):
    start = perf_counter_ns()
    graph, native = None, None
    if mode in ("branch", "bound", "guarded"):
        graph, native = build_graph(guarded_range=mode == "guarded")
    built = perf_counter_ns()
    try:
        result, history, prepared, issued, drained = run_steps(size, commands, mode, graph, native)
    finally:
        if graph is not None:
            graph.close()
    end = perf_counter_ns()
    failed = np.flatnonzero(commands != 1)
    accepted = len(commands) - len(failed)
    expected = [len(commands), accepted, len(failed), failed[0] + 1 if failed.size else 0]
    np.testing.assert_array_equal(history, expected)
    np.testing.assert_array_equal(result, np.full(size, accepted, np.float32))
    return dict(mode=mode, device_branch=False if mode == "guarded" else native,
                attempts=len(commands), accepted=accepted,
                backup_bytes=size * 4, build_us=(built - start) / 1e3, setup_us=(prepared - built) / 1e3,
                issue_us=(issued - prepared) / 1e3, drain_read_us=(drained - issued) / 1e3,
                close_us=(end - drained) / 1e3, us_per_accepted=(end - start) / (1e3 * accepted))


def run_steps(size, commands, mode, graph, native):
    x = ti.ndarray(ti.f32, size)
    saved = ti.ndarray(ti.f32, size)
    inputs = ti.ndarray(ti.f32, len(commands))
    counts = ti.ndarray(ti.i32, 4)
    rejected = ti.ndarray(ti.i32, ())
    x.fill(0)
    counts.fill(0)
    inputs.from_numpy(commands)
    args = dict(x=x, saved=saved, commands=inputs, counts=counts, rejected=rejected)
    if mode in ("bound", "guarded"):
        # Include prebinding in setup for both graph representations.
        args = graph.bind(args)
    prepared = perf_counter_ns()
    for _ in commands:
        if graph is not None:
            if native:
                graph.submit(args, observations=False)
            else:
                graph.run(args)
        elif mode == "range":
            range_step(x, saved, inputs, counts, rejected)
        else:
            saved.copy_from(x)
            host_attempt(x, inputs, counts, rejected)
            if rejected[None]:
                x.copy_from(saved)
            finish(counts, rejected)
    issued = perf_counter_ns()
    ti.sync()
    result = x.to_numpy()
    history = counts.to_numpy()
    return result, history, prepared, issued, perf_counter_ns()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    parser.add_argument("--size", type=int, default=65536)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--every", type=int, default=8, help="inject two rejections every N steps, zero disables")
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()
    if min(args.size, args.steps, args.rounds) < 1 or args.every < 0 or args.steps >= 2**24:
        parser.error("need positive size, rounds and exact f32 steps, and nonnegative rejection period")
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, debug=False)
    commands = workload(args.steps, args.every)
    print(json.dumps(vars(args)))
    modes = ("host", "range", "branch", "bound", "guarded")
    for r in range(args.rounds + 1):
        for mode in (reversed(modes) if r % 2 else modes):
            row = measure(args.size, commands, mode)
            print(json.dumps(dict(round=r, **row)), flush=True)


if __name__ == "__main__":
    main()
