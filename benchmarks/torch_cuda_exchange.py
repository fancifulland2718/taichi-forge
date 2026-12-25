"""Compare complete four-step periods, including the final consumer drain.

Run from a CUDA build with python benchmarks/torch_cuda_exchange.py.
Add --map-size 512 for a velocity map on a second CUDA stream.
Add --aos --forge-reader for interleaved joints and a Forge statistics kernel.
Use --map-size 768 --extra-reader --summary-every 8 to read both Torch
totals every eight periods with and without a host wait. The _sample
and _local paths reduce reader outputs before the next publication, on
a separate stream or the velocity map stream. Neither needs post-step state.
Use --domain-capacity 32 to prepare the same physics on an independent
CUDA domain (matching split runtime required). --diagnose adds an untimed
pass with device completion markers. The hand path uses the same gather
and scatter kernels as the public exchange with a fixed set of readers.
Prepared runs retry queue admission. Physics itself never rejects a step.
"""

import argparse
from contextlib import ExitStack, closing, contextmanager, nullcontext
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
import torch

import taichi_forge as ti
from taichi_forge.interop._exchange import _Transfer


def _policy(obs, cmd):
    torch.mul(obs.qpos, -3.0, out=cmd.force)
    cmd.force.add_(obs.qvel, alpha=-0.5).clamp_(-1.0, 1.0)


class _VelocityMap:
    """A second consumer accumulating joint velocity in configuration space."""

    def __init__(self, n, width):
        self.axis = torch.linspace(-1, 1, width, device="cuda")
        self.x = torch.empty((n, width), device="cuda")
        self.y = torch.empty_like(self.x)
        self.weight = torch.empty((n, width, width), device="cuda")
        self.total = torch.zeros_like(self.weight)

    def __call__(self, obs, tick, generation):
        torch.sub(self.axis, obs.qpos[:, :1], out=self.x).square_()
        torch.sub(self.axis, obs.qpos[:, 1:2], out=self.y).square_()
        torch.add(self.x[:, :, None], self.y[:, None, :], out=self.weight)
        self.weight.mul_(-128).exp_()
        # The last read of velocity occurs after rasterization.
        self.total.addcmul_(self.weight, obs.qvel[:, 0, None, None])


def _joint_stats(n, total=None):
    """Accept an application-owned output allocated before storage freeze."""
    if total is None:
        total = ti.field(ti.f32, (n, 4))
    elif total.shape != (n, 4) or total.dtype != ti.f32:
        raise ValueError("Expected an f32 statistics Field with four columns per selected world")

    @ti.func
    def update(i, j, q, v):
        total[i, j] += q * q
        total[i, j + 2] += v * v

    @ti.kernel
    def named(qvel: ti.types.ndarray(ti.f32, 2), qpos: ti.types.ndarray(ti.f32, 2)):
        for i, j in ti.ndrange(n, 2):
            update(i, j, qpos[i, j], qvel[i, j])

    @ti.kernel
    def packed(frame: ti.types.ndarray(ti.f32, 2)):
        for i, j in ti.ndrange(n, 2):
            update(i, j, frame[i, j], frame[i, j + 2])

    return SimpleNamespace(total=total, named=named, packed=packed)


class _CrossMoment:
    def __init__(self, n):
        self.total = torch.zeros((n, 2), device="cuda")

    def __call__(self, obs, tick, generation):
        self.total.addcmul_(obs.qpos, obs.qvel)


class _ResetSchedule:
    """Replay the same accepted-step trace after each untimed initialization."""

    def __init__(self, trace):
        self.trace = trace
        self.start = None

    def __call__(self, tick):
        if self.start is None:
            self.start = tick
        return self.trace.get(tick - self.start)


class _Summaries:
    """Take identical snapshots at fixed period boundaries on every path."""

    def __init__(self, reader, audit, periods, every):
        self.reader, self.audit = reader, audit
        self.every = every
        self.stream = torch.cuda.Stream()
        self.values = torch.empty((periods // every, len(audit.total)), device="cuda")
        self.index = 0

    def reset(self):
        self.values.fill_(float("nan"))
        self.index = 0

    def sample(self, obs, tick, generation):
        self.index += self.every
        self.reduce()

    def reduce(self):
        result = self.values[self.index // self.every - 1]
        torch.sum(self.reader.total, dim=(1, 2), out=result)
        result.add_(self.audit.total[:, 0])

    def wrap(self, cycle, scope):
        def run():
            cycle()
            self.index += 1
            if self.index % self.every == 0:
                with scope(self.stream):
                    self.reduce()

        return run


def _with_drain(exchange):
    @contextmanager
    def read(stream):
        exchange.drain()
        with torch.cuda.stream(stream):
            yield
        stream.synchronize()

    return read


def _reference(kind, options, delay, stream, step, reader, monitor, stats=None, audit=None, summaries=None):
    rows = options["worlds"]
    owner = torch.cuda.default_stream()
    early = kind in ("events_sample", "events_local")
    asynchronous = early or kind in ("events", "events_owner")
    if early:
        summary_stream = monitor if kind == "events_local" else summaries.stream
        summary_scope = torch.cuda.stream(summary_stream)
        summary_done = torch.cuda.Event()
        if stats is not None:
            stats_done = torch.cuda.Event()
    pending_summary = False
    read = _Transfer(options["observations"], rows, 3 if asynchronous else 1, scatter=False, graph=True)
    write = _Transfer(options["commands"], rows, 2 if asynchronous else 1, scatter=True, graph=True)
    host = SimpleNamespace(force=torch.empty_like(write.slots[0].group.force, device="cpu"))
    packed = ti.interop.torch_cuda_view(read.slots[0].data) if kind == "host" else None
    scope = torch.cuda.stream(stream)
    reading = torch.cuda.stream(monitor)
    tails = [torch.cuda.Event() for _ in read.slots]
    audit_tails = [torch.cuda.Event() for _ in read.slots] if audit is not None else None
    schedule = options.get("reset_at")
    if schedule is not None:
        positions = {w: i for i, w in enumerate(rows)}
        original_ids = ti.interop.torch_cuda_view(read.ids)
        active_ids = ti.interop.torch_cuda_view(write.ids)
        reset_worlds = options["reset"]

    def boundary(tick, pending):
        masked = False
        ids = schedule(tick)
        if ids:
            reset_worlds(ids)
            if pending:
                for w in ids:
                    if w in positions:
                        active_ids[positions[w]].fill_(-1)
                        masked = True

        return masked

    if stats is not None:
        # A specialized reference knows the exact packed column order.
        builder = ti.graph.GraphBuilder()
        builder.dispatch(stats.packed, ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "frame", ti.f32, ndim=2))
        graph = builder.compile()
        bindings = [graph.bind({"frame": slot.data}) for slot in read.slots]
    index = completed = 0

    def join_summary():
        nonlocal completed, pending_summary
        owner.wait_event(summary_done)
        pending_summary = False
        completed = index

    def cycle():
        nonlocal index, pending_summary
        if pending_summary:
            join_summary()
        row = index % len(read.slots)
        a = read.slots[row]
        b = write.slots[index % len(write.slots)]
        if schedule is not None:
            boundary(4 * index, False)
        if asynchronous and index - completed >= len(tails):
            if reader is not None:
                owner.wait_event(tails[row])
            if audit is not None:
                owner.wait_event(audit_tails[row])
        read.run(a)
        if asynchronous:
            a.ready.record(owner)
        if kind == "host":
            data = packed.cpu()
            _policy(SimpleNamespace(qpos=data[:, :2], qvel=data[:, 2:]), host)
            b.group.force.copy_(host.force)
        elif kind == "events":
            stream.wait_event(a.ready)
            with scope:
                _policy(a.group, b.group)
            b.ready.record(stream)
        else:
            _policy(a.group, b.group)
        if reader is not None:
            if asynchronous:
                monitor.wait_event(a.ready)
                with reading:
                    reader(a.group, 4 * index, None)
                tails[row].record(monitor)
            else:
                reader(a.group, 4 * index, None)
        if audit is not None:
            if asynchronous:
                if kind != "events":
                    stream.wait_event(a.ready)
                with scope:
                    audit(a.group, 4 * index, None)
                audit_tails[row].record(stream)
            else:
                audit(a.group, 4 * index, None)
        if stats is not None:
            graph.run(bindings[row])
        if early and (index + 1) % summaries.every == 0:
            if stats is not None:
                stats_done.record(owner)
                summary_stream.wait_event(stats_done)
            if summary_stream != monitor:
                summary_stream.wait_event(tails[row])
            summary_stream.wait_event(audit_tails[row])
            with summary_scope:
                summaries.sample(a.group, 4 * index, None)
            summary_done.record(summary_stream)
            pending_summary = True
        masked = False
        for offset in range(1, delay + 1):
            step()
            if schedule is not None:
                masked |= boundary(4 * index + offset, True)
        if kind == "events":
            owner.wait_event(b.ready)
        write.run(b)
        if masked:
            active_ids.copy_(original_ids)
        for offset in range(delay, 4):
            if schedule is not None and offset > delay:
                boundary(4 * index + offset, False)
            step()
        index += 1

    def drain():
        nonlocal completed
        if pending_summary:
            join_summary()
        if asynchronous and index > completed:
            last = (index - 1) % len(tails)
            if reader is not None:
                owner.wait_event(tails[last])
            if audit is not None:
                owner.wait_event(audit_tails[last])
        owner.synchronize()
        completed = index

    def close():
        drain()
        if stats is not None:
            graph.close()
        read.graph.close()
        write.graph.close()

    if summaries is not None and not early:
        if asynchronous:
            produced, returned = torch.cuda.Event(), torch.cuda.Event()

            @contextmanager
            def read_results(side):
                last = (index - 1) % len(tails)
                produced.record(owner)
                side.wait_event(produced)
                side.wait_event(tails[last])
                side.wait_event(audit_tails[last])
                with torch.cuda.stream(side):
                    try:
                        yield
                    finally:
                        returned.record(side)
                        owner.wait_event(returned)

            cycle = summaries.wrap(cycle, read_results)
        else:
            cycle = summaries.wrap(cycle, lambda _: nullcontext())
    return cycle, drain, close


def _manual_step(execution, owner, retries):
    """Reference only. Each admitted submission accepts exactly one physics step."""
    domain = execution._prepared._execution_domain
    stream = torch.cuda.ExternalStream(domain.info["stream"], device=owner.device)
    before, after = torch.cuda.Event(), torch.cuda.Event()

    def step():
        before.record(owner)
        stream.wait_event(before)
        # Retry the missing submission, never the earlier steps in this period.
        try:
            ticket = execution.submit()
            while ticket is None:
                retries[0] += 1
                ticket = execution.submit()
            ticket.close()
        finally:
            after.record(stream)
            owner.wait_event(after)

    return step


def _finish_period(advance, retries):
    """A full domain can return halfway through the period, after applying a command."""

    def cycle():
        while advance() is False:
            retries[0] += 1

    return cycle


def _measure_window(cycle, drain, periods, *, single):
    """Keep the terminal drain inside both boundaries. Return elapsed and drain in ms."""
    elapsed, waits = [], []
    for _ in range(periods if single else 1):
        start = perf_counter_ns()
        if single:
            cycle()
        else:
            for _ in range(periods):
                cycle()
        issued = perf_counter_ns()
        drain()
        stop = perf_counter_ns()
        elapsed.append((stop - start) / 1e6)
        waits.append((stop - issued) / 1e6)
    return elapsed, waits


def _completion_gaps(cycle, drain, periods, streams):
    """Separate CUDA diagnostic. Mark all participating stream tails without joining them."""
    # The owner's tail includes the due policy and all four accepted steps,
    # even for independent physics. Side readers can still be outstanding.
    marks = [[torch.cuda.Event(enable_timing=True) for _ in streams] for _ in range(periods)]
    # Materialize event handles before the diagnostic. Never insert a wait
    # between periods, or feed marker events back to any participating stream.
    for row in marks:
        for event in row:
            event.record(streams[0])
    streams[0].synchronize()
    for row in marks:
        cycle()
        for stream, event in zip(streams, row):
            event.record(stream)
    drain()
    for event in marks[-1]:
        event.synchronize()
    base = marks[0][0]
    completed = [max(base.elapsed_time(event) for event in row) for row in marks]
    return np.diff(completed).tolist()


def measure(
    options,
    reset,
    step,
    snapshot,
    *,
    delay,
    windows,
    periods,
    map_size=0,
    reverse=False,
    forge_reader=False,
    stats_field=None,
    extra_reader=False,
    summary_every=0,
    execution=None,
    diagnose=False,
    samples=None,
):
    if diagnose and periods < 2:
        raise ValueError("Need two or more periods to measure completion gaps")
    stream, monitor = torch.cuda.Stream(), torch.cuda.Stream()
    owner = torch.cuda.default_stream()
    # Only one path runs at a time. Count refusals within each timed region,
    # excluding any encountered during warmup, validation and diagnostics.
    retries = [0]
    if execution is not None:
        execution.initialize()
        step = _manual_step(execution, owner, retries)
    if samples is None:
        samples = {}
    reader = _VelocityMap(len(options["worlds"]), map_size) if map_size else None
    if stats_field is not None:
        from taichi_forge.lang.field import ScalarField

        if not forge_reader or not isinstance(stats_field, ScalarField):
            raise ValueError("stats_field requires forge_reader=True and a scalar Field")
        # Initialization clears the output before the first reference run.
        # Reject a solver member here, even on paths without a named reader.
        for group in (options["observations"], options["commands"]):
            if any(field.snode.ptr.id == stats_field.snode.ptr.id for field, _ in group.values()):
                raise ValueError("Expected a separate statistics Field")
    stats = _joint_stats(len(options["worlds"]), stats_field) if forge_reader else None
    audit = _CrossMoment(len(options["worlds"])) if extra_reader else None
    summaries = _Summaries(reader, audit, periods, summary_every) if summary_every else None
    schedule = options.get("reset_at")
    paths = {}
    results = {}
    expected = None
    names = ["host", "serial", "events", "exchange"]
    if reader is not None or audit is not None:
        names.extend(["events_owner", "exchange_owner"])
    elif stats is not None:
        names.append("exchange_owner")
    if summaries is not None:
        names.extend(["exchange_drain", "events_sample", "exchange_sample", "events_local", "exchange_local"])
    if reverse:
        names.reverse()

    def initialize():
        reset()
        if schedule is not None:
            schedule.start = None
        if summaries is not None:
            summaries.reset()
        if audit is not None:
            audit.total.zero_()
        if reader is not None:
            reader.total.zero_()
        if stats is not None:
            stats.total.fill(0)
        owner.synchronize()

    def check_end():
        if len(expected) == periods:
            np.testing.assert_array_equal(snapshot(), expected[-1])
        if summaries is not None:
            torch.testing.assert_close(summaries.values.cpu(), expected_summaries, rtol=0, atol=0)

    try:
        for name in names:
            initialize()
            start = perf_counter_ns()
            if name.startswith("exchange"):
                exchange = ti.interop.TorchCudaExchange(**options, delay=delay)
                policy_stream = stream if name == "exchange" else owner
                readers = ((monitor, reader),) if reader is not None else ()
                if audit is not None:
                    readers += ((stream, audit),)
                if stats is not None:
                    readers += (stats.named,)
                physical = step if execution is None else exchange.prepare_step(execution)
                early = name in ("exchange_sample", "exchange_local")
                if early:
                    target = monitor if name == "exchange_local" else summaries.stream
                    cycle = exchange.prepare_cycle(
                        _policy,
                        policy_stream,
                        physical,
                        readers=readers,
                        after_readers=(target, summaries.sample),
                        summary_every=summary_every,
                    )
                else:
                    cycle = exchange.prepare_cycle(_policy, policy_stream, physical, readers=readers)
                if execution is not None:
                    # Count and reduce only finished periods, including when
                    # a retry resumes an already published sample.
                    cycle = _finish_period(cycle, retries)
                if summaries is not None and not early:
                    scope = _with_drain(exchange) if name == "exchange_drain" else exchange.read_results
                    cycle = summaries.wrap(cycle, scope)
                paths[name] = cycle, exchange.drain, exchange.close
            else:
                paths[name] = _reference(name, options, delay, stream, step, reader, monitor, stats, audit, summaries)
            owner.synchronize()
            prep = (perf_counter_ns() - start) / 1e6
            cycle, drain, _ = paths[name]
            start = perf_counter_ns()
            cycle()
            drain()
            first = (perf_counter_ns() - start) / 1e6
            if summary_every > 1:
                # All compared windows must start on the same sample phase.
                for _ in range(summary_every - 1):
                    cycle()
                drain()
            results[name] = prep, first, [], []
            samples[name] = dict(single_drain_ms=[], window_drain_ms=[], single_retries=0, window_retries=0)
            states = []
            initialize()
            for _ in range(periods if schedule is not None or summaries is not None else 32):
                cycle()
                states.append(snapshot())
            drain()
            if expected is None:
                expected = np.array(states)
                assert np.isfinite(expected).all()
                if summaries is not None:
                    expected_summaries = summaries.values.cpu()
                    assert torch.isfinite(expected_summaries).all()
                if audit is not None:
                    expected_audit = audit.total.cpu()
                    assert torch.isfinite(expected_audit).all()
                if stats is not None:
                    expected_stats = stats.total.to_numpy()
                    assert np.isfinite(expected_stats).all() and expected_stats.any()
                if reader is not None:
                    reference = reader.total.cpu()
                    assert torch.isfinite(reference).all() and torch.count_nonzero(reference)
            else:
                np.testing.assert_array_equal(states, expected)
                if summaries is not None:
                    torch.testing.assert_close(summaries.values.cpu(), expected_summaries, rtol=0, atol=0)
                if audit is not None:
                    torch.testing.assert_close(audit.total.cpu(), expected_audit, rtol=0, atol=0)
                if stats is not None:
                    np.testing.assert_array_equal(stats.total.to_numpy(), expected_stats)
                if reader is not None:
                    torch.testing.assert_close(reader.total.cpu(), reference, rtol=0, atol=0)

        if diagnose:
            for name in names:
                cycle, drain, _ = paths[name]
                streams = [owner]
                if name not in ("host", "serial"):
                    if reader is not None:
                        streams.append(monitor)
                    if audit is not None:
                        streams.append(stream)
                    if name.endswith("_sample"):
                        streams.append(summaries.stream)
                initialize()
                samples[name]["completion_gap_ms"] = _completion_gaps(cycle, drain, periods, streams)
                check_end()

        for n in range(windows):
            k = n % len(names)
            order = names[k:] + names[:k]
            if n // len(names) % 2:
                order.reverse()
            for name in order:
                cycle, drain, _ = paths[name]
                _, _, batches, latencies = results[name]
                initialize()
                retries[0] = 0
                elapsed, waits = _measure_window(cycle, drain, periods, single=True)
                samples[name]["single_retries"] += retries[0]
                latencies.extend(elapsed)
                samples[name]["single_drain_ms"].extend(waits)
                check_end()
                initialize()
                retries[0] = 0
                elapsed, waits = _measure_window(cycle, drain, periods, single=False)
                samples[name]["window_retries"] += retries[0]
                batches.append(elapsed[0] / periods)
                samples[name]["window_drain_ms"].extend(waits)
                check_end()

        print(f"delay={delay}, map={map_size}, forge_reader={forge_reader}, milliseconds, median / p95 / p99")
        quantiles = [50, 95, 99]
        for name, (prep, first, batches, latencies) in results.items():
            print(
                name,
                "prepare",
                round(prep, 4),
                "first",
                round(first, 4),
                "single",
                np.percentile(latencies, quantiles),
                "single-drain",
                np.percentile(samples[name]["single_drain_ms"], quantiles),
                "window-mean",
                np.percentile(batches, quantiles),
                "window-final-drain",
                np.percentile(samples[name]["window_drain_ms"], quantiles),
                "periods/s",
                round(1000 / np.mean(batches)),
            )
            if execution is not None:
                print(
                    name,
                    "admission retries (single / window)",
                    samples[name]["single_retries"],
                    samples[name]["window_retries"],
                )
            if diagnose:
                print(
                    name, "diagnostic GPU completion gaps", np.percentile(samples[name]["completion_gap_ms"], quantiles)
                )
        for name in names:
            if name.startswith("exchange"):
                link = paths[name][1].__self__
                assert link.pending == 0
                if schedule is None:
                    assert link.submitted == link.applied
                print(name, "applied", link.applied, "bytes", link.gather_bytes, link.scatter_bytes, link.copy_bytes)
        return results
    finally:
        for _, _, close in paths.values():
            close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--windows", type=int, default=16)
    parser.add_argument("--periods", type=int, default=128)
    parser.add_argument("--map-size", type=int, default=0, help="Width per world, zero disables the second reader")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--domain-capacity", type=int, help="Use independent prepared physics with this queue capacity")
    parser.add_argument("--diagnose", action="store_true", help="Mark stream tails in a separate continuous window")
    parser.add_argument("--summary-every", type=int, default=0, help="Read both Torch totals every N periods")
    parser.add_argument("--extra-reader", action="store_true", help="Also accumulate position times velocity in Torch")
    parser.add_argument("--resets", action="store_true", help="Replay irregular partial resets in every window")
    parser.add_argument("--aos", action="store_true", help="Interleave state, unused padding and commands")
    parser.add_argument("--forge-reader", action="store_true", help="Also accumulate joint statistics in Forge")
    args = parser.parse_args()
    if args.domain_capacity is not None and args.domain_capacity < 1:
        parser.error("--domain-capacity must be positive")
    if args.diagnose and args.periods < 2:
        parser.error("--diagnose requires at least two periods")
    if args.map_size and args.map_size < 4:
        parser.error("Use zero or a map size of at least four")
    if min(args.worlds, args.windows, args.periods) <= 0:
        parser.error("All sizes must be positive")
    if args.summary_every and (
        args.summary_every < 0 or args.periods % args.summary_every or not (args.map_size and args.extra_reader)
    ):
        parser.error("--summary-every requires --map-size, --extra-reader and a positive divisor of --periods")
    ti.init(arch=ti.cuda, enable_fallback=False)
    shape = (args.worlds, 2)
    worlds = tuple(range(args.worlds - 1, -1, -2))
    stats_field = ti.field(ti.f32, (len(worlds), 4)) if args.forge_reader else None
    if args.aos:
        state = ti.types.struct(speed=ti.f32, pad=ti.f32, drive=ti.f32, angle=ti.f32).field(
            shape=shape, layout=ti.Layout.AOS
        )
        state.pad.fill(17)
        qpos, qvel, force = state.angle, state.speed, state.drive
    else:
        state = ti.types.struct(qpos=ti.f32, qvel=ti.f32).field(shape=shape, layout=ti.Layout.SOA)
        qpos, qvel, force = state.qpos, state.qvel, ti.field(ti.f32, shape)
    options = dict(
        observations={"qpos": (qpos, 2), "qvel": (qvel, 2)},
        commands={"force": (force, 2)},
        worlds=worlds,
    )

    @ti.kernel
    def physics():
        for w, j in force:
            qvel[w, j] += 0.0005 * force[w, j]
            qpos[w, j] += 0.0005 * qvel[w, j]

    def reset():
        qpos.fill(0.25)
        qvel.fill(0)
        force.fill(0)

    if args.resets:

        @ti.kernel
        def reset_one(w: ti.i32):
            for j in range(2):
                qpos[w, j] = 0.0
                qvel[w, j] = 0.0
                force[w, j] = 0.0

        def reset_worlds(worlds):
            for world in worlds:
                reset_one(world)

        trace = {}
        rng = np.random.default_rng(123)
        for world in range(args.worlds):
            tick = int(rng.integers(1, 4 * args.periods))
            trace.setdefault(tick, []).append(world)
        options.update(reset_at=_ResetSchedule(trace), reset=reset_worlds)

    def snapshot():
        return np.stack([f.to_numpy() for f in (qpos, qvel, force)])

    print("layout", "AoS" if args.aos else "SoA")
    with ExitStack() as stack:
        execution = None
        if args.domain_capacity is not None:
            start = perf_counter_ns()
            domain = stack.enter_context(ti.graph.execution_domain(capacity=args.domain_capacity))
            builder = ti.graph.GraphBuilder()
            builder.dispatch(physics)
            graph = stack.enter_context(closing(builder.compile()))
            execution = stack.enter_context(graph.prepare({}, execution_domain=domain))
            execution.initialize()
            print("domain capacity", args.domain_capacity, "physics preparation ms", (perf_counter_ns() - start) / 1e6)
        for delay in (2, 0) if args.reverse else (0, 2):
            measure(
                options,
                reset,
                physics,
                snapshot,
                delay=delay,
                windows=args.windows,
                periods=args.periods,
                map_size=args.map_size,
                reverse=args.reverse,
                forge_reader=args.forge_reader,
                stats_field=stats_field,
                extra_reader=args.extra_reader,
                summary_every=args.summary_every,
                execution=execution,
                diagnose=args.diagnose,
            )
            if args.aos:
                np.testing.assert_array_equal(state.pad.to_numpy(), 17)


if __name__ == "__main__":
    main()
