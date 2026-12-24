"""Compare complete four-step periods, including the final consumer drain.

Run from a CUDA build with python benchmarks/torch_cuda_exchange.py.
Add --map-size 512 for a velocity map on a second CUDA stream.
The hand path intentionally uses the same gather/scatter kernels as the
public exchange, with a fixed reader and no exceptions or rejections.
"""

import argparse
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


def _reference(kind, options, delay, stream, step, reader, monitor):
    rows = options["worlds"]
    owner = torch.cuda.default_stream()
    asynchronous = kind in ("events", "events_owner")
    read = _Transfer(options["observations"], rows, 3 if asynchronous else 1, scatter=False, graph=True)
    write = _Transfer(options["commands"], rows, 2 if asynchronous else 1, scatter=True, graph=True)
    host = SimpleNamespace(force=torch.empty_like(write.slots[0].group.force, device="cpu"))
    packed = ti.interop.torch_cuda_view(read.slots[0].data) if kind == "host" else None
    scope = torch.cuda.stream(stream)
    reading = torch.cuda.stream(monitor)
    tails = [torch.cuda.Event() for _ in read.slots]
    index = 0

    def cycle():
        nonlocal index
        row = index % len(read.slots)
        a = read.slots[row]
        b = write.slots[index % len(write.slots)]
        if asynchronous and reader is not None and index >= len(tails):
            owner.wait_event(tails[row])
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
        for _ in range(delay):
            step()
        if kind == "events":
            owner.wait_event(b.ready)
        write.run(b)
        for _ in range(4 - delay):
            step()
        index += 1

    def drain():
        if asynchronous and reader is not None and index:
            # Only one monitor stream. Its most recent fence covers all slots.
            owner.wait_event(tails[(index - 1) % len(tails)])
        owner.synchronize()

    def close():
        drain()
        read.graph.close()
        write.graph.close()

    return cycle, drain, close


def measure(options, reset, step, snapshot, *, delay, windows, periods, map_size=0, reverse=False):
    stream, monitor = torch.cuda.Stream(), torch.cuda.Stream()
    owner = torch.cuda.default_stream()
    reader = _VelocityMap(len(options["worlds"]), map_size) if map_size else None
    paths = {}
    results = {}
    expected = None
    names = ["host", "serial", "events", "exchange"]
    if reader is not None:
        names.extend(["events_owner", "exchange_owner"])
    if reverse:
        names.reverse()

    def initialize():
        reset()
        if reader is not None:
            reader.total.zero_()
        owner.synchronize()

    try:
        for name in names:
            initialize()
            start = perf_counter_ns()
            if name.startswith("exchange"):
                exchange = ti.interop.TorchCudaExchange(**options, delay=delay)
                policy_stream = owner if name == "exchange_owner" else stream
                readers = ((monitor, reader),) if reader is not None else ()
                cycle = exchange.prepare_cycle(_policy, policy_stream, step, readers=readers)
                paths[name] = cycle, exchange.drain, exchange.close
            else:
                paths[name] = _reference(name, options, delay, stream, step, reader, monitor)
            owner.synchronize()
            prep = (perf_counter_ns() - start) / 1e6
            cycle, drain, _ = paths[name]
            start = perf_counter_ns()
            cycle()
            drain()
            first = (perf_counter_ns() - start) / 1e6
            results[name] = prep, first, [], []
            states = []
            initialize()
            for _ in range(32):
                cycle()
                states.append(snapshot())
            drain()
            if expected is None:
                expected = np.array(states)
                assert np.isfinite(expected).all()
                if reader is not None:
                    reference = reader.total.cpu()
                    assert torch.isfinite(reference).all() and torch.count_nonzero(reference)
            else:
                np.testing.assert_array_equal(states, expected)
                if reader is not None:
                    torch.testing.assert_close(reader.total.cpu(), reference, rtol=0, atol=0)

        for n in range(windows):
            k = n % len(names)
            order = names[k:] + names[:k]
            if n // len(names) % 2:
                order.reverse()
            for name in order:
                cycle, drain, _ = paths[name]
                _, _, batches, latencies = results[name]
                initialize()
                for _ in range(16):
                    start = perf_counter_ns()
                    cycle()
                    drain()
                    latencies.append((perf_counter_ns() - start) / 1e6)
                initialize()
                start = perf_counter_ns()
                for _ in range(periods):
                    cycle()
                drain()
                batches.append((perf_counter_ns() - start) / periods / 1e6)

        print(f"delay={delay}, map={map_size}, milliseconds, median and p95")
        for name, (prep, first, batches, latencies) in results.items():
            print(
                name,
                "prepare",
                round(prep, 4),
                "first",
                round(first, 4),
                "one",
                np.percentile(latencies, [50, 95]),
                "window",
                np.percentile(batches, [50, 95]),
                "periods/s",
                round(1000 / np.mean(batches)),
            )
        for name in names:
            if name.startswith("exchange"):
                link = paths[name][1].__self__
                assert link.pending == 0 and link.submitted == link.applied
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
    args = parser.parse_args()
    if args.map_size and args.map_size < 4:
        parser.error("Use zero or a map size of at least four")
    if min(args.worlds, args.windows, args.periods) <= 0:
        parser.error("All sizes must be positive")
    ti.init(arch=ti.cuda, enable_fallback=False)
    state = ti.types.struct(qpos=ti.f32, qvel=ti.f32).field(shape=(args.worlds, 2), layout=ti.Layout.SOA)
    force = ti.field(ti.f32, (args.worlds, 2))
    options = dict(
        observations={"qpos": (state.qpos, 2), "qvel": (state.qvel, 2)},
        commands={"force": (force, 2)},
        worlds=tuple(range(args.worlds - 1, -1, -2)),
    )

    @ti.kernel
    def physics():
        for w, j in force:
            state.qvel[w, j] += 0.0005 * force[w, j]
            state.qpos[w, j] += 0.0005 * state.qvel[w, j]

    def reset():
        state.qpos.fill(0.25)
        state.qvel.fill(0)
        force.fill(0)

    def snapshot():
        return np.stack([f.to_numpy() for f in (state.qpos, state.qvel, force)])

    for delay in (0, 2):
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
        )


if __name__ == "__main__":
    main()
