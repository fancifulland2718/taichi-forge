"""Compare complete four-step periods, including the final default stream drain.

Run from a CUDA build with python benchmarks/torch_cuda_exchange.py.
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


def _reference(kind, options, delay, stream, step):
    rows = options["worlds"]
    owner = torch.cuda.default_stream()
    read = _Transfer(options["observations"], rows, 3 if kind == "events" else 1, scatter=False, graph=True)
    write = _Transfer(options["commands"], rows, 2 if kind == "events" else 1, scatter=True, graph=True)
    host = SimpleNamespace(force=torch.empty_like(write.slots[0].group.force, device="cpu"))
    scope = torch.cuda.stream(stream)
    index = 0

    def cycle():
        nonlocal index
        a = read.slots[index % len(read.slots)]
        b = write.slots[index % len(write.slots)]
        read.run(a)
        if kind == "host":
            _policy(SimpleNamespace(qpos=a.group.qpos.cpu(), qvel=a.group.qvel.cpu()), host)
            b.group.force.copy_(host.force)
        elif kind == "serial":
            _policy(a.group, b.group)
        else:
            a.ready.record(owner)
            stream.wait_event(a.ready)
            with scope:
                _policy(a.group, b.group)
            b.ready.record(stream)
        for _ in range(delay):
            step()
        if kind == "events":
            owner.wait_event(b.ready)
        write.run(b)
        for _ in range(4 - delay):
            step()
        index += 1

    def close():
        read.graph.close()
        write.graph.close()

    return cycle, close


def measure(options, reset, step, snapshot, *, delay, windows, periods):
    stream = torch.cuda.Stream()
    owner = torch.cuda.default_stream()
    paths = {}
    results = {}
    expected = None
    try:
        for name in ("host", "serial", "events", "exchange"):
            reset()
            owner.synchronize()
            start = perf_counter_ns()
            if name == "exchange":
                exchange = ti.interop.TorchCudaExchange(**options, delay=delay)
                cycle = exchange.prepare_cycle(_policy, stream, step)
                paths[name] = cycle, exchange.close
            else:
                paths[name] = _reference(name, options, delay, stream, step)
            owner.synchronize()
            prep = (perf_counter_ns() - start) / 1e6
            results[name] = prep, [], []
            cycle, _ = paths[name]
            states = []
            for _ in range(32):
                cycle()
                states.append(snapshot())
            if expected is None:
                expected = np.array(states)
                assert np.isfinite(expected).all()
            else:
                np.testing.assert_array_equal(states, expected)

        names = list(paths)
        for n in range(windows):
            k = n % len(names)
            order = names[k:] + names[:k]
            if n // len(names) % 2:
                order.reverse()
            for name in order:
                cycle, _ = paths[name]
                _, batches, latencies = results[name]
                reset()
                owner.synchronize()
                for _ in range(16):
                    start = perf_counter_ns()
                    cycle()
                    owner.synchronize()
                    latencies.append((perf_counter_ns() - start) / 1e6)
                reset()
                owner.synchronize()
                start = perf_counter_ns()
                for _ in range(periods):
                    cycle()
                owner.synchronize()
                batches.append((perf_counter_ns() - start) / periods / 1e6)

        assert exchange.pending == 0
        print(f"delay={delay}, milliseconds, median and p95")
        for name, (prep, batches, latencies) in results.items():
            print(
                name,
                "prepare",
                round(prep, 4),
                "one",
                np.percentile(latencies, [50, 95]),
                "window",
                np.percentile(batches, [50, 95]),
                "periods/s",
                round(1000 / np.mean(batches)),
            )
        print("exchange bytes", exchange.gather_bytes, exchange.scatter_bytes, exchange.copy_bytes)
    finally:
        owner.synchronize()
        for _, close in paths.values():
            close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--windows", type=int, default=16)
    parser.add_argument("--periods", type=int, default=128)
    args = parser.parse_args()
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
        measure(options, reset, physics, snapshot, delay=delay, windows=args.windows, periods=args.periods)


if __name__ == "__main__":
    main()
