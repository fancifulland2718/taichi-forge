"""Compare stable CUDA sort handoffs from Forge and back.

Each timed group alternates two workers and includes caller completion.
The input and two output slots are persistent Forge allocations. Paths
returning fresh results skip those slots. Torch peaks exclude Forge storage.
"""

import argparse
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def generate(x: ti.types.ndarray(ti.f32, 1), offset: ti.i32):
    for i in x:
        x[i] = (i * 13 + offset) % 97


@ti.kernel
def restore(keys: ti.types.ndarray(ti.f32, 1), order: ti.types.ndarray(ti.i64, 1), out: ti.types.ndarray(ti.f32, 1)):
    for i in keys:
        out[order[i]] = keys[i]


def stable(x, *, out=None):
    return torch.sort(x, stable=True, out=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=65536)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.size <= 100000000 or args.rounds < 1:
        parser.error("expected 1..100000000 elements and positive rounds")

    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    n = args.size
    x = ti.ndarray(ti.f32, n)
    slots = ti.ndarray(ti.f32, n), ti.ndarray(ti.i64, n)
    view = ti.interop.torch_cuda_view(x)
    aliases = tuple(map(ti.interop.torch_cuda_view, slots))
    streams = torch.cuda.Stream(), torch.cuda.Stream()
    owner = torch.cuda.default_stream()
    ready, done = torch.cuda.Event(), torch.cuda.Event()
    result = torch.empty(n, device="cuda")
    modes = ["direct", "manual", "pipeline", "pipeline_out", "publish", "apply", "fresh", "copy", "tuple"]
    if args.reverse:
        modes.reverse()

    def step(mode, index, check=False):
        worker = streams[index % 2]
        ti.interop.launch_torch_batch([(generate, (x, index % 97))])
        inputs = slots
        if mode == "direct":
            inputs = stable(view)
        elif mode == "manual":
            # Fixed allocation lifetimes. Both producer and consumer use
            # the default stream, so this one return event suffices.
            owner.record_event(ready)
            with torch.cuda.stream(worker):
                worker.wait_event(ready)
                try:
                    stable(view, out=aliases)
                finally:
                    worker.record_event(done)
            owner.wait_event(done)
        elif mode in ("publish", "apply"):
            with ti.interop.torch_cuda_pipeline() as pipe, torch.cuda.stream(worker):
                if mode == "apply":
                    inputs = pipe.apply(stable, x, allow_tuple=True)
                else:
                    with pipe.access(reads=(x,)) as (src,):
                        inputs = stable(src)
                        pipe.publish(inputs.values, inputs.indices)
        elif mode in ("pipeline", "pipeline_out"):
            with ti.interop.torch_cuda_pipeline() as pipe, torch.cuda.stream(worker):
                if mode == "pipeline_out":
                    pipe.apply(stable, x, out=slots)
                else:
                    with pipe.access(reads=(x,), writes=slots) as bound:
                        stable(bound[0], out=bound[1:])
        else:
            with ti.interop.torch_cuda_workers() as group:
                if mode == "tuple":
                    pair = group.apply(worker, stable, x, out=slots)
                    group.join(pair[index % 2])
                else:
                    pair = group.apply(worker, stable, x)
                    group.join(pair.indices)
                    if mode == "fresh":
                        inputs = pair
                    else:
                        with ti.interop.torch_cuda_access(reads=pair, writes=slots) as (a, b, c, d):
                            c.copy_(a)
                            d.copy_(b)
        ti.interop.launch_torch_batch([(restore, (*inputs, result))])
        if check:
            expected = ((torch.arange(n, device="cuda") * 13 + index % 97) % 97).float()
            torch.testing.assert_close(result, expected, atol=0, rtol=0)
            with ti.interop.torch_cuda_access(reads=inputs) as actual:
                observed = inputs if actual is None else actual
                torch.testing.assert_close(tuple(observed), tuple(stable(expected)), atol=0, rtol=0)

    for mode in modes:
        for i in range(4):
            step(mode, i, check=True)
    owner.synchronize()
    base = torch.cuda.memory_allocated()
    samples = {mode: [] for mode in modes}
    peaks = {mode: [] for mode in modes}
    steps = 16
    for r in range(args.rounds):
        start = r % len(modes)
        for mode in modes[start:] + modes[:start]:
            torch.cuda.reset_peak_memory_stats()
            t = perf_counter_ns()
            for j in range(steps):
                step(mode, r * steps + j)
            owner.synchronize()
            samples[mode].append((perf_counter_ns() - t) / (steps * 1e6))
            peaks[mode].append(torch.cuda.max_memory_allocated() - base)

    print(f"n={n} rounds={args.rounds} steps={steps} Forge input={4*n} B, output slots={12*n} B")
    for mode in modes:
        copied = 12 * n if mode == "copy" else 0
        print(f"{mode:9} {median(samples[mode]):.4f} ms/step, Torch peak +{median(peaks[mode])} B, transfer {copied} B")


if __name__ == "__main__":
    main()
