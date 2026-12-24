"""Compare recycling CUDA input rows before consuming worker results.

Run with --rows 16, 128 and 512. Each submitted operation reads one row.
Only the mapped path needs the association between row and result at
recycle time. Worker results are consumed after all writes have returned.

With --queued, the producer returns one deferred read per row of a
padded Forge array. Include publication, dispatch and retirement in
the timing. The bridge consumes the entire queue in an outer access
and uses on() plus explicit allocator records. The copy control clones
each selected row before dispatch. Peaks cover the Torch allocator.
"""

import argparse
from contextlib import nullcontext
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--queued", action="store_true", help="dispatch deferred strided rows of a Forge array")
    args = parser.parse_args()
    if min(args.rows, args.width, args.rounds) < 1:
        parser.error("positive rows, width and rounds required")

    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    torch.manual_seed(316)
    owner = torch.cuda.current_stream()
    pool = [torch.cuda.Stream() for _ in range(4)]
    initial = torch.rand((args.rows, args.width), device="cuda")
    expected = initial.square().sum(0)

    if args.queued:
        native = ti.ndarray(ti.f32, (args.rows, 2 * args.width))
        view = ti.interop.torch_cuda_view(native)[:, ::2]

    def publish(source):
        return tuple(torch.from_dlpack(row) for row in source[:, ::2].unbind())

    def copy_rows(source):
        return tuple(row.clone() for row in source[:, ::2].unbind())

    def run(mode):
        bank = view.copy_(initial) if args.queued else initial.clone()
        slots = bank.unbind()
        total = torch.zeros_like(expected)
        owner.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter_ns()
        sources = slots
        if args.queued:
            with ti.interop.torch_cuda_pipeline(allow_strided=True) as producer:
                operation = copy_rows if mode == "copy" else publish
                sources = producer.defer_call(operation, native, rebind_aliases=True)
        pipeline = ti.interop.torch_cuda_pipeline(allow_strided=args.queued) if mode == "pipeline" else nullcontext()
        with pipeline as pipe:
            with ti.interop.torch_cuda_workers() if mode in ("mapped", "reads") else nullcontext() as active:
                results = []
                access = ti.interop.torch_cuda_access(reads=sources) if mode == "bridge" else nullcontext(sources)
                workers = ti.interop.torch_cuda_workers() if mode in ("whole", "bridge", "copy") else nullcontext(active)
                with access as inputs, workers as group:
                    for i, row in enumerate(inputs):
                        stream = pool[i % len(pool)]
                        if mode == "bridge":
                            with group.on(stream):
                                result = torch.square(row)
                                result.record_stream(owner)
                                results.append(result)
                        elif pipe is None:
                            results.append(group.apply(stream, torch.square, row))
                        else:
                            with torch.cuda.stream(stream):
                                results.append(pipe.apply(torch.square, row))
                for i in reversed(range(args.rows)):
                    if mode == "mapped":
                        active.join(results[i])
                    elif mode == "reads":
                        count = active.join_reads(slots[i])
                        assert count == 1
                    access = pipe.access if pipe is not None else ti.interop.torch_cuda_access
                    with access(writes=(slots[i],)):
                        slots[i].zero_()
        for result in reversed(results):
            total.add_(result)
        owner.synchronize()
        duration = (perf_counter_ns() - start) * 1e-6
        peak = torch.cuda.max_memory_allocated() - baseline
        if args.queued:
            assert all(reader.closed for reader in sources)
        torch.testing.assert_close(total, expected)
        assert not bank.any().item()
        return duration, peak

    modes = ["whole", "mapped", "reads", "pipeline"]
    if args.queued:
        modes.extend(("bridge", "copy"))
        print("copy control B/batch", initial.nbytes)
    if args.reverse:
        modes.reverse()
    for mode in modes:
        run(mode)
    samples = {mode: [] for mode in modes}
    for i in range(args.rounds):
        k = i % len(modes)
        for mode in modes[k:] + modes[:k]:
            samples[mode].append(run(mode))
    for mode, values in samples.items():
        delta = median(a[0] - b[0] for a, b in zip(values, samples["mapped"]))
        print(mode, "ms/batch", median(t for t, _ in values), "vs mapped", delta, "peak B", median(p for _, p in values))


if __name__ == "__main__":
    main()
