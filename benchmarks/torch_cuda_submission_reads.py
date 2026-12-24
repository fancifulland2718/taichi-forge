"""Compare captured views, manual registration and explicit input copies.

A caller supplies x, a strided target and a strided weight. The two
captures share one allocation. The manual route knows both the allocation
owner and the absence of conflicting writers. All timings include caller
completion. Only the copied route clones inputs into new storage.
"""

import argparse
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def square(x: ti.types.ndarray(ti.f32, 1), y: ti.types.ndarray(ti.f32, 1)):
    for i in x:
        y[i] = x[i] * x[i]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--size", type=int, default=65536)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.size < 1 or args.rounds < 1:
        parser.error("size and rounds must be positive")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    caller, default = torch.cuda.Stream(), torch.cuda.default_stream()
    if args.native:
        storage = ti.interop.torch_cuda_view(ti.ndarray(ti.f32, 2 * args.size))
    else:
        storage = torch.empty(2 * args.size, device="cuda")
    target, weight = storage[::2], storage[1::2]
    target.fill_(1)
    weight.fill_(3)
    caller.wait_stream(default)

    def compute(x, label, scale):
        y = torch.empty_like(x)
        ti.interop.launch_torch_batch([(square, (x, y))])
        return (y - label) * scale

    def step(mode, x):
        if mode == "copy":
            return ti.interop.torch_cuda_call(compute, x, target.clone(), weight.clone())

        def apply(value):
            return compute(value, target, weight)

        if mode == "declared":
            return ti.interop.torch_cuda_call(apply, x, reads=(target, weight))
        with ti.interop.torch_cuda_submission(inputs=(x,)) as owner:
            if not args.native:
                storage.record_stream(default)
            result = apply(x)
            result.record_stream(owner)
            return result

    modes = ["manual", "copy", "declared"]
    if args.reverse:
        modes.reverse()
    samples = {m: [] for m in modes}
    with torch.cuda.stream(caller):
        x = torch.full((args.size,), 2.0, device="cuda")
        for mode in modes:
            warmup = step(mode, x)
            assert warmup.eq(9).all()
        for i in range(args.rounds):
            k = i % len(modes)
            for mode in modes[k:] + modes[:k]:
                caller.synchronize()
                start = perf_counter_ns()
                for _ in range(16):
                    result = step(mode, x)
                caller.synchronize()
                samples[mode].append((perf_counter_ns() - start) / 16e6)
                assert result.eq(9).all()

    for mode in modes:
        copied = target.nbytes + weight.nbytes if mode == "copy" else 0
        print(f"{mode:10} {median(samples[mode]):.4f} ms/step, input copies {copied} B")


if __name__ == "__main__":
    main()
