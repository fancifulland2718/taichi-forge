"""Feed foreign subviews and fresh forces back into a Forge CUDA step.

Forge assembles two spring extensions. A Torch module selects an active
row and returns linear and cubic terms. The first crosses DLPack with
independent storage metadata. The second is freshly allocated. Only the
fixed and manual controls duplicate the provider's selection rule.
"""

import argparse
from contextlib import nullcontext
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def assemble(x: ti.types.ndarray(ti.f32, 1), bank: ti.types.ndarray(ti.f32, 2), stride: ti.i32):
    for i in x:
        bank[0, 1 + i * stride] = x[i] - 0.125
        bank[1, 1 + i * stride] = x[i] + 0.125


@ti.kernel
def integrate(x: ti.types.ndarray(ti.f32, 1), linear: ti.types.ndarray(ti.f32, 1), cubic: ti.types.ndarray(ti.f32, 1)):
    for i in x:
        x[i] -= (linear[i] + cubic[i]) / 8.0


class Spring:
    def __init__(self, phase, stride):
        self.phase = phase
        self.stride = stride

    def __call__(self, bank):
        active = bank[self.phase, 1 :: self.stride]
        return torch.from_dlpack(active), active.pow(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=65536)
    parser.add_argument("--stride", type=int, choices=(1, 2), default=1)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.size, args.rounds) < 1:
        parser.error("positive size, steps and rounds required")

    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    owner = torch.cuda.default_stream()
    worker = torch.cuda.Stream()
    ready, done = torch.cuda.Event(), torch.cuda.Event()
    modules = [Spring(i, args.stride) for i in range(2)]
    modes = ["fixed", "manual", "clone", "rebind", "call"]
    if args.reverse:
        modes.reverse()

    def step(mode, pipe, phase):
        launch = pipe.launch_batch if pipe else ti.interop.launch_torch_batch
        launch([(assemble, (state, bank, args.stride))])
        module = modules[phase]
        copied = 0
        if mode == "fixed":
            worker.wait_event(owner.record_event(ready))
            with torch.cuda.stream(worker):
                try:
                    _, cubic = module(view)
                    linear = view[phase, 1 :: args.stride]
                    cubic.record_stream(owner)
                finally:
                    worker.record_event(done)
            owner.wait_event(done)
        else:
            with torch.cuda.stream(worker):
                if mode == "call":
                    linear, cubic = pipe.defer_call(module, bank, rebind_aliases=True)
                else:
                    with pipe.access(reads=(bank,)) as (source,):
                        foreign, force = module(source)
                        if mode == "manual":
                            foreign = source[phase, 1 :: args.stride]
                        elif mode == "clone":
                            foreign = foreign.clone(memory_format=torch.contiguous_format)
                            copied = foreign.nbytes
                        linear, cubic = pipe.defer_results(foreign, force, rebind_aliases=mode == "rebind")
        packed = launch([(integrate, (state, linear, cubic))], pack_inputs=args.stride != 1)
        return copied, packed or 0

    def run(mode, check=False):
        current.copy_(initial)
        owner.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        copied = packed = 0
        start = perf_counter_ns()
        with ti.interop.torch_cuda_pipeline(allow_strided=True) if mode != "fixed" else nullcontext() as pipe:
            for i in range(args.steps):
                a, b = step(mode, pipe, i % 2)
                copied += a
                packed += b
                if check:
                    torch.testing.assert_close(current, reference[i], rtol=1e-5, atol=1e-6)
        owner.synchronize()
        duration = (perf_counter_ns() - start) / (args.steps * 1e6)
        peak = torch.cuda.max_memory_allocated() - baseline
        torch.testing.assert_close(current, reference[-1], rtol=1e-5, atol=1e-6)
        total = initial.nbytes * args.steps
        assert copied == (total if mode == "clone" else 0)
        assert packed == (total if mode != "clone" and args.stride > 1 else 0)
        return duration, peak, copied, packed

    with torch.cuda.stream(owner):
        state = ti.ndarray(ti.f32, args.size)
        bank = ti.ndarray(ti.f32, (2, args.size * args.stride + 1))
        current, view = map(ti.interop.torch_cuda_view, (state, bank))
        initial = torch.linspace(-1, 1, args.size, device="cuda")
        reference = []
        x = initial
        for i in range(args.steps):
            extension = x + (0.125 if i % 2 else -0.125)
            x = x - (extension + extension.pow(3)) / 8
            reference.append(x)
        for mode in modes:
            run(mode, check=True)
        samples = {mode: [] for mode in modes}
        for i in range(args.rounds):
            k = i % len(modes)
            for mode in modes[k:] + modes[:k]:
                samples[mode].append(run(mode))
        for mode, rows in samples.items():
            delta = median(a[0] - b[0] for a, b in zip(rows, samples["manual"]))
            print(
                mode, "ms/step", median(r[0] for r in rows), "vs manual", delta,
                "peak B", median(r[1] for r in rows), "clone/pack B", rows[0][2:],
            )


if __name__ == "__main__":
    main()
