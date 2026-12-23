"""Compare compact target reuse over several CUDA training steps.

Use a strided, immutable target for a Forge prediction error and a Torch
loss. Include preparation, a late snapshot of the model, a checked write
and two backward passes in each timed group. The manual path assumes a
ready, stable target. Only the deferred paths guard the prepared value.
"""

import argparse
from contextlib import nullcontext
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def residual(x: ti.types.ndarray(ti.f32, 1), label: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f32, 1)):
    for i in out:
        out[i] = x[i] - label[i]


def run(mode, target, model, steps, check=False):
    reserve = ti.interop.defer_torch_cuda_read
    access = ti.interop.torch_cuda_access
    error = torch.empty_like(model)
    if mode == "manual":
        scope = nullcontext((target.contiguous(),))
    elif mode == "shared":
        pending = reserve(target, pack=True)
        assert pending.snapshot_bytes == target.nbytes
        scope = access(reads=(pending,), across_stages=True)
    else:
        scope = nullcontext((target,))

    model.detach().fill_(3)
    with scope as (source,):
        for i in range(steps):
            if mode == "stage":
                stage = access(reads=(reserve(source, pack=True),))
            else:
                stage = nullcontext((source.contiguous(),))
            with stage as (label,):
                ti.interop.launch_torch_batch([(residual, (model.detach(), label, error))])
                with ti.interop.torch_cuda_saved_group(protect=True) as group:
                    loss = (model * label + model.square()).sum()
            with ti.interop.torch_cuda_pipeline() as pipe:
                copied = pipe.snapshot_saved([group], before_writing=(model,))
                assert copied == model.nbytes
            with access(writes=(model,)):
                model.detach().add_(1)
            for retain in (True, False):
                with group.consume():
                    (grad,) = torch.autograd.grad(loss, model, retain_graph=retain)
                if check:
                    torch.testing.assert_close(grad, target + 2 * (i + 3))
                    torch.testing.assert_close(error, (i + 3) - target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--size", type=int, default=262144)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--steps", type=int, default=8)
    opts = parser.parse_args()
    if opts.size < 2 or min(opts.rounds, opts.steps) < 1:
        parser.error("size must exceed one and rounds and steps must be positive")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    device = ti.interop.torch_cuda_device()
    if opts.native:
        bank = ti.interop.torch_cuda_view(ti.ndarray(ti.f32, opts.size * 2))
    else:
        bank = torch.empty(opts.size * 2, device=device)
    target = bank[1::2]
    target.copy_(torch.linspace(0, 1, opts.size, device=device))
    caller = torch.cuda.Stream(device=device)
    caller.wait_stream(torch.cuda.default_stream(device))
    modes = ["step", "stage", "manual", "shared"]
    if opts.reverse:
        modes.reverse()
    times = {m: [] for m in modes}
    peaks = {m: [] for m in modes}
    with torch.cuda.stream(caller):
        model = torch.empty_like(target, requires_grad=True)
        for mode in modes:
            run(mode, target, model, opts.steps, check=True)
        for i in range(opts.rounds):
            k = i % len(modes)
            for mode in modes[k:] + modes[:k]:
                caller.synchronize()
                before = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
                start = perf_counter_ns()
                run(mode, target, model, opts.steps)
                caller.synchronize()
                times[mode].append((perf_counter_ns() - start) / (opts.steps * 1e6))
                peaks[mode].append(torch.cuda.max_memory_allocated(device) - before)
    for mode in modes:
        copies = opts.steps if mode in ("step", "stage") else 1
        print(
            f"{mode:6} {median(times[mode]):.4f} ms/step, target copies {copies * target.nbytes} B/group, "
            f"model snapshots {opts.steps * model.nbytes} B/group, Torch peak delta {median(peaks[mode]):.0f} B"
        )


if __name__ == "__main__":
    main()
