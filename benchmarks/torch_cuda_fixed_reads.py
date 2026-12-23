"""Time two overlapping workspaces sharing one constant CUDA operand.

Both forwards read the same weight. Consume the second graph before the
first and repeat the first backward. All modes check the same gradients.
Only the copy mode allocates a private weight for each live workspace.
"""

import argparse
from contextlib import nullcontext
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import torch

import taichi_forge as ti


@ti.kernel
def adjoint(
    x: ti.types.ndarray(ti.f32, 1),
    weight: ti.types.ndarray(ti.f32, 1),
    dy: ti.types.ndarray(ti.f32, 1),
    dx: ti.types.ndarray(ti.f32, 1),
):
    for i in dx:
        dx[i] = 2.0 * x[i] * weight[i] * dy[i]


def differentiate(plan, saved, dy):
    (x,) = saved
    dx = torch.empty_like(x)
    ti.interop.launch_torch_batch([(adjoint, (x.detach(), plan.weight, dy, dx))])
    return dx


class WeightedSquare(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, mode):
        plan = SimpleNamespace(weight=weight.clone() if mode == "copy" else weight.detach())
        fixed = (plan.weight,) if mode in ("fixed", "plain") else ()
        ctx.state = ti.interop.torch_cuda_save_workspace(ctx, plan, x, fixed_reads=fixed, prepare_backward=True)
        return x.square() * plan.weight

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        return ctx.state.call(ctx, differentiate, dy), None, None


def step(mode, x, weight, dy, check=False):
    def evaluate():
        with ti.interop.torch_cuda_saved_group(protect=True) if mode != "plain" else nullcontext() as group:
            with group.workspace(weight) if mode == "outer" else nullcontext((weight,)) as args:
                return WeightedSquare.apply(x, args[0], mode), group

    a, b = evaluate(), evaluate()
    for (y, group), retain in ((b, False), (a, True), (a, False)):
        with group.consume() if group is not None else nullcontext():
            (dx,) = torch.autograd.grad(y, x, dy, retain_graph=retain)
        if check:
            torch.testing.assert_close(dx, 2 * x * weight * dy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--size", type=int, default=65536)
    parser.add_argument("--rounds", type=int, default=12)
    args = parser.parse_args()
    if args.size < 1 or args.rounds < 1:
        parser.error("size and rounds must be positive")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    device = ti.interop.torch_cuda_device()
    if args.native:
        weight = ti.interop.torch_cuda_view(ti.ndarray(ti.f32, args.size))
    else:
        weight = torch.empty(args.size, device=device)
    weight.fill_(3)
    caller = torch.cuda.Stream(device=device)
    caller.wait_stream(torch.cuda.default_stream(device))
    modes = ["copy", "outer", "fixed", "plain"]
    if args.reverse:
        modes.reverse()
    times = {m: [] for m in modes}
    peaks = {m: [] for m in modes}
    with torch.cuda.stream(caller):
        x = torch.linspace(1, 2, args.size, device=device, requires_grad=True)
        dy = torch.linspace(0.25, 1.75, args.size, device=device)
        for mode in modes:
            step(mode, x, weight, dy, check=True)
        for i in range(args.rounds):
            k = i % len(modes)
            for mode in modes[k:] + modes[:k]:
                caller.synchronize()
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter_ns()
                for _ in range(8):
                    step(mode, x, weight, dy)
                caller.synchronize()
                times[mode].append((perf_counter_ns() - start) / 8e6)
                peaks[mode].append(torch.cuda.max_memory_allocated() - before)

    for mode in modes:
        copied = 2 * weight.nbytes if mode == "copy" else 0
        print(
            f"{mode:5} {median(times[mode]):.4f} ms/step, weight copies {copied} B/step, "
            f"Torch peak delta {median(peaks[mode]):.0f} B"
        )


if __name__ == "__main__":
    main()
