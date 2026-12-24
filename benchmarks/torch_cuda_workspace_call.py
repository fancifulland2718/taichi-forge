"""Compare workspace backward with a preemptive copy and late snapshots.

Change the reusable input after forward every fourth step. Manual and
managed use the same saved values and the same checked write. The copy
route prepares a differentiable clone on every step. All three run a
Forge adjoint twice and include caller completion in the group time.
"""

import argparse
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import torch

import taichi_forge as ti


@ti.kernel
def adjoint(
    x: ti.types.ndarray(ti.f32, 1), dy: ti.types.ndarray(ti.f32, 1), dx: ti.types.ndarray(ti.f32, 1), scale: ti.f32
):
    for i in x:
        dx[i] = x[i] * dy[i] * scale


def apply_adjoint(plan, saved, dy):
    (x,) = saved
    dx = torch.empty_like(x)
    ti.interop.launch_torch_batch([(adjoint, (x.detach(), dy, dx, plan.scale))])
    return dx


class Square(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mode):
        ctx.mode = mode
        # This forward runs only Torch. The first Forge kernel can land
        # on a different thread during autograd.
        plan = SimpleNamespace(scale=2.0)
        ctx.state = ti.interop.torch_cuda_save_workspace(ctx, plan, x, prepare_backward=True)
        return x.square()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        if ctx.mode == "manual":
            plan, saved = ctx.state.unpack(ctx)
            dx = ti.interop.torch_cuda_call(lambda: apply_adjoint(plan, saved, dy), reads=(*saved, dy))
        else:
            dx = ctx.state.call(ctx, apply_adjoint, dy)
        return dx, None


def run(mode, buffer, dy, check=False):
    copied = 0
    for i in range(8):
        buffer.fill_(i + 1)
        x = buffer.detach().requires_grad_()
        with ti.interop.torch_cuda_saved_group(protect=True) as group:
            if mode == "copy":
                y = Square.apply(x.clone(), mode)
                copied += x.nbytes
            else:
                y = Square.apply(x, mode)
        if i % 4 == 0:
            if mode != "copy":
                with ti.interop.torch_cuda_pipeline() as pipe:
                    copied += pipe.snapshot_saved([group], before_writing=(buffer,))
            with ti.interop.torch_cuda_access(writes=(buffer,)):
                buffer.zero_()
        for retain in (True, False):
            with group.consume():
                (dx,) = torch.autograd.grad(y, x, dy, retain_graph=retain)
            if check:
                torch.testing.assert_close(dx, dy * (2 * (i + 1)))
    return copied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=65536)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--rounds", type=int, default=12)
    args = parser.parse_args()
    if args.size < 1 or args.rounds < 1:
        parser.error("size and rounds must be positive")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    device = ti.interop.torch_cuda_device()
    if args.native:
        buf = ti.interop.torch_cuda_view(ti.ndarray(ti.f32, args.size))
    else:
        buf = torch.empty(args.size, device=device)
    caller = torch.cuda.Stream(device=device)
    caller.wait_stream(torch.cuda.default_stream(device))
    modes = ["copy", "manual", "managed"]
    if args.reverse:
        modes.reverse()
    samples = {m: [] for m in modes}
    with torch.cuda.stream(caller):
        dy = torch.linspace(0.25, 1.75, args.size, device=device)
        for mode in modes:
            copied = run(mode, buf, dy, check=True)
            assert copied == (8 if mode == "copy" else 2) * buf.nbytes
        for i in range(args.rounds):
            k = i % len(modes)
            for mode in modes[k:] + modes[:k]:
                caller.synchronize()
                start = perf_counter_ns()
                copied = run(mode, buf, dy)
                caller.synchronize()
                samples[mode].append((perf_counter_ns() - start) / 8e6)
                assert copied == (8 if mode == "copy" else 2) * buf.nbytes
    for mode in modes:
        copied = (8 if mode == "copy" else 2) * buf.nbytes
        print(f"{mode:8} {median(samples[mode]):.4f} ms/step, input copies {copied} B/8 steps")


if __name__ == "__main__":
    main()
