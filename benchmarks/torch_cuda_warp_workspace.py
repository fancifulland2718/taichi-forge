"""Measure stream-bound scratch reuse with a retained history of losses.

Warp supplies a custom forward and two reverse passes. Forge consumes
both gradients. Run with an initialized CUDA installation of NVIDIA Warp
and PyTorch. This pool is restricted to one size and one live stream.
"""

import argparse
from statistics import median
from time import perf_counter_ns
from weakref import finalize

import torch
import warp as wp

import taichi_forge as ti


@wp.kernel
def square(x: wp.array(dtype=wp.float32), y: wp.array(dtype=wp.float32), slope: wp.array(dtype=wp.float32)):
    i = wp.tid()
    y[i] = x[i] * x[i]
    slope[i] = 2.0 * x[i]


@wp.kernel
def reverse(slope: wp.array(dtype=wp.float32), scale: wp.array(dtype=wp.float32), dx: wp.array(dtype=wp.float32)):
    i = wp.tid()
    dx[i] = slope[i] * scale[0]


@ti.kernel
def combine(a: ti.types.ndarray(ti.f32, 1), b: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f32, 1)):
    for i in out:
        out[i] = a[i] + b[i]


def array(tensor):
    return wp.from_torch(tensor, requires_grad=False)


class Lease:
    def __init__(self, pool, x, stream):
        self.stream = stream
        self.slope = pool.pop() if pool else torch.empty_like(x)
        # Return to this stream only. No host wait or cross-stream reuse.
        finalize(self, pool.append, self.slope)


class Loss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, pool, managed):
        with ti.interop.torch_cuda_warp_stream() as stream:
            lease = Lease(pool, x, stream)
            y = torch.empty_like(x)
            wp.launch(square, dim=x.numel(), inputs=[array(x), array(y), array(lease.slope)])
            ctx.managed = managed
            if managed:
                ctx.state = ti.interop.torch_cuda_save_workspace(ctx, lease, x)
            else:
                ctx.state = lease
                ctx.save_for_backward(x)
            return y.sum()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, scale):
        if ctx.managed:
            lease, (x,) = ctx.state.unpack(ctx)
        else:
            lease, (x,) = ctx.state, ctx.saved_tensors
        with ti.interop.torch_cuda_warp_stream(expected=lease.stream):
            dx = torch.empty_like(x)
            wp.launch(reverse, dim=x.numel(), inputs=[array(lease.slope), array(scale.reshape(1)), array(dx)])
        return dx, None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if not 2 <= args.steps <= 128:
        parser.error("use 2 to 128 steps")
    wp.init()
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    device = ti.interop.torch_cuda_device()
    if torch.cuda.current_device() != device.index:
        raise RuntimeError(f"Run on the Forge CUDA device {device}")
    caller = torch.cuda.Stream(device=device)
    ambient = wp.Stream(device=wp.device_from_torch(device))
    n = 65536
    output = ti.ndarray(ti.f32, n)

    def run(mode):
        pool, losses = [], []
        caller.synchronize()
        start = perf_counter_ns()
        for i in range(args.steps):
            x = torch.full((n,), float(i % 8 + 1), device=device, dtype=torch.float32, requires_grad=True)
            loss = Loss.apply(x, pool, mode == "saved")
            (a,) = torch.autograd.grad(loss, x, retain_graph=True)
            assert not pool
            (b,) = torch.autograd.grad(loss, x)
            losses.append(loss.detach() if mode == "detached" else loss)
            del loss
            ti.interop.launch_torch_batch([(combine, (a, b, output))])
        caller.synchronize()
        elapsed = (perf_counter_ns() - start) / 1e6 / args.steps
        assert wp.get_stream(device=str(device)) is ambient
        assert torch.stack(losses).tolist() == [n * (i % 8 + 1) ** 2 for i in range(args.steps)]
        assert ti.interop.torch_cuda_view(output).eq(4 * ((args.steps - 1) % 8 + 1)).all()
        losses.clear()
        assert len(pool) == (args.steps if mode == "context" else 1)
        return elapsed, len(pool) * n * 4

    modes = ["context", "detached", "saved"]
    if args.reverse:
        modes.reverse()
    with torch.cuda.stream(caller), wp.ScopedStream(ambient, sync_enter=False):
        samples = {mode: [] for mode in modes}
        for mode in modes:
            run(mode)
        for i in range(9):
            offset = i % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                samples[mode].append(run(mode))
        for mode, rows in samples.items():
            elapsed, scratch = map(median, zip(*rows))
            print(mode, f"{elapsed:.4f} ms/step, {scratch} bytes of slope storage")


if __name__ == "__main__":
    main()
