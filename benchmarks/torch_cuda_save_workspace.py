"""Measure native CUDA workspace retention with live outputs after backward.

The ctx baseline keeps every workspace until its graph object dies. The
saved route lets Torch release workspaces with its saved tensors. Both use
a single stream for native scratch and keep the same scalar losses alive.
"""

import argparse
from contextlib import nullcontext
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def forward(x: ti.types.ndarray(ti.f32, 1), slope: ti.types.ndarray(ti.f32, 1), y: ti.types.ndarray(ti.f32, 1)):
    for i in x:
        slope[i] = 2.0 * x[i]
        y[i] = x[i] * x[i]


@ti.kernel
def adjoint(slope: ti.types.ndarray(ti.f32, 1), dy: ti.types.ndarray(ti.f32, 1), dx: ti.types.ndarray(ti.f32, 1)):
    for i in dx:
        dx[i] = slope[i] * dy[i]


class Pool:
    def __init__(self, n):
        self.n = n
        self.idle = []
        self.created = 0

    def acquire(self):
        if not self.idle:
            self.idle.append(ti.ndarray(ti.f32, self.n))
            self.created += 1
        return Lease(self, self.idle.pop())


class Lease:
    def __init__(self, pool, array):
        self.pool = pool
        self.array = array

    def __del__(self):
        # This example always submits scratch reads and reuse to the Forge
        # default stream. A destructor alone cannot order other streams.
        self.pool.idle.append(self.array)


class Square(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, pool, managed):
        lease = pool.acquire()
        ctx.managed = managed
        if managed:
            ctx.state = ti.interop.torch_cuda_save_workspace(ctx, lease, x)
        else:
            ctx.lease = lease
            ctx.save_for_backward(x)
        y = torch.empty_like(x)
        ti.interop.launch_torch_batch([(forward, (x, lease.array, y))])
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        if ctx.managed:
            lease, (x,) = ctx.state.unpack(ctx)
        else:
            lease, (x,) = ctx.lease, ctx.saved_tensors
        dx = torch.empty_like(x)
        ti.interop.launch_torch_batch([(adjoint, (lease.array, dy, dx))])
        return dx, None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--size", type=int, default=65536)
    parser.add_argument("--protect", action="store_true")
    args = parser.parse_args()
    if args.steps < 2 or args.size < 1:
        parser.error("need at least two steps and positive size")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.default_stream())

    def run(pool, managed, steps, check=False):
        losses = []
        for i in range(steps):
            x = torch.full((args.size,), float(i + 1), device="cuda", requires_grad=True)
            dy = torch.ones_like(x)
            with ti.interop.torch_cuda_saved_group(protect=True) if args.protect else nullcontext() as group:
                y = Square.apply(x, pool, managed)
            losses.append(y.sum())
            for retain in (True, False):
                with group.consume() if group else nullcontext():
                    (dx,) = torch.autograd.grad(y, x, dy, retain_graph=retain)
                if check:
                    torch.testing.assert_close(dx, x * 2)
                    if managed:
                        assert len(pool.idle) == int(not retain)
        stream.synchronize()
        return pool.created - len(pool.idle)

    with torch.cuda.stream(stream):
        for managed in (False, True):
            pool = Pool(args.size)
            run(pool, managed, 2, check=True)
            held = run(pool, managed, args.steps)
            assert held == (0 if managed else args.steps)
            samples = []
            for _ in range(7):
                start = perf_counter_ns()
                current = run(pool, managed, args.steps)
                assert current == held
                samples.append((perf_counter_ns() - start) / args.steps / 1e6)
            assert pool.created == len(pool.idle)
            print(
                f"{'saved' if managed else 'ctx'} ms/step={median(samples):.4f} "
                f"held={held} pool_bytes={pool.created * args.size * 4}"
            )


if __name__ == "__main__":
    main()
