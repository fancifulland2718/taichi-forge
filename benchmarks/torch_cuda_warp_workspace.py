"""Measure stream-bound scratch reuse with a retained history of losses.

Warp supplies a custom forward and two reverse passes. Forge consumes
both gradients. Run with an initialized CUDA installation of NVIDIA Warp
and PyTorch. Each pool is restricted to one size and one live stream.
With --workers, compare passing the live stream through the call stack
with looking it up at the point of use. Keep both worker streams alive.
With --worker-saves, compare collecting a shared forward and two worker
losses together with passing separate records to both reverse passes.
"""

import argparse
from contextlib import nullcontext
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


def acquire(pools, x, stream):
    if stream is None:
        stream = ti.interop.current_torch_cuda_warp_stream(x.device)
    return Lease(pools[stream.cuda_stream or 0], x, stream)


class Loss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, pools, managed, query):
        with ti.interop.torch_cuda_warp_stream(x.device) as stream:
            lease = acquire(pools, x, None if query else stream)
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
        return dx, None, None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--workers", action="store_true", help="use two stream-specific pools and joint backward")
    parser.add_argument("--worker-saves", action="store_true", help="compare split and joined worker saves")
    args = parser.parse_args()
    if args.worker_saves:
        args.workers = True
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

    streams = [torch.cuda.Stream(device=device) for _ in range(2)] if args.workers else [caller]

    def run(mode):
        pools = {s.cuda_stream: [] for s in streams}
        losses = []

        joined = mode in ("joined", "nested")
        lookup = args.worker_saves or mode == "lookup"
        managed = lookup or mode == "saved"

        def evaluate(x):
            if mode in ("manual", "nested"):
                with ti.interop.torch_cuda_saved_values() as local:
                    if mode == "manual":
                        records.append(local)
                    return Loss.apply(x, pools, managed, lookup)
            return Loss.apply(x, pools, managed, lookup)

        def dispatch(shared, group=None):
            with ti.interop.torch_cuda_workers(saves=group) as workers:
                terms = [workers.apply(s, evaluate, shared) for s in streams]
            return terms[0] + terms[1]

        caller.synchronize()
        start = perf_counter_ns()
        for i in range(args.steps):
            x = torch.full((n,), float(i % 8 + 1), device=device, dtype=torch.float32, requires_grad=True)
            if args.workers:
                records = []
                if args.worker_saves:
                    with ti.interop.torch_cuda_saved_group(protect=True) as saves:
                        shared = x.square()
                        if joined:
                            loss = dispatch(shared, saves)
                    if not joined:
                        with ti.interop.torch_cuda_saved_values() if mode == "split" else nullcontext() as outer:
                            if outer is not None:
                                records.append(outer)
                            loss = dispatch(shared)
                    assert saves.saved_count + sum(record.saved_count for record in records) == 3
                else:
                    # Join gradients on the caller before they reach the leaf.
                    with ti.interop.torch_cuda_saved_values() as saves:
                        loss = dispatch(x.view_as(x))
                with saves.consume(also=records):
                    (a,) = torch.autograd.grad(loss, x, retain_graph=True)
                assert not any(pools.values())
                with saves.consume(also=records):
                    (b,) = torch.autograd.grad(loss, x)
            else:
                loss = evaluate(x)
                (a,) = torch.autograd.grad(loss, x, retain_graph=True)
                assert not any(pools.values())
                (b,) = torch.autograd.grad(loss, x)
            losses.append(loss.detach() if mode == "detached" else loss)
            del loss
            ti.interop.launch_torch_batch([(combine, (a, b, output))])
        caller.synchronize()
        elapsed = (perf_counter_ns() - start) / 1e6 / args.steps
        assert wp.get_stream(device=str(device)) is ambient
        power = 4 if args.worker_saves else 2
        assert torch.stack(losses).tolist() == [len(streams) * n * (i % 8 + 1) ** power for i in range(args.steps)]
        expected = 2 * len(streams) * power * ((args.steps - 1) % 8 + 1) ** (power - 1)
        assert ti.interop.torch_cuda_view(output).eq(expected).all()
        losses.clear()
        assert all(len(pool) == (args.steps if mode == "context" else 1) for pool in pools.values())
        return elapsed, sum(map(len, pools.values())) * n * 4

    modes = ["saved", "lookup"] if args.workers else ["context", "detached", "saved"]
    if args.worker_saves:
        modes = ["split", "joined", "manual", "nested"]
    if args.reverse:
        modes.reverse()
    with torch.cuda.stream(caller), wp.ScopedStream(ambient, sync_enter=False):
        samples = {mode: [] for mode in modes}
        for mode in modes:
            run(mode)
        for i in range(12 if args.workers else 9):
            offset = i % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                samples[mode].append(run(mode))
        for mode, rows in samples.items():
            elapsed, scratch = map(median, zip(*rows))
            print(mode, f"{elapsed:.4f} ms/step, {scratch} bytes of slope storage")


if __name__ == "__main__":
    main()
