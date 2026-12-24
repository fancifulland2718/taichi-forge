"""Measure CUDA storage turnover including publication and Torch consumption.

One producer wrapper advances to its next allocation before the last reader
uses the old values. Compare an explicit detached alias, managed imports
with raw or published Graph arguments, and an ordinary borrowed kernel.
All routes include allocation, forward, backward and stream completion.
Graph routes import once per generation and check all tickets at group end.
The batch route borrows directly without an import or binding.
"""

import argparse
from contextlib import nullcontext
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def advance(x: ti.types.ndarray(ti.f32, 2)):
    for i, j in x:
        x[i, j] = x[i, j] * 0.5 + 0.125


def _graph():
    builder = ti.graph.GraphBuilder()
    builder.dispatch(advance, ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.f32, ndim=2))
    return builder.compile()


def _group(graph, mode, steps, reuse, weights, worker, *, check=False):
    # The caller runs on a non-default stream. Fill the next allocation
    # while the current submission is pending, before creating a new tape.
    tickets = []
    producer = torch.full_like(weights, 1.0, requires_grad=False)
    separate = mode in ("batch", "manual")
    bound = None
    batch = mode == "batch"
    for start in range(0, steps, reuse):
        generation = start // reuse
        alias = producer.detach() if separate else None
        with nullcontext() if batch else ti.interop.from_dlpack(producer) as view:
            if mode == "raw":
                args = {"x": view}
            elif not batch:
                if bound is None:
                    bound = graph.bind({"x": view})
                else:
                    bound.update(x=view)
                args = bound
            expected = float(1 + generation % 3)
            for index in range(reuse):
                if batch:
                    ti.interop.launch_torch_batch([(advance, (alias,))])
                else:
                    tickets.append(graph.submit(args))
                if index + 1 == reuse:
                    producer.set_(torch.full_like(producer, float(1 + (generation + 1) % 3)))
                # launch_torch_batch already returns the dependency to this
                # stream. Graph work needs one access scope for both passes.
                access = nullcontext() if batch else ti.interop.torch_cuda_access(alias if separate else view)
                with access as resolved:
                    values = alias if separate else resolved[0]
                    with ti.interop.torch_cuda_saved_values() as saves:
                        prediction = values * weights
                    loss = prediction.square().mean()
                    (grad,) = torch.autograd.grad(loss, weights)
                    if check:
                        expected = expected * 0.5 + 0.125
                        assert saves.saved_count == 1 and saves.snapshot_bytes == 0
                        torch.testing.assert_close(values, torch.full_like(values, expected))
                        torch.testing.assert_close(grad, weights * (2 * expected**2 / weights.numel()))
    # Each access or borrowed batch returned the dependency to the worker.
    # Observing only the last ticket need not retire earlier native leases.
    worker.synchronize()
    for ticket in tickets:
        if not ticket.done():
            raise RuntimeError("Forge submission still pending after the consumer stream completed")
    return loss.detach(), grad


def run(graph, steps, groups, reuse):
    modes = ("batch", "manual", "raw", "bound")
    worker = torch.cuda.Stream()
    with torch.cuda.stream(worker):
        w = torch.linspace(-1, 1, 4096, device="cuda").reshape(256, 16).requires_grad_()
        for mode in modes:
            _group(graph, mode, steps, reuse, w, worker, check=True)
        samples = {mode: [] for mode in modes}
        for group in range(groups):
            index = group % len(modes)
            order = modes[index:] + modes[:index]
            if (group // len(modes)) % 2:
                order = order[::-1]
            reference = None
            for mode in order:
                worker.synchronize()
                start = perf_counter_ns()
                result = _group(graph, mode, steps, reuse, w, worker)
                samples[mode].append((perf_counter_ns() - start) / (1000 * steps))
                if reference is None:
                    reference = result
                else:
                    torch.testing.assert_close(result, reference)
        for mode in modes:
            paired = [x - y for x, y in zip(samples[mode], samples["manual"], strict=True)]
            print(
                f"{reuse:3} steps/buffer  {mode:6}  {median(samples[mode]):8.2f} us/step  "
                f"paired vs manual {median(paired):+8.2f} us/step"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--groups", type=int, default=16)
    parser.add_argument("--reuse", type=int, nargs="+", default=[1, 4, 32])
    args = parser.parse_args()
    if min(args.groups, args.steps, *args.reuse) <= 0 or any(args.steps % r for r in args.reuse):
        parser.error("use positive values and a step count divisible by each reuse interval")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    graph = _graph()
    try:
        for reuse in args.reuse:
            run(graph, args.steps, args.groups, reuse)
    finally:
        graph.close()


if __name__ == "__main__":
    main()
