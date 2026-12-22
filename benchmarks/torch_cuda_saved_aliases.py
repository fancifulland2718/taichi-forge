"""Compare lifetimes of foreign stiffness views saved by a Torch energy.

Forge assembles two rows and consumes the gradient. One row is needed
until backward. The other can be overwritten immediately if the producer
knows which one it is. The checked path probes availability by byte range.
"""

import argparse
from contextlib import nullcontext
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def assemble(bank: ti.types.ndarray(ti.f32, 2)):
    for i, j in bank:
        bank[i, j] = 1.0 + i


@ti.kernel
def recycle(row: ti.types.ndarray(ti.f32, 1)):
    for i in row:
        row[i] = -3.0


@ti.kernel
def integrate(x: ti.types.ndarray(ti.f32, 1), force: ti.types.ndarray(ti.f32, 1)):
    for i in x:
        x[i] -= force[i] / 32.0


def external_energy(x, bank, phase, stride):
    return energy(x, bank[phase, ::stride])


def energy(x, row):
    stiffness = torch.from_dlpack(row)
    return 0.5 * (stiffness * x.square()).sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=65536)
    parser.add_argument("--stride", type=int, default=1, choices=(1, 2))
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument(
        "--reuse-first", action="store_true", help="also compare deciding to recycle row zero after forward"
    )
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if min(args.size, args.steps, args.rounds) < 1:
        parser.error("positive size, steps and rounds required")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    owner = torch.cuda.default_stream()
    worker = torch.cuda.Stream()
    ready, forward, done = torch.cuda.Event(), torch.cuda.Event(), torch.cuda.Event()
    modes = ["fixed", "whole", "manual", "observed", "copy"]
    if args.reuse_first:
        modes += ["known", "late"]
    if args.reverse:
        modes.reverse()

    def step(mode, pipe, phase, before):
        launch = pipe.launch_batch if pipe else ti.interop.launch_torch_batch
        launch([(assemble, (bank,))])
        x = current.detach().requires_grad_()
        copied = 0
        if pipe is None:
            worker.wait_event(owner.record_event(ready))
            with torch.cuda.stream(worker):
                try:
                    loss = external_energy(x, bank, phase, args.stride)
                    worker.record_event(forward)
                    (grad,) = torch.autograd.grad(loss, x)
                    grad.record_stream(owner)
                finally:
                    worker.record_event(done)
            owner.wait_event(forward)
            launch([(recycle, (bank[1 - phase],))])
            owner.wait_event(done)
        else:
            snapshot = (bank,) if mode == "copy" else ()
            if mode == "known":
                snapshot = (bank[0],)
            with torch.cuda.stream(worker), pipe.access(reads=(bank, x)):
                with ti.interop.torch_cuda_saved_group(protect=True, snapshot=snapshot) as group:
                    if mode == "manual":
                        with group.workspace(bank[phase, :: args.stride]) as (row,):
                            loss = energy(x, row)
                    else:
                        with group.workspace(bank) if mode == "whole" else nullcontext((bank,)) as (inputs,):
                            loss = external_energy(x, inputs, phase, args.stride)
                copied = group.snapshot_bytes
            if mode == "late":
                # The new request arrives only after the module has saved
                # its selection. The caller need not know which row it chose.
                with torch.cuda.stream(worker):
                    copied = pipe.snapshot_saved([group], before_writing=(bank[0],))
            late = []
            for row in bank.unbind():
                if pipe.write_status(row) == "protected":
                    late.append(row)
                else:
                    launch([(recycle, (row,))])
            if before is not None:
                if mode in ("known", "late"):
                    assert len(late) == phase and pipe.write_status(bank[0]) != "protected"
                else:
                    assert len(late) == {"whole": 2, "manual": 1, "observed": 1, "copy": 0}[mode]
            with torch.cuda.stream(worker), group.consume(pipeline=pipe):
                (grad,) = torch.autograd.grad(loss, x)
                pipe.publish(grad)
            for row in late:
                launch([(recycle, (row,))])
        if pipe is None:
            launch([(recycle, (bank[phase],))])
        launch([(integrate, (state, grad))])
        if before is not None:
            torch.testing.assert_close(grad, before * (1 + phase))
        return copied

    def run(mode, check=False):
        current.copy_(initial)
        owner.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        copied = 0
        start = perf_counter_ns()
        with ti.interop.torch_cuda_pipeline(allow_strided=True) if mode != "fixed" else nullcontext() as pipe:
            for i in range(args.steps):
                copied += step(mode, pipe, i % 2, current.clone() if check else None)
        owner.synchronize()
        duration = (perf_counter_ns() - start) / (args.steps * 1e6)
        peak = torch.cuda.max_memory_allocated() - baseline
        torch.testing.assert_close(current, expected, rtol=1e-5, atol=1e-6)
        snapshots = {"known": (args.steps + 1) // 2, "late": (args.steps + 1) // 2, "copy": args.steps}
        assert copied == initial.nbytes * snapshots.get(mode, 0)
        return duration, peak, copied

    with torch.cuda.stream(owner):
        initial = torch.linspace(-1, 1, args.size, device="cuda")
        state = ti.ndarray(ti.f32, args.size)
        current = ti.interop.torch_cuda_view(state)
        bank = torch.empty((2, args.size * args.stride), device="cuda")
        expected = initial
        for i in range(args.steps):
            expected = expected * (1 - (1 + i % 2) / 32)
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
                "peak B", median(r[1] for r in rows), "snapshot B", rows[0][2],
            )


if __name__ == "__main__":
    main()
