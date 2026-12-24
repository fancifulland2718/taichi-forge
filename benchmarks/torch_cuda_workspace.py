"""Compare ownership of an auxiliary matrix in a CUDA quadratic energy.

Forge assembles 2x2 transforms, Torch evaluates 1/2 ||A x||^2 and Forge
updates x with the gradient. The custom backward saves A x through Torch
and retains A in a separate workspace. An independent writer needs the
first matrix slot on every step, even when the second slot is in use.
"""

import argparse
from contextlib import contextmanager, nullcontext
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def assemble(a: ti.types.ndarray(ti.f32, 3), shear: ti.f32):
    for i in range(a.shape[0]):
        a[i, 0, 0] = 1.0
        a[i, 0, 1] = shear
        a[i, 1, 0] = 0.0
        a[i, 1, 1] = 1.5


@ti.kernel
def update(x: ti.types.ndarray(ti.f32, 2), grad: ti.types.ndarray(ti.f32, 2)):
    for i, j in x:
        x[i, j] -= grad[i, j] / 32.0


class Energy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, matrix):
        z = torch.bmm(matrix, x.unsqueeze(-1))
        ctx.save_for_backward(z)
        ctx.matrix = matrix.detach()
        return z.square().sum() * 0.5

    @staticmethod
    def backward(ctx, dy):
        (z,) = ctx.saved_tensors
        return torch.bmm(ctx.matrix.transpose(1, 2), z).squeeze(-1) * dy, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=65536)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.size < 1 or args.steps < 2 or args.rounds < 1:
        parser.error("use positive size and rounds and at least two steps")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    default, worker = torch.cuda.default_stream(), torch.cuda.Stream()
    ready, done = torch.cuda.Event(), torch.cuda.Event()
    state = ti.ndarray(ti.f32, (args.size, 2))
    slots = [ti.ndarray(ti.f32, (args.size, 2, 2)) for _ in range(2)]
    views = list(map(ti.interop.torch_cuda_view, slots))
    x = ti.interop.torch_cuda_view(state).requires_grad_()
    initial = (torch.arange(2 * args.size, device="cuda") % 37).float().view(-1, 2) / 32
    shears = [0.5 if i % 3 else -0.25 for i in range(args.steps)]
    launch = ti.interop.launch_torch_batch
    overwrite = [(assemble, (slots[0], 3.0))]

    def derivative(value, shear):
        a, b = value.unbind(1)
        u = a + shear * b
        return torch.stack((u, shear * u + 2.25 * b), dim=1)

    expected = initial
    for shear in shears:
        expected = expected - derivative(expected, shear) / 32

    @contextmanager
    def events():
        worker.wait_event(default.record_event(ready))
        try:
            yield
        finally:
            default.wait_event(worker.record_event(done))

    def reset():
        x.detach().copy_(initial)
        default.synchronize()

    def run(mode, check=False):
        fixed = mode == "fixed"
        late = mode == "late"
        declare = mode in ("workspace", "late")
        copied = 0
        for i, shear in enumerate(shears):
            k = i % 2
            launch([(assemble, (slots[k], shear))])
            matrix = views[k]
            selection = (views[0],) if mode in ("workspace", "builtin", "unsafe") else ()
            with torch.cuda.stream(worker):
                with events() if fixed else ti.interop.torch_cuda_access(x, matrix):
                    scope = nullcontext() if fixed else ti.interop.torch_cuda_saved_group(
                        protect=True, snapshot=selection
                    )
                    with scope as saves:
                        if mode == "builtin":
                            loss = torch.bmm(matrix, x.unsqueeze(-1)).square().sum() * 0.5
                        elif declare:
                            with saves.workspace(matrix) as (operand,):
                                loss = Energy.apply(x, operand)
                        else:
                            # The fixed controls know exactly which slot is used.
                            clone = mode == "always" or (mode in ("fixed", "manual") and k == 0)
                            operand = matrix.clone() if clone else matrix
                            if clone:
                                copied += matrix.nbytes
                            loss = Energy.apply(x, operand)
                            if mode == "manual":
                                hold = ti.interop.defer_torch_cuda_read(operand)
                    if not fixed:
                        copied += saves.snapshot_bytes + saves.workspace_snapshot_bytes
            if check and declare:
                try:
                    launch([(assemble, (operand, 3.0))])
                except RuntimeError as exc:
                    if "saved for backward" not in str(exc):
                        raise
                else:
                    raise AssertionError("workspace lost protection")
            if not late:
                launch(overwrite)
            with torch.cuda.stream(worker):
                reads = (hold,) if mode == "manual" else ()
                with events() if fixed else saves.consume(reads=reads):
                    (grad,) = torch.autograd.grad(loss, x)
            if late:
                launch(overwrite)
            if check:
                truth = derivative(x.detach(), shear)
                if mode == "unsafe":
                    return (grad - truth).abs().max().item()
                torch.testing.assert_close(grad, truth, atol=2e-5, rtol=2e-5)
            launch([(update, (state, grad))])
            if mode != "builtin":
                del operand
            del loss, grad
        default.synchronize()
        return copied

    reset()
    error = run("unsafe", check=True)
    assert error > 0
    print("Max gradient error with hook snapshot alone", error)
    modes = ("fixed", "late", "manual", "always", "workspace", "builtin")
    if args.reverse:
        modes = modes[::-1]
    copies = {}
    for mode in modes:
        reset()
        copies[mode] = run(mode, check=True)
        if mode != "builtin":
            count = 0 if mode == "late" else args.steps if mode == "always" else (args.steps + 1) // 2
            assert copies[mode] == count * views[0].nbytes
        torch.testing.assert_close(x, expected, atol=2e-5, rtol=2e-5)
    times = {m: [] for m in modes}
    peaks = {m: [] for m in modes}
    base = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    for trial in range(args.rounds):
        k = trial % len(modes)
        order = modes[k:] + modes[:k]
        if trial // len(modes) % 2:
            order = order[::-1]
        for mode in order:
            reset()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter_ns()
            cost = run(mode)
            times[mode].append((perf_counter_ns() - start) / args.steps / 1e6)
            peaks[mode].append(torch.cuda.max_memory_allocated() - base)
            assert cost == copies[mode]
            torch.testing.assert_close(x, expected, atol=2e-5, rtol=2e-5)
    print("Torch drift B", torch.cuda.memory_allocated() - base, torch.cuda.memory_reserved() - reserved)
    for mode in modes:
        diffs = [a - b for a, b in zip(times[mode], times["manual"])]
        print(
            f"{mode:10s} {median(times[mode]):.4f} ms/step, paired vs manual {median(diffs):+.4f}, "
            f"copies {copies[mode]} B/run, Torch peak +{median(peaks[mode]):.0f} B"
        )


if __name__ == "__main__":
    main()
