"""Forge-driven periodic deblurring with a Torch FFT and its adjoint.

Forge owns the iterate and residual. Off the default stream, Torch alternates
between two workers.
The default and fixed controls know every access and the final backward.
The order route just replaces the events. The access routes also guard saves.
Compare an explicit stride in the update kernel with input packing for
the noncompact real gradient often produced by the complex FFT backward.
"""

import argparse
from contextlib import contextmanager
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def subtract(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    out: ti.types.ndarray(ti.f32, 1),
    stage: ti.template(),
    stride: ti.i32,
):
    for i in out:
        if ti.static(stage == "residual"):
            out[i] = a[i] - b[i]
        else:
            out[i] = a[i] - 0.5 * b[i * stride]


def blur(x, response):
    return torch.fft.irfft(torch.fft.rfft(x) * response, n=x.numel())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=65536)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    n = args.size
    if min(args.steps, args.rounds) < 1 or n < 2:
        parser.error("use at least two samples and positive steps and rounds")

    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    default = torch.cuda.default_stream()
    workers = torch.cuda.Stream(), torch.cuda.Stream()
    ready, done = torch.cuda.Event(), torch.cuda.Event()
    state, residual = ti.ndarray(ti.f32, n), ti.ndarray(ti.f32, n)
    x = ti.interop.torch_cuda_view(state).requires_grad_()
    seed = ti.interop.torch_cuda_view(residual)
    original = (torch.arange(n, device="cuda") % 61).float() / 61
    response = torch.linspace(1, 0.1, n // 2 + 1, device="cuda")
    target = blur(original, response)
    spectrum = torch.fft.rfft(original)
    # In frequency space the real symmetric blur multiplies by H. Each
    # gradient step multiplies the error by 1 - H**2 / 2, starting at x = 0.
    decay = 1 - 0.5 * response.square()

    def reference(step):
        return torch.fft.irfft(spectrum * (1 - decay.pow(step)), n=n)

    @contextmanager
    def fixed(stream):
        stream.wait_event(default.record_event(ready))
        try:
            with torch.cuda.stream(stream):
                yield
        finally:
            default.wait_event(stream.record_event(done))

    def run(mode, check=False):
        pack = mode.endswith("_pack")
        copied = 0
        for j in range(args.steps):
            worker = workers[j % 2]
            if mode == "default":
                pred = blur(x, response)
            elif mode.startswith("fixed"):
                with fixed(worker):
                    pred = blur(x, response)
            elif mode == "order":
                with torch.cuda.stream(worker), ti.interop.torch_cuda_access(x, response):
                    pred = blur(x, response)
            else:
                with torch.cuda.stream(worker), ti.interop.torch_cuda_access(reads=(x, response)):
                    with ti.interop.torch_cuda_saved_group(protect=True) as saves:
                        pred = blur(x, response)

            launch = ti.interop.launch_torch_batch
            launch([(subtract, (pred.detach(), target, residual, "residual", 1))])
            if mode == "default":
                (grad,) = torch.autograd.grad(pred, x, seed)
            elif mode.startswith("fixed"):
                with fixed(worker):
                    (grad,) = torch.autograd.grad(pred, x, seed)
            elif mode == "order":
                with torch.cuda.stream(worker), ti.interop.torch_cuda_access(seed):
                    (grad,) = torch.autograd.grad(pred, x, seed)
            else:
                with torch.cuda.stream(worker), saves.consume(reads=(seed,)):
                    (grad,) = torch.autograd.grad(pred, x, seed)

            # Release the completed graph before switching streams so that
            # the leaf accumulator is not inherited from the previous worker.
            del pred
            if check:
                expected_grad = 2 * (reference(j) - reference(j + 1))
                torch.testing.assert_close(grad, expected_grad, atol=2e-5, rtol=2e-5)
            stride = grad.stride(0)
            if check and j == 0 and not grad.is_contiguous():
                try:
                    launch([(subtract, (state, grad, state, "update", 1))])
                except BufferError as exc:
                    if "compact" not in str(exc):
                        raise
                else:
                    raise AssertionError("strict borrow accepted a noncompact gradient")
            if pack:
                size = launch([(subtract, (state, grad, state, "update", 1))], pack_inputs=True)
                if check:
                    assert size == (0 if grad.is_contiguous() else grad.nbytes)
                copied += size
            else:
                # Only for a known one-dimensional result. Preserve its offset,
                # stop at its last element and never read the gaps in the kernel.
                span = grad.as_strided((1 + (n - 1) * stride,), (1,))
                launch([(subtract, (state, span, state, "update", stride))])
                del span
            del grad
            if check:
                torch.testing.assert_close(x, reference(j + 1), atol=2e-5, rtol=2e-5)
        default.synchronize()
        return stride, copied

    def reset():
        x.detach().zero_()
        default.synchronize()

    modes = ("default", "fixed", "order", "access", "fixed_pack", "access_pack")
    if args.reverse:
        modes = modes[::-1]
    expected = reference(args.steps)
    costs = {}
    for mode in modes:
        reset()
        costs[mode] = run(mode, check=True)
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
            assert cost == costs[mode]
            torch.testing.assert_close(x, expected, atol=2e-5, rtol=2e-5)
    drift = torch.cuda.memory_allocated() - base, torch.cuda.memory_reserved() - reserved
    print("Torch drift (active, reserved) B", *drift)
    for mode in modes:
        baseline = "fixed_pack" if mode.endswith("_pack") else "fixed"
        diffs = [a - b for a, b in zip(times[mode], times[baseline])]
        stride, copied = costs[mode]
        print(
            f"{mode:12s} {median(times[mode]):.4f} ms/step, paired vs {baseline} {median(diffs):+.4f}, "
            f"stride {stride}, packed {copied} B/run, Torch peak +{median(peaks[mode]):.0f} B"
        )


if __name__ == "__main__":
    main()
