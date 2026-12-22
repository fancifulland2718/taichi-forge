"""Train a Torch regressor while a Forge Graph still reads the saved minibatch.

The graph produces labels *after* Torch forward. Compare ordered reuse,
separate and combined backward handoffs, and two early overwrite policies.
Every path performs two writes and one label pass per step. One exact diagnostic per group survives
until the end of the group. Only the untimed negative control is unsafe.
"""

import argparse
from contextlib import nullcontext
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def publish(x: ti.types.ndarray(ti.f32, 2), bias: ti.f32):
    for i, j in x:
        x[i, j] = ti.cast((i * 17 + j * 7) % 63 - 31, ti.f32) / 32.0 + bias


@ti.kernel
def label(x: ti.types.ndarray(ti.f32, 2), y: ti.types.ndarray(ti.f32, 2)):
    for i, j in x:
        y[i, j] = 0.5 * x[i, j] - 0.125


@ti.kernel
def count_positive(x: ti.types.ndarray(ti.f32, 2), count: ti.types.ndarray(ti.i32, 0)):
    count[None] = 0
    for i, j in x:
        if x[i, j] > 0:
            count[None] += 1


def build_graphs():
    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.f32, ndim=2)
    y = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "y", ti.f32, ndim=2)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(publish, x, ti.graph.Arg(ti.graph.ArgKind.SCALAR, "bias", ti.f32))
    writer = builder.compile()

    def reader(sample):
        b = ti.graph.GraphBuilder()
        b.dispatch(label, x, y)
        if sample:
            count = b.private_ndarray("count", ti.i32, ())
            b.dispatch(count_positive, x, count)
            b.observe(count, name="input")
        return b.compile()

    return writer, reader(False), reader(True)


def exercise(inputs, labels, bindings, graphs, steps, groups):
    x, y = bindings
    writer, reader, sampled = graphs
    data, overwrite = (writer.bind({"x": x, "bias": b}) for b in (0.25, -0.5))
    plain, diagnostic = (g.bind({"x": x, "y": y}) for g in (reader, sampled))
    batch, width = labels.shape
    worker = torch.cuda.Stream()
    modes = ("ordered", "separate", "protected", "clone", "snapshot")

    def weights():
        return (torch.eye(width, device="cuda") * 0.125).requires_grad_()

    def update(w, pred, truth):
        loss = (pred - truth).square().mean()
        (grad,) = torch.autograd.grad(loss, w)
        with torch.no_grad():
            w.add_(grad, alpha=-0.1)
        return loss.detach(), grad

    def step(mode, w, sample, *, check=False):
        early = mode in ("clone", "snapshot", "unsafe")
        guarded = mode in ("separate", "protected", "snapshot")
        writer.submit(data)
        with ti.interop.torch_cuda_access(inputs):
            borrow = inputs.clone() if mode == "clone" else inputs
            targets = (inputs,) if mode == "snapshot" else ()
            with ti.interop.torch_cuda_saved_values(snapshot=targets) if guarded else nullcontext() as saves:
                hidden = borrow @ w
            pred = hidden.tanh()
        # A read-only use must remain legal while the same bytes are on tape.
        ticket = sampled.submit(diagnostic) if sample else reader.submit(plain)
        if check:
            ticket.wait()
            if mode == "protected":
                try:
                    writer.submit(overwrite)
                except RuntimeError as exc:
                    if "saved for backward" not in str(exc):
                        raise
                else:
                    raise AssertionError("completed reader allowed a write to the saved batch")
        if early:
            writer.submit(overwrite)
        if mode == "separate":
            with ti.interop.torch_cuda_access(labels), saves.consume():
                loss, grad = update(w, pred, labels)
        else:
            with saves.consume(reads=(labels,)) if saves else ti.interop.torch_cuda_access(labels):
                loss, grad = update(w, pred, labels)
        if not early:
            writer.submit(overwrite)
        if check and saves:
            assert saves.snapshot_bytes == (inputs.nbytes if early else 0)
        return ticket, loss, grad

    i = torch.arange(batch, device="cuda")[:, None]
    j = torch.arange(width, device="cuda")
    expected = ((i * 17 + j * 7) % 63 - 31).float() / 32 + 0.25
    truth = 0.5 * expected - 0.125
    metric = {"input": {"count": int((expected > 0).sum())}}
    oracle = weights()
    reference = []
    for _ in range(16):
        loss, grad = update(oracle, (expected @ oracle).tanh(), truth)
        reference.append((loss, grad, oracle.detach().clone()))
    default = torch.cuda.default_stream()
    for mode in (*modes, "unsafe"):
        w = weights()
        max_error = 0.0
        for index, (loss_ref, grad_ref, params_ref) in enumerate(reference):
            with torch.cuda.stream(worker):
                ticket, loss, grad = step(mode, w, True, check=True)
            assert ticket.observations() == metric
            torch.testing.assert_close(inputs, expected - 0.75)
            torch.testing.assert_close(labels, truth)
            torch.testing.assert_close(loss, loss_ref)
            max_error = max(max_error, float((grad - grad_ref).abs().max()))
            if mode == "unsafe":
                assert max_error > 1e-5
                print(f"negative control at step {index}: same loss, gradient error {max_error:.6g}")
                break
            torch.testing.assert_close(grad, grad_ref)
            torch.testing.assert_close(w, params_ref)
        else:
            copied = inputs.nbytes if mode in ("clone", "snapshot") else 0
            print(f"{mode} max gradient error {max_error:.6g}, copied {copied} B/step")
    print(f"reference loss {float(reference[0][0]):.6g} -> {float(reference[-1][0]):.6g}")

    def group(mode):
        w = weights()
        default.synchronize()
        start = perf_counter_ns()
        with torch.cuda.stream(worker):
            held = step(mode, w, True)[0]
            for _ in range(1, steps):
                step(mode, w, False)
        default.synchronize()
        observed = held.observations()
        elapsed = (perf_counter_ns() - start) / (steps * 1000)
        assert observed == metric
        return elapsed

    timings = {mode: [] for mode in modes}
    for mode in modes:
        group(mode)
    for index in range(groups):
        split = index % len(modes)
        order = modes[split:] + modes[:split]
        if (index // len(modes)) % 2:
            order = order[::-1]
        for mode in order:
            timings[mode].append(group(mode))
    for mode, samples in timings.items():
        print(f"{mode} median {median(samples):.2f} us/step, range {min(samples):.2f} to {max(samples):.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--groups", type=int, default=30)
    args = parser.parse_args()
    if min(args.steps, args.groups) < 1:
        parser.error("steps and groups must be positive")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    inputs = torch.empty((256, 16), device="cuda", dtype=torch.float32)
    labels = torch.empty_like(inputs)
    with ti.interop.from_dlpack(inputs) as x, ti.interop.from_dlpack(labels) as y:
        writer, reader, sampled = build_graphs()
        try:
            exercise(inputs, labels, (x, y), (writer, reader, sampled), args.steps, args.groups)
        finally:
            for graph in (writer, reader, sampled):
                graph.close()


if __name__ == "__main__":
    main()
