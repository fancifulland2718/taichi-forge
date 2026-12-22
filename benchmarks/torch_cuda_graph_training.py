"""Train a Torch regressor while a Forge Graph still reads the saved minibatch.

The graph produces labels *after* Torch forward. Compare ordered reuse,
separate and combined backward handoffs, and two early overwrite policies.
Every path performs two writes and one label pass per step. One exact
diagnostic per group survives until the end of the group. Only the untimed
negative control is unsafe. Use --compare-owners to alternate between
Torch-owned and Forge-owned storage on the same graphs and worker stream.
Use --compare-bindings to keep both Torch allocations and their imports
fixed while alternating raw dictionaries and published Graph bindings.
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


def _prepare_group(inputs, labels, bindings, graphs, steps, worker, modes, name, *, raw=False):
    x, y = bindings
    writer, reader, sampled = graphs

    def prepare_frame(graph, args):
        return args if raw else graph.bind(args)

    data, overwrite = (prepare_frame(writer, {"x": x, "bias": b}) for b in (0.25, -0.5))
    plain, diagnostic = (prepare_frame(g, {"x": x, "y": y}) for g in (reader, sampled))
    batch, width = labels.shape
    if name and not raw:
        frames = (data, overwrite, plain, diagnostic)
        qualified = sum(frame.fast_path_qualified for frame in frames)
        reasons = sorted({reason for frame in frames for reason in frame.statistics()["volatile_reasons"]})
        print(f"{name} binding fast path {qualified}/{len(frames)}, blockers {reasons}")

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

    return group


def exercise(inputs, labels, bindings, graphs, steps, groups, *, compare_owners=False, compare_bindings=False):
    worker = torch.cuda.Stream()
    modes = ("ordered", "separate", "protected", "clone", "snapshot")
    runs = {}
    if compare_bindings:
        # Keep the dictionaries too. This measures replay, excluding both
        # Python mapping construction and initial binding publication.
        runs["raw"] = _prepare_group(inputs, labels, bindings, graphs, steps, worker, modes, "raw", raw=True)
        runs["bound"] = _prepare_group(inputs, labels, bindings, graphs, steps, worker, modes, "bound")
    else:
        name = "torch" if compare_owners else ""
        runs[name] = _prepare_group(inputs, labels, bindings, graphs, steps, worker, modes, name)
    if compare_owners:
        # Allocate here only when the caller is free to choose the producer.
        # Do not copy existing Torch data or change providers on export failure.
        arrays = tuple(ti.ndarray(ti.f32, tuple(t.shape)) for t in (inputs, labels))
        views = tuple(ti.interop.torch_cuda_view(a) for a in arrays)
        runs["forge"] = _prepare_group(*views, arrays, graphs, steps, worker, modes, "forge")

    names = tuple(runs)
    timings = {(name, mode): [] for name in names for mode in modes}
    for mode in modes:
        for run in runs.values():
            run(mode)
    for index in range(groups):
        split = index % len(modes)
        order = modes[split:] + modes[:split]
        if (index // len(modes)) % 2:
            order = order[::-1]
        name_order = names if index % 2 == 0 else names[::-1]
        for mode in order:
            for name in name_order:
                timings[name, mode].append(runs[name](mode))
    for (name, mode), samples in timings.items():
        prefix = f"{name} " if name else ""
        print(f"{prefix}{mode} median {median(samples):.2f} us/step, range {min(samples):.2f} to {max(samples):.2f}")
    if len(runs) == 2:
        first, second = runs
        label = "bound minus raw" if compare_bindings else "Forge minus Torch"
        for mode in modes:
            deltas = [b - a for a, b in zip(timings[first, mode], timings[second, mode], strict=True)]
            print(f"{mode} paired median ({label}) {median(deltas):+.2f} us/step")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--groups", type=int, default=30)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-owners", action="store_true", help="pair each group with Forge-owned buffers")
    comparison.add_argument("--compare-bindings", action="store_true", help="pair raw and bound Torch imports")
    args = parser.parse_args()
    if min(args.steps, args.groups) < 1:
        parser.error("steps and groups must be positive")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    inputs = torch.empty((256, 16), device="cuda", dtype=torch.float32)
    labels = torch.empty_like(inputs)
    with ti.interop.from_dlpack(inputs) as x, ti.interop.from_dlpack(labels) as y:
        writer, reader, sampled = build_graphs()
        try:
            exercise(
                inputs,
                labels,
                (x, y),
                (writer, reader, sampled),
                args.steps,
                args.groups,
                compare_owners=args.compare_owners,
                compare_bindings=args.compare_bindings,
            )
        finally:
            for graph in (writer, reader, sampled):
                graph.close()


if __name__ == "__main__":
    main()
