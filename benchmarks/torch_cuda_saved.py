"""Differentiate a spectral diffusion step while Forge reuses its CUDA buffer.

Compare hand-ordered and guarded reads, then allow overwrite before
backward using an explicit clone or a targeted saved-value snapshot.
Reported times include submission and group completion on the same stream.
Use --graph for bound JIT submissions. The read-only observer can run while
the tape is live. Direct Graph submissions are outside the staged pipeline.
"""

import argparse
from contextlib import nullcontext
from math import exp
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def publish(field: ti.types.ndarray(ti.f32, 2), scale: ti.f32):
    for i, j in field:
        field[i, j] = scale * ti.sin(6.283185307 * i / field.shape[0]) + ti.cos(12.566370614 * j / field.shape[1])


@ti.kernel
def observe(field: ti.types.ndarray(ti.f32, 2), out: ti.types.ndarray(ti.f32, 2)):
    for i, j in field:
        out[i, j] = field[i, j] * field[i, j]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--graph", action="store_true", help="reuse JIT Graph bindings for publish and observe")
    args = parser.parse_args()
    n = args.size
    if n < 8 or args.steps < 1:
        parser.error("need size >= 8 and steps >= 1")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    worker = torch.cuda.Stream()
    default = torch.cuda.default_stream()
    field = ti.ndarray(ti.f32, (n, n))
    out = ti.ndarray(ti.f32, (n, n))
    view = ti.interop.torch_cuda_view(field)
    observed = ti.interop.torch_cuda_view(out)
    gain = torch.tensor(1.5, device="cuda", requires_grad=True)
    freqs = torch.fft.fftfreq(n, d=1 / n, device="cuda")
    multiplier = torch.exp(-0.1 * (freqs[:, None].square() + freqs[None, : n // 2 + 1].square()))
    modes = ("events", "immediate", "staged", "clone", "snapshot")

    if args.graph:
        modes = ("events", "immediate", "clone", "snapshot")
        arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "field", ti.f32, ndim=2)
        producer = ti.graph.GraphBuilder()
        producer.dispatch(publish, arg, ti.graph.Arg(ti.graph.ArgKind.SCALAR, "scale", ti.f32))
        writer = producer.compile()
        frames = {v: writer.bind({"field": field, "scale": v}) for v in (-1.0, 0.5, 0.75, 1.0, 1.25)}
        consumer = ti.graph.GraphBuilder()
        consumer.dispatch(observe, arg, ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "out", ti.f32, ndim=2))
        reader = consumer.compile()
        observation = reader.bind({"field": field, "out": out})

    def step(mode, scale, *, check=False):
        staged = mode == "staged"
        early = mode in ("clone", "snapshot")
        guard = mode not in ("events", "clone")
        with ti.interop.torch_cuda_pipeline() if staged else nullcontext() as pipe:
            launch = pipe.launch_batch if staged else ti.interop.launch_torch_batch
            if args.graph:
                writer.submit(frames[scale])
            else:
                launch([(publish, (field, scale))])
            if mode == "events":
                worker.wait_stream(default)
                access = nullcontext()
            elif staged:
                access = pipe.access(reads=(view,))
            else:
                access = ti.interop.torch_cuda_access(view)

            with torch.cuda.stream(worker), access:
                # Only multiplication saves a value from the reusable buffer.
                target = (field,) if mode == "snapshot" else ()
                with ti.interop.torch_cuda_saved_values(snapshot=target) if guard else nullcontext() as saves:
                    source = gain * (view.clone() if mode == "clone" else view)
                spectrum = torch.fft.rfft2(source)
                diffused = torch.fft.irfft2(spectrum * multiplier, s=(n, n))
                loss = diffused.square().mean()
            if args.graph:
                reader.submit(observation)
                if early:
                    writer.submit(frames[-1.0])
                elif check and guard:
                    try:
                        writer.submit(frames[-1.0])
                    except RuntimeError as exc:
                        if "saved for backward" not in str(exc):
                            raise
                    else:
                        raise AssertionError("Graph overwrote a live backward input")
            elif early:
                launch([(observe, (field, out)), (publish, (field, -1.0))])

            with torch.cuda.stream(worker):
                with saves.consume(pipeline=pipe) if guard else nullcontext():
                    (grad,) = torch.autograd.grad(loss, gain)
            if not early:
                if not args.graph:
                    launch([(observe, (field, out))])
                if mode == "events":
                    default.wait_stream(worker)
                if args.graph:
                    writer.submit(frames[-1.0])
                else:
                    launch([(publish, (field, -1.0))])
            elif mode == "clone":
                default.wait_stream(worker)
            copied = saves.snapshot_bytes if guard else (view.nbytes if early else 0)
            return loss.detach(), grad, copied

    # The two orthogonal modes have squared wave numbers 1 and 4.
    for mode in modes:
        for scale in (0.5, 1.25):
            loss, grad, copied = step(mode, scale, check=True)
            energy = (scale**2 * exp(-0.2) + exp(-0.8)) / 2
            torch.testing.assert_close(loss, gain.square() * energy)
            torch.testing.assert_close(grad, 2 * gain * energy)
            torch.testing.assert_close(observed.mean(), gain.new_tensor((scale**2 + 1) / 2))
            assert copied == (view.nbytes if mode in ("clone", "snapshot") else 0)
        print(f"{mode} saved-value copy {copied} bytes/step")

    samples = {mode: [] for mode in modes}
    default.synchronize()
    for j in range(4 * len(modes)):
        start = j % len(modes)
        order = modes[start:] + modes[:start]
        if (j // len(modes)) % 2:
            order = order[::-1]
        for mode in order:
            t = perf_counter_ns()
            for i in range(args.steps):
                step(mode, 0.5 + (i % 4) / 4)
            default.synchronize()
            samples[mode].append((perf_counter_ns() - t) / 1000 / args.steps)
    for mode in modes:
        print(f"{mode} {median(samples[mode]):.2f} us/step")


if __name__ == "__main__":
    main()
