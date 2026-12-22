"""Two masses per nonlinear spring. Alternate the orientation of the extension.

Forge produces the cotangent and advances the masses. Torch differentiates
the extension. In the tested Torch subtraction one gradient borrows the
cotangent, the other is fresh. A second stream also reads the first gradient.
With --queued the diagnostic is submitted after the next cotangent is
written (except for the final drain). The direct control reads immediately.
"""

import argparse
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def tension(extension: ti.types.ndarray(ti.f32, 1), result: ti.types.ndarray(ti.f32, 1)):
    for i in result:
        d = extension[i]
        result[i] = d * (2.0 + 0.5 * d * d)


@ti.kernel
def advance(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    va: ti.types.ndarray(ti.f32, 1),
    vb: ti.types.ndarray(ti.f32, 1),
    ga: ti.types.ndarray(ti.f32, 1),
    gb: ti.types.ndarray(ti.f32, 1),
):
    for i in a:
        va[i] = 0.99 * va[i] - ga[i] / 64
        vb[i] = 0.99 * vb[i] - gb[i] / 64
        a[i] += va[i] / 64
        b[i] += vb[i] / 64


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--springs", type=int, default=65536)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--delay", type=int, default=0, help="extra device cycles before the second reader")
    parser.add_argument("--queued", action="store_true", help="submit diagnostics one step late")
    args = parser.parse_args()
    if args.steps < 2 or args.springs < 1 or args.delay < 0:
        parser.error("use at least two steps, a positive spring count and a nonnegative delay")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    default, worker, monitor = torch.cuda.default_stream(), torch.cuda.Stream(), torch.cuda.Stream()
    state = tuple(ti.ndarray(ti.f32, args.springs) for _ in range(4))
    a, b, va, vb = map(ti.interop.torch_cuda_view, state)
    a.requires_grad_()
    b.requires_grad_()
    slots = [ti.ndarray(ti.f32, args.springs) for _ in range(2)]
    views = list(map(ti.interop.torch_cuda_view, slots))
    stats = torch.empty(args.steps, device="cuda")
    samples = stats.unbind()
    initial = (torch.arange(args.springs, device="cuda") % 31).float() / 32
    x, y = initial, -initial
    u, v = torch.zeros_like(x), torch.zeros_like(y)
    norms = []
    for _ in samples:
        delta = x - y
        force = 2 * delta + 0.5 * delta.pow(3)
        norms.append(torch.linalg.vector_norm(force))
        u, v = 0.99 * u - force / 64, 0.99 * v + force / 64
        x, y = x + u / 64, y + v / 64
    reference = (x, y, u, v, torch.stack(norms))

    def reset():
        a.detach().copy_(initial)
        b.detach().copy_(-initial)
        va.zero_()
        vb.zero_()
        stats.fill_(-1)
        default.synchronize()

    def observe(pipe, diagnostic, sample):
        with torch.cuda.stream(monitor), pipe.access(reads=(diagnostic,), writes=(sample,)) as resolved:
            if args.delay:
                torch.cuda._sleep(args.delay)
            grad = diagnostic if resolved is None else resolved[0]
            torch.linalg.vector_norm(grad, out=sample)

    def run(mode, check=False):
        queued = args.queued and mode != "direct"
        pending = None
        with ti.interop.torch_cuda_pipeline() as pipe:
            for i, sample in enumerate(samples):
                reverse = i % 2
                index = reverse if mode == "rotate" else 0
                slot, cotangent = slots[index], views[index]
                with torch.cuda.stream(worker), ti.interop.torch_cuda_saved_values() as saves:
                    extension = pipe.apply(torch.sub, b, a) if reverse else pipe.apply(torch.sub, a, b)
                pipe.launch_batch([(tension, (extension.detach(), slot))])
                if pending is not None:
                    observe(pipe, *pending)
                    pending = None
                with torch.cuda.stream(worker), saves.consume(pipeline=pipe, reads=(slot,)):
                    grads = torch.autograd.grad(extension, (a, b), grad_outputs=cotangent)
                    if check:
                        # The manual baselines require this operator-specific fact.
                        assert grads[reverse].data_ptr() == cotangent.data_ptr()
                        assert grads[1 - reverse].data_ptr() != cotangent.data_ptr()
                    if queued and mode in ("late", "rotate"):
                        ga, gb = pipe.defer_results(*grads)
                    elif mode in ("mixed", "rotate", "snapshot") or queued:
                        # The queued manual control knows both the reader and
                        # the operator's alias behavior before leaving backward.
                        copy = mode == "snapshot" or (queued and not reverse)
                        extra = grads[0].clone() if copy else grads[0]
                        ga, gb, diagnostic = pipe.defer_results(*grads, extra)
                    else:
                        if mode == "clone":
                            grads = tuple(g.clone() for g in grads)
                            pipe.publish(*grads)
                        else:
                            pipe.publish(grads[1 - reverse])
                        if mode == "direct":
                            ga, gb, diagnostic = (*grads, grads[0])
                        else:
                            ga, gb, diagnostic = map(ti.interop.defer_torch_cuda_read, (*grads, grads[0]))
                if queued and mode in ("late", "rotate"):
                    # Only the scheduler knows which storage will be reused.
                    reuse = (slot,) if mode == "late" else ()
                    diagnostic = ti.interop.defer_torch_cuda_read(ga, snapshot=reuse, pipeline=pipe)
                    if check:
                        expected = cotangent.nbytes if reuse and not reverse else 0
                        assert diagnostic.snapshot_bytes == expected
                pipe.launch_batch([(advance, (*state, ga, gb))])
                if check and mode != "direct":
                    assert ga.closed and gb.closed and not diagnostic.closed
                if queued:
                    pending = diagnostic, sample
                else:
                    observe(pipe, diagnostic, sample)
            if pending is not None:
                observe(pipe, *pending)
        default.synchronize()

    def validate():
        for actual, expected in zip((a, b, va, vb, stats), reference):
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    modes = ("direct", "manual", "clone", "mixed", "snapshot", "rotate")
    if args.queued:
        modes = ("direct", "manual", "snapshot", "late", "rotate")
    times = {m: [] for m in modes}
    for mode in modes:
        reset()
        run(mode, check=True)
        validate()
    for trial in range(8 * len(modes)):
        start = trial % len(modes)
        order = modes[start:] + modes[:start]
        if trial // len(modes) % 2:
            order = order[::-1]
        for mode in order:
            reset()
            start_ns = perf_counter_ns()
            run(mode)
            times[mode].append((perf_counter_ns() - start_ns) / args.steps / 1e6)
            validate()
    for mode in modes:
        copied = {"clone": 2, "snapshot": 1}.get(mode, 0) * views[0].nbytes
        if args.queued and mode in ("manual", "late"):
            copied = ((args.steps + 1) // 2) * views[0].nbytes / args.steps
        print(f"{mode:8s} {median(times[mode]):.4f} ms/step, {copied} explicit B/step")


if __name__ == "__main__":
    main()
