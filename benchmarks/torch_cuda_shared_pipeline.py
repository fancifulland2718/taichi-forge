"""Compare CUDA handoffs in a variable-ratio spring simulation.

Forge sets the lever ratio and tension, Torch differentiates extension,
and Forge updates both masses. A third submitter observes the gradient
two steps late. Only the direct control submits the diagnostic immediately.
Fixed controls rely on the exact alias rule and slot schedule. Use
--per-step to compare a new backward scope per step with long-lived scopes.
Use --ground to add a spring from the second mass to ground. Its force
shares a padded array with the coupling force. The first gradient then
borrows just the second row of a noncompact cotangent.
"""

import argparse
from contextlib import nullcontext
from statistics import median
from time import perf_counter_ns

import torch
from torch_cuda_deferred_results import advance, tension

import taichi_forge as ti


@ti.kernel
def set_ratio(ratio: ti.types.ndarray(ti.f32, 1), scale: ti.f32):
    for i in ratio:
        ratio[i] = scale


def extension(a, b, ratio):
    return a - b * ratio


def grounded_extension(a, b, ratio):
    return torch.stack((b, a - b * ratio))


@ti.kernel
def grounded_tension(delta: ti.types.ndarray(ti.f32, 2), out: ti.types.ndarray(ti.f32, 2)):
    for row, i in delta:
        d = delta[row, i]
        out[row, i] = d * (2.0 + 0.5 * d * d)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--springs", type=int, default=65536)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--delay", type=int, default=0, help="extra cycles on the diagnostic stream")
    parser.add_argument("--delay-every", type=int, default=1, help="apply the delay every N samples, starting at zero")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--ground", action="store_true", help="compare split gradients from padded force rows")
    variants.add_argument("--per-step", action="store_true", help="compare linked returns with a four-slot ring")
    args = parser.parse_args()
    if args.steps < 4 or args.springs < 1 or args.delay < 0:
        parser.error("use at least four steps, positive spring count and nonnegative delay")

    if args.delay_every < 1:
        parser.error("use a positive delay interval")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    default, worker, monitor = torch.cuda.default_stream(), torch.cuda.Stream(), torch.cuda.Stream()
    state = tuple(ti.ndarray(ti.f32, args.springs) for _ in range(4))
    a, b, va, vb = map(ti.interop.torch_cuda_view, state)
    a.requires_grad_()
    b.requires_grad_()
    ratio = ti.ndarray(ti.f32, args.springs)
    lever = ti.interop.torch_cuda_view(ratio)
    ring_size = 4 if args.per_step else 3
    shape = (2, args.springs + 16) if args.ground else args.springs
    slots = [ti.ndarray(ti.f32, shape) for _ in range(ring_size)]
    views = list(map(ti.interop.torch_cuda_view, slots))
    if args.ground:
        views = [view[:, : args.springs] for view in views]
    borrowed = [view[1] for view in views] if args.ground else views
    inputs = views if args.ground else slots
    measure = grounded_extension if args.ground else extension
    forces = grounded_tension if args.ground else tension
    stats = torch.empty(args.steps, device="cuda")
    samples = stats.unbind()
    scales = [1.0 - (i % 4) / 16 for i in range(args.steps)]
    initial = (torch.arange(args.springs, device="cuda") % 31).float() / 32
    x, y = initial, -initial
    u, v = torch.zeros_like(x), torch.zeros_like(y)
    norms = []
    for scale in scales:
        delta = x - y * scale
        force = 2 * delta + 0.5 * delta.pow(3)
        norms.append(torch.linalg.vector_norm(force))
        u, v = 0.99 * u - force / 64, 0.99 * v + force * scale / 64
        if args.ground:
            v = v - (2 * y + 0.5 * y.pow(3)) / 64
        x, y = x + u / 64, y + v / 64
    reference = (x, y, u, v, torch.stack(norms))

    def reset():
        a.detach().copy_(initial)
        b.detach().copy_(-initial)
        va.zero_()
        vb.zero_()
        stats.fill_(-1)
        default.synchronize()

    # A specialized control can preallocate events, knowing exactly which
    # streams, slots and aliases will be used. Keep the manual edges explicit.
    ratio_done, extension_done, grad_done = (torch.cuda.Event() for _ in range(3))
    read_done = [torch.cuda.Event() for _ in slots]
    ready = [torch.cuda.Event() for _ in slots]

    def fixed():
        # This control owns the entire schedule, all persistent views and
        # the exact alias rule. The first gradient is a view of the cotangent.
        # Use only fixed streams and a fixed ring. Raw Torch calls
        # rely on this schedule for lifetime and both directions of ordering.
        def sample(index):
            k = index % ring_size
            monitor.wait_event(ready[k])
            with torch.cuda.stream(monitor):
                if args.delay and index % args.delay_every == 0:
                    torch.cuda._sleep(args.delay)
                torch.linalg.vector_norm(borrowed[k], out=samples[index])
            monitor.record_event(read_done[k])

        try:
            for i, scale in enumerate(scales):
                k = i % ring_size
                ti.interop.launch_torch_batch([(set_ratio, (ratio, scale))])
                worker.wait_event(default.record_event(ratio_done))
                with torch.cuda.stream(worker), ti.interop.torch_cuda_saved_group(protect=True):
                    delta = measure(a, b, lever)
                default.wait_event(worker.record_event(extension_done))
                if i >= ring_size:
                    default.wait_event(read_done[k])
                ti.interop.launch_torch_batch([(forces, (delta.detach(), slots[k]))])
                worker.wait_event(default.record_event(ready[k]))
                with torch.cuda.stream(worker):
                    ga, gb = torch.autograd.grad(delta, (a, b), grad_outputs=views[k])
                default.wait_event(worker.record_event(grad_done))
                ti.interop.launch_torch_batch([(advance, (*state, ga, gb))])
                del ga, gb
                if i >= 2:
                    sample(i - 2)
            for i in range(args.steps - 2, args.steps):
                sample(i)
        finally:
            default.wait_stream(worker)
            default.wait_stream(monitor)
        default.synchronize()

    def run(mode, check=False):
        if mode == "fixed":
            return fixed()
        manual = mode == "events"
        short = mode in ("full", "selected", "defer")
        direct = mode == "direct"
        # A known ring guarantees the diagnostic is submitted before slot
        # reuse. Publish only the fresh result, without reserving readers.
        known = direct or mode == "ring"
        pipeline = ti.interop.torch_cuda_pipeline
        pending = []

        def scope(sim):
            if mode in ("shared", "ring"):
                return pipeline(share=sim, allow_strided=args.ground)
            return pipeline() if manual else nullcontext(sim)

        def observe(item):
            index, diagnostic = item
            if manual:
                monitor.wait_event(ready[index % ring_size])
            with torch.cuda.stream(monitor), display.access(reads=(diagnostic,), writes=(samples[index],)) as values:
                if args.delay and index % args.delay_every == 0:
                    torch.cuda._sleep(args.delay)
                torch.linalg.vector_norm(diagnostic if known else values[0], out=samples[index])
            if manual:
                monitor.record_event(read_done[index % ring_size])

        with pipeline(allow_strided=args.ground) as sim, scope(sim) as model, scope(sim) as display:
            for i, scale in enumerate(scales):
                k = 0 if direct else i % ring_size
                sim.launch_batch([(set_ratio, (ratio, scale))])
                if manual:
                    worker.wait_event(default.record_event(ratio_done))
                with torch.cuda.stream(worker), ti.interop.torch_cuda_saved_group(protect=True) as saves:
                    delta = model.apply(measure, a, b, ratio)
                if check:
                    assert saves.snapshot_bytes == 0 and sim.write_status(ratio) == "protected"
                if manual:
                    default.wait_event(worker.record_event(extension_done))
                    if i >= ring_size:
                        default.wait_event(read_done[k])
                sim.launch_batch([(forces, (delta.detach(), slots[k]))])
                if manual:
                    worker.wait_event(default.record_event(ready[k]))
                with pipeline(share=sim, allow_strided=args.ground) if short else nullcontext(model) as backward:
                    with torch.cuda.stream(worker), saves.consume(pipeline=backward, reads=(inputs[k],)):
                        ga, gb = torch.autograd.grad(delta, (a, b), grad_outputs=views[k])
                        if check:
                            assert ga.data_ptr() == borrowed[k].data_ptr()
                        if known:
                            backward.publish(gb)
                            diagnostic = ga
                        elif mode == "split":
                            # Manual reservation requires knowing which result borrows.
                            diagnostic = ti.interop.defer_torch_cuda_read(ga)
                            ga = ti.interop.defer_torch_cuda_read(ga)
                            (gb,) = backward.defer_results(gb)
                        elif mode == "copy":
                            fresh = ga.clone()
                            ga, gb, diagnostic = backward.defer_results(fresh, gb, fresh)
                            del fresh
                        else:
                            ga, gb, diagnostic = backward.defer_results(ga, gb, ga)
                    if mode == "selected":
                        backward.return_only(ga, gb)
                    elif mode == "defer":
                        backward.return_only()
                if manual:
                    default.wait_event(worker.record_event(grad_done))
                sim.launch_batch([(advance, (*state, ga, gb))])
                if check:
                    assert sim.write_status(ratio) != "protected"
                    if args.ground:
                        assert sim.write_status(views[k][0]) != "protected"
                        assert (sim.write_status(borrowed[k]) == "protected") == (not known and mode != "copy")
                del ga, gb
                pending.append((i, diagnostic))
                if direct or len(pending) > 2:
                    observe(pending.pop(0))
            for item in pending:
                observe(item)
        default.synchronize()

    def validate():
        for actual, expected in zip((a, b, va, vb, stats), reference):
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    modes = ("direct", "fixed", "single", "events", "shared", "ring")
    if args.per_step:
        modes = ("fixed", "single", "events", "shared", "full", "selected", "defer")
    if args.ground:
        modes = ("fixed", "ring", "split", "copy", "single", "shared", "selected")
    times = {m: [] for m in modes}
    for mode in modes:
        reset()
        run(mode, check=True)
        validate()
    for trial in range(10 * len(modes)):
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
        baseline = "split" if args.ground else "full" if args.per_step else "events"
        paired = [a - b for a, b in zip(times[mode], times[baseline])]
        print(f"{mode:8s} {median(times[mode]):.4f} ms/step, paired vs {baseline} {median(paired):+.4f} ms/step")


if __name__ == "__main__":
    main()
