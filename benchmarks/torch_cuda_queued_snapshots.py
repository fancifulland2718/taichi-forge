"""Compare two delayed readers when the upstream slot is needed again.

Forge integrates nonlinear springs after Torch differentiates alternating
orientations. The first gradient alternately borrows a slot or owns storage.
Queue its norm and maximum separately. Their lags vary in bursts. Compare
a known schedule, a large pool, early copies, manual queue replacement and
late snapshots in a small pool. Direct consumes both values immediately.
"""

import argparse
from statistics import median
from time import perf_counter_ns

import torch
from torch_cuda_deferred_results import advance, tension

import taichi_forge as ti


def replace_readers(pipe, jobs, slot):
    # This application knows that all matching jobs hold the same view
    # from one step. It owns both queues and can replace their handles.
    matches = [i for i, (_, reader, _, _) in enumerate(jobs) if reader.overlaps(slot)]
    first = ti.interop.defer_torch_cuda_read(jobs[matches[0]][1], snapshot=(slot,), pipeline=pipe)
    for j, i in enumerate(matches):
        due, old, dest, op = jobs[i]
        jobs[i] = (due, first if not j else ti.interop.defer_torch_cuda_read(first), dest, op)
        old.close()
    return first.snapshot_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--springs", type=int, default=65536)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--delay", type=int, default=0, help="extra device cycles per diagnostic")
    args = parser.parse_args()
    if args.steps < 8 or args.springs < 1 or args.delay < 0:
        parser.error("use at least eight steps, positive spring count and nonnegative delay")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    default = torch.cuda.default_stream()
    worker, norm_stream, max_stream = (torch.cuda.Stream() for _ in range(3))
    state = tuple(ti.ndarray(ti.f32, args.springs) for _ in range(4))
    a, b, va, vb = map(ti.interop.torch_cuda_view, state)
    a.requires_grad_()
    b.requires_grad_()
    slots = [ti.ndarray(ti.f32, args.springs) for _ in range(5)]
    views = list(map(ti.interop.torch_cuda_view, slots))
    samples = torch.empty((2, args.steps), device="cuda")
    norms, maxima = (row.unbind() for row in samples)
    initial = (torch.arange(args.springs, device="cuda") % 31).float() / 32
    x, y = initial, -initial
    u, v = torch.zeros_like(x), torch.zeros_like(y)
    reference = []
    for _ in range(args.steps):
        d = x - y
        force = 2 * d + 0.5 * d.pow(3)
        reference.append(torch.stack((torch.linalg.vector_norm(force), torch.amax(force))))
        u, v = 0.99 * u - force / 64, 0.99 * v + force / 64
        x, y = x + u / 64, y + v / 64
    expected = (x, y, u, v, torch.stack(reference, dim=1))

    def reset():
        a.detach().copy_(initial)
        b.detach().copy_(-initial)
        va.zero_()
        vb.zero_()
        samples.fill_(float("nan"))
        default.synchronize()

    def validate():
        for result, ref in zip((a, b, va, vb, samples), expected):
            torch.testing.assert_close(result, ref, rtol=2e-5, atol=2e-5)

    def observe(pipe, jobs, step, known):
        for i in range(len(jobs) - 1, -1, -1):
            due, value, dest, op = jobs[i]
            if due > step:
                continue
            stream = max_stream if op is torch.amax else norm_stream
            with torch.cuda.stream(stream), pipe.access(reads=(value,), writes=(dest,)) as resolved:
                if args.delay:
                    torch.cuda._sleep(args.delay)
                op(value if known else resolved[0], out=dest)
            jobs.pop(i)

    def run(mode, check=False):
        jobs = []
        copied = 0
        known = mode in ("direct", "fixed")
        pool = views[:sizes[mode]]
        with ti.interop.torch_cuda_pipeline() as pipe:
            for i in range(args.steps):
                reverse = i % 2
                if mode == "fixed":
                    # Even steps borrow for at most seven steps. Odd steps
                    # produce a fresh first gradient and reuse the fifth slot.
                    k = 4 if reverse else (i // 2) % 4
                elif mode in ("direct", "eager"):
                    k = 0
                else:
                    k = next((j for j, view in enumerate(pool) if pipe.write_status(view) != "protected"), None)
                    if k is None:
                        k = 0
                        if mode == "manual":
                            copied += replace_readers(pipe, jobs, pool[k])
                        elif mode == "late":
                            copied += pipe.snapshot_reads([job[1] for job in jobs], before_writing=(pool[k],))
                        else:
                            raise AssertionError("large pool exhausted")
                with torch.cuda.stream(worker), ti.interop.torch_cuda_saved_values() as saves:
                    delta = pipe.apply(torch.sub, b, a) if reverse else pipe.apply(torch.sub, a, b)
                pipe.launch_batch([(tension, (delta.detach(), slots[k]))])
                with torch.cuda.stream(worker), saves.consume(pipeline=pipe, reads=(slots[k],)):
                    grads = torch.autograd.grad(delta, (a, b), grad_outputs=pool[k])
                    if check:
                        assert grads[reverse].data_ptr() == pool[k].data_ptr()
                    if known:
                        pipe.publish(grads[1 - reverse])
                        ga, gb = grads
                        first = second = ga
                    elif mode == "eager":
                        ga, gb = pipe.defer_results(*grads)
                    else:
                        ga, gb, first, second = pipe.defer_results(*grads, grads[0], grads[0])
                if mode == "eager":
                    first = ti.interop.defer_torch_cuda_read(ga, snapshot=(pool[k],), pipeline=pipe)
                    copied += first.snapshot_bytes
                    second = ti.interop.defer_torch_cuda_read(first)
                pipe.launch_batch([(advance, (*state, ga, gb))])
                lags = (3, 7) if i % 8 < 3 else (0, 1)
                if mode == "direct":
                    lags = (0, 0)
                jobs.append((i + lags[0], first, norms[i], torch.linalg.vector_norm))
                jobs.append((i + lags[1], second, maxima[i], torch.amax))
                observe(pipe, jobs, i, known)
            observe(pipe, jobs, args.steps + 7, known)
        default.synchronize()
        return copied

    sizes = {"direct": 1, "fixed": 5, "pool": 5, "eager": 1, "manual": 2, "late": 2}
    modes = list(sizes)
    times = {mode: [] for mode in modes}
    costs = {}
    for mode in modes:
        reset()
        costs[mode] = run(mode, check=True)
        validate()
    assert costs["late"] == costs["manual"] > 0
    for trial in range(8 * len(modes)):
        start = trial % len(modes)
        order = modes[start:] + modes[:start]
        for mode in order[::-1] if trial // len(modes) % 2 else order:
            reset()
            t = perf_counter_ns()
            copied = run(mode)
            times[mode].append((perf_counter_ns() - t) / args.steps / 1e6)
            assert copied == costs[mode]
            validate()
    for mode in modes:
        paired = [t - baseline for t, baseline in zip(times[mode], times["manual"])]
        print(
            f"{mode:8s} {median(times[mode]):.4f} ms/step, paired vs manual {median(paired):+.4f}, "
            f"{sizes[mode]} slots, {costs[mode]} B copied per group"
        )


if __name__ == "__main__":
    main()
