"""Two masses per nonlinear spring. Alternate the orientation of the extension.

Forge produces the cotangent and advances the masses. Torch differentiates
the extension. In the tested Torch subtraction one gradient borrows the
cotangent, the other is fresh. A second stream also reads the first gradient.
With --queued the diagnostic is submitted after the next cotangent is
written (except for the final drain). Use --lag N for longer queues.
The direct control reads immediately.
"""

import argparse
from collections import deque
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


def choose_slot(pipe, views, *, prefer_ordered):
    # A pending access can be ordered by the next checked batch. An
    # unsubmitted reader cannot. Keep the first pending slot as fallback.
    fallback = None
    for index, view in enumerate(views):
        status = pipe.write_status(view)
        if status == "ordered":
            return index
        if status == "pending" and fallback is None:
            if not prefer_ordered:
                return index
            fallback = index
    return fallback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--springs", type=int, default=65536)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--delay", type=int, default=0, help="extra device cycles before the second reader")
    queue = parser.add_mutually_exclusive_group()
    queue.add_argument("--queued", action="store_true", help="submit diagnostics one step late")
    queue.add_argument("--lag", type=int, help="submit diagnostics N steps late, with N >= 2")
    args = parser.parse_args()
    if args.steps < 2 or args.springs < 1 or args.delay < 0:
        parser.error("use at least two steps, a positive spring count and a nonnegative delay")
    if args.lag is not None and not 2 <= args.lag < args.steps:
        parser.error("use a lag of at least two and less than the step count")
    lag = args.lag or int(args.queued)
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    default, worker, monitor = torch.cuda.default_stream(), torch.cuda.Stream(), torch.cuda.Stream()
    state = tuple(ti.ndarray(ti.f32, args.springs) for _ in range(4))
    a, b, va, vb = map(ti.interop.torch_cuda_view, state)
    a.requires_grad_()
    b.requires_grad_()
    # A fixed ring needs lag + 1 slots. Alternating borrowed and fresh
    # gradients leave at most ceil(lag / 2) slots protected before a write.
    ring_size = max(2, lag + 1)
    pool_size = (lag + 1) // 2 + 1
    slots = [ti.ndarray(ti.f32, args.springs) for _ in range(ring_size)]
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
        queued = lag > 0 and mode != "direct"
        reserve_later = queued and (args.lag is not None or mode in ("late", "rotate"))
        pending = deque()
        pool = views[:pool_size - 1] if mode == "limited" else views[:pool_size]
        early = 0
        release_after = [-1] * pool_size if args.lag and mode == "manual" else None
        with ti.interop.torch_cuda_pipeline() as pipe:
            for i, sample in enumerate(samples):
                reverse = i % 2
                index = i % ring_size if mode == "rotate" else 0
                if release_after is not None:
                    index = next(j for j, last in enumerate(release_after) if last < i)
                    if not reverse:
                        release_after[index] = i + lag
                elif mode in ("tracked", "select", "limited"):
                    index = choose_slot(pipe, pool, prefer_ordered=mode != "tracked")
                    while index is None:
                        # Only this diagnostic allows early submission. Leave
                        # other results queued, including fresh gradients.
                        task = next((job for job in pending if job[1].overlaps(*pool)), None)
                        if mode != "limited" or task is None:
                            raise RuntimeError("No eligible reader can release a slot")
                        pending.remove(task)
                        observe(pipe, task[1], task[2])
                        early += 1
                        index = choose_slot(pipe, pool, prefer_ordered=True)
                slot, cotangent = slots[index], views[index]
                with torch.cuda.stream(worker), ti.interop.torch_cuda_saved_values() as saves:
                    extension = pipe.apply(torch.sub, b, a) if reverse else pipe.apply(torch.sub, a, b)
                pipe.launch_batch([(tension, (extension.detach(), slot))])
                if pending and pending[0][0] <= i:
                    _, reader, dest = pending.popleft()
                    observe(pipe, reader, dest)
                with torch.cuda.stream(worker), saves.consume(pipeline=pipe, reads=(slot,)):
                    grads = torch.autograd.grad(extension, (a, b), grad_outputs=cotangent)
                    if check:
                        # The manual baselines require this operator-specific fact.
                        assert grads[reverse].data_ptr() == cotangent.data_ptr()
                        assert grads[1 - reverse].data_ptr() != cotangent.data_ptr()
                    if reserve_later:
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
                if reserve_later:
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
                    pending.append((i + lag, diagnostic, sample))
                else:
                    observe(pipe, diagnostic, sample)
            for _, reader, dest in pending:
                observe(pipe, reader, dest)
        default.synchronize()
        if check and mode == "limited":
            print(f"limited uses {len(pool)} slots and submits {early} diagnostics early")

    def validate():
        for actual, expected in zip((a, b, va, vb, stats), reference):
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    modes = ("direct", "manual", "clone", "mixed", "snapshot", "rotate")
    if args.queued:
        modes = ("direct", "manual", "snapshot", "late", "rotate")
    elif args.lag:
        modes = ("direct", "manual", "tracked", "select", "late", "rotate", "limited")
        print(f"{lag} steps late, slots: direct/late 1, manual/tracked/select {pool_size}, rotate {ring_size}")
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
        if (lag and mode == "late") or (args.queued and mode == "manual"):
            copied = ((args.steps + 1) // 2) * views[0].nbytes / args.steps
        print(f"{mode:8s} {median(times[mode]):.4f} ms/step, {copied} explicit B/step")


if __name__ == "__main__":
    main()
