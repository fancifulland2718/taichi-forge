"""A periodic spring chain with Torch forces and a Forge semi-implicit update.

An independent stream samples the gradient norm after every other submission.
Compare direct handoff, pipeline exit, manual events, fresh publication and
a preallocated leaf gradient. All modes finish the same group of steps.
"""

import argparse
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def advance(x: ti.types.ndarray(ti.f32, 1), v: ti.types.ndarray(ti.f32, 1), grad: ti.types.ndarray(ti.f32, 1)):
    for i in x:
        velocity = 0.99 * v[i] - grad[i] / 64
        v[i] = velocity
        x[i] += velocity / 64


def energy(x):
    stretch = x - torch.roll(x, 1)
    return 0.5 * stretch.square().sum() + 0.25 * x.square().sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=65536)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--delay", type=int, default=0, help="extra device cycles before each diagnostic")
    args = parser.parse_args()
    if args.particles < 3 or args.steps < 2 or args.delay < 0:
        parser.error("use at least three particles and two steps, with a nonnegative delay")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    default, worker, monitor = torch.cuda.default_stream(), torch.cuda.Stream(), torch.cuda.Stream()
    positions = ti.ndarray(ti.f32, args.particles)
    velocities = ti.ndarray(ti.f32, args.particles)
    x = ti.interop.torch_cuda_view(positions).requires_grad_()
    v = ti.interop.torch_cuda_view(velocities)
    buf = torch.empty_like(x)
    stats = torch.empty(args.steps // 2, device="cuda")
    samples = tuple(stats.unbind())
    initial = (torch.arange(args.particles, device="cuda") % 31).float() / 32
    expected_x, expected_v = initial, torch.zeros_like(v)
    norms = []
    for i in range(args.steps):
        # Analytic gradient of the periodic springs and the restoring force.
        g = 2.5 * expected_x - torch.roll(expected_x, 1) - torch.roll(expected_x, -1)
        expected_v = 0.99 * expected_v - g / 64
        expected_x = expected_x + expected_v / 64
        if i % 2:
            norms.append(torch.linalg.vector_norm(g))
    expected_stats = torch.stack(norms)

    def reset():
        x.detach().copy_(initial)
        v.zero_()
        stats.fill_(-1)
        default.synchronize()

    def observe(grad, index):
        if args.delay:
            torch.cuda._sleep(args.delay)
        torch.linalg.vector_norm(grad, out=samples[index // 2])

    def direct():
        # The caller knows all readers. Hold the owner for the whole run.
        for i in range(args.steps):
            worker.wait_stream(default)
            with torch.cuda.stream(worker):
                (grad,) = torch.autograd.grad(energy(x), x)
                ready = worker.record_event()
            default.wait_event(ready)
            ti.interop.launch_torch_batch([(advance, (positions, velocities, grad))])
            if i % 2:
                monitor.wait_event(ready)
                with torch.cuda.stream(monitor):
                    grad.record_stream(monitor)
                    observe(grad, i)
        default.wait_stream(monitor)

    def exit_each():
        for i in range(args.steps):
            with ti.interop.torch_cuda_pipeline() as pipe, torch.cuda.stream(worker):
                with pipe.access(reads=(x,)), ti.interop.torch_cuda_saved_values() as saves:
                    loss = energy(x)
                with saves.consume(pipeline=pipe):
                    (grad,) = torch.autograd.grad(loss, x)
            ti.interop.launch_torch_batch([(advance, (positions, velocities, grad))])
            if i % 2:
                with torch.cuda.stream(monitor), ti.interop.torch_cuda_access(grad, stats):
                    observe(grad, i)

    def staged(mode):
        with ti.interop.torch_cuda_pipeline() as pipe:
            for i in range(args.steps):
                with torch.cuda.stream(worker):
                    with pipe.access(reads=(x,)), ti.interop.torch_cuda_saved_values() as saves:
                        loss = energy(x)
                    if mode == "buffer":
                        x.grad = buf
                        with saves.consume(pipeline=pipe, writes=(buf,)):
                            buf.zero_()
                            loss.backward()
                            assert x.grad is buf
                            grad = buf
                    else:
                        with saves.consume(pipeline=pipe):
                            (grad,) = torch.autograd.grad(loss, x)
                            if mode == "publish":
                                pipe.publish(grad)
                            else:
                                ready = worker.record_event()
                if mode == "event":
                    default.wait_event(ready)
                pipe.launch_batch([(advance, (positions, velocities, grad))])
                if i % 2:
                    if mode == "event":
                        monitor.wait_event(ready)
                    with torch.cuda.stream(monitor), pipe.access(reads=(grad,), writes=(samples[i // 2],)):
                        observe(grad, i)
        x.grad = None

    modes = ("direct", "exit", "event", "publish", "buffer")

    def run(mode):
        if mode == "direct":
            direct()
        elif mode == "exit":
            exit_each()
        else:
            staged(mode)
        default.synchronize()

    def validate():
        torch.testing.assert_close(x, expected_x, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(v, expected_v, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(stats, expected_stats, atol=2e-5, rtol=2e-5)

    times = {mode: [] for mode in modes}
    for mode in modes:
        reset()
        run(mode)
        validate()
    for trial in range(6 * len(modes)):
        start = trial % len(modes)
        order = modes[start:] + modes[:start]
        if trial // len(modes) % 2:
            order = order[::-1]
        for mode in order:
            reset()
            begin = perf_counter_ns()
            run(mode)
            times[mode].append((perf_counter_ns() - begin) / (args.steps * 1e6))
            validate()
    for mode in modes:
        print(f"{mode:8s} {median(times[mode]):.4f} ms/step")


if __name__ == "__main__":
    main()
