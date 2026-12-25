"""Use two CUDA streams to collect a pair of samples for the next two decisions.

Run with python -m taichi_forge.examples.graph.torch_alternating_feedback.
"""

import numpy as np
import torch

import taichi_forge as ti


def main():
    ti.init(arch=ti.cuda, enable_fallback=False)
    device = ti.interop.torch_cuda_device()
    workers = (torch.cuda.Stream(device=device), torch.cuda.Stream(device=device))
    summary = torch.cuda.Stream(device=device)
    selected = (4, 1)
    speed = ti.field(ti.f32, (6, 1))
    force = ti.field(ti.f32, (6, 1))
    speed.fill(0)
    force.fill(0)
    feedback = torch.zeros((len(selected), 1), device=device)
    samples = torch.empty((2, len(selected), 1), device=device)
    period = 4

    @ti.kernel
    def step():
        for world in range(6):
            speed[world, 0] += force[world, 0]

    def policy(obs, command):
        torch.add(feedback, 1, out=command.force)

    def observe(obs, tick, generation):
        # Each worker writes its own row. Only the reduction combines them.
        samples[(tick // period) % 2].copy_(obs.speed)

    def average(obs, tick, generation):
        torch.add(samples[0], samples[1], out=feedback)
        feedback.mul_(0.5)

    with ti.interop.TorchCudaExchange(
        observations={"speed": (speed, 1)},
        commands={"force": (force, 1)},
        worlds=selected,
        period=period,
        delay=2,
    ) as exchange:
        cycles = [
            exchange.prepare_cycle(
                policy, worker, step, readers=((worker, observe),), after_readers=(summary, average), summary_every=2
            )
            for worker in workers
        ]
        for i in range(4):
            cycle = cycles[i % 2]
            while not cycle():
                # Retry the same step before switching workers.
                pass
        assert exchange.tick == 16 and exchange.pending == 0

    # Sampled speeds are 0, 2, 6, 12. Forces 1, 1, 2, 2 apply at ticks 2, 6, 10, 14.
    result = speed.to_numpy()[:, 0]
    np.testing.assert_array_equal(result, [0, 20, 0, 0, 20, 0])
    np.testing.assert_array_equal(feedback.cpu().numpy(), 9)
    print(f"steps={exchange.tick}, speeds={result}, feedback={feedback[0, 0].item()}")


if __name__ == "__main__":
    main()
