"""Feed one sample's filtered velocity back into the next CUDA policy.

Run with python -m taichi_forge.examples.graph.torch_feedback.
"""

import numpy as np
import torch

import taichi_forge as ti


def main():
    ti.init(arch=ti.cuda, enable_fallback=False)
    device = ti.interop.torch_cuda_device()
    worker = torch.cuda.Stream(device=device)
    monitor = torch.cuda.Stream(device=device)
    selected = (7, 5, 3, 1)
    schedule = {9: (5, 6), 16: (1,), 34: (7,)}
    shape = (8, 2)
    state = ti.types.struct(position=ti.f32, speed=ti.f32).field(shape=shape, layout=ti.Layout.SOA)
    force = ti.field(ti.f32, shape=shape)
    state.position.fill(0.25)
    state.speed.fill(0)
    force.fill(0)
    filtered = torch.zeros((len(selected), 2), device=device)
    previous = (0,) * len(selected)

    @ti.kernel
    def integrate():
        for w, j in force:
            state.speed[w, j] += 0.0005 * force[w, j]
            state.position[w, j] += 0.0005 * state.speed[w, j]

    @ti.kernel
    def reset_one(w: ti.i32):
        for j in range(2):
            state.position[w, j] = 0.125
            state.speed[w, j] = 0
            force[w, j] = 0

    def reset(ids):
        for w in ids:
            reset_one(w)

    def policy(obs, cmd):
        # A reset between samples invalidates just that world's filter.
        if previous != exchange.generation:
            for i, (before, now) in enumerate(zip(previous, exchange.generation)):
                if before != now:
                    filtered[i].zero_()
        torch.mul(obs.qpos, -3.0, out=cmd.force)
        cmd.force.add_(obs.qvel, alpha=-0.25).add_(filtered, alpha=-0.25).clamp_(-1, 1)

    def update_filter(obs, tick, generation):
        nonlocal previous
        # The policy has finished reading the old estimate. Borrow qvel
        # directly and update on the monitor while physics can run.
        filtered.add_(obs.qvel).mul_(0.5)
        previous = generation

    with ti.interop.TorchCudaExchange(
        observations={"qpos": (state.position, 2), "qvel": (state.speed, 2)},
        commands={"force": (force, 2)},
        worlds=selected,
        period=4,
        delay=2,
        reset_at=schedule.get,
        reset=reset,
    ) as exchange:
        cycle = exchange.prepare_cycle(policy, worker, integrate, after_readers=(monitor, update_filter))
        for _ in range(32):
            cycle()
        assert exchange.tick == 128 and exchange.pending == 0
        assert exchange.generation == (1, 1, 0, 1)

    # Validate after draining. No state or filter is read back in the loop.
    positions = state.position.to_numpy()
    np.testing.assert_array_equal(positions[[0, 2, 4]], 0.25)
    np.testing.assert_array_equal(positions[6], 0.125)
    assert np.all(positions[[7, 5, 1]] < 0.125)
    assert np.all(positions[3] < 0.25)
    assert (filtered < 0).all()
    print(f"{exchange.applied} commands, position={positions[7, 0]:.8f}, filtered speed={filtered[0, 0].item():.8f}")


if __name__ == "__main__":
    main()
