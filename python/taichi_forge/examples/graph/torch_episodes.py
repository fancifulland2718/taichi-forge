"""Use a host timeout to reset two worlds while a CUDA command is in flight.

Run with python -m taichi_forge.examples.graph.torch_episodes.
"""

import numpy as np
import torch

import taichi_forge as ti


def main():
    ti.init(arch=ti.cuda, enable_fallback=False)
    worker = torch.cuda.Stream(device=ti.interop.torch_cuda_device())
    position = ti.field(ti.f32, shape=(6, 1))
    position.fill(0.5)
    velocity = ti.ndarray(ti.f32, (6, 1))
    actuator = ti.interop.torch_cuda_view(velocity)
    actuator.zero_()
    applied = []

    @ti.kernel
    def integrate(v: ti.types.ndarray(ti.f32, 2)):
        for i in range(6):
            position[i, 0] += 0.0005 * v[i, 0]

    @ti.kernel
    def restart(i: ti.i32, v: ti.types.ndarray(ti.f32, 2)):
        position[i, 0] = 0.25
        v[i, 0] = 0.0

    def reset(worlds):
        for world in worlds:
            restart(world, velocity)

    def policy(state, out):
        torch.neg(state.q, out=out.speed)

    def apply(worlds, command):
        # The actuator owns its limits. Only live rows arrive, in world order.
        for row, world in enumerate(worlds):
            torch.clamp(command.speed[row], -0.4, 0.4, out=actuator[world])
        applied.append((exchange.tick, worlds))

    with ti.interop.TorchCudaExchange(
        observations={"q": (position, 1)},
        commands={"speed": 1},
        apply=apply,
        worlds=(4, 1, 3),
        period=4,
        delay=2,
    ) as exchange:
        control = exchange.controller(policy, worker)
        # A host-side episode timeout, reported once after one accepted step.
        timeout = np.array([False, True, True, False, False, False])
        while exchange.tick < 8:
            if exchange.due:
                control()
            exchange.advance(lambda: integrate(velocity))
            if exchange.tick == 1:
                exchange.reset_worlds(timeout, reset)

        assert exchange.generation == (0, 1, 0)
        assert applied == [(2, (4, 3)), (6, (4, 1, 3))]
        # Rows 0 and 2 of the first command were compacted on the device.
        assert exchange.copy_bytes == 8 and exchange.pending == 0

    q = position.to_numpy()[:, 0]
    np.testing.assert_allclose(q, [0.5, 0.24975, 0.25, 0.4988, 0.4988, 0.5], atol=1e-6)
    print(f"steps={exchange.tick}, applied={applied}, positions={q}")


if __name__ == "__main__":
    main()
