"""Independent Torch policy over selected rows of an in-place CUDA simulation.

Run with python -m taichi_forge.examples.graph.torch_control.
The demonstration uses a unit-mass joint with no contact.
"""

import numpy as np
import torch

import taichi_forge as ti


def main():
    ti.init(arch=ti.cuda, enable_fallback=False)
    device = ti.interop.torch_cuda_device()
    worker = torch.cuda.Stream(device=device)
    monitor = torch.cuda.Stream(device=device)
    joints = ti.types.struct(qpos=ti.f32, qvel=ti.f32).field(shape=(64, 2), layout=ti.Layout.SOA)
    force = ti.field(ti.f32, shape=(64, 2))
    selected = tuple(range(63, -1, -2))

    @ti.kernel
    def physics():
        for i, j in force:
            joints.qvel[i, j] += 0.0005 * force[i, j]
            joints.qpos[i, j] += 0.0005 * joints.qvel[i, j]

    def policy(state, out):
        # Use only the current stream. Fill the whole group or raise.
        torch.mul(state.qpos, -3.0, out=out.force)
        out.force.add_(state.qvel, alpha=-0.5).clamp_(-1.0, 1.0)

    def observe(state, tick, generation):
        energy.addcmul_(state.qvel, state.qvel)

    energy = torch.empty((len(selected), 2), device=device)
    for delay in (0, 2):
        energy.zero_()
        joints.qpos.fill(0.25)
        joints.qvel.fill(0)
        force.fill(0)
        with ti.interop.TorchCudaExchange(
            observations={"qpos": (joints.qpos, 2), "qvel": (joints.qvel, 2)},
            commands={"force": (force, 2)},
            worlds=selected,
            period=4,
            delay=delay,
        ) as exchange:
            cycle = exchange.prepare_cycle(policy, worker, physics, readers=((monitor, observe),))
            for _ in range(32):
                cycle()
            assert exchange.pending == 0 and exchange.tick == 128
        # Closing the exchange also drains the independent monitor.
        assert torch.isfinite(energy).all() and (energy > 0).all()
        positions = joints.qpos.to_numpy()
        np.testing.assert_array_equal(positions[::2], 0.25)
        assert np.all(positions[1::2] < 0.25)
        print(f"delay={delay}, steps={exchange.tick}, qpos={positions[1, 0]:.8f}")


if __name__ == "__main__":
    main()
