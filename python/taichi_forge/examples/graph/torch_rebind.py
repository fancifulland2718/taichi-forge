"""Reuse the same CUDA control declaration after a cold rebuild.

Run with python -m taichi_forge.examples.graph.torch_rebind.
"""

import numpy as np
import torch

import taichi_forge as ti


def policy(obs, cmd):
    torch.mul(obs.q, -2.0, out=cmd.force)
    cmd.force.add_(obs.v, alpha=-0.25)


def run(spec, *, size, layout, graph):
    ti.init(arch=ti.cuda, enable_fallback=False)
    worker = torch.cuda.Stream(device=ti.interop.torch_cuda_device())
    state = ti.types.struct(position=ti.f32, velocity=ti.f32).field(shape=(size, 2), layout=layout)
    force = ti.field(ti.f32, shape=(size, 2))
    total = ti.field(ti.f32, shape=(len(spec.worlds), 2))
    state.position.from_numpy(np.arange(2 * size, dtype=np.float32).reshape(size, 2) / 16)
    state.velocity.fill(0)
    force.fill(0)
    total.fill(0)

    @ti.kernel
    def integrate():
        for i, j in force:
            state.velocity[i, j] += 0.0005 * force[i, j]
            state.position[i, j] += 0.0005 * state.velocity[i, j]

    rows = len(spec.worlds)

    @ti.kernel
    def accumulate(v: ti.types.ndarray(ti.f32, 2)):
        for i in range(rows):
            for j in ti.static(range(2)):
                total[i, j] += v[i, j]

    with spec.bind(
        observations={"v": state.velocity, "q": state.position},
        commands={"force": force},
        graph=graph,
    ) as exchange:
        cycle = exchange.prepare_cycle(policy, worker, integrate, readers=(accumulate,))
        for _ in range(32):
            cycle()
        assert exchange.tick == 128 and exchange.pending == 0

    return state.position.to_numpy(), total.to_numpy()


def main():
    spec = ti.interop.TorchCudaExchangeSpec(
        observations={"q": 2, "v": 2}, commands={"force": 2}, worlds=(5, 1, 3), period=4, delay=2
    )
    initial, sums = run(spec, size=6, layout=ti.Layout.SOA, graph=False)
    ti.reset()
    rebuilt, new_sums = run(spec, size=8, layout=ti.Layout.AOS, graph=True)
    np.testing.assert_array_equal(rebuilt[:6], initial)
    np.testing.assert_array_equal(new_sums, sums)
    original = np.arange(16, dtype=np.float32).reshape(8, 2) / 16
    np.testing.assert_array_equal(rebuilt[[0, 2, 4, 6, 7]], original[[0, 2, 4, 6, 7]])
    assert (sums < 0).all() and (rebuilt[list(spec.worlds)] < original[list(spec.worlds)]).all()
    print(f"Both runs agree after 128 accepted steps in worlds {spec.worlds}")


if __name__ == "__main__":
    main()
