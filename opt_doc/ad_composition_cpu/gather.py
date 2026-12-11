"""Gather velocities at fixed sample indices, then form a weighted observation."""

import json

import numpy as np
import taichi_forge as ti


def probe():
    ti.init(arch=ti.cpu, enable_fallback=False, offline_cache=False, cpu_max_num_threads=1)
    velocity = ti.ndarray(ti.f32, 3, needs_grad=True)
    sampled = ti.ndarray(ti.f32, 3, needs_grad=True)
    indices = ti.ndarray(ti.i32, 3)
    saved_indices = ti.ndarray(ti.i32, 3)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    weights = (2.0, -1.0, 3.0)
    original = np.array([0, 0, 2], dtype=np.int32)
    next_step = np.array([1, 1, 0], dtype=np.int32)
    values = np.array([0.5, 1.25, -2.0], dtype=np.float32)
    velocity.from_numpy(values)
    vector = ti.types.ndarray(ndim=1)

    @ti.kernel
    def gather(x: vector, index: vector, y: vector):
        for i in range(3):
            y[i] = x[index[i]]

    @ti.kernel
    def observe(y: vector):
        for i in ti.static(range(3)):
            loss[None] += weights[i] * y[i]

    def native(index):
        ti.algorithms.experimental_gather(velocity, index, sampled, method="cpu_native")

    @ti.ad.grad_replaced
    def custom_kernel(index):
        gather(velocity, index, sampled)

    @ti.ad.grad_replaced
    def custom_native(index):
        native(index)

    # Both boundaries claim exactly the same complete VJP.
    @ti.ad.grad_for(custom_kernel)
    def kernel_vjp(index):
        gather.grad(velocity, index, sampled)

    @ti.ad.grad_for(custom_native)
    def native_vjp(index):
        gather.grad(velocity, index, sampled)

    expected = np.bincount(original, weights, minlength=3)
    stale = np.bincount(next_step, weights, minlength=3)
    results = {}
    for label, forward, save, overwrite, observed in (
        ("kernel", lambda index: gather(velocity, index, sampled), False, False, expected),
        ("native", native, False, False, expected),
        ("custom_kernel", custom_kernel, False, False, expected),
        ("custom_native", custom_native, False, False, 2 * expected),
        ("reused_indices", native, False, True, stale),
        ("saved_indices", native, True, True, expected),
    ):
        indices.from_numpy(original)
        velocity.grad.fill(0)
        sampled.grad.fill(0)
        if save:
            saved_indices.copy_from(indices)
        with ti.ad.Tape(loss) as tape:
            forward(saved_indices if save else indices)
            observe(sampled)
            # Record the differentiable prefix separately from the host-side update.
            prefix = [getattr(call, "op_name", type(call).__name__) for call, _ in tape.calls]
            if overwrite:
                indices.from_numpy(next_step)
        grad = velocity.grad.to_numpy()
        np.testing.assert_array_equal(loss[None], np.dot(values[original], weights))
        np.testing.assert_array_equal(grad, observed)
        results[label] = dict(loss=loss[None], dx=grad.tolist(), tape_prefix=prefix)
    return dict(expected=expected.tolist(), observations=results)


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2))
