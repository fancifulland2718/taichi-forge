"""Drive prepared CUDA physics, then rebind a saved plan after a restart.

Run with python -m taichi_forge.examples.graph.torch_domain.
Requires a matching split runtime with the runtime C API enabled.
"""

from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import taichi_forge as ti


def physics_graph():
    @ti.kernel
    def integrate(q: ti.types.ndarray(ti.f32, 2), v: ti.types.ndarray(ti.f32, 2), force: ti.types.ndarray(ti.f32, 2)):
        for i, j in q:
            v[i, j] += 0.0005 * force[i, j]
            q[i, j] += 0.0005 * v[i, j]

    builder = ti.graph.GraphBuilder()
    builder.dispatch(
        integrate, *(ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.f32, ndim=2) for name in ("q", "v", "force"))
    )
    return builder.compile()


def policy(obs, cmd):
    torch.mul(obs.q, -2.0, out=cmd.force)
    cmd.force.add_(obs.v, alpha=-0.25)


def run(spec, artifact, *, load):
    ti.init(arch=ti.cuda, enable_fallback=False)
    worker = torch.cuda.Stream(device=ti.interop.torch_cuda_device())
    q, v, force = (ti.field(ti.f32, shape=(6, 2)) for _ in range(3))
    q.from_numpy(np.arange(12, dtype=np.float32).reshape(6, 2) / 16)
    v.fill(0)
    force.fill(0)
    fields = dict(q=q, v=v, force=force)
    views = {name: ti.experimental.ndarray_view(field) for name, field in fields.items()}

    with ExitStack() as stack:
        if load:
            runtime = stack.enter_context(ti.aot.borrow_runtime())
            module = stack.enter_context(runtime.load_module(artifact))
            arrays = {k: stack.enter_context(closing(runtime.import_dense_view(view))) for k, view in views.items()}
            domain = stack.enter_context(runtime.execution_domain(capacity=16))
            execution = stack.enter_context(module.prepare_execution("step", arrays, execution_domain=domain))
        else:
            domain = stack.enter_context(ti.graph.execution_domain(capacity=16))
            graph = stack.enter_context(closing(physics_graph()))
            producer = ti.aot.Module()
            producer.add_execution_plan("step", graph)
            producer.archive(str(artifact))
            execution = stack.enter_context(graph.prepare(views, execution_domain=domain))

        # Close the exchange before the execution, domain and storage loans.
        link = stack.enter_context(spec.bind(observations=dict(q=q, v=v), commands=dict(force=force)))
        step = link.prepare_step(execution)
        cycle = link.prepare_cycle(policy, worker, step)
        completed = 0
        while completed < 32:
            # If admission pauses, retry only the unfinished part of the period.
            if cycle():
                completed += 1
        assert link.tick == 128 and link.applied == link.submitted == 32 and not link.pending
    return np.stack([field.to_numpy() for field in fields.values()])


def main():
    spec = ti.interop.TorchCudaExchangeSpec(
        observations={"q": 2, "v": 2}, commands={"force": 2}, worlds=(5, 1, 3), period=4, delay=2
    )
    with TemporaryDirectory() as folder:
        artifact = Path(folder) / "step.tcm"
        prepared = run(spec, artifact, load=False)
        ti.reset()
        loaded = run(spec, artifact, load=True)

    np.testing.assert_array_equal(loaded, prepared)
    initial = np.arange(12, dtype=np.float32).reshape(6, 2) / 16
    np.testing.assert_array_equal(loaded[0, ::2], initial[::2])
    assert (loaded[0, 1::2] < initial[1::2]).all()
    print("Prepared JIT and reloaded AOT agree after 128 accepted steps")


if __name__ == "__main__":
    main()
