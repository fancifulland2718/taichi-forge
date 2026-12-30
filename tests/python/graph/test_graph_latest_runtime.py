import pytest

import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], debug=False, offline_cache=False)
def test_latest_payload_progress_and_exact_ownership(tmp_path):
    @ti.kernel
    def advance(x: ti.types.ndarray(ti.i32, ndim=0)):
        x[None] += 1

    builder = ti.graph.GraphBuilder()
    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=0)
    builder.dispatch(advance, x)
    builder.observe(x, name="after")
    graph = builder.compile()
    module = ti.aot.Module()
    module.add_observed_graph("step", graph)
    module.save(str(tmp_path))
    arch = str(ti.lang.impl.current_cfg().arch).split(".")[-1]
    with Runtime(arch) as runtime:
        loaded = runtime.load_module(tmp_path)
        state = dict(x=runtime.ndarray("i32", ()))
        state["x"].fill(0)
        with loaded.prepare_observed_graph("step", state, capacity=2) as run:
            assert run.poll_observations() is None
            first = run.submit(observations=True)
            second = run.submit(observations=True)
            assert not run.submit_latest()
            assert run.read(second) == {"after.x": 2}
            assert run.read(first) == {"after.x": 1}
            second.release()
            first.release()
            accepted = [index for index in range(2, 22) if run.submit_latest()]
            runtime.wait()
            sample = run.poll_observations()
            assert sample.index == accepted[-1]
            assert sample.values == {"after.x": sample.index + 2}
            assert run.poll_observations() is None
            assert state["x"].to_numpy().item() == 23
            stats = run.latest_observation_stats()
            assert stats == dict(submitted=21, delivered=1, pending=0, skipped=21 - len(accepted),
                                 superseded=len(accepted) - 1)
            assert run.submit_latest()
            runtime.wait()
            assert run.submit_latest()
            runtime.wait()
            assert run.submit_latest()
            runtime.wait()
            assert run.poll_observations().values == {"after.x": 26}
            assert sample.values == {"after.x": sample.index + 2}
            assert run.submit_latest()
        with pytest.raises(RuntimeError):
            run.poll_observations()
        with loaded.prepare_observed_graph("step", state, capacity=1) as run:
            with run.submit(observations=True) as exact:
                assert exact.arrays
            # Raw storage escaped. A later writer can no longer assume privacy.
            run.request_observation()
            assert not run.submit_latest()
            assert run.poll_observations() is None
            with run.submit(observations="requested") as requested:
                assert run.read(requested) == {"after.x": 30}
            assert not run.info["requested"]
        loaded.close()
