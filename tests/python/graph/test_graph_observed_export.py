import json

import pytest

import taichi_forge as ti
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge_runtime.aot import ExecutionPlan
from taichi_forge_runtime.aot._observations import _outputs
from tests import test_utils


@test_utils.test(arch=[ti.cuda, ti.vulkan], debug=False)
def test_observed_plan_boundaries_and_freshness(tmp_path):
    @ti.kernel
    def advance(x: ti.types.ndarray(ti.i32, ndim=0)):
        x[None] += 1

    @ti.kernel
    def derive(x: ti.types.ndarray(ti.i32, ndim=0), y: ti.types.ndarray(ti.i32, ndim=0)):
        y[None] = x[None] * 2

    def build(mode):
        builder = ti.graph.GraphBuilder()
        name = "before.y" if mode == "collision" else "x"
        x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=0)
        y = builder.private_ndarray("y", ti.i32, ())
        builder.dispatch(advance, x)
        if mode == "old":
            builder.observe(y, name="old")
        if mode == "accumulate":
            builder.dispatch(advance, y)
        else:
            builder.dispatch(derive, x, y)
        builder.observe(y, name="before")
        builder.dispatch(advance, x)
        builder.observe(x, name="after")
        if mode == "reader":
            builder.dispatch(derive, y, x)
        return builder.compile()

    module = ti.aot.Module()
    for mode, message in (("accumulate", "fresh"), ("old", "precedes"), ("collision", "Ambiguous")):
        with pytest.raises(TaichiRuntimeError, match=message):
            module.add_observed_graph("step", build(mode))
    graph = build("plain")
    with pytest.raises(TaichiRuntimeError, match="cannot reconstruct"):
        module.add_execution_plan("step", graph)
    base, full = module.add_observed_graph("step", graph)
    assert _outputs(base, full)[0] == {name: dict(dtype="i32", shape=(1,)) for name in ("before.y", "after.x")}
    with pytest.raises(ValueError, match="Duplicate"):
        module.add_observed_graph("step", graph)
    operations = json.loads(full.to_json())["operations"]
    assert len(operations) == 5
    assert json.loads(base.to_json())["operations"] == [operations[0], operations[3]]
    reader, capture = module.add_observed_graph("reader", build("reader"))
    assert len(json.loads(reader.to_json())["operations"]) == 4
    assert len(json.loads(capture.to_json())["operations"]) == 6
    with pytest.raises(ValueError, match="ordered payload"):
        _outputs(reader, full)
    invalid = json.loads(full.to_json())
    invalid["constraints"][0].pop("dtype")
    with pytest.raises(ValueError, match="typed scalar"):
        _outputs(base, ExecutionPlan.from_json(json.dumps(invalid)))
    module.save(str(tmp_path))

    from taichi_forge_runtime.aot import Runtime

    arch = str(ti.lang.impl.current_cfg().arch).split(".")[-1]
    with Runtime(arch) as runtime:
        loaded = runtime.load_module(tmp_path)
        state = dict(x=runtime.ndarray("i32", ()))
        state["x"].fill(2)
        with loaded.prepare_observed_graph("step", state, capacity=1) as run:
            with run.submit(observations=True) as lease:
                run.submit().wait()
                assert run.read(lease) == {"before.y": 6, "after.x": 4}
                assert state["x"].to_numpy().item() == 6
        loaded.close()
    # The directory writer leaves files from removed entries in place.
    replacement = ti.aot.Module()
    replacement.add_observed_graph("replacement", graph)
    replacement.save(str(tmp_path))
    assert (tmp_path / "executions" / "step.observed.json").exists()
    with Runtime(arch) as runtime:
        loaded = runtime.load_module(tmp_path)
        with pytest.raises(ValueError, match="inventory"):
            loaded.prepare_observed_graph("step", {}, capacity=1)


@pytest.mark.parametrize("embedded", [False, True])
@pytest.mark.parametrize("control_reader", [False, True])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_observed_control_reader_and_late_results(tmp_path, control_reader, embedded):
    from taichi_forge_runtime.aot import Runtime, WorkspaceBusyError, WorkspaceLease
    from tests.python.graph.test_graph_control_probes import build

    graph, args = build(mixed=True, derived=True, control_reader=control_reader, embedded=embedded)
    module = ti.aot.Module()
    base, full = module.add_observed_graph("step", graph)
    a, b = (json.loads(plan.to_json()) for plan in (base, full))
    assert len(b["operations"]) - len(a["operations"]) == (2 if control_reader else 3)
    assert [op for op in b["operations"] if op["kind"] == "while"] == [
        op for op in a["operations"] if op["kind"] == "while"
    ]
    b["resources"][-1]["offset"] = 0
    with pytest.raises(ValueError, match="offset"):
        _outputs(base, ExecutionPlan.from_json(json.dumps(b)))
    path = tmp_path / "observed.tcm"
    module.archive(str(path))
    arch = str(ti.lang.impl.current_cfg().arch).split(".")[-1]
    with Runtime(arch) as runtime:
        loaded = runtime.load_module(path)
        state = {name: runtime.ndarray("i32", array.shape) for name, array in args.items()}
        with loaded.prepare_observed_graph("step", state, capacity=1) as run:
            state["limit"].fill(1)
            held = run.submit(observations=True)
            held.wait()
            assert held.done()
            with pytest.raises(WorkspaceBusyError):
                run.submit(observations=True)
            with pytest.raises(ValueError):
                run.submit(observations=1)
            run.request_observation()
            for limit in (0, 3, 7, 0, 2):
                state["limit"].fill(limit)
                ticket = run.submit(observations="requested")
                assert not isinstance(ticket, WorkspaceLease)
                ticket.wait()
                with pytest.raises(ValueError):
                    run.read(ticket)
                depth = min(limit, 4)
                if control_reader:
                    assert state["visits"].to_numpy().item() == min(2 * depth + 1, 4)
                assert state["saved"].to_numpy().item() == depth + 1 and state["x"][1] == -3
            assert run.info["requested"]
            assert run.read(held) == {"sample.score": 9, "sample.counter": 1}
            held.release()
            with run.submit(observations="requested") as latest:
                assert not run.info["requested"]
                with pytest.raises(RuntimeError):
                    run.read(held)
                assert run.read(latest) == {"sample.score": 25, "sample.counter": 2}
        with pytest.raises(RuntimeError):
            run.submit()


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_completed_snapshot_does_not_drain_later_work(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot import Runtime
    from tests.python.graph.test_graph_control_probes import build

    graph, args = build(mixed=True, derived=True, control_reader=True)
    module = ti.aot.Module()
    module.add_observed_graph("step", graph)
    module.save(str(tmp_path))
    with Runtime(ti.cfg.arch.name) as runtime:
        loaded = runtime.load_module(tmp_path)
        state = {name: runtime.ndarray("i32", array.shape) for name, array in args.items()}
        state["limit"].fill(1)
        with loaded.prepare_observed_graph("step", state, capacity=1) as run:
            if ti.cfg.arch == ti.cuda and not runtime._observation_pins:
                pytest.skip("No ordinary CUDA host mapping")
            held = run.submit(observations=True)
            held.wait()
            state["limit"].fill(3)
            tail = run.submit()
            api = runtime._api
            original = api.call
            calls = []

            def track(fn, *values):
                calls.append(fn.__name__)
                return original(fn, *values)

            monkeypatch.setattr(api, "call", track)
            assert run.read(held) == {"sample.score": 9, "sample.counter": 1}
            if ti.cfg.arch == ti.cuda:
                assert calls == []
                assert len(runtime._observation_pins) == 1
            else:
                assert calls == ["ti_map_memory", "ti_unmap_memory"]
                calls.clear()

                def fail_map(fn, *values):
                    if fn is api.ti_map_memory:
                        raise RuntimeError("injected map failure")
                    return track(fn, *values)

                with monkeypatch.context() as patch:
                    patch.setattr(api, "call", fail_map)
                    with pytest.raises(RuntimeError, match="map failure"):
                        run.read(held)
                assert not calls
                assert run.read(held) == {"sample.score": 9, "sample.counter": 1}
            assert run._payload in runtime._pending
            tail.wait()
            assert state["visits"].to_numpy().item() == 4
            # Public array access permits a different writer. A completed
            # lease alone cannot justify ignoring its subsequent work.
            held.arrays["sample.i32"].fill(17)
            calls.clear()
            assert run.read(held) == {"sample.score": 17, "sample.counter": 17}
            assert "ti_copy_ndarray_to_host_ext" in calls
            held.release()
            with run.submit(observations=True) as reused:
                calls.clear()
                assert run.read(reused) == {"sample.score": 49, "sample.counter": 3}
                assert "ti_copy_ndarray_to_host_ext" in calls
        assert not runtime._observation_pins


@test_utils.test(arch=[ti.cuda], offline_cache=False, debug=False)
def test_cuda_snapshot_retirement_and_fallback(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot import Runtime, _observation_cuda
    from tests.python.graph.test_graph_control_probes import build

    graph, args = build(mixed=True, derived=True)
    module = ti.aot.Module()
    module.add_observed_graph("step", graph)
    module.save(str(tmp_path))
    with Runtime("cuda") as runtime:
        loaded = runtime.load_module(tmp_path)
        state = {name: runtime.ndarray("i32", array.shape) for name, array in args.items()}
        state["limit"].fill(2)
        with monkeypatch.context() as patch:
            patch.setattr(_observation_cuda, "cuda_context_info", lambda **_: dict(context_mode="vulkan_cig"))
            with loaded.prepare_observed_graph("step", state, capacity=1) as run:
                with run.submit(observations=True) as held:
                    assert not runtime._observation_pins
                    assert run.read(held) == {"sample.score": 25, "sample.counter": 2}

        driver = _observation_cuda.observation_driver(runtime)
        if driver is None:
            pytest.skip("No ordinary CUDA host mapping")
        facts = _observation_cuda.cuda_context_info(library_path=runtime._api.library._name)
        facts["device_uuid"] = "ff" * 16
        with monkeypatch.context() as patch:
            patch.setattr(_observation_cuda, "cuda_context_info", lambda **_: facts)
            assert _observation_cuda.observation_driver(runtime) is None
        monkeypatch.setattr(_observation_cuda, "observation_driver", lambda _: driver)
        with monkeypatch.context() as patch:
            patch.setattr(driver, "allocate", lambda *_: 2)
            with loaded.prepare_observed_graph("step", state, capacity=1) as run:
                assert not runtime._observation_pins
                with run.submit(observations=True) as held:
                    assert run.read(held)["sample.score"] == 25

        with monkeypatch.context() as patch:
            patch.setattr(driver, "allocate", lambda *_: 700)
            with pytest.raises(RuntimeError, match="status 700"):
                loaded.prepare_observed_graph("step", state, capacity=1)
            assert not runtime._observation_pins

        run = loaded.prepare_observed_graph("step", state, capacity=2)
        held = run.submit(observations=True)
        assert len(runtime._observation_pins) == 2
        original = runtime._api.call

        def fail_free(fn, *values):
            if fn is runtime._api.ti_free_memory and values[-1] in runtime._observation_pins:
                raise RuntimeError("injected import retirement failure")
            return original(fn, *values)

        with monkeypatch.context() as patch:
            patch.setattr(runtime._api, "call", fail_free)
            with pytest.raises(RuntimeError, match="retirement failure"):
                runtime.close()
            assert len(runtime._observation_pins) == 2
        runtime.close()
        assert not runtime._observation_pins
        with pytest.raises(RuntimeError):
            run.read(held)
        held.release()
        run.close()
