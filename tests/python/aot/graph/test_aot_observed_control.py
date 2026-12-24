"""Exercise both CUDA schedules without relying on device timing."""

import json

import pytest

import taichi_forge as ti
from taichi_forge_runtime.aot import ExecutionPlan, Runtime, WorkspaceBusyError
from taichi_forge_runtime.aot import _completion, _observations
from taichi_forge_runtime.aot._c_api import AotError
from tests import test_utils
from tests.python.graph.test_graph_control_policy import build, require_routes


def _state(runtime, args):
    arrays = {key: runtime.ndarray("i32", ()) for key in args}
    for array in arrays.values():
        array.fill(0)
    return arrays


@pytest.mark.parametrize("archive", (False, True))
@test_utils.test(arch=ti.cuda, offline_cache=False, debug=False)
def test_observed_policy_validates_and_measures_the_actual_batch(tmp_path, monkeypatch, archive):
    require_routes()
    graph, args = build(audit_condition=True)
    module = ti.aot.Module()
    base, capture = module.add_observed_graph("step", graph)
    assert all("lowering" not in op for op in json.loads(base.to_json())["operations"])
    assert set(capture.argument_names) > set(base.argument_names)
    fixed, _ = build(masked_execution=False)
    module.add_observed_graph("fixed", fixed)
    candidates = [key for key in module._execution_plans if key.startswith("__forge_aot_masked_")]
    assert len(candidates) == 1
    path = tmp_path / "solver.tcm" if archive else tmp_path
    if archive:
        module.archive(str(path), shared_execution_plans=True)
    else:
        module.save(str(path))

    with Runtime("cuda") as runtime:
        loaded = runtime.load_module(path)
        arrays = _state(runtime, args)
        with loaded.prepare_observed_graph("fixed", arrays, capacity=1) as fixed_step:
            assert fixed_step._policy is None
        with loaded.prepare_observed_graph("step", arrays, capacity=1) as run:
            policy = run._policy
            assert policy is not None
            # An artificial clock controls only the cost comparison. Every
            # wait, launch, condition side effect and snapshot is real.
            now = 0
            monkeypatch.setattr(_observations, "perf_counter_ns", lambda: now)
            monkeypatch.setattr(_completion, "perf_counter_ns", lambda: now)
            total = steps = 0
            for batch, limit in enumerate([0, 2, 8, 12, 1, 0, 3, 13, 2, 0, 7, 2, 9]):
                arrays["limit"].fill(limit)
                depth = min(8, limit)
                held = run.submit(observations=True)
                with pytest.raises(WorkspaceBusyError):
                    run.submit(observations=True)
                for _ in range(3):
                    ticket = run.submit()
                assert policy.masked == (policy._order[batch] if batch < 12 else True)
                now += 200 if policy.masked else 400
                ticket.wait()
                assert run.read(held) == {"observation.counter": depth, "observation.total": total + depth}
                held.release()
                total += 4 * depth
                steps += 4
                assert arrays["starts"].to_numpy().item() == steps
                assert arrays["checks"].to_numpy().item() == 3 * (total + steps)
                assert arrays["predicate"].to_numpy().item() == int(limit > 8)
                assert arrays["total"].to_numpy().item() == total
            assert policy.selected and policy.costs == (100, 50)
            assert run._alternate.info["launches"] == 7 * 3
            # A post-launch failure must never repeat that step.
            submit = run._alternate.submit

            def fail():
                submit().wait()
                raise RuntimeError("submitted once")

            monkeypatch.setattr(run._alternate, "submit", fail)
            with pytest.raises(RuntimeError, match="submitted once"):
                run.submit()
            assert arrays["starts"].to_numpy().item() == steps + 1
            assert not policy.active

        prepare = loaded.prepare_execution

        def unavailable(plan, *args, **kwargs):
            if '"cuda_masked"' in plan.to_json():
                raise AotError("prepare", -1, "unsupported")
            return prepare(plan, *args, **kwargs)

        monkeypatch.setattr(loaded, "prepare_execution", unavailable)
        with loaded.prepare_observed_graph("step", arrays, capacity=1) as run:
            assert run._policy is None
            run.submit().wait()
            assert arrays["starts"].to_numpy().item() == steps + 2

        candidate = loaded.execution_plan(candidates[0])
        document = json.loads(candidate.to_json())
        loop = next(op for op in document["operations"] if op["kind"] == "while")
        loop["max_iterations"] -= 1
        changed = ExecutionPlan.from_json(json.dumps(document))
        monkeypatch.setattr(loaded, "execution_plan", lambda _: changed)
        with pytest.raises(ValueError, match="Changed observed"):
            _observations._trial_plan(loaded, "step", base, ["execution:" + candidates[0]])
        changed_name = _observations._trial_name("step", base, changed)
        with pytest.raises(ValueError, match="changed the payload"):
            _observations._trial_plan(loaded, "step", base, ["execution:" + changed_name])


@pytest.mark.parametrize("embedded", (False, True))
@pytest.mark.parametrize("reader", (False, True))
@test_utils.test(arch=ti.cuda, offline_cache=False, debug=False)
def test_masked_payload_preserves_held_result_and_resumes_pending_request(tmp_path, monkeypatch, reader, embedded):
    from tests.python.graph.test_graph_control_probes import build as probe

    require_routes()
    graph, args = probe(adaptive=True, mixed=True, current_reader=reader, derived=True, embedded=embedded)
    module = ti.aot.Module()
    module.add_observed_graph("step", graph)
    module.save(str(tmp_path))
    with Runtime("cuda") as runtime:
        loaded = runtime.load_module(tmp_path)
        state = {key: runtime.ndarray("i32", value.shape) for key, value in args.items()}
        with loaded.prepare_observed_graph("step", state, capacity=1) as run:
            assert run._policy is not None
            # Start with a trial batch independently of the host clock.
            monkeypatch.setattr(run._policy, "_order", (True,) + run._policy._order[1:])
            state["limit"].fill(2)
            held = run.submit(observations=True)
            held.wait()
            run.request_observation()
            run.request_observation()
            for limit in (0, 7, 1):
                state["limit"].fill(limit)
                tail = run.submit(observations="requested")
                if limit == 1:
                    assert run.read(held) == {"sample.score": 25, "sample.counter": 2}
                    if runtime._observation_pins:
                        assert run._alternate in runtime._pending
                tail.wait()
                depth = min(4, limit)
                assert state["result"].to_numpy().item() == 11 * depth + (2 * depth + 1 if reader else 0)
                assert state["saved"].to_numpy().item() == depth + 1
                assert state["x"].to_numpy().tolist() == [-1, -3]
            assert run.info["requested"] and run._alternate.info["launches"] == 3
            held.release()
            with run.submit(observations="requested") as resumed:
                assert run.read(resumed) == {"sample.score": 9, "sample.counter": 1}
                assert not run.info["requested"]
        assert not runtime._observation_pins


@test_utils.test(arch=ti.cuda, offline_cache=False, debug=False)
def test_dense_snapshot_trials_keep_one_lease_and_one_effect(tmp_path, monkeypatch):
    require_routes()
    graph, args = build(audit_condition=True)
    module = ti.aot.Module()
    module.add_observed_graph("step", graph)
    module.save(str(tmp_path))
    with Runtime("cuda") as runtime:
        loaded = runtime.load_module(tmp_path)
        arrays = _state(runtime, args)
        arrays["limit"].fill(2)
        with loaded.prepare_observed_graph("step", arrays, capacity=2) as run:
            now = 0
            monkeypatch.setattr(_observations, "perf_counter_ns", lambda: now)
            monkeypatch.setattr(_completion, "perf_counter_ns", lambda: now)
            for i in range(192):
                with run.submit(observations=True) as lease:
                    now += 100 if run._policy.masked else 200
                    assert run.read(lease) == {"observation.counter": 2, "observation.total": 2 * (i + 1)}
                    now += 9999999  # Host work between snapshots is not a device cost.
            assert run._policy.costs == (200, 100) and run._policy.selected
            assert run.info["snapshots"]["array_bytes"] == 16
            for slot in run._pool._slots:
                assert slot.call.info["launches"] == slot.alternate.info["launches"] == 48
            assert arrays["checks"].to_numpy().item() == 192 * 9
            call = run._pool._slots[0].alternate
            submit = call.submit

            def fail():
                submit().wait()
                raise RuntimeError("late capture failure")

            monkeypatch.setattr(call, "submit", fail)
            with pytest.raises(RuntimeError, match="late capture"):
                run.submit(observations=True)
            with pytest.raises(RuntimeError, match="pool failed"):
                run.submit()
            assert arrays["starts"].to_numpy().item() == 193
        assert not runtime._observation_pins


@test_utils.test(arch=ti.cuda, offline_cache=False, debug=False)
def test_capture_recording_budget_and_partial_failure(tmp_path, monkeypatch):
    require_routes()
    graph, args = build()
    module = ti.aot.Module()
    module.add_observed_graph("step", graph)
    module.save(str(tmp_path))
    with Runtime("cuda") as runtime:
        loaded = runtime.load_module(tmp_path)
        arrays = _state(runtime, args)
        arrays["limit"].fill(1)
        prepare = loaded.prepare_execution
        recordings = []

        def limited(plan, bindings, **kwargs):
            if '"cuda_masked"' in plan.to_json() and len(bindings) > len(arrays):
                if recordings:
                    raise AotError("prepare", -11, "out of memory")
                recordings.append(prepare(plan, bindings, **kwargs))
                return recordings[0]
            return prepare(plan, bindings, **kwargs)

        monkeypatch.setattr(loaded, "prepare_execution", limited)
        for capacity in (5, 2):
            with loaded.prepare_observed_graph("step", arrays, capacity=capacity) as run:
                assert not run._capture_trial and run._alternate is not None
                assert all(slot.alternate is None for slot in run._pool._slots)
                assert len(recordings) == int(capacity == 2)
                if recordings:
                    assert recordings[0]._handle is None
                monkeypatch.setattr(run._policy, "_order", (True,) + run._policy._order[1:])
                with run.submit(observations=True) as lease:
                    assert run.read(lease)["observation.counter"] == 1
            assert not runtime._observation_pins


@pytest.mark.parametrize("archive", (False, True))
@test_utils.test(arch=ti.cuda, offline_cache=False, debug=False)
def test_ordered_tail_preserves_check_effects_and_requires_separation(tmp_path, monkeypatch, archive):
    require_routes()
    graph, args = build()
    module = ti.aot.Module()
    base, _ = module.add_observed_graph("step", graph)
    entries = len(module._exported_kernels)
    module.add_observed_graph("again", graph)
    assert len(module._exported_kernels) == entries
    original = next(op for op in json.loads(base.to_json())["operations"] if op["kind"] == "while")
    assert len(original["body"]) == 2
    prefix = _observations._trial_name("step", base, joined=True)
    (key,) = [name for name in module._execution_plans if name.startswith(prefix)]
    candidate = module._execution_plans[key]
    doc = json.loads(candidate.to_json())
    loop = next(op for op in doc["operations"] if op["kind"] == "while")
    assert len(loop["body"]) == 1
    assert loop["body"][0]["arguments"] == ["predicate", "counter", "limit", "checks"]
    path = tmp_path / "ordered.tcm" if archive else tmp_path
    if archive:
        module.archive(str(path), shared_execution_plans=True)
    else:
        module.save(str(path))

    with Runtime("cuda") as runtime:
        loaded = runtime.load_module(path)
        arrays = _state(runtime, args)
        with loaded.prepare_observed_graph("step", arrays, capacity=2) as run:
            assert run._capture_trial
            monkeypatch.setattr(run._policy, "_order", (True,) * 12)
            total = 0
            for step, limit in enumerate((0, 1, 5, 8, 12, 0), 1):
                arrays["limit"].fill(limit)
                depth = min(limit, 8)
                total += depth
                with run.submit(observations=True) as lease:
                    assert run.read(lease) == {"observation.counter": depth, "observation.total": total}
                assert arrays["checks"].to_numpy().item() == total + step
                assert arrays["predicate"].to_numpy().item() == int(limit > 8)
            assert sum(slot.alternate.info["launches"] for slot in run._pool._slots) == 6

        # Aliasing checks with limit changes the next decision. The ordinary
        # two-dispatch program is legal and must keep reading the updated limit.
        aliases = dict(arrays, limit=arrays["checks"])
        aliases["checks"].fill(1)
        with loaded.prepare_observed_graph("step", aliases, capacity=1) as run:
            assert run._policy is None
            run.submit().wait()
            assert aliases["checks"].to_numpy().item() == 10
            assert aliases["counter"].to_numpy().item() == 8
        with pytest.raises((AotError, ValueError, RuntimeError), match="overlap"):
            loaded.prepare_execution(candidate, aliases)

        # Re-hashing a structurally different plan cannot relax its contract.
        for alter in ("order", "separation"):
            changed = json.loads(candidate.to_json())
            if alter == "order":
                body = next(op for op in changed["operations"] if op["kind"] == "while")["body"]
                body[-1]["arguments"].reverse()
            else:
                changed["constraints"].pop()
            plan = ExecutionPlan.from_json(json.dumps(changed))
            monkeypatch.setattr(loaded, "execution_plan", lambda _: plan)
            name = _observations._trial_name("step", base, plan, joined=True)
            with pytest.raises(ValueError, match="ordered control tail"):
                _observations._trial_plan(loaded, "step", base, ["execution:" + name], arrays)


@test_utils.test(arch=ti.cuda, offline_cache=False, debug=False)
def test_ordered_tail_preserves_deployment_overrides_and_public_plans():
    require_routes()
    graph, _ = build()
    ordinary = ti.aot.Module(compile_options={"fast_math": False})
    expected = ordinary.add_observed_graph("step", graph)
    assert any(name.startswith("__forge_aot_masked_") for name in ordinary._execution_plans)
    joined = ti.aot.Module()
    actual = joined.add_observed_graph("step", graph)
    assert any(name.startswith("__forge_aot_tail_") for name in joined._execution_plans)
    assert [plan.to_json() for plan in actual] == [plan.to_json() for plan in expected]


def _guarded_graph(*, overwrite=False, width=16, budget=8):
    from tests.python.graph.test_graph_control_policy import S, finish, start

    @ti.kernel
    def signed(counter: S, limit: S, predicate: S, checks: S):
        predicate[None] = -7 * int(counter[None] < limit[None])
        checks[None] += 1

    @ti.kernel
    def scan(hits: S):
        for i in range(width):
            hits[None] += 1

    @ti.kernel
    def clear(value: S):
        for i in range(width):
            if i == 0:
                value[None] = 0

    @ti.kernel
    def next_level(counter: S):
        counter[None] += 1

    builder = ti.graph.GraphBuilder()
    names = ("counter", "starts", "limit", "predicate", "checks", "total", "hits")
    counter, starts, limit, predicate, checks, total, hits = (
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=0) for name in names
    )
    builder.dispatch(start, counter, starts)
    builder.observe(starts, name="before")
    cond = builder.create_sequential()
    cond.dispatch(signed, counter, limit, predicate, checks)
    body = builder.create_sequential()
    if overwrite:
        body.dispatch(clear, predicate)
    else:
        body.dispatch(scan, hits)
    body.dispatch(next_level, counter)
    builder.while_loop(cond, body, predicate=predicate, counter=counter,
                       control_inputs=(counter, limit, checks), carried_state=(counter,),
                       max_iterations=budget, masked_execution=True)
    builder.dispatch(finish, counter, total)
    if overwrite:
        builder.observe(counter, total)
    else:
        builder.observe(counter, total, hits)
    return builder.compile(), names


@pytest.mark.parametrize("width", (16, 64))
@pytest.mark.parametrize("archive", (False, True))
@test_utils.test(arch=ti.cuda, offline_cache=False, debug=False)
def test_guarded_iteration_replays_signed_checks_and_separate_capture_offsets(tmp_path, monkeypatch, archive, width):
    require_routes()
    graph, args = _guarded_graph(width=width)
    block = width == 64
    module = ti.aot.Module()
    base, _ = module.add_observed_graph("step", graph)
    prefix = "__forge_aot_block_" if block else "__forge_aot_guarded_"
    candidate, = [plan for name, plan in module._execution_plans.items() if name.startswith(prefix)]
    operations = json.loads(candidate.to_json())["operations"]
    if block:
        assert len(operations) == 4
        assert operations[2]["entry"].startswith("__forge_aot_block_while_8_")
    else:
        assert operations[2:10] == [operations[2]] * 8
    assert operations[2]["arguments"] == ["hits", "counter", "limit", "predicate", "checks"]
    path = tmp_path / "guarded.tcm" if archive else tmp_path
    if archive:
        module.archive(str(path), shared_execution_plans=True)
    else:
        module.save(str(path))

    with Runtime("cuda") as runtime:
        loaded = runtime.load_module(path)
        arrays = _state(runtime, args)
        with loaded.prepare_observed_graph("step", arrays, capacity=1) as run:
            if block:
                assert run._policy is run._alternate is None
            else:
                assert run._capture_trial
                monkeypatch.setattr(run._policy, "_order", (True,) * 12)
            total = 0
            for step, limit in enumerate((0, 1, 7, 8, 12, 0), 1):
                arrays["limit"].fill(limit)
                depth = min(limit, 8)
                total += depth
                with run.submit(observations=True) as lease:
                    assert run.read(lease) == {"before.starts": step, "observation.counter": depth,
                                               "observation.total": total, "observation.hits": total * width}
                assert arrays["checks"].to_numpy().item() == total + step
                assert arrays["predicate"].to_numpy().item() == (-7 if limit > 8 else 0)
            slot = run._pool._slots[0]
            assert (slot.call if block else slot.alternate).info["launches"] == 6
            held = run.submit(observations=True)
            run.request_observation()
            run.request_observation()
            arrays["limit"].fill(2)
            run.submit(observations="requested").wait()
            assert run.read(held)["observation.total"] == total
            assert arrays["total"].to_numpy().item() == total + 2
            held.release()
            with run.submit(observations="requested") as lease:
                assert run.read(lease)["observation.total"] == total + 4

            target = run._payload if block else run._alternate
            submit = target.submit

            def late_failure():
                submit().wait()
                raise RuntimeError("guarded launch failed")

            monkeypatch.setattr(target, "submit", late_failure)
            with pytest.raises(RuntimeError, match="guarded launch"):
                run.submit()
            assert arrays["total"].to_numpy().item() == total + 6
            assert run._policy is None or not run._policy.active

        aliases = dict(arrays, hits=arrays["predicate"])
        assert _observations._trial_plan(loaded, "step", base, None, aliases) is None
        with loaded.prepare_observed_graph("step", aliases, capacity=1) as run:
            assert run._policy is None
            run.submit().wait()
            assert arrays["counter"].to_numpy().item() == 2
            assert arrays["predicate"].to_numpy().item() == 0
        with pytest.raises((AotError, ValueError, RuntimeError), match="overlap"):
            loaded.prepare_execution(candidate, aliases)

        changes = ["count", "binding", "separation"]
        if block:
            changes.append("budget")
        for change in changes:
            doc = json.loads(candidate.to_json())
            if change == "count":
                if block:
                    doc["operations"].insert(2, operations[2])
                else:
                    doc["operations"].pop(3)
            elif change == "budget":
                doc["operations"][2]["entry"] = "__forge_aot_block_while_16_0"
            elif change == "binding":
                doc["operations"][2 if block else 4]["arguments"].reverse()
            else:
                doc["constraints"].pop()
            plan = ExecutionPlan.from_json(json.dumps(doc))
            monkeypatch.setattr(loaded, "execution_plan", lambda _: plan)
            name = _observations._trial_name("step", base, plan, direct=True, block=block)
            with pytest.raises(ValueError, match="guarded iteration"):
                _observations._trial_plan(loaded, "step", base, ["execution:" + name], arrays)


@test_utils.test(arch=ti.cuda, offline_cache=False, debug=False)
def test_block_while_checks_budget_and_rejects_incomplete_blocks(tmp_path):
    require_routes()
    module = ti.aot.Module()
    cases = (("first", 128, 4), ("second", 128, 16), ("partial", 127, 8), ("large", 512, 8))
    for name, width, budget in cases:
        graph, args = _guarded_graph(width=width, budget=budget)
        module.add_observed_graph(name, graph)
    entries = [key for key in module._execution_plans if key.startswith("__forge_aot_block_")]
    assert len(entries) == 2
    module.save(str(tmp_path))
    with Runtime("cuda") as runtime:
        loaded = runtime.load_module(tmp_path)
        for name, width, budget in cases:
            arrays = _state(runtime, args)
            arrays["limit"].fill(20)
            with loaded.prepare_observed_graph(name, arrays, capacity=1) as run:
                assert (run._policy is None) == (width == 128)
                run.submit().wait()
                assert arrays["hits"].to_numpy().item() == width * budget
                assert arrays["checks"].to_numpy().item() == budget + 1


@test_utils.test(arch=ti.cuda, offline_cache=False, debug=False)
def test_guarded_iteration_keeps_latch_for_body_predicate_access(tmp_path, monkeypatch):
    require_routes()
    graph, _ = _guarded_graph(overwrite=True)
    module = ti.aot.Module()
    module.add_observed_graph("step", graph)
    assert any(key.startswith("__forge_aot_tail_") for key in module._execution_plans)
    assert not any(key.startswith("__forge_aot_guarded_") for key in module._execution_plans)

    module.save(str(tmp_path))
    with Runtime("cuda") as runtime:
        loaded = runtime.load_module(tmp_path)
        arrays = _state(runtime, loaded.execution_plan("step").argument_names)
        arrays["limit"].fill(3)
        with loaded.prepare_observed_graph("step", arrays, capacity=1) as run:
            monkeypatch.setattr(run._policy, "_order", (True,) * 12)
            run.submit().wait()
            # The first dispatch clears the predicate. The latched decision
            # must still execute the increment and the entire next check.
            assert run._alternate.info["launches"] == 1
            assert arrays["counter"].to_numpy().item() == 3
            assert arrays["checks"].to_numpy().item() == 4


@pytest.mark.parametrize("failure", (None, -1, -11, -2))
@pytest.mark.parametrize("width", (16, 32))
@test_utils.test(arch=ti.cuda, offline_cache=False, debug=False)
def test_guarded_recordings_roll_back_before_initialization(tmp_path, monkeypatch, failure, width):
    require_routes()
    graph, args = _guarded_graph(width=width)
    block = width == 32
    module = ti.aot.Module()
    base, capture = module.add_observed_graph("step", graph)
    module.save(str(tmp_path))
    with Runtime("cuda") as runtime:
        loaded = runtime.load_module(tmp_path)
        arrays = _state(runtime, args)
        prepare = loaded.prepare_execution
        partial, originals = [], []

        def record(plan, bindings, **kwargs):
            doc = json.loads(plan.to_json())
            loop = next((op for op in doc["operations"] if op["kind"] == "while"), None)
            if loop is not None and len(loop["body"]) > 1:
                originals.append(plan.to_json())
                return prepare(plan, bindings, **kwargs)
            if block:
                assert loop is None
                entry, = [op for op in doc["operations"] if op["entry"].startswith("__forge_aot_block_while_8_")]
            elif loop is None:
                return prepare(plan, bindings, **kwargs)
            else:
                entry, = loop["body"]
                assert entry["entry"].startswith("__forge_aot_guarded_iteration_")
                assert loop["max_iterations"] == 8 and not loop["condition"]
            assert doc["constraints"][-1] == _observations._tail_separation(entry["arguments"])
            if failure is not None and len(partial) == 2:
                raise AotError("prepare", failure, "injected second slot failure")
            call = prepare(plan, bindings, **kwargs)
            partial.append(call)
            return call

        monkeypatch.setattr(loaded, "prepare_execution", record)
        if failure == -2:
            with pytest.raises(AotError, match="injected"):
                loaded.prepare_observed_graph("step", arrays, capacity=2)
            assert not originals and len(partial) == 2
            assert all(call._handle is None for call in partial)
            return

        with loaded.prepare_observed_graph("step", arrays, capacity=2) as run:
            assert arrays["starts"].to_numpy().item() == 0
            if failure is None:
                assert not originals and len(partial) == 3
                if block:
                    assert run._policy is run._alternate is None
                else:
                    assert run._capture_trial
                    monkeypatch.setattr(run._policy, "_order", (False,) * 12)
            else:
                assert run._policy is None and len(partial) == 2
                assert all(call._handle is None for call in partial)
                assert originals == [base.to_json(), capture.to_json(), capture.to_json()]
            total = 0
            for step, limit in enumerate((0, 1, 8, 11, 2, 0), 1):
                arrays["limit"].fill(limit)
                total += min(limit, 8)
                if step % 2:
                    run.submit().wait()
                else:
                    with run.submit(observations=True) as lease:
                        assert run.read(lease) == {"before.starts": step, "observation.counter": min(limit, 8),
                                                   "observation.total": total, "observation.hits": width * total}
                assert arrays["starts"].to_numpy().item() == step
                assert arrays["checks"].to_numpy().item() == total + step
                assert arrays["predicate"].to_numpy().item() == (-7 if limit > 8 else 0)
            assert run._payload.info["launches"] == 3
            assert sum(s.call.info["launches"] for s in run._pool._slots) == 3


@pytest.mark.parametrize("period", (0, 8))
@test_utils.test(arch=ti.cuda, offline_cache=False, debug=False)
def test_guarded_short_waits_never_add_samples_or_replay(tmp_path, monkeypatch, period):
    require_routes()
    graph, args = _guarded_graph()
    module = ti.aot.Module()
    module.add_observed_graph("step", graph)
    module.save(str(tmp_path))
    with Runtime("cuda") as runtime:
        loaded = runtime.load_module(tmp_path)
        arrays = _state(runtime, args)
        with loaded.prepare_observed_graph("step", arrays, capacity=1) as run:
            policy = run._policy
            now = total = 0
            monkeypatch.setattr(_observations, "perf_counter_ns", lambda: now)
            monkeypatch.setattr(_completion, "perf_counter_ns", lambda: now)
            for step in range(144):
                limit = (0, 1, 7, 12)[step % 4]
                arrays["limit"].fill(limit)
                total += min(limit, 8)
                capture = bool(period and step % period == 0)
                with run.submit(observations=capture) as ticket:
                    now += 100 if policy.masked else 200
                    if capture:
                        result = run.read(ticket)
                        assert result["before.starts"] == step + 1
                        assert result["observation.total"] == total
                    else:
                        ticket.wait()
                now += 3_000_000
            assert policy.costs == (200, 100) and policy.selected
            slot, = run._pool._slots
            captures = slot.call.info["launches"] + slot.alternate.info["launches"]
            assert captures == (18 if period else 0)
            assert run._payload.info["launches"] + run._alternate.info["launches"] == 144 - captures
            assert run._alternate.info["launches"] + slot.alternate.info["launches"] == 80
            assert arrays["starts"].to_numpy().item() == 144
            assert arrays["checks"].to_numpy().item() == total + 144
            assert arrays["hits"].to_numpy().item() == total * 16
            assert arrays["predicate"].to_numpy().item() == -7

            if period:
                # Hold the only lease past the next expected capture.
                # Requested snapshots coalesce. The missed capture must
                # interrupt timing without interrupting the current step.
                arrays["limit"].fill(1)
                held = run.submit(observations=True)
                now += 100
                held.wait()
                run.request_observation()
                run.request_observation()
                for i in range(period):
                    ticket = run.submit(observations="requested")
                    now += 100
                    ticket.wait()
                    assert policy.selected == (i + 1 < period)
                assert run.info["requested"] and not policy.costs
                assert arrays["total"].to_numpy().item() == total + 1 + period
                assert run.read(held)["observation.total"] == total + 1
                held.release()
                with run.submit(observations="requested") as current:
                    now += 200
                    assert run.read(current)["observation.total"] == total + 2 + period
                assert not run.info["requested"]
                assert run.info["snapshots"]["available"] == 1
                assert arrays["starts"].to_numpy().item() == 146 + period


def _prefix_graph(width, variant="prefix"):
    from tests.python.graph.test_graph_control_policy import S, check, finish, start

    @ti.kernel
    def visit(live: S, counter: S, updates: ti.types.ndarray(ti.i32, ndim=1)):
        if ti.static(variant == "layout"):
            ti.loop_config(block_dim=128)
        for i in range(width):
            if i < live[None] and counter[None] != 2:
                updates[i] += 1 << counter[None]
                if ti.static(variant == "mutable"):
                    if i == 0:
                        live[None] = 1
            else:
                if ti.static(variant == "suffix"):
                    updates[i] += 16

    @ti.kernel
    def advance(counter: S, live: S):
        counter[None] += 1
        live[None] -= 257

    builder = ti.graph.GraphBuilder()
    keys = ("counter", "starts", "limit", "predicate", "checks", "total", "live")
    counter, starts, limit, predicate, checks, total, live = (
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=0) for name in keys
    )
    writes = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "updates", ti.i32, ndim=1)
    builder.dispatch(start, counter, starts)
    builder.observe(live, name="before")
    condition = builder.create_sequential()
    condition.dispatch(check, counter, limit, predicate, checks)
    body = builder.create_sequential()
    body.dispatch(visit, live, counter, writes)
    body.dispatch(advance, counter, live)
    builder.while_loop(condition, body, predicate=predicate, counter=counter,
                       control_inputs=(counter, limit, checks), carried_state=(counter, live, writes),
                       max_iterations=4, masked_execution=True)
    builder.dispatch(finish, counter, total)
    builder.observe(live, counter, total)
    return builder.compile(), keys


@pytest.mark.parametrize("width", (1031, 8193))
@test_utils.test(arch=ti.cuda, offline_cache=False, debug=False)
def test_prefix_reloads_the_current_bound_and_masks_only_inactive_lanes(tmp_path, width):
    import numpy as np

    require_routes()
    graph, keys = _prefix_graph(width)
    module = ti.aot.Module()
    base, _ = module.add_observed_graph("step", graph)
    assert sum(name.startswith("__forge_aot_block_") for name in module._execution_plans) == 1
    module.save(str(tmp_path))
    with Runtime("cuda") as runtime:
        loaded = runtime.load_module(tmp_path)
        state = _state(runtime, keys)
        state["updates"] = runtime.ndarray("i32", (width + 5,))
        state["updates"].fill(0)
        expected = np.zeros(width + 5, dtype=np.int32)
        total = 0
        with loaded.prepare_observed_graph("step", state, capacity=1) as run:
            assert run._policy is run._alternate is None
            for step, (n, limit) in enumerate(((-1, 2), (0, 1), (257, 4), (513, 0), (width - 1, 3),
                                                (2**31 - 1, 5), (width, 4), (1, 1)), 1):
                state["limit"].fill(limit)
                state["live"].fill(n)
                turns = min(limit, 4)
                total += turns
                for turn in range(turns):
                    if turn != 2:
                        expected[:max(0, min(width, n - turn * 257))] += 1 << turn
                if step % 2:
                    run.submit().wait()
                else:
                    with run.submit(observations=True) as lease:
                        assert run.read(lease) == {"before.live": n, "observation.live": n - turns * 257,
                                                   "observation.counter": turns, "observation.total": total}
                np.testing.assert_array_equal(state["updates"].to_numpy(), expected)
                assert state["starts"].to_numpy().item() == step
                assert state["checks"].to_numpy().item() == step + total
                assert state["predicate"].to_numpy().item() == int(limit > 4)

            # Each step consumes the previous publication, even while
            # a slow display owns the sole snapshot for several steps.
            state["live"].fill(width)
            state["limit"].fill(1)
            held = run.submit(observations=True)
            for _ in range(6):
                run.request_observation()
                ticket = run.submit(observations="requested")
            ticket.wait()
            assert run.info["requested"] and run.info["snapshots"]["available"] == 0
            assert state["live"].to_numpy().item() == width - 7 * 257
            assert run.read(held) == {"before.live": width, "observation.live": width - 257,
                                      "observation.counter": 1, "observation.total": total + 1}
            held.release()
            with run.submit(observations="requested") as lease:
                assert run.read(lease) == {"before.live": width - 7 * 257, "observation.live": width - 8 * 257,
                                           "observation.counter": 1, "observation.total": total + 8}
            assert not run.info["requested"] and run.info["snapshots"]["available"] == 1
            for turn in range(8):
                expected[:max(0, width - turn * 257)] += 1
            np.testing.assert_array_equal(state["updates"].to_numpy(), expected)
        alias = dict(state, live=state["limit"])
        assert _observations._trial_plan(loaded, "step", base, None, alias) is None


@test_utils.test(arch=ti.cuda, offline_cache=False, debug=False)
def test_prefix_declines_unproven_scans_and_preserves_suffix_effects(tmp_path):
    import numpy as np

    require_routes()
    module = ti.aot.Module()
    for variant in ("suffix", "mutable", "layout", "large"):
        graph, keys = _prefix_graph(16385 if variant == "large" else 1031, variant)
        module.add_observed_graph(variant, graph)
    assert not any(key.startswith("__forge_aot_block_") for key in module._execution_plans)
    module.save(str(tmp_path))
    with Runtime("cuda") as runtime:
        loaded = runtime.load_module(tmp_path)
        state = _state(runtime, keys)
        state["updates"] = runtime.ndarray("i32", (1031,))
        state["updates"].fill(0)
        state["live"].fill(3)
        state["limit"].fill(1)
        with loaded.prepare_observed_graph("suffix", state, capacity=1) as run:
            run.submit().wait()
            np.testing.assert_array_equal(state["updates"].to_numpy(), np.where(np.arange(1031) < 3, 1, 16))
