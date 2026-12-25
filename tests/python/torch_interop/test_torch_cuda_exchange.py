"""Selected-row state exchange on independent streams, including slot wrap."""

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


def _state(layout=ti.Layout.SOA):
    pair = ti.types.struct(position=ti.f32, speed=ti.f32).field(shape=(6, 3), layout=layout)
    force = ti.field(ti.f32, shape=(6, 3))
    pair.position.from_numpy(np.arange(18, dtype=np.float32).reshape(6, 3))
    pair.speed.fill(1)
    force.fill(0)
    return pair, force


def _options(pair, force):
    return dict(
        observations={"q": (pair.position, 2), "v": (pair.speed, 1)},
        commands={"u": (force, 1)},
        worlds=(4, 1),
    )


@pytest.mark.parametrize("graph,layout", [(False, ti.Layout.SOA), (True, ti.Layout.AOS)])
@pytest.mark.parametrize("delay", [0, 2])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_exchange_drives_only_selected_worlds(graph, layout, delay):
    torch = _torch()
    worker, slow = torch.cuda.Stream(), torch.cuda.Stream()
    pair, force = _state(layout)
    q, v, u = pair.position.to_numpy(), pair.speed.to_numpy(), force.to_numpy()
    rows = [4, 1]
    commands = {}

    @ti.kernel
    def physics():
        for w in range(6):
            pair.speed[w, 0] += force[w, 0]
            pair.position[w, 0] += pair.speed[w, 0]

    with ti.interop.TorchCudaExchange(**_options(pair, force), graph=graph, delay=delay) as link:
        for k in range(32):
            if link.due:
                frame = link.sample()
                commands[k + delay] = q[rows, 0] - v[rows, 0]
                with torch.cuda.stream(worker), frame.read() as obs, link.write(frame, target=k + delay) as cmd:
                    torch.sub(obs.q[:, :1], obs.v, out=cmd.u)
                if k == 0:
                    first = frame
                else:
                    frame.close()
            link.advance(physics)
            if k in commands:
                u[rows, 0] = commands[k]
            v[:, 0] += u[:, 0]
            q[:, 0] += v[:, 0]
            if k == 19:
                with torch.cuda.stream(slow), first.read() as old:
                    torch.cuda._sleep(2_000_000)
                    saved = old.q.clone()
                first.close()

        assert link.tick == 32 and link.submitted == link.applied == 8 and link.pending == 0
        assert (link.gather_bytes, link.scatter_bytes, link.copy_bytes) == (192, 64, 0)
    np.testing.assert_array_equal(saved.cpu(), [[12, 13], [3, 4]])
    np.testing.assert_array_equal(force.to_numpy(), u)
    np.testing.assert_array_equal(pair.position.to_numpy(), q)
    np.testing.assert_array_equal(pair.speed.to_numpy(), v)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_exchange_retry_cancel_reset_and_atomic_failure():
    torch = _torch()
    pair, force = _state()
    other = ti.field(ti.f32, (6, 2))
    other.fill(11)
    opts = _options(pair, force)
    opts["commands"]["aux"] = (other, 2)
    worker = torch.cuda.Stream()
    with ti.interop.TorchCudaExchange(**opts, period=2, delay=1) as link:
        held = link.sample()
        assert link.advance(lambda: True)
        with pytest.raises(BlockingIOError):
            link.advance(lambda: pytest.fail("must not step without input"))
        with torch.cuda.stream(worker):
            with pytest.raises(ValueError, match="target"):
                with link.write(held, target=0):
                    pytest.fail()
            with pytest.raises(ValueError, match="aux"):
                link.submit(held, u=torch.ones((2, 1), device="cuda"), aux=torch.zeros((1, 2), device="cuda"))
            with pytest.raises(RuntimeError, match="aborted"), link.write(held) as partial:
                partial.u.fill_(91)
                raise RuntimeError("aborted")
            assert link.submitted == 0 and link.pending == 0
            link.submit(held, u=torch.ones((2, 1), device="cuda"), aux=torch.zeros((2, 2), device="cuda"))
        with pytest.raises(ValueError, match="duplicate"):
            link.cancel(held)
        link.invalidate([4])
        assert not link.advance(lambda: False)
        assert (link.tick, link.applied, link.copy_bytes, link.scatter_bytes) == (1, 1, 24, 12)
        assert force[4, 0] == 0 and other[4, 0] == 11
        assert force[1, 0] == 1 and other[1, 0] == 0
        with pytest.raises(ValueError, match="duplicate"):
            link.cancel(held)
        with pytest.raises(RuntimeError, match="retry"):
            link.invalidate([1])
        force[1, 0] = 7
        with pytest.raises(RuntimeError, match="sample"):
            link.sample()
        assert link.advance(lambda: None)
        assert force[1, 0] == 7 and link.applied == 1
        with link.sample() as second:
            link.invalidate([1])
            with pytest.raises(ValueError, match="generation"), link.write(second):
                pytest.fail()
            link.cancel(second)
        for _ in range(2):
            link.advance(lambda: True)
        with pytest.raises(ValueError, match="Late"):
            link.cancel(held)
        held.close()
        assert link.tick == 4 and link.pending == 0 and force[1, 0] == 7


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_exchange_all_readers_must_return_and_storage_must_stay_live():
    torch = _torch()
    pair, force = _state()
    opts = _options(pair, force)
    with pytest.raises(ValueError, match="Aliased"):
        ti.interop.TorchCudaExchange(**dict(opts, commands={"out": (pair.position, 1)}))
    for rows in ((1, 1), (), (-1, 0), (2, 6), (1, True)):
        with pytest.raises(ValueError):
            ti.interop.TorchCudaExchange(**dict(opts, worlds=rows))
    with pytest.raises(ValueError, match="Too few"):
        ti.interop.TorchCudaExchange(**opts, delay=8)
    with pytest.raises(ValueError, match="gather"):
        ti.interop.TorchCudaExchange(**opts, strict_zero_copy=True)

    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    with ti.interop.TorchCudaExchange(**opts, period=1) as link:
        frames = []
        for i in range(3):
            frames.append(link.sample())
            link.cancel(frames[-1])
            link.advance(lambda: pair.position.fill(12))
        with pytest.raises(BufferError):
            link.sample()
        with torch.cuda.stream(s1), frames[0].read() as a:
            with torch.cuda.stream(s2), frames[0].read() as b:
                torch.cuda._sleep(3_000_000)
                x = b.q.clone()
            with pytest.raises(RuntimeError, match="active"):
                frames[0].close()
            y = a.q.clone()
        frames[0].close()
        with link.sample() as frame:
            link.cancel(frame)
        with pytest.raises(RuntimeError, match="closed"), frames[0].read():
            pytest.fail()
        frames[2].close()
        frames[1].close()
    for value in (x, y):
        np.testing.assert_array_equal(value.cpu(), [[12, 13], [3, 4]])


@pytest.mark.parametrize("delay", [0, 2, 4])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_prepared_cycle_retries_and_failed_policy(delay):
    torch = _torch()
    pair, force = _state()
    attempts = []
    launches = []
    stream = torch.cuda.Stream()

    def step():
        attempts.append(float(force[4, 0]))
        return len(attempts) != delay + 1

    def policy(obs, out):
        launches.append(link.tick)
        out.u.fill_(len(launches))
        if len(launches) == 1:
            torch.cuda._sleep(1_000_000)
            out.u.fill_(99)
            raise RuntimeError("failed policy")

    with ti.interop.TorchCudaExchange(**_options(pair, force), delay=delay) as link:
        cycle = link.prepare_cycle(policy, stream, step)
        with pytest.raises(RuntimeError, match="failed policy"):
            cycle()
        assert link.due and link.submitted == link.applied == link.tick == 0
        if delay == 4:
            assert cycle()
        assert not cycle()
        assert link.tick == delay and link.applied == 1
        assert cycle()
        assert attempts == [0.0] * delay + [2.0] * (link.tick - delay + 1)
        assert launches == [0, *range(0, link.tick, 4)]
        assert force[1, 0] == 2 and force[0, 0] == 0


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_exchange_two_consumers_and_generation():
    torch = _torch()
    pair, force = _state()
    field = ti.field(ti.f32)
    builder = ti.FieldsBuilder()
    builder.dense(ti.ij, (6, 3)).place(field)
    tree = builder.finalize()
    field.fill(17)
    result = ti.ndarray(ti.f32, 2)

    @ti.kernel
    def sum_row(values: ti.types.ndarray(ti.f32, 2), out: ti.types.ndarray(ti.f32, 1)):
        for i in range(2):
            out[i] = values[i, 0] + values[i, 1] + values[i, 2]

    args = _options(pair, force)
    args["observations"]["v"] = (field, 1)
    with ti.interop.TorchCudaExchange(**args) as link:
        with link.sample() as frame:
            with torch.cuda.stream(torch.cuda.Stream()), frame.read() as obs:
                saved = obs.v.clone()
            with frame.read_forge() as packed:
                sum_row(packed, result)
            link.cancel(frame)
        for _ in range(4):
            link.advance(lambda: None)
        tree.destroy()
        with pytest.raises(RuntimeError, match="retired"):
            link.sample()
    np.testing.assert_array_equal(result.to_numpy(), [42, 24])
    np.testing.assert_array_equal(saved.cpu(), [[17], [17]])


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_exchange_rejects_unsupported_modes_and_rebinding():
    torch = _torch()
    pair, force = _state()
    options = _options(pair, force)
    with pytest.raises(ValueError, match="JIT Graph"):
        ti.interop.TorchCudaExchange(**options, graph="aot")
    for invalid in ((pair.position, 4), (pair.position, 0), (pair.position, True)):
        with pytest.raises(ValueError):
            ti.interop.TorchCudaExchange(**dict(options, observations={"x": invalid}))
    with ti.interop.TorchCudaExchange(**options) as link:
        with link.sample() as frame:
            with pytest.raises(AttributeError), link.write(frame) as dst:
                dst.u = torch.zeros_like(dst.u)
            with pytest.raises(ValueError, match="Invalid command"):
                link.submit(frame, u=torch.zeros((2, 1), dtype=torch.float64, device="cuda"))
            assert link.pending == 0
            link.cancel(frame)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_exchange_slow_due_command_and_late_reader():
    torch = _torch()
    pair, force = _state()
    stream, observer = torch.cuda.Stream(), torch.cuda.Stream()
    with ti.interop.TorchCudaExchange(**_options(pair, force), delay=2, observation_slots=1) as link:
        for k in range(12):
            with link.sample() as frame:
                with torch.cuda.stream(observer), frame.read() as view:
                    if k == 0:
                        torch.cuda._sleep(3_000_000)
                        snapshot = view.q.clone()
                assert link.advance(lambda: None)
                assert link.advance(lambda: None)
                with pytest.raises(BlockingIOError):
                    link.advance(lambda: pytest.fail("late command"))
                with torch.cuda.stream(stream), link.write(frame) as out:
                    torch.cuda._sleep(1_000_000)
                    out.u.fill_(k + 1)
            assert link.advance(lambda: None)
            assert force[4, 0] == k + 1
            assert link.advance(lambda: pair.position.fill(-1))
        assert link.submitted == link.applied == 12
    np.testing.assert_array_equal(snapshot.cpu(), [[12, 13], [3, 4]])


@pytest.mark.parametrize("owner_policy", [True, False])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_prepared_readers_wait_only_at_slot_reuse_and_drain(monkeypatch, owner_policy):
    torch = _torch()
    pair, force = _state()
    owner, slow, second = torch.cuda.default_stream(), torch.cuda.Stream(), torch.cuda.Stream()
    worker = owner if owner_policy else torch.cuda.Stream()
    waits = []
    real_wait = torch.cuda.Stream.wait_event
    reads = []

    def wait(stream, event):
        if stream == owner:
            waits.append(event)
        real_wait(stream, event)

    def policy(obs, out):
        out.u.copy_(obs.q[:, :1])

    def first(obs, tick, generation):
        assert torch.cuda.current_stream() == slow
        torch.cuda._sleep(2_000_000)
        reads.append((tick, generation, obs.q.clone()))

    def other(obs, tick, generation):
        assert torch.cuda.current_stream() == second
        reads.append((tick, generation, obs.q.clone()))

    with ti.interop.TorchCudaExchange(**_options(pair, force), period=1, observation_slots=2) as link:
        cycle = link.prepare_cycle(policy, worker, lambda: None, readers=((slow, first), (second, other)))
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "wait_event", wait)
            for i in range(6):
                pair.position.fill(i)
                assert cycle()
                # The owner waits for independent readers only on overwrite.
                assert len(waits) == (not owner_policy) * (i + 1) + 2 * max(i - 1, 0)
            link.drain()
            assert len(waits) == (not owner_policy) * 6 + 10
            link.drain()
            assert len(waits) == (not owner_policy) * 6 + 10
        assert force[4, 0] == 5
        assert link.pending == 0
    assert len(reads) == 12
    for idx, (tick, generation, view) in enumerate(reads):
        assert tick == idx // 2 and generation == (0, 0)
        np.testing.assert_array_equal(view.cpu(), tick)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_reader_exception_preserves_submission_and_remaining_callbacks():
    torch = _torch()
    pair, force = _state()
    worker, reader, other = torch.cuda.Stream(), torch.cuda.Stream(), torch.cuda.Stream()
    active = []
    saved = []
    attempts = []

    def policy(obs, cmd):
        cmd.u.fill_(8)

    def partial(obs, tick, generation):
        if tick == 0:
            torch.cuda._sleep(2_000_000)
            saved.append(obs.q.clone())
            raise ValueError("partial read")

    def audit(obs, tick, generation):
        active.append((tick, generation))

    def step():
        attempts.append(link.tick)
        return len(attempts) != 3

    with ti.interop.TorchCudaExchange(**_options(pair, force), delay=2, observation_slots=1) as link:
        with pytest.raises(ValueError, match="one reader"):
            link.controller(policy, worker, readers=((reader, partial), (reader, audit)))
        cycle = link.prepare_cycle(policy, worker, step, readers=((reader, partial), (other, audit)))
        with pytest.raises(ValueError, match="partial read"):
            cycle()
        assert (link.tick, link.submitted, link.applied, link.pending) == (0, 1, 0, 1)
        assert active == [(0, (0, 0))] and not attempts
        link.invalidate([4])
        link.drain()
        assert (link.tick, link.pending, link.applied) == (0, 1, 0)
        assert not cycle()
        assert (link.tick, link.applied, link.submitted) == (2, 1, 1)
        assert force[4, 0] == 0 and force[1, 0] == 8
        assert cycle()
        assert attempts == [0, 1, 2, 2, 3]
        pair.position.fill(99)
        assert cycle()
        assert active == [(0, (0, 0)), (4, (1, 0))]
        assert force[4, 0] == 8
    np.testing.assert_array_equal(saved[0].cpu(), [[12, 13], [3, 4]])


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_mixed_policy_streams_reuse_one_command_and_one_observation():
    torch = _torch()
    pair, force = _state()
    worker, owner = torch.cuda.Stream(), torch.cuda.default_stream()
    history = []
    calls = []

    def policy(obs, out):
        calls.append(link.tick)
        out.u.copy_(obs.q[:, :1])
        if len(calls) == 1:
            raise RuntimeError("cancelled")

    def audit(obs, tick, generation):
        torch.cuda._sleep(1_000_000)
        history.append(obs.q.clone())

    with ti.interop.TorchCudaExchange(**_options(pair, force), period=1, observation_slots=1, command_slots=1) as link:
        cycles = [
            link.prepare_cycle(policy, stream, lambda: None, readers=((worker, audit),)) for stream in (worker, owner)
        ]
        with pytest.raises(RuntimeError, match="cancelled"):
            cycles[0]()
        assert not history and link.due
        for tick in range(8):
            pair.position.fill(tick)
            assert cycles[tick % 2]()
        assert link.submitted == link.applied == 8
    assert len(history) == 8
    for i, tensor in enumerate(history):
        np.testing.assert_array_equal(tensor.cpu(), i)


@pytest.mark.parametrize("graph", [True, False])
@pytest.mark.parametrize("layout", [ti.Layout.SOA, ti.Layout.AOS])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_named_forge_readers_share_one_frame_across_retry_and_reset(graph, layout):
    torch = _torch()
    worker, monitor = torch.cuda.Stream(), torch.cuda.Stream()
    state = ti.types.struct(speed=ti.f32, pad=ti.f32, position=ti.f32, force=ti.f32).field(shape=(6, 3), layout=layout)
    state.position.from_numpy(np.arange(18, dtype=np.float32).reshape(6, 3))
    state.speed.fill(1)
    state.pad.fill(23)
    state.force.fill(-1)
    sums = ti.field(ti.f32, (2, 2))
    last = ti.field(ti.f32, 2)
    history = []

    @ti.kernel
    def accumulate(v: ti.types.ndarray(ti.f32, 2), q: ti.types.ndarray(ti.f32, 2)):
        for i, j in q:
            sums[i, j] += q[i, j] + v[i, 0]

    @ti.kernel
    def save(q: ti.types.ndarray(ti.f32, 2)):
        for i in range(2):
            last[i] = q[i, 1]

    def slow(obs, tick, generation):
        torch.cuda._sleep(1_000_000)
        history.append((tick, generation, obs.q.clone()))

    def policy(obs, dst):
        torch.add(obs.q[:, :1], obs.v, out=dst.u)

    opts = _options(state, state.force)
    with ti.interop.TorchCudaExchange(**opts, period=2, delay=1, observation_slots=1, graph=graph) as link:
        readers = (accumulate, (monitor, slow), save)
        control = link.controller(policy, worker, readers=readers)
        cycle = link.prepare_cycle(policy, worker, lambda: True, readers=readers)
        assert not history and link.due
        control()
        link.invalidate([4])
        assert link.advance(lambda: True)
        assert not link.advance(lambda: False)
        assert link.applied == 1 and link.tick == 1
        assert state.force[4, 0] == -1 and state.force[1, 0] == 4
        assert cycle()
        for n in range(1, 8):
            state.position.fill(n)
            assert cycle()
        assert (link.tick, link.submitted, link.applied, link.pending) == (16, 8, 8, 0)
        assert (link.gather_bytes, link.scatter_bytes, link.copy_bytes) == (192, 60, 0)
    assert len(history) == 8
    for n, (tick, generation, obs) in enumerate(history):
        assert tick == n * 2 and generation == (int(n != 0), 0)
        np.testing.assert_array_equal(obs.cpu(), n if n else [[12, 13], [3, 4]])
    np.testing.assert_array_equal(last.to_numpy(), [7, 7])
    np.testing.assert_array_equal(sums.to_numpy(), [[48, 49], [39, 40]])
    np.testing.assert_array_equal(state.pad.to_numpy(), 23)
    expected = np.full((6, 3), -1, np.float32)
    expected[[4, 1], 0] = 8
    np.testing.assert_array_equal(state.force.to_numpy(), expected)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_forge_reader_rejects_unknowns_and_writes_before_policy():
    torch = _torch()
    pair, force = _state(ti.Layout.AOS)
    owner = torch.cuda.default_stream()

    @ti.kernel
    def missing(no_such_name: ti.types.ndarray(ti.f32, 2)):
        for i in range(2):
            force[i, 1] = no_such_name[i, 0]

    @ti.kernel
    def wrong(q: ti.types.ndarray(ti.f32, 1)):
        for i in q:
            q[i] = 0

    @ti.kernel
    def mutate(q: ti.types.ndarray(ti.f32, 2), v: ti.types.ndarray(ti.f32, 2)):
        for i in range(2):
            v[i, 0] += q[i, 0]

    @ti.kernel
    def corrupt(q: ti.types.ndarray(ti.f32, 2)):
        for i in range(2):
            force[i, 0] = q[i, 0]

    with ti.interop.TorchCudaExchange(**_options(pair, force)) as link:
        for reader, error, match in (
            (missing, ValueError, "Unknown observation"),
            (wrong, TypeError, "2D f32"),
            (mutate, ValueError, "read-only"),
            (corrupt, ValueError, "separate output"),
            (lambda: None, TypeError, "reader kernel"),
        ):
            with pytest.raises(error, match=match):
                link.controller(pytest.fail, owner, readers=(reader,))
        assert link.due and link.submitted == link.gather_bytes == 0
    np.testing.assert_array_equal(force.to_numpy(), 0)


@pytest.mark.parametrize("graph", [True, False])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_forge_reader_failure_and_output_retirement(graph):
    torch = _torch()
    pair, force = _state()
    total = ti.field(ti.f32)
    builder = ti.FieldsBuilder()
    builder.dense(ti.i, 2).place(total)
    tree = builder.finalize()
    total.fill(0)

    @ti.kernel
    def save(v: ti.types.ndarray(ti.f32, 2)):
        for i in range(2):
            total[i] += v[i, 0]

    def broken(obs, tick, generation):
        raise RuntimeError("failed monitor")

    def policy(obs, cmd):
        cmd.u.copy_(obs.v)

    with ti.interop.TorchCudaExchange(**_options(pair, force), graph=graph) as link:
        worker = torch.cuda.Stream()
        cycle = link.prepare_cycle(policy, worker, lambda: True, readers=((worker, broken), save))
        with pytest.raises(RuntimeError, match="failed monitor"):
            cycle()
        assert link.submitted == 1 and link.tick == 0 and cycle()
        link.drain()
        np.testing.assert_array_equal(total.to_numpy(), [1, 1])
        tree.destroy()
        with pytest.raises(RuntimeError, match="retired"):
            cycle()
        assert link.due and link.submitted == link.applied == 1
        assert link.prepare_cycle(policy, worker, lambda: True)()


@pytest.mark.parametrize("graph", [True, False])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_reset_masks_reuse_device_rows_without_sync_or_cross_frame_leaks(monkeypatch, graph):
    from taichi_forge.lang import impl

    torch = _torch()
    pair, force = _state(ti.Layout.AOS)
    worker = torch.cuda.Stream()
    worlds = (3, 0, 5, 1, 2)
    opts = dict(_options(pair, force), worlds=worlds)
    expected = np.zeros(force.shape, np.float32)

    def policy(obs, cmd):
        cmd.u.fill_(link.submitted + 1)

    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected host synchronization or allocation during reset")

    with ti.interop.TorchCudaExchange(**opts, period=2, delay=1, graph=graph) as link:
        control = link.controller(policy, worker)
        # Warm both transfers, then reject the old allocation/upload path.
        control()
        for _ in range(2):
            assert link.advance(lambda: True)
        expected[list(worlds), 0] = 1
        rows = len(worlds)
        masks = ((3, 0, 1), worlds, (0, 5, 2), (3, 2), ())
        for k, mask in enumerate(masks, 2):
            with monkeypatch.context() as patch:
                patch.setattr(impl.get_runtime(), "sync", unexpected)
                patch.setattr(ti, "ndarray", unexpected)
                patch.setattr(torch.cuda, "synchronize", unexpected)
                patch.setattr(torch.cuda.Stream, "synchronize", unexpected)
                control()
                if mask:
                    link.invalidate(mask)
                assert link.advance(lambda: True)
                with torch.cuda.stream(worker):
                    assert not link.advance(lambda: False)
                assert link.advance(lambda: True)
            for w in worlds:
                if w not in mask:
                    expected[w, 0] = k
                    rows += 1
            np.testing.assert_array_equal(force.to_numpy(), expected)
        assert link.submitted == 6 and link.applied == 5 and link.pending == 0
        assert link.scatter_bytes == rows * 4


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_reset_keeps_distinct_masks_for_overlapping_future_commands():
    torch = _torch()
    pair, force = _state(ti.Layout.AOS)
    worker = torch.cuda.Stream()
    seen = []

    def policy(obs, cmd):
        torch.cuda._sleep(500_000)
        cmd.u.copy_(obs.q[:, :1])

    def observe(obs, tick, generation):
        seen.append((tick, generation))

    opts = dict(_options(pair, force), worlds=(4, 1, 3))
    with ti.interop.TorchCudaExchange(**opts, period=1, delay=2, command_slots=3, observation_slots=1) as link:
        control = link.controller(policy, worker, readers=((worker, observe),))
        for k in range(5):
            pair.position.fill(k + 1)
            control()
            if k == 0:
                link.invalidate([4])
            if k == 1:
                link.invalidate([1])
            assert link.advance(lambda: True)
            expected = ([0, 0, 0], [0, 0, 0], [0, 0, 1], [2, 0, 2], [3, 3, 3])[k]
            np.testing.assert_array_equal(force.to_numpy()[[4, 1, 3], 0], expected)
        link.drain()
        assert (link.pending, link.applied, link.submitted) == (2, 3, 5)
        assert link.scatter_bytes == 24
    assert seen == [(0, (0, 0, 0)), (1, (1, 0, 0))] + [(i, (1, 1, 0)) for i in range(2, 5)]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_mask_restored_after_failed_scatter(monkeypatch):
    torch = _torch()
    pair, force = _state()
    with ti.interop.TorchCudaExchange(**_options(pair, force), period=1) as link:
        control = link.controller(lambda obs, cmd: cmd.u.fill_(7), torch.cuda.Stream())
        control()
        link.invalidate([4])

        def fail(slot):
            raise RuntimeError("scatter not launched")

        with monkeypatch.context() as patch:
            patch.setattr(link._input, "run", fail)
            with pytest.raises(RuntimeError, match="not launched"):
                link.advance(lambda: pytest.fail("must not step"))
        assert (link.tick, link.applied, link.pending) == (0, 0, 1)
        assert link.advance(lambda: True)
        assert force[1, 0] == 7 and force[4, 0] == 0
        control()
        assert link.advance(lambda: True)
        assert force[4, 0] == 7
        assert (link.tick, link.applied, link.pending) == (2, 2, 0)


@pytest.mark.parametrize("delay", [0, 2])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_scheduled_reset_before_sample_and_scatter_survives_retries(delay):
    torch = _torch()
    pair, force = _state(ti.Layout.AOS)
    worker = torch.cuda.Stream()
    monitor = torch.cuda.Stream()
    schedule = {0: (4, 0), 1: (5,), 2: (1,), 4: (1, 4)}
    queries, resets, attempts, observations = [], [], [], []

    def reset_at(tick):
        queries.append(tick)
        return schedule.get(tick)

    def reset(ids):
        assert torch.cuda.current_stream() == torch.cuda.default_stream()
        with pytest.raises(RuntimeError, match="physics step"):
            link.sample()
        resets.append(ids)
        for w in ids:
            pair.position[w, 0] = 100 + link.tick
            force[w, 0] = -5

    def step():
        attempts.append((link.tick, force[4, 0], force[1, 0]))
        return len(attempts) != 2 and len(attempts) != 4

    def observe(obs, tick, generation):
        torch.cuda._sleep(1_000_000)
        observations.append((tick, generation, obs.q[:, 0].clone()))

    policies = []

    def policy(obs, cmd):
        policies.append(link.tick)
        cmd.u.copy_(obs.q[:, :1])
        if len(policies) == 1:
            raise RuntimeError("retry policy")

    with ti.interop.TorchCudaExchange(
        **_options(pair, force), delay=delay, reset_at=reset_at, reset=reset, observation_slots=1
    ) as link:
        cycle = link.prepare_cycle(policy, worker, step, readers=((monitor, observe),))
        with pytest.raises(RuntimeError, match="retry policy"):
            cycle()
        assert not cycle()
        assert link.tick == 1
        with pytest.raises(RuntimeError, match="retry"):
            link.invalidate((1,))
        assert not cycle()
        assert link.tick == 2
        assert cycle() and cycle()
        assert link.tick == 8 and link.submitted == link.applied == 2
        assert link.scatter_bytes == (16 if delay == 0 else 12)
    assert queries == list(range(8))
    assert resets == list(schedule.values())
    assert policies == [0, 0, 4]
    assert attempts[0] == ((0, 100, 3) if delay == 0 else (0, -5, 0))
    assert attempts[1] == attempts[2]
    assert attempts[3] == attempts[4] == (2, 100, -5)
    assert attempts[-1] == (7, 104, 104)
    assert [(t, g) for t, g, _ in observations] == [(0, (1, 0)), (4, (2, 2))]
    np.testing.assert_array_equal(observations[0][2].cpu(), [100, 3])
    np.testing.assert_array_equal(observations[1][2].cpu(), [104, 104])
    assert force[0, 0] == force[5, 0] == -5


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_scheduled_reset_preflight_and_missing_command():
    torch = _torch()
    pair, force = _state()
    opts = _options(pair, force)
    schedule = {0: (4, 4), 1: (4,)}
    calls = []

    def reset(ids):
        calls.append(ids)
        if len(calls) == 1:
            raise ValueError("reset failed")
        if len(calls) == 2:
            return False

    with pytest.raises(TypeError, match="both"):
        ti.interop.TorchCudaExchange(**opts, reset=reset)
    with ti.interop.TorchCudaExchange(**opts, delay=1, reset_at=schedule.get, reset=reset) as link:
        for ids in ((4, 4), (4, 6), (-1,), (True,)):
            schedule[0] = ids
            with pytest.raises(ValueError):
                link.sample()
        assert not calls
        schedule[0] = (1,)
        with pytest.raises(ValueError, match="reset failed"):
            link.sample()
        with pytest.raises(RuntimeError, match="rejected"):
            link.sample()
        assert link.generation == (0, 0) and link.due and link.gather_bytes == 0
        with link.sample() as frame:
            assert frame.generation == (0, 1)
            assert link.advance(lambda: None)
            with pytest.raises(BlockingIOError):
                link.advance(lambda: None)
            assert link.generation == (0, 1)
            with torch.cuda.stream(torch.cuda.Stream()), link.write(frame) as cmd:
                cmd.u.fill_(7)
            assert link.advance(lambda: None)
        assert link.generation == (1, 1) and calls == [(1,)] * 3 + [(4,)]
        assert force[4, 0] == 0 and force[1, 0] == 7


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_handoff_waits_for_actual_last_uses_without_releasing_slots(monkeypatch):
    torch = _torch()
    pair, force = _state(ti.Layout.AOS)
    owner = torch.cuda.default_stream()
    first, second, downstream = (torch.cuda.Stream() for _ in range(3))
    records, waits, seen = {}, [], []
    record = torch.cuda.Event.record
    wait = torch.cuda.Stream.wait_event

    def on_record(event, stream):
        records[stream.cuda_stream] = event
        return record(event, stream)

    def on_wait(stream, event):
        waits.append((stream.cuda_stream, event))
        return wait(stream, event)

    def no_wait(*args):
        pytest.fail("Unexpected synchronization while enqueueing a handoff")

    with ti.interop.TorchCudaExchange(**_options(pair, force), period=1, delay=3, command_slots=4) as link:
        with pytest.raises(ValueError, match="CUDA stream"):
            link.wait_on(None)
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Event, "record", on_record)
            patch.setattr(torch.cuda.Stream, "wait_event", on_wait)
            patch.setattr(torch.cuda.Stream, "synchronize", no_wait)
            patch.setattr(torch.cuda.Event, "synchronize", no_wait)
            patch.setattr(torch.cuda, "synchronize", no_wait)
            frames = []
            for _ in range(3):
                frames.append(link.sample())
                link.advance(lambda: None)
            with pytest.raises(RuntimeError, match="leases"):
                link.wait_on(downstream)
            for i in (2, 0, 1):
                frame = frames[i]
                with torch.cuda.stream(first), frame.read() as obs, link.write(frame) as cmd:
                    cmd.u.copy_(obs.q[:, :1])
                with torch.cuda.stream(second), frame.read() as obs:
                    if i == 1:
                        torch.cuda._sleep(3_000_000)
                    seen.append(obs.q.clone())
                frame.close()
            assert (link.pending, link.applied, link.tick) == (3, 0, 3)
            waits.clear()
            link.wait_on(downstream)
            assert len(waits) == 3
            assert all(target == downstream.cuda_stream for target, _ in waits)
            assert {id(e) for _, e in waits} == {id(records[s.cuda_stream]) for s in (first, second, owner)}
            with torch.cuda.stream(downstream):
                result = torch.stack(seen)
            waits.clear()
            link.wait_on(first)
            assert len(waits) == 2
            assert {id(e) for _, e in waits} == {id(records[s.cuda_stream]) for s in (second, owner)}
            waits.clear()
            with link.sample() as frame:
                link.cancel(frame)
            # A handoff cannot free the original slot on the producer.
            assert len(waits) == 2 and all(target == owner.cuda_stream for target, _ in waits)
            assert link.advance(lambda: None) and link.applied == 1
        link.drain()
        assert (link.pending, link.tick) == (3, 4)
    downstream.synchronize()
    np.testing.assert_array_equal(result.cpu(), np.array([[[12, 13], [3, 4]]] * 3))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_handoff_from_failed_writer_and_repeated_wrap(monkeypatch):
    torch = _torch()
    pair, force = _state()
    reader, downstream = torch.cuda.Stream(), torch.cuda.Stream()
    waits = []
    wait = torch.cuda.Stream.wait_event

    def track(stream, event):
        if stream == downstream:
            waits.append(event)
        return wait(stream, event)

    history = []

    def abort(obs, cmd):
        torch.cuda._sleep(2_000_000)
        history.append(obs.q.clone())
        cmd.u.fill_(13)
        raise ValueError("abort")

    with ti.interop.TorchCudaExchange(**_options(pair, force), period=1, observation_slots=1) as link:
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "wait_event", track)
            control = link.controller(abort, reader)
            for k in range(4):
                pair.position.fill(k)
                with pytest.raises(ValueError, match="abort"):
                    control()
                link.wait_on(downstream)
                with torch.cuda.stream(downstream):
                    history[-1] = history[-1].clone()
                assert len(waits) == 2 * (k + 1)
            assert link.due and link.pending == link.submitted == link.tick == 0
        with link.sample() as frame:
            with link.write(frame) as cmd:
                cmd.u.fill_(42)
        assert link.advance(lambda: None)
    downstream.synchronize()
    for k, values in enumerate(history):
        np.testing.assert_array_equal(values.cpu(), k)
    assert force[1, 0] == force[4, 0] == 42


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_reusing_policy_stream_keeps_later_reader_fence(monkeypatch):
    torch = _torch()
    owner, worker = torch.cuda.default_stream(), torch.cuda.Stream()
    pair, force = _state()
    history, waits = [], []
    original = torch.cuda.Stream.wait_event

    def track(stream, event):
        waits.append(stream.cuda_stream)
        return original(stream, event)

    def observe(obs, tick, generation):
        torch.cuda._sleep(1_000_000)
        history.append(obs.q.clone())

    with ti.interop.TorchCudaExchange(**_options(pair, force), period=1, observation_slots=1) as link:
        cycle = link.prepare_cycle(lambda obs, cmd: cmd.u.fill_(3), worker, lambda: None, readers=((worker, observe),))
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "wait_event", track)
            for k in range(4):
                pair.position.fill(k)
                cycle()
            link.drain()
        assert waits.count(worker.cuda_stream) == 4
        # Four due commands plus three reuses and a final drain.
        assert waits.count(owner.cuda_stream) == 8
    for k, observed in enumerate(history):
        np.testing.assert_array_equal(observed.cpu(), k)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_result_scope_protects_repeated_updates_even_on_exception(monkeypatch):
    torch = _torch()
    pair, force = _state()
    owner = torch.cuda.default_stream()
    worker, monitor, downstream = (torch.cuda.Stream() for _ in range(3))
    a, b = (torch.empty((2, 2), device="cuda") for _ in range(2))
    history = torch.empty((12, 2, 2), device="cuda")

    def no_wait(*args):
        pytest.fail("Unexpected host synchronization in the result scope")

    def observe(obs, tick, generation):
        a.copy_(obs.q)

    def audit(obs, tick, generation):
        b.fill_(tick)

    with ti.interop.TorchCudaExchange(**_options(pair, force), period=1) as link:
        cycle = link.prepare_cycle(
            lambda obs, cmd: cmd.u.fill_(1), owner, lambda: None, readers=((worker, observe), (monitor, audit))
        )
        with pytest.raises(ValueError, match="CUDA stream"), link.read_results(None):
            pass
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "synchronize", no_wait)
            patch.setattr(torch.cuda.Event, "synchronize", no_wait)
            patch.setattr(torch.cuda, "synchronize", no_wait)
            for i, stream in enumerate((downstream, owner, monitor, worker) * 3):
                pair.position.fill(i + 5)
                assert cycle()
                try:
                    with link.read_results(stream):
                        assert torch.cuda.current_stream() == stream
                        with pytest.raises(RuntimeError, match="result scope"):
                            cycle()
                        torch.cuda._sleep(2_000_000)
                        torch.add(a, b, out=history[i])
                        if i == 4:
                            raise LookupError("after enqueue")
                except LookupError:
                    assert i == 4
                assert torch.cuda.current_stream() == owner
            assert link.tick == link.applied == link.submitted == 12
        link.drain()
        assert downstream.query()
    for i, value in enumerate(history.cpu()):
        np.testing.assert_array_equal(value, i * 2 + 5)


@pytest.mark.parametrize("failure", ["record", "wait"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_result_scope_failed_return_finishes_only_consumer(monkeypatch, failure):
    torch = _torch()
    pair, force = _state()
    owner = torch.cuda.default_stream()
    downstream = torch.cuda.Stream()
    finished = []
    sync = torch.cuda.Stream.synchronize
    record = torch.cuda.Event.record
    wait = torch.cuda.Stream.wait_event

    def on_record(event, stream):
        if stream == downstream and failure == "record":
            raise ValueError("record")
        return record(event, stream)

    def on_wait(stream, event):
        if stream == owner and failure == "wait":
            raise ValueError("wait")
        return wait(stream, event)

    def on_finish(stream):
        finished.append(stream)
        return sync(stream)

    with ti.interop.TorchCudaExchange(**_options(pair, force)) as link:
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Event, "record", on_record)
            patch.setattr(torch.cuda.Stream, "wait_event", on_wait)
            patch.setattr(torch.cuda.Stream, "synchronize", on_finish)
            with pytest.raises(ValueError, match=failure), link.read_results(downstream):
                torch.cuda._sleep(2_000_000)
            assert finished == [downstream] and downstream.query()
        with link.read_results(owner):
            assert torch.cuda.current_stream() == owner
        assert link.tick == link.submitted == 0


@pytest.mark.parametrize("placement", ["owner", "reader", "side"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_sample_summary_precedes_next_update_but_not_physics(monkeypatch, placement):
    torch = _torch()
    pair, force = _state()
    owner = torch.cuda.default_stream()
    x, y, side = (torch.cuda.Stream() for _ in range(3))
    target = {"owner": owner, "reader": x, "side": side}[placement]
    a, b, c = (torch.empty((2, 2), device="cuda") for _ in range(3))
    snapshots = []
    attempts, reports, waits = [], [], []
    wait = torch.cuda.Stream.wait_event

    def track(stream, event):
        if stream == owner:
            waits.append(event)
        return wait(stream, event)

    def observe(obs, tick, generation):
        torch.cuda._sleep(1_000_000)
        a.copy_(obs.q)

    def audit(obs, tick, generation):
        b.fill_(tick)

    def extra(obs, tick, generation):
        c.fill_(generation[0])

    def result(obs, tick, generation):
        assert torch.cuda.current_stream() == target
        reports.append((tick, generation))
        torch.cuda._sleep(2_000_000)
        snapshots.append(a + b + c)

    def step():
        attempts.append(link.tick)
        if len(attempts) == 3:
            return False
        pair.position.fill(link.tick + 1)

    def no_wait(*args):
        pytest.fail("Unexpected host wait")

    with ti.interop.TorchCudaExchange(
        **_options(pair, force), period=2, delay=1, reset_at={2: (4,), 6: (1,)}.get, reset=lambda ids: None
    ) as link:
        cycle = link.prepare_cycle(
            lambda obs, cmd: cmd.u.fill_(11),
            owner,
            step,
            readers=((x, observe), (y, audit), (owner, extra)),
            after_readers=(target, result),
            summary_every=2,
        )
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "wait_event", track)
            patch.setattr(torch.cuda.Stream, "synchronize", no_wait)
            patch.setattr(torch.cuda.Event, "synchronize", no_wait)
            patch.setattr(torch.cuda, "synchronize", no_wait)
            assert cycle()
            assert not cycle()
            if target != owner:
                assert waits == []
            assert cycle()
            if target != owner:
                assert waits == []
            for _ in range(8):
                assert cycle()
        assert (link.tick, link.submitted, link.applied, link.pending) == (20, 10, 10, 0)
        assert attempts == [0, 1, 2, *range(2, 20)]
        assert reports == [(2, (1, 0))] + [(t, (1, 1)) for t in (6, 10, 14, 18)]
        with link.read_results(side):
            final = snapshots[-1].clone()
    for (t, _), values in zip(reports, snapshots):
        np.testing.assert_array_equal(values.cpu(), 2 * t + 1)
    np.testing.assert_array_equal(final.cpu(), 37)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_sample_summary_errors_and_alternating_controllers():
    torch = _torch()
    pair, force = _state()
    worker, monitor, side = (torch.cuda.Stream() for _ in range(3))
    total = torch.empty((2, 2), device="cuda")
    samples, seen = [], []

    def policy(obs, cmd):
        cmd.u.fill_(7)

    def read(obs, tick, generation):
        total.fill_(tick)
        if tick == 0:
            raise ValueError("reader failed")

    def finish(obs, tick, generation):
        seen.append(tick)
        torch.cuda._sleep(3_000_000)
        samples.append(total.clone())
        if tick == 1:
            raise ValueError("summary failed")

    with ti.interop.TorchCudaExchange(**_options(pair, force), period=1, observation_slots=1) as link:
        readers = ((monitor, read),)
        for pair_arg in ((side, None), (object(), finish), (side,), finish):
            with pytest.raises(ValueError):
                link.controller(policy, worker, readers=readers, after_readers=pair_arg)
        with pytest.raises(ValueError):
            link.controller(policy, worker, readers=readers, summary_every=2)
        with pytest.raises(ValueError):
            link.controller(policy, worker, readers=readers, after_readers=(side, finish), summary_every=True)
        cycle = link.prepare_cycle(policy, worker, lambda: None, readers=readers, after_readers=(side, finish))
        other = link.prepare_cycle(policy, worker, lambda: None, readers=readers)
        with pytest.raises(ValueError, match="reader failed"):
            cycle()
        assert cycle() and not seen
        with pytest.raises(ValueError, match="summary failed"):
            cycle()
        assert link.tick == 1 and link.pending == 1 and link.submitted == 2
        assert cycle() and other() and cycle()
        assert (link.tick, link.applied, link.pending) == (4, 4, 0)
        assert seen == [1, 3]
        link.wait_on(monitor)
        with torch.cuda.stream(monitor):
            copy = samples[-1].clone()
        link.drain()
        assert side.query()
        assert force[4, 0] == 7
    monitor.synchronize()
    for value, tick in zip(samples, seen):
        np.testing.assert_array_equal(value.cpu(), tick)
    np.testing.assert_array_equal(copy.cpu(), 3)


@pytest.mark.parametrize("placement", ["owner", "external", "shared"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_feedback_reads_previous_summary_before_overwrite(placement):
    torch = _torch()
    pair, force = _state()
    owner = torch.cuda.default_stream()
    reader, side = torch.cuda.Stream(), torch.cuda.Stream()
    worker = {"owner": owner, "external": torch.cuda.Stream(), "shared": reader}[placement]
    feedback = torch.zeros((2, 1), device="cuda")
    sample = torch.empty_like(feedback)
    previous = []
    commands, summaries = [], []
    attempts = []

    def update(obs, tick, generation):
        sample.fill_(tick + 1)

    def summarize(obs, tick, generation):
        feedback.copy_(sample)
        previous[:] = generation
        summaries.append(tick)

    def control(obs, cmd):
        # Use a delayed read so that the next summary could otherwise replace it.
        torch.cuda._sleep(4_000_000)
        cmd.u.copy_(feedback)
        for i, (before, now) in enumerate(zip(previous, link.generation)):
            if before != now:
                cmd.u[i].zero_()
        commands.append(cmd.u.clone())

    def step():
        attempts.append(link.tick)
        return len(attempts) != 4

    with ti.interop.TorchCudaExchange(
        **_options(pair, force), period=2, delay=1, reset_at={3: (4,), 6: (1,)}.get, reset=lambda ids: None
    ) as link:
        cycle = link.prepare_cycle(control, worker, step, readers=((reader, update),), after_readers=(side, summarize))
        assert cycle()
        assert not cycle()
        assert cycle()
        for _ in range(6):
            assert cycle()
        assert link.tick == 16 and link.applied == link.submitted == 8 and link.pending == 0
    assert summaries == list(range(0, 16, 2))
    np.testing.assert_array_equal(
        torch.stack(commands).cpu()[:, :, 0], [[0, 0], [1, 1], [0, 3], [5, 0], [7, 7], [9, 9], [11, 11], [13, 13]]
    )


@pytest.mark.parametrize("delay,placement", [(0, "owner"), (2, "side"), (4, "side"), (4, "owner")])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_summary_orders_alternating_streams_across_samples(monkeypatch, delay, placement):
    torch = _torch()
    pair, force = _state()
    owner = torch.cuda.default_stream()
    slow, fast, side = (torch.cuda.Stream() for _ in range(3))
    summary = owner if placement == "owner" else side
    feedback = torch.zeros((2, 1), device="cuda")
    values = torch.zeros((2, 2, 1), device="cuda")
    commands = torch.empty((8, 2, 1), device="cuda")
    history = torch.empty((4, 2, 1), device="cuda")
    last, waits = [], []
    record, wait = torch.cuda.Event.record, torch.cuda.Stream.wait_event

    def track_record(event, stream):
        if stream == slow:
            last[:] = [event]
        return record(event, stream)

    def track_wait(stream, event):
        if stream == summary and last and event is last[0]:
            waits.append(link.tick)
        return wait(stream, event)

    def no_wait(*args):
        pytest.fail("Unexpected host wait")

    def policy(obs, cmd):
        if delay == 4 and link.tick % 8 == 0:
            # The previous policy is still reading the old summary when the
            # other worker reaches the next reduction.
            torch.cuda._sleep(5_000_000)
        cmd.u.copy_(feedback)
        commands[link.tick // 4].copy_(cmd.u)

    def observe(obs, tick, generation):
        if delay != 4 and tick % 8 == 0:
            torch.cuda._sleep(5_000_000)
        values[tick // 4 % 2].fill_(tick + 1)

    def summarize(obs, tick, generation):
        torch.add(values[0], values[1], out=feedback)
        history[tick // 8].copy_(feedback)

    with ti.interop.TorchCudaExchange(**_options(pair, force), delay=delay) as link:
        cycles = [
            link.prepare_cycle(
                policy,
                worker,
                lambda: None,
                readers=((worker, observe),),
                after_readers=(summary, summarize),
                summary_every=2,
            )
            for worker in (slow, fast)
        ]
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Event, "record", track_record)
            patch.setattr(torch.cuda.Stream, "wait_event", track_wait)
            patch.setattr(torch.cuda.Stream, "synchronize", no_wait)
            patch.setattr(torch.cuda.Event, "synchronize", no_wait)
            patch.setattr(torch.cuda, "synchronize", no_wait)
            for i in range(8):
                assert cycles[i % 2]()
        assert waits == [4, 12, 20, 28]
        assert (link.tick, link.submitted, link.pending) == (32, 8, int(delay == 4))
    np.testing.assert_array_equal(history.cpu()[:, 0, 0], [6, 22, 38, 54])
    np.testing.assert_array_equal(commands.cpu()[:, 0, 0], [0, 0, 6, 6, 22, 22, 38, 38])


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_summary_joins_latest_prepared_use_only(monkeypatch):
    torch = _torch()
    pair, force = _state()
    owner = torch.cuda.default_stream()
    worker, manual, summary = (torch.cuda.Stream() for _ in range(3))
    records, waits = [], []
    record, wait = torch.cuda.Event.record, torch.cuda.Stream.wait_event

    def track_record(event, stream):
        if stream == worker:
            records.append(event)
        return record(event, stream)

    def track_wait(stream, event):
        if stream == summary:
            waits.append(event)
        return wait(stream, event)

    def policy(obs, cmd):
        cmd.u.fill_(1)

    with ti.interop.TorchCudaExchange(
        **_options(pair, force), period=1, delay=3, command_slots=4, observation_slots=4
    ) as link:
        first = link.controller(policy, worker)
        last = link.controller(policy, owner, after_readers=(summary, lambda *args: None))
        with link.sample() as frame, torch.cuda.stream(manual), frame.read():
            link.cancel(frame)
        assert link.advance(lambda: None)
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Event, "record", track_record)
            patch.setattr(torch.cuda.Stream, "wait_event", track_wait)
            for _ in range(2):
                first()
                assert link.advance(lambda: None)
            last()
        # One owner edge and only the latest worker event. Manual leases
        # still belong to their own slot, even after the frame is closed.
        assert len(waits) == 2 and records and records[-1] in waits
        assert link.advance(lambda: None)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_failed_summary_wait_preserves_all_reader_events(monkeypatch):
    torch = _torch()
    pair, force = _state()
    a, b, side, consumer = (torch.cuda.Stream() for _ in range(4))
    owner = torch.cuda.default_stream()
    events, seen = {}, []
    record, wait = torch.cuda.Event.record, torch.cuda.Stream.wait_event

    def remember(event, stream):
        if stream in (a, b):
            events[stream.cuda_stream] = event
        return record(event, stream)

    def interrupt(stream, event):
        if stream == side and event in events.values():
            seen.append(event)
            if len(seen) == 2:
                raise RuntimeError("reader wait")
        if stream == consumer:
            seen.append(event)
        return wait(stream, event)

    with ti.interop.TorchCudaExchange(**_options(pair, force), period=1) as link:
        cycles = [
            link.prepare_cycle(
                lambda obs, cmd: cmd.u.fill_(1),
                owner,
                lambda: None,
                readers=((worker, lambda *args: None),),
                after_readers=(side, lambda *args: pytest.fail("summary ran")),
                summary_every=2,
            )
            for worker in (a, b)
        ]
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Event, "record", remember)
            patch.setattr(torch.cuda.Stream, "wait_event", interrupt)
            assert cycles[0]()
            with pytest.raises(RuntimeError, match="reader wait"):
                cycles[1]()
            assert link.tick == 1 and link.submitted == 2
            seen.clear()
            link.wait_on(consumer)
            assert len(events) == 2 and all(event in seen for event in events.values())
        assert cycles[1]() and link.tick == link.applied == 2


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_summary_record_error_and_retrying_next_gather(monkeypatch):
    torch = _torch()
    pair, force = _state()
    owner, side, reader = torch.cuda.default_stream(), torch.cuda.Stream(), torch.cuda.Stream()
    sync, record, wait = torch.cuda.Stream.synchronize, torch.cuda.Event.record, torch.cuda.Stream.wait_event
    finished, reports = [], []

    def finish(obs, tick, generation):
        reports.append(tick)
        torch.cuda._sleep(1_000_000)

    def on_record(event, stream):
        if stream == side:
            raise RuntimeError("summary record")
        return record(event, stream)

    def on_wait(stream, event):
        if stream == owner:
            raise RuntimeError("summary wait")
        return wait(stream, event)

    def on_sync(stream):
        finished.append(stream)
        return sync(stream)

    with ti.interop.TorchCudaExchange(**_options(pair, force), period=1) as link:
        cycle = link.prepare_cycle(
            lambda obs, cmd: cmd.u.fill_(7),
            owner,
            lambda: None,
            readers=((reader, lambda obs, tick, generation: None),),
            after_readers=(side, finish),
        )
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Event, "record", on_record)
            patch.setattr(torch.cuda.Stream, "synchronize", on_sync)
            with pytest.raises(RuntimeError, match="summary record"):
                cycle()
            assert finished == [side] and side.query()
        assert link.submitted == 1 and link.applied == 0
        assert cycle() and cycle()
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "wait_event", on_wait)
            with pytest.raises(RuntimeError, match="summary wait"):
                cycle()
            assert link.due and link.tick == link.submitted == 2
        assert cycle()
        assert reports == [0, 1, 2]


@pytest.mark.parametrize("placement", ["owner", "external", "same"])
@pytest.mark.parametrize("delay", [0, 2])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_after_policy_borrows_frame_until_actual_last_read(placement, delay):
    torch = _torch()
    pair, force = _state()
    monitor = torch.cuda.Stream()
    policy_stream = {"owner": torch.cuda.default_stream(), "same": monitor, "external": torch.cuda.Stream()}[placement]
    held = []

    def observe(obs, tick, generation):
        torch.cuda._sleep(1_000_000)
        held.append(obs.q.clone())

    with ti.interop.TorchCudaExchange(
        **_options(pair, force), period=1, delay=delay, observation_slots=1, command_slots=3
    ) as link:
        cycle = link.prepare_cycle(
            lambda obs, cmd: cmd.u.fill_(7), policy_stream, lambda: None, after_readers=(monitor, observe)
        )
        for i in range(9):
            pair.position.fill(i)
            assert cycle()
        assert link.applied == 9 - delay and link.pending == delay
    assert monitor.query() and len(held) == 9
    for i, obs in enumerate(held):
        np.testing.assert_array_equal(obs.cpu(), i)


@pytest.mark.parametrize("graph", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_reported_reset_preserves_live_frames_and_overlapping_commands(graph):
    torch = _torch()
    pair, force = _state()
    worker, reader = torch.cuda.Stream(), torch.cuda.Stream()
    calls, observations = [], []

    def reset(ids):
        assert torch.cuda.current_stream() == torch.cuda.default_stream()
        calls.append(ids)
        for i in ids:
            force[i, 0] = -7
            pair.position[i, 0] = 40 + i

    with ti.interop.TorchCudaExchange(**_options(pair, force), period=1, delay=2, command_slots=3, graph=graph) as link:
        for i in range(2):
            with link.sample() as frame:
                with torch.cuda.stream(worker), link.write(frame) as cmd:
                    cmd.u.fill_(i + 1)
                with torch.cuda.stream(reader), frame.read() as obs:
                    torch.cuda._sleep(1_000_000)
                    observations.append(obs.q.clone())
            assert link.advance(lambda: None)
        with torch.cuda.stream(worker):
            done = np.array([False, False, True, False, True, False])
            assert link.reset_worlds(done, reset) == (2, 4)
            assert torch.cuda.current_stream() == worker
        assert (link.tick, link.pending, link.generation) == (2, 2, (1, 0))
        with link.sample() as frame:
            with link.write(frame) as cmd:
                cmd.u.fill_(3)
        assert not link.advance(lambda: False)
        assert (force[4, 0], force[1, 0], force[2, 0]) == (-7, 1, -7)
        with pytest.raises(RuntimeError, match="retry"):
            link.reset_worlds((1,), reset)
        assert link.advance(lambda: True)
        assert link.reset_worlds(np.array([5, 1], dtype=np.int32), reset) == (5, 1)
        assert link.generation == (1, 1)
        for _ in range(2):
            with link.sample() as frame:
                link.cancel(frame)
            assert link.advance(lambda: None)
        assert (force[4, 0], force[1, 0]) == (3, -7)
        assert (link.applied, link.scatter_bytes, link.submitted) == (2, 8, 3)
    assert calls == [(2, 4), (5, 1)]
    for observed in observations:
        np.testing.assert_array_equal(observed.cpu(), [[12, 13], [3, 4]])


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_reported_reset_validates_before_mutation_and_never_polls_devices():
    torch = _torch()
    pair, force = _state()
    calls = []

    class DeviceOnly:
        @property
        def device(self):
            return "cuda"

        def __iter__(self):
            pytest.fail("must not iterate device data")

    def reset(ids):
        calls.append(ids)
        with pytest.raises(RuntimeError, match="reset"):
            link.reset_worlds(ids, reset)
        if len(calls) == 1:
            raise LookupError("restore")
        return len(calls) > 2

    with ti.interop.TorchCudaExchange(**_options(pair, force)) as link:
        for bad in (
            np.ones(2, bool),
            np.zeros((6, 1), bool),
            np.array([1.0, 4.0]),
            np.array([4, 4]),
            np.ma.array([1], mask=True),
            np.array([3, 6]),
            [True, False],
            [-1],
        ):
            with pytest.raises(ValueError):
                link.reset_worlds(bad, reset)
        for bad in (
            DeviceOnly(),
            torch.ones(6, device="cuda", requires_grad=True),
            torch.zeros(6, device="cuda", dtype=torch.bool),
        ):
            with pytest.raises(TypeError, match="host"):
                link.reset_worlds(bad, reset)
        with pytest.raises(TypeError, match="callback"):
            link.reset_worlds([1], None)
        assert link.reset_worlds(np.zeros(6, bool), reset) == link.reset_worlds([], reset) == ()
        assert calls == []
        with pytest.raises(LookupError):
            link.reset_worlds([1], reset)
        with pytest.raises(RuntimeError, match="rejected"):
            link.reset_worlds([1], reset)
        with pytest.raises(RuntimeError, match="rejected"):
            link.reset_worlds([1], lambda group: np.bool_(False))
        assert link.generation == (0, 0)
        with link.sample() as frame:
            assert link.reset_worlds([1], reset) == (1,)
            with pytest.raises(ValueError, match="Stale"), link.write(frame):
                pass
            link.cancel(frame)
        assert link.generation == (0, 1)
        assert link.advance(lambda: None)
        assert calls == [(1,)] * 3


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_reset_schedule_accepts_host_mask_and_retries_same_boundary():
    _torch()
    pair, force = _state()
    ids = []
    queries = []

    def report(tick):
        queries.append(tick)
        return np.array([False, True, True, False, False, False]) if tick == 0 else None

    with ti.interop.TorchCudaExchange(**_options(pair, force), reset_at=report, reset=ids.append) as link:
        with link.sample() as frame:
            with link.write(frame) as cmd:
                with pytest.raises(RuntimeError, match="active"):
                    link.reset_worlds([1], ids.append)
                cmd.u.fill_(3)
        assert not link.advance(lambda: False)
        assert link.advance(lambda: True)
        assert (ids, queries, link.generation) == ([(1, 2)], [0], (0, 1))


@pytest.mark.parametrize("graph", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_application_commands_compact_only_live_rows_on_owner(graph):
    torch = _torch()
    worker = torch.cuda.Stream()
    pair, force = _state(ti.Layout.AOS)
    opts = dict(_options(pair, force), worlds=(4, 1, 3, 0, 5), commands={"u": 2, "bias": 1})
    received = []

    def apply(ids, cmd):
        assert torch.cuda.current_stream() == torch.cuda.default_stream()
        assert cmd.u.is_contiguous() and cmd.bias.is_contiguous()
        torch.cuda._sleep(1_000_000)
        received.append((link.tick, ids, cmd.u.clone(), cmd.bias.clone()))

    with ti.interop.TorchCudaExchange(**opts, period=1, delay=2, command_slots=3, apply=apply, graph=graph) as link:
        for i in range(6):
            with link.sample() as frame, torch.cuda.stream(worker):
                if i < 3:
                    with frame.read() as obs, link.write(frame) as cmd:
                        cmd.u.copy_(obs.q).add_(i)
                        cmd.bias.fill_(i)
                elif i == 3:
                    link.submit(
                        frame, u=torch.full((5, 2), 7.0, device="cuda"), bias=torch.full((5, 1), -2.0, device="cuda")
                    )
                else:
                    link.cancel(frame)
            if i == 0:
                link.reset_worlds((1, 0), lambda ids: None)
            if i == 1:
                link.reset_worlds((4, 3, 5), lambda ids: None)
            if i == 2:
                link.reset_worlds((1, 0, 4, 5), lambda ids: None)
            with torch.cuda.stream(worker):
                assert link.advance(lambda: None)
                assert torch.cuda.current_stream() == worker
        assert (link.tick, link.pending, link.submitted, link.applied, link.cancelled) == (6, 2, 4, 2, 2)
        assert (link.scatter_bytes, link.copy_bytes) == (0, 60)
    assert [(t, ids) for t, ids, _, _ in received] == [(4, (3,)), (5, opts["worlds"])]
    np.testing.assert_array_equal(received[0][2].cpu(), [[11, 12]])
    np.testing.assert_array_equal(received[0][3].cpu(), [[2]])
    np.testing.assert_array_equal(received[1][2].cpu(), 7)
    np.testing.assert_array_equal(received[1][3].cpu(), -2)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_application_command_retry_keeps_submission_and_physics_retry_skips_apply():
    torch = _torch()
    pair, force = _state()
    opts = dict(_options(pair, force), worlds=(4, 1, 3, 2, 0), commands={"u": 2, "bias": 1})
    attempts = []
    policies = []
    steps = []

    def policy(obs, cmd):
        policies.append(link.tick)
        cmd.u.copy_(obs.q)
        cmd.bias.copy_(obs.v)

    def apply(ids, cmd):
        with pytest.raises(RuntimeError, match="scope"):
            link.advance(step)
        attempts.append((ids, cmd.u.clone(), cmd.bias.clone()))
        if len(attempts) == 1:
            raise LookupError("rolled back")
        if len(attempts) == 2:
            return False
        if len(attempts) == 3:
            return 1
        return True

    def step():
        steps.append(link.tick)
        return len(steps) != 3

    with ti.interop.TorchCudaExchange(**opts, apply=apply, delay=2) as link:
        cycle = link.prepare_cycle(policy, torch.cuda.Stream(), step)
        control = link.controller(policy, torch.cuda.Stream())
        control()
        assert link.advance(step)
        link.reset_worlds([1, 2], lambda ids: None)
        for error in (LookupError, RuntimeError, TypeError):
            with pytest.raises(error):
                cycle()
            assert (link.tick, link.applied, link.pending) == (2, 0, 1)
            with pytest.raises(RuntimeError, match="retry"):
                link.invalidate([4])
        assert not cycle()
        assert (link.tick, link.applied, link.pending) == (2, 1, 0)
        assert cycle()
        assert (link.tick, link.submitted, link.applied) == (4, 1, 1)
        assert (link.copy_bytes, link.scatter_bytes) == (4 * 3 * 3 * 4, 0)
    assert (policies, steps, len(attempts)) == ([0], [0, 1, 2, 2, 3], 4)
    for ids, u, bias in attempts:
        assert ids == (4, 3, 0)
        np.testing.assert_array_equal(u.cpu(), [[12, 13], [9, 10], [0, 1]])
        np.testing.assert_array_equal(bias.cpu(), 1)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_application_command_slot_reuse_after_slow_owner_read():
    torch = _torch()
    pair, force = _state()
    worker = torch.cuda.Stream()
    seen = []

    def apply(ids, cmd):
        torch.cuda._sleep(1_000_000)
        seen.append(cmd.u.clone())

    opts = dict(_options(pair, force), commands={"u": 1}, apply=apply, command_slots=1, period=1)
    with ti.interop.TorchCudaExchange(**opts) as link:
        for i in range(10):
            with link.sample() as frame, torch.cuda.stream(worker):
                with pytest.raises(ValueError, match="tensor"):
                    link.submit(frame, u=torch.ones((3, 1), device="cuda"))
                with link.write(frame) as out:
                    out.u.fill_(i)
            assert link.advance(lambda: None)
        assert (link.applied, link.copy_bytes, link.scatter_bytes) == (10, 0, 0)
    for i, x in enumerate(seen):
        np.testing.assert_array_equal(x.cpu(), i)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_application_command_schema():
    _torch()
    pair, force = _state()
    opts = dict(_options(pair, force), commands={"u": 1})
    with pytest.raises(TypeError, match="apply"):
        ti.interop.TorchCudaExchange(**opts)
    with pytest.raises(TypeError, match="apply"):
        ti.interop.TorchCudaExchange(**opts, apply=0)
    for spec in ({"u": (force, 1)}, {"u": True}, {"u": 0}, {"v": 1, "u": (force, 1)}, {"_v": 1}, {"if": 1}):
        with pytest.raises(ValueError):
            ti.interop.TorchCudaExchange(**dict(opts, commands=spec), apply=lambda ids, cmd: None)
    with pytest.raises(ValueError, match="gather"):
        ti.interop.TorchCudaExchange(**opts, apply=lambda ids, cmd: None, strict_zero_copy=True)


def _retirable_state():
    q = ti.field(ti.f32)
    u = ti.field(ti.f32)
    builder = ti.FieldsBuilder()
    builder.dense(ti.ij, (6, 2)).place(q, u)
    tree = builder.finalize()
    q.fill(7)
    u.fill(0)
    return q, u, tree


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("delay", [0, 2])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_cycle_stops_at_tree_retirement_between_accepted_steps(graph, delay):
    torch = _torch()
    q, u, tree = _retirable_state()
    steps = []

    def step():
        steps.append(link.tick)
        if link.tick == 0:
            tree.destroy()

    with ti.interop.TorchCudaExchange(
        observations={"q": (q, 2)}, commands={"u": (u, 2)}, worlds=(4, 1), graph=graph, delay=delay
    ) as link:
        cycle = link.prepare_cycle(lambda obs, out: out.u.copy_(obs.q), torch.cuda.Stream(), step)
        with pytest.raises(RuntimeError, match="retired"):
            cycle()
        assert steps == [0] and link.tick == 1 and link.submitted == 1
        assert (link.applied, link.pending) == ((1, 0) if delay == 0 else (0, 1))
        with pytest.raises(RuntimeError, match="retired"):
            cycle()
        link.drain()
        assert steps == [0]


@pytest.mark.parametrize("stage", ["schedule", "reset", "apply", "policy"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_application_retirement_stops_before_next_device_access(stage):
    torch = _torch()
    q, _, tree = _retirable_state()
    calls = []

    def retire(when):
        calls.append(when)
        if when == stage:
            tree.destroy()

    def schedule(tick):
        retire("schedule")
        return (1,)

    def reset(ids):
        retire("reset")

    def decide(obs, cmd):
        cmd.u.copy_(obs.q)
        retire("policy")

    def apply(ids, cmd):
        retire("apply")

    with ti.interop.TorchCudaExchange(
        observations={"q": (q, 2)},
        commands={"u": 2},
        worlds=(4, 1),
        apply=apply,
        delay=int(stage == "policy") * 2,
        reset_at=schedule,
        reset=reset,
    ) as link:
        cycle = link.prepare_cycle(decide, torch.cuda.default_stream(), lambda: pytest.fail("stale physics"))
        with pytest.raises(RuntimeError, match="retired"):
            cycle()
        order = ["schedule", "reset", "policy", "apply"]
        assert calls == order[: order.index(stage) + 1]
        assert link.tick == 0 and link.applied == int(stage == "apply")
        assert link.gather_bytes == (16 if stage in ("policy", "apply") else 0)
        assert link.generation == (0, int(stage != "schedule"))
        link.drain()


@pytest.mark.parametrize("graph", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_retired_forge_reader_is_not_dispatched_after_policy(graph):
    torch = _torch()
    pair, force = _state()
    total, _, tree = _retirable_state()

    @ti.kernel
    def save(q: ti.types.ndarray(ti.f32, 2)):
        for i in range(2):
            total[i, 0] = q[i, 0]

    def policy(obs, cmd):
        cmd.u.fill_(3.0)
        tree.destroy()

    with ti.interop.TorchCudaExchange(**_options(pair, force), graph=graph) as link:
        cycle = link.prepare_cycle(policy, torch.cuda.default_stream(), lambda: None, readers=(save,))
        with pytest.raises(RuntimeError, match="reader Field storage retired"):
            cycle()
        assert (link.tick, link.applied, link.pending) == (0, 0, 1)
        assert cycle()
        assert link.tick == 4 and link.applied == link.submitted == 1
        assert force[1, 0] == 3


def test_cuda_exchange_declaration_is_independent_of_runtime_and_inputs():
    widths = {"q": 2, "v": 1}
    worlds = [4, 1]
    spec = ti.interop.TorchCudaExchangeSpec(observations=widths, commands={"u": 1}, worlds=worlds)
    worlds.reverse()
    widths.clear()
    assert spec.observations == (("q", 2), ("v", 1)) and spec.worlds == (4, 1)
    with pytest.raises(AttributeError):
        spec.delay = 1
    valid = dict(observations={"q": 1}, commands={"u": 2}, worlds=(4, 1))
    for change in (
        {"worlds": (1, 1)},
        {"worlds": (-1,)},
        {"worlds": (False,)},
        {"commands": {}},
        {"commands": {"u": True}},
        {"period": 0},
        {"delay": 8},
        {"observation_slots": 0},
        {"observations": {"yield": 2}},
    ):
        with pytest.raises(ValueError):
            ti.interop.TorchCudaExchangeSpec(**dict(valid, **change))
    with pytest.raises(TypeError):
        ti.interop.TorchCudaExchangeSpec(**dict(valid, commands=[("u", 2)]))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_exchange_spec_requires_full_unaliased_live_bindings():
    _torch()
    q, u, tree = _retirable_state()
    spec = ti.interop.TorchCudaExchangeSpec(observations={"q": 2}, commands={"u": 1}, worlds=(0, 1))
    fields = dict(observations={"q": q}, commands={"u": u})
    for invalid in (
        {"commands": {}},
        {"commands": {"other": u}},
        {"observations": {"q": q, "v": u}},
        {"commands": {"u": q}},
        {"commands": None},
        {"apply": lambda ids, cmd: None},
        {"strict_zero_copy": True},
    ):
        with pytest.raises(ValueError):
            spec.bind(**dict(fields, **invalid))
    for mode in ("prepared", "aot", "vulkan", "auto", None, 1):
        with pytest.raises(ValueError, match="JIT Graph"):
            spec.bind(**fields, graph=mode)
    tree.destroy()
    with pytest.raises(RuntimeError, match="retired"):
        spec.bind(**fields)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_exchange_spec_binding_keeps_inflight_versions_and_rebinds_by_name():
    torch = _torch()
    worker = torch.cuda.Stream()
    schema = ti.interop.TorchCudaExchangeSpec(observations={"q": 2, "v": 1}, commands={"u": 1}, worlds=(4, 1), delay=2)
    a, fa = _state(ti.Layout.SOA)
    b, fb = _state(ti.Layout.AOS)
    b.speed.fill(5)
    receipts = []

    def policy(obs, out):
        assert obs._fields == ("q", "v")
        torch.add(obs.q[:, :1], obs.v, out=out.u)

    def apply(worlds, cmd):
        receipts.append((worlds, cmd.u.clone()))

    s1 = {"v": a.speed, "q": a.position}
    with schema.bind(observations=s1, commands={"u": fa}, graph=False) as left:
        control = left.controller(policy, worker)
        control()
        assert left.advance(lambda: None)
        left.reset_worlds((4,), lambda ids: None)
        s1["q"] = b.position
        with schema.bind(observations={"q": b.position, "v": b.speed}, apply=apply) as right:
            assert (right.tick, right.generation, right.pending) == (0, (0, 0), 0)
            cycle = right.prepare_cycle(policy, worker, lambda: None)
            assert cycle()
            assert (left.tick, left.generation, left.pending) == (1, (1, 0), 1)
            assert (fa[1, 0], fa[4, 0]) == (0, 0)
            assert left.advance(lambda: None)
            assert not left.advance(lambda: False)
            assert (fa[1, 0], fa[4, 0]) == (4, 0)
            assert left.advance(lambda: None)
            assert left.advance(lambda: None)
            assert left.applied == 1 and left.pending == 0
        with pytest.raises(RuntimeError, match="closed"):
            cycle()
        control()
        assert left.advance(lambda: None)
    assert len(receipts) == 1 and receipts[0][0] == (4, 1)
    np.testing.assert_array_equal(receipts[0][1].cpu(), [[17], [8]])
    np.testing.assert_array_equal(fb.to_numpy(), 0)


@pytest.mark.parametrize("graph", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_exchange_spec_crosses_program_reset_without_reusing_bindings(graph):
    torch = _torch()
    schema = ti.interop.TorchCudaExchangeSpec(observations={"q": 2}, commands={"u": 2}, worlds=(4, 1), delay=2)
    q, u, tree = _retirable_state()

    def policy(obs, cmd):
        cmd.u.copy_(obs.q)

    with schema.bind(observations={"q": q}, commands={"u": u}, graph=graph) as old:
        old.reset_worlds([1], lambda ids: None)
        run = old.prepare_cycle(policy, torch.cuda.Stream(), lambda: None)
        assert run()
        assert old.generation == (0, 1) and u[4, 0] == 7
    ti.reset()
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    x, y, new_tree = _retirable_state()
    x.fill(-3)
    with pytest.raises(RuntimeError, match="reset"):
        schema.bind(observations={"q": q}, commands={"u": y})
    with pytest.raises(RuntimeError, match="reset"):
        schema.bind(observations={"q": x}, commands={"u": u})
    with schema.bind(observations={"q": x}, commands={"u": y}, graph=not graph) as fresh:
        with pytest.raises(RuntimeError, match="closed"):
            run()
        assert (fresh.tick, fresh.pending, fresh.generation) == (0, 0, (0, 0))
        assert fresh.prepare_cycle(policy, torch.cuda.Stream(), lambda: None)()
        assert fresh.applied == 1 and y[4, 0] == -3 and y[1, 1] == -3 and y[0, 0] == 0
    new_tree.destroy()


@test_utils.test(arch=[ti.cpu, ti.vulkan], offline_cache=False)
def test_exchange_spec_rejects_non_cuda_program():
    pytest.importorskip("torch")
    spec = ti.interop.TorchCudaExchangeSpec(observations={"q": 2}, commands={"u": 1}, worlds=(1,))
    pair, force = _state()
    for graph in (False, True):
        with pytest.raises(RuntimeError, match="ti.cuda"):
            spec.bind(observations={"q": pair.position}, commands={"u": force}, graph=graph)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_exchange_spec_rechecks_capacity_without_disturbing_live_binding():
    torch = _torch()
    spec = ti.interop.TorchCudaExchangeSpec(observations={"q": 2}, commands={"u": 1}, worlds=(4, 1), delay=2)
    pair, force = _state()
    small = ti.field(ti.f32, shape=(4, 2))
    sink = ti.field(ti.f32, shape=(4, 1))
    narrow = ti.field(ti.f32, shape=(6, 1))

    def send(obs, cmd):
        cmd.u.copy_(obs.q[:, :1])

    with spec.bind(observations={"q": pair.position}, commands={"u": force}) as link:
        control = link.controller(send, torch.cuda.Stream())
        control()
        assert link.advance(lambda: None)
        for q, u in ((small, sink), (small, force), (narrow, force)):
            with pytest.raises(ValueError):
                spec.bind(observations={"q": q}, commands={"u": u}, graph=False)
        assert (link.tick, link.submitted, link.pending, link.applied) == (1, 1, 1, 0)
        assert link.advance(lambda: None)
        assert force[4, 0] == 0
        assert link.advance(lambda: None)
        assert force[4, 0] == 12 and force[1, 0] == 3


@pytest.mark.parametrize("graph", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_exchange_reader_reports_opaque_access_before_sampling(graph):
    torch = _torch()
    spec = ti.interop.TorchCudaExchangeSpec(observations={"q": 2, "v": 2}, commands={"u": 1}, worlds=(5, 1, 3))
    pair, force = _state()
    total = ti.field(ti.f32, shape=(3, 2))
    total.fill(0)

    @ti.kernel
    def opaque_reader(v: ti.types.ndarray(ti.f32, 2)):
        for i, j in total:
            total[i, j] += v[i, j]

    @ti.kernel
    def explicit_reader(v: ti.types.ndarray(ti.f32, 2)):
        for i in range(3):
            for j in ti.static(range(2)):
                total[i, j] += v[i, j]

    with spec.bind(observations={"v": pair.speed, "q": pair.position}, commands={"u": force}, graph=graph) as link:
        worker = torch.cuda.Stream()
        with pytest.raises(ValueError, match="opaque_reader.*top_level_side_effect"):
            link.controller(pytest.fail, worker, readers=(opaque_reader,))
        assert link.due and link.submitted == link.gather_bytes == 0
        cycle = link.prepare_cycle(lambda obs, out: out.u.fill_(3), worker, lambda: None, readers=(explicit_reader,))
        assert cycle() and link.tick == 4
    np.testing.assert_array_equal(total.to_numpy(), 1)
