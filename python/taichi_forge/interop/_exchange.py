"""CUDA control loops over selected rows of in-place scalar fields."""

import itertools
from collections import deque, namedtuple
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from keyword import iskeyword
from threading import get_ident
from types import SimpleNamespace

import numpy as np

from taichi_forge._lib import core
from taichi_forge.lang import impl
from taichi_forge.lang.field import ScalarField

from ._torch_cuda import _streams, torch_cuda_view


def _index(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _rows(worlds, count=None):
    rows = tuple(_index(w, "world") for w in worlds)
    if not rows or len(set(rows)) != len(rows) or (count is not None and max(rows) >= count):
        raise ValueError("Expected unique in-range world indices")
    return rows


def _check_schedule(period, delay, observation_slots, command_slots):
    _index(period, "period", 1)
    _index(delay, "delay")
    _index(observation_slots, "observation_slots", 1)
    if _index(command_slots, "command_slots", 1) <= delay // period:
        raise ValueError("Too few command slots for this delay")


def _check_name(name):
    if not isinstance(name, str) or not name.isidentifier() or iskeyword(name) or name.startswith("_"):
        raise ValueError("Expected public member names")


def _slot(group, parts, **storage):
    import torch

    return SimpleNamespace(
        parts=parts,
        group=group(**parts),
        ready=torch.cuda.Event(),
        tails={},
        reusable=[],
        busy=False,
        scattered=False,
        on_owner=False,
        **storage,
    )


class _ApplicationCommands:
    """The application consumes compact CUDA tensors instead of a Field scatter."""

    graph = None

    def __init__(self, widths, size, count, device):
        import torch

        def allocate():
            return {
                name: torch.empty((size, width), device=device, dtype=torch.float32) for name, width in widths.items()
            }

        group = namedtuple("Command", widths)
        self.slots = deque(_slot(group, allocate()) for _ in range(count))
        for slot in self.slots:
            # Even a first manual write may reuse memory from the owner's allocator.
            slot.scattered = True
        self.row_bytes = sum(widths.values()) * 4
        self.scratch = group(**allocate())

    def select(self, group, rows):
        # One owner stream reads this scratch and orders all later overwrites.
        # A contiguous selection needs no staging, including the common single row.
        first, stop = rows[0], rows[-1] + 1
        if stop - first == len(rows):
            return type(group)(*(part[first:stop] for part in group)), 0
        start = 0
        for end in range(1, len(rows) + 1):
            if end == len(rows) or rows[end] != rows[end - 1] + 1:
                for dst, src in zip(self.scratch, group):
                    dst[start:end].copy_(src[rows[start] : rows[end - 1] + 1])
                start = end
        return type(group)(*(part[: len(rows)] for part in self.scratch)), len(rows) * self.row_bytes


class _Transfer:
    """Specialize one gather or scatter and bind every slot once."""

    def __init__(self, members, rows, count, *, scatter, graph):
        import taichi_forge as ti

        fields = tuple(field for field, _ in members.values())
        widths = tuple(width for _, width in members.values())
        starts = tuple(sum(widths[:i]) for i in range(len(widths)))
        size = len(rows)
        self.columns = {name: slice(start, start + width) for name, start, width in zip(members, starts, widths)}
        self.row_bytes = sum(widths) * 4
        self.ids = ti.ndarray(ti.i32, size)
        self.ids.from_numpy(np.asarray(rows, dtype=np.int32))

        @ti.kernel
        def transfer(ids: ti.types.ndarray(ti.i32, ndim=1), data: ti.types.ndarray(ti.f32, ndim=2)):
            for i in range(size):
                world = ids[i]
                if world >= 0:
                    for m in ti.static(range(len(fields))):
                        for j in range(ti.static(widths[m])):
                            if ti.static(scatter):
                                fields[m][world, j] = data[i, starts[m] + j]
                            else:
                                data[i, starts[m] + j] = fields[m][world, j]

        self.kernel = transfer
        self.graph = None
        if graph:
            builder = ti.graph.GraphBuilder()
            builder.dispatch(
                transfer,
                ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "ids", ti.i32, ndim=1),
                ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "data", ti.f32, ndim=2),
            )
            self.graph = builder.compile()

        group = namedtuple("Command" if scatter else "Observation", members.keys())
        self.slots = deque()
        for _ in range(count):
            data = ti.ndarray(ti.f32, (size, sum(widths)))
            view = torch_cuda_view(data)
            parts = {name: view[:, cols] for name, cols in self.columns.items()}
            self.slots.append(
                _slot(
                    group,
                    parts,
                    data=data,
                    controlled=False,
                    binding=self.graph.bind({"ids": self.ids, "data": data}) if graph else None,
                )
            )

    def run(self, slot):
        if self.graph is not None:
            self.graph.run(slot.binding)
        else:
            self.kernel(self.ids, slot.data)


def _join(slot, stream):
    if not slot.tails:
        return
    for other, (_, tail) in slot.tails.items():
        if other != stream.cuda_stream:
            stream.wait_event(tail)
    _recycle(slot)


def _keep_latest(latest, handle, tail):
    if handle not in latest or tail[0] > latest[handle][0]:
        latest[handle] = tail


def _recycle(slot):
    slot.reusable.extend(slot.tails.values())
    slot.tails.clear()


def _record(event, stream):
    try:
        event.record(stream)
    except BaseException:
        stream.synchronize()
        raise


class _DomainStep:
    """Each accepted submission advances physics by exactly one step."""

    def __init__(self, exchange, execution):
        from taichi_forge.graph._execution_domain import GraphExecution
        from taichi_forge_runtime.aot import PreparedCall

        if not isinstance(execution, (GraphExecution, PreparedCall)):
            raise TypeError("Expected a prepared Graph or AOT execution")
        call = execution._prepared if isinstance(execution, GraphExecution) else execution
        domain = call._execution_domain
        if (
            domain is None
            or domain.backend != "cuda"
            or getattr(call._runtime, "_frontend_program", None) is not impl.get_runtime().prog
            or domain._runtime is not call._runtime
        ):
            raise ValueError("Expected a CUDA execution domain borrowed from this Program")
        if call._submission_parameters.names or call._return_layout is not None:
            raise ValueError("Expected a fixed physics step without return values")
        self.exchange = exchange
        self.domain = domain
        self.call = call
        self.submit = execution.submit
        info = self._live()
        execution.initialize()
        self.stream = exchange._cuda.ExternalStream(info["stream"], device=exchange._device)
        self.before = exchange._cuda.Event()
        self.after = exchange._cuda.Event()

    def _live(self):
        # An unrelated Field loan on this domain can also retire the stream.
        self.call._check()
        info = self.domain.info
        if not info["accepting"] or not info["stream"]:
            raise RuntimeError("Physics execution domain is retired or stopped")
        return info

    def _submit_steps(self, count):
        link = self.exchange
        info = self._live()
        # A busy retry must not grow a queue of redundant stream waits.
        if info["pending"] == info["capacity"] and not self.domain.collect():
            return False

        self.before.record(link._owner)
        self.stream.wait_event(self.before)
        try:
            for _ in range(count):
                link._retrying = True
                ticket = self.submit()
                if ticket is None:
                    return False
                # Admission is irrevocable, even if a later ticket fails.
                link._accept()
                ticket.close()
            return True
        except BaseException:
            # A failed native submission can already have enqueued work.
            # Never offer to replay an indeterminate prefix.
            link._failed = True
            raise
        finally:
            try:
                self.after.record(self.stream)
                link._owner.wait_event(self.after)
            except BaseException:
                link._failed = True
                self.stream.synchronize()
                raise


class _ForgeReader:
    """Project the requested members once per slot. Only the owner stream uses them."""

    def __init__(self, kernel, transfer, protected):
        import taichi_forge as ti
        from taichi_forge.lang.kernel_impl import Kernel
        from taichi_forge.types.ndarray_type import NdarrayType

        primal = getattr(kernel, "_primal", None)
        if not isinstance(primal, Kernel) or not primal.arguments or primal.return_type:
            raise TypeError("Expected a Forge reader kernel with observation arguments and no return")
        names = tuple(arg.name for arg in primal.arguments)
        for arg in primal.arguments:
            if arg.name not in transfer.columns:
                raise ValueError(f"Unknown observation member {arg.name}")
            annotation = arg.annotation
            if not isinstance(annotation, NdarrayType) or annotation.ndim != 2 or annotation.dtype != ti.f32:
                raise TypeError("Forge readers require 2D f32 ndarray arguments")

        def views(slot):
            return tuple(
                ti.experimental.ndarray_view(slot.data, slices=(slice(None), transfer.columns[name])) for name in names
            )

        self.kernel = kernel
        self.graph = None
        self.frames = {id(slot): views(slot) for slot in transfer.slots}
        first = next(iter(self.frames.values()))
        compiled = primal.compiled_kernels[primal.ensure_compiled(*first)]
        runtime = impl.get_runtime()
        effects = runtime.prog._kernel_resource_effects(compiled)
        # An ndarray_view itself is writable. Verify the actual specialization
        # before permitting concurrent Torch uses of its underlying storage.
        if not effects.get("available") or effects.get("opaque", True) or primal.has_print:
            reason = "print" if primal.has_print else effects.get("blocker") or "incomplete resource effects"
            raise ValueError(f"Cannot prove a read-only Forge observation for {primal.func.__name__} ({reason})")
        lifetimes = set()
        for effect in effects["effects"]:
            if effect["resource_kind"] == "argument" and effect["access"] == "read":
                continue
            if effect["resource_kind"] != "snode" or effect["snode_id"] in protected:
                raise ValueError("Forge readers require read-only observations and separate output Fields")
            lifetimes.add(runtime._field_layout_lifetimes[effect["snode_tree_id"]])
        self.lifetimes = tuple(lifetimes)
        if transfer.graph is not None:
            builder = ti.graph.GraphBuilder()
            builder.dispatch(kernel, *(ti.graph.Arg(ti.graph.ArgKind.NDARRAY, n, ti.f32, ndim=2) for n in names))
            graph = builder.compile()
            try:
                self.frames = {key: graph.bind(dict(zip(names, args))) for key, args in self.frames.items()}
            except BaseException:
                graph.close()
                raise
            self.graph = graph

    def __call__(self, slot):
        frame = self.frames[id(slot)]
        if self.graph is None:
            self.kernel(*frame)
        else:
            self.graph.run(frame)

    def close(self):
        if self.graph is not None:
            self.graph.close()
        self.frames.clear()


class _Frame:
    def __init__(self, link, slot):
        self._link = link
        self._slot = slot
        self._readers = 0
        self._tick = link.tick
        self._generation = link.generation

    @property
    def tick(self):
        return self._tick

    @property
    def generation(self):
        return self._generation

    @contextmanager
    def read_forge(self):
        """Borrow the packed ndarray on Forge's default stream, in declaration order."""
        self._link._check()
        if self._slot is None:
            raise RuntimeError("Frame closed")
        self._readers += 1
        try:
            # Both gather and all later overwrites run on this stream.
            yield self._slot.data
        finally:
            self._readers -= 1

    @contextmanager
    def read(self):
        """Borrow on the current Torch stream. Do not mutate or retain these views."""
        self._link._check()
        stream = self._link._cuda.current_stream()
        slot = self._slot
        if slot is None:
            raise RuntimeError("Frame closed")
        stream.wait_event(slot.ready)
        self._readers += 1
        try:
            yield slot.group
        finally:
            try:
                self._link._retire(slot, stream)
            finally:
                self._readers -= 1

    def close(self):
        self._link._check(releasing=True)
        if self._readers:
            raise RuntimeError("Frame still has active readers")
        if self._slot is not None:
            self._slot.busy = False
            self._slot = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _schema(widths):
    if not isinstance(widths, Mapping):
        raise TypeError("Expected a name to width mapping")
    if not widths:
        raise ValueError("Expected non-empty exchange members")
    for name, width in widths.items():
        _check_name(name)
        _index(width, "command or observation width", 1)
    return tuple(widths.items())


def _bind_members(schema, fields, name):
    expected = dict(schema)
    if not isinstance(fields, Mapping) or fields.keys() != expected.keys():
        raise ValueError(f"Expected exactly these {name} fields: {tuple(expected)}")
    return {key: (fields[key], width) for key, width in schema}


@dataclass(frozen=True, init=False)
class TorchCudaExchangeSpec:
    """Reusable CUDA control declaration, independent of any Program or storage.

    Declare each group as {name: valid_columns}. Bind live Fields by name
    after materialization. Bindings preserve declaration order, even when
    the mappings arrive in a different order. They share no slots or state.
    """

    observations: tuple
    commands: tuple
    worlds: tuple
    period: int
    delay: int
    observation_slots: int
    command_slots: int

    def __init__(self, *, observations, commands, worlds, period=4, delay=0, observation_slots=3, command_slots=2):
        _check_schedule(period, delay, observation_slots, command_slots)
        object.__setattr__(self, "observations", _schema(observations))
        object.__setattr__(self, "commands", _schema(commands))
        object.__setattr__(self, "worlds", _rows(worlds))
        object.__setattr__(self, "period", period)
        object.__setattr__(self, "delay", delay)
        object.__setattr__(self, "observation_slots", observation_slots)
        object.__setattr__(self, "command_slots", command_slots)

    def bind(
        self, *, observations, commands=None, apply=None, graph=True, reset_at=None, reset=None, strict_zero_copy=False
    ):
        """Start at tick zero using either command Fields or an application callback.

        Use graph=False for ordinary kernels and True for bound JIT Graphs.
        Bind a fresh instance after a cold rebuild. Close the previous
        exchange before teardown. Pending commands never migrate.
        """
        if (commands is None) == (apply is None):
            raise ValueError("Bind either command Fields or apply, exclusively")
        return TorchCudaExchange(
            observations=_bind_members(self.observations, observations, "observation"),
            commands=_bind_members(self.commands, commands, "command") if apply is None else dict(self.commands),
            worlds=self.worlds,
            period=self.period,
            delay=self.delay,
            observation_slots=self.observation_slots,
            command_slots=self.command_slots,
            graph=graph,
            apply=apply,
            reset_at=reset_at,
            reset=reset,
            strict_zero_copy=strict_zero_copy,
        )


class TorchCudaExchange:
    """Single-host-thread, lossless CUDA exchange at accepted physics boundaries.

    Declare non-aliasing scalar f32 Fields as {name: (field, valid_columns)}.
    World IDs specify row order. Use sample() once at each sampling tick, then
    write(frame) on the policy stream. advance(step) consumes the due command
    before step(). Returning False from step retries the same applied command.
    For application-owned writes, declare commands as {name: width} and
    supply apply(worlds, command). Read only the live rows on the owner
    stream inside this callback. Return None or True on success. On failure
    restore any partial changes and retry advance() with the same command.

    Use reset_worlds(worlds, reset) when the application reports termination,
    invalidate() after a separate physical reset,
    or pass reset_at(tick) and reset(worlds) to schedule application resets
    once per accepted boundary before sampling or applying a due command.

    Run ordinary physics on the Forge default stream. Bind independent
    physics with prepare_step(). Borrowed views stay in their declared
    stream and scope, without autograd. Close before storage teardown.
    """

    def __init__(
        self,
        *,
        observations,
        commands,
        worlds,
        period=4,
        delay=0,
        observation_slots=3,
        command_slots=2,
        graph=True,
        strict_zero_copy=False,
        apply=None,
        reset_at=None,
        reset=None,
    ):
        if reset_at is not None or reset is not None:
            if not callable(reset_at) or not callable(reset):
                raise TypeError("Provide both reset_at(tick) and reset(worlds)")
        if type(graph) is not bool:
            raise ValueError("Expected graph=True for JIT Graph or graph=False for ordinary kernels")
        if strict_zero_copy:
            raise ValueError("In-place observations require a device gather")
        import torch

        self._cuda = torch.cuda
        _, self._device, current, self._owner = _streams()
        if current != self._owner:
            raise RuntimeError("Prepare on the Forge default stream")
        self._thread = get_ident()
        self._epoch = impl.runtime_generation()
        _check_schedule(period, delay, observation_slots, command_slots)
        self._period = period
        self._delay = delay
        if not observations or not commands:
            raise ValueError("Expected non-empty observations and commands")
        groups = (observations, commands)
        self._apply = apply
        if apply is not None:
            if not callable(apply):
                raise TypeError("Expected an apply callback")
            for name, width in commands.items():
                _check_name(name)
                _index(width, "command width", 1)
            groups = (observations,)
        runtime = impl.get_runtime()
        runtime.materialize()
        count = None
        used = set()
        self._lifetimes = []
        for group in groups:
            for name, spec in group.items():
                _check_name(name)
                if type(spec) is int:
                    raise TypeError("Width-only commands require an apply callback")
                field, width = spec
                if isinstance(field, ScalarField) and field._get_field_members()[0].ptr._snode_retired():
                    raise RuntimeError("Cannot bind a retired exchange Field")
                if not isinstance(field, ScalarField) or field.dtype != impl.f32 or len(field.shape) != 2:
                    raise TypeError("Expected 2D scalar f32 Fields")
                if count is None:
                    count = field.shape[0]
                if count != field.shape[0] or _index(width, "width", 1) > field.shape[1]:
                    raise ValueError("Inconsistent Field extent")
                node = field.snode.ptr
                if (
                    any(node.offset)
                    or node.parent.type != core.SNodeType.dense
                    or node.parent.parent.type != core.SNodeType.root
                ):
                    raise ValueError("Expected zero-based dense Fields with one dense level")
                key = node.id
                if key in used:
                    raise ValueError("Aliased exchange members")
                used.add(key)
                self._lifetimes.append(runtime.field_layout_lifetime(field))
        # One lifetime per layout tree, even for wide SoA/AoS schemas.
        self._lifetimes = tuple(dict.fromkeys(self._lifetimes))
        self._protected = used
        self._forge_readers = {}
        self._world_count = count
        self._worlds = _rows(worlds, count)
        self._reset_at = reset_at
        self._reset = reset
        self._reset_tick = -1
        self._failed = False
        self._retrying = False
        self._generation = (0,) * len(self.worlds)
        self._output = _Transfer(observations, self.worlds, observation_slots, scatter=False, graph=graph)
        if apply is None:
            self._input = _Transfer(commands, self.worlds, command_slots, scatter=True, graph=graph)
            self._gather_ids = torch_cuda_view(self._output.ids)
            self._scatter_ids = torch_cuda_view(self._input.ids)
        else:
            self._input = _ApplicationCommands(commands, len(self.worlds), command_slots, self._device)
        self._free = deque(self._input.slots)
        self._pending = {}
        self._event_order = itertools.count()
        self._owner_done = self._cuda.Event()
        self._results_done = self._cuda.Event()
        self._summary_done = self._cuda.Event()
        self._summary_tail = None
        self._tick = 0
        self._sampled = self._applied = self._closed = self._writing = self._in_callback = False
        self.submitted = self.applied = self.cancelled = 0
        self.gather_bytes = self.scatter_bytes = self.copy_bytes = 0

    @property
    def tick(self):
        return self._tick

    @property
    def worlds(self):
        return self._worlds

    @property
    def generation(self):
        return self._generation

    @property
    def due(self):
        return self.tick % self._period == 0 and not self._sampled

    @property
    def pending(self):
        return len(self._pending)

    def _check_storage(self):
        # User code can retire a tree between accepted steps of one cycle.
        # Check cached lifetime tokens without touching retired SNode pointers.
        if self._epoch != impl.runtime_generation():
            raise RuntimeError("Exchange belongs to an earlier runtime generation")
        for token in self._lifetimes:
            if not token.live:
                raise RuntimeError("Exchange Field storage retired")

    def _check(self, *, releasing=False):
        if self._closed or self._thread != get_ident() or self._epoch != impl.runtime_generation():
            raise RuntimeError("Exchange closed, wrong thread or runtime generation")
        if self._in_callback:
            raise RuntimeError("Exchange in physics step, command, reset or result scope")
        if not releasing:
            if self._failed:
                raise RuntimeError("Independent physics failed. Retire this exchange")
            self._check_storage()
        if self._cuda.current_device() != self._device.index or self._cuda.is_current_stream_capturing():
            raise RuntimeError("Expected the exchange device outside CUDA Graph capture")
        runtime = impl.get_runtime()
        if runtime.target_tape is not None or runtime.fwd_mode_manager is not None or runtime.grad_replaced:
            raise RuntimeError("Exchange does not support automatic differentiation")

    def sample(self):
        """Publish a lossless group at the start of an accepted-state tick."""
        self._check()
        return _Frame(self, self._publish())

    def _publish(self, *, record=True, controlled=False):
        if self._writing or not self.due:
            raise RuntimeError("No sample due")
        for _ in range(len(self._output.slots)):
            slot = self._output.slots[0]
            self._output.slots.rotate(-1)
            if not slot.busy:
                # A sample summary reads mutable reader outputs, not the
                # solver. Only the next publication needs its return edge.
                if self._summary_tail is not None:
                    self._owner.wait_event(self._summary_done)
                    self._summary_tail = None
                if self._reset_at is not None:
                    self._begin_tick()
                _join(slot, self._owner)
                self._output.run(slot)
                if record:
                    _record(slot.ready, self._owner)
                slot.busy = True
                slot.controlled = controlled
                self._sampled = True
                self.gather_bytes += self._output.row_bytes * len(self.worlds)
                return slot
        raise BufferError("All observation slots leased")

    def _command_ready(self, slot, stream):
        slot.on_owner = stream == self._owner
        if not slot.on_owner:
            _record(slot.ready, stream)
            slot.producer = stream.cuda_stream, (next(self._event_order), slot.ready)

    def _retire(self, slot, stream):
        handle = stream.cuda_stream
        try:
            tail = slot.tails.get(handle)
            if tail is None and slot.reusable:
                tail = slot.reusable.pop()
            event = self._cuda.Event() if tail is None else tail[1]
            event.record(stream)
            slot.tails[handle] = next(self._event_order), event
        except BaseException:
            slot.tails.pop(handle, None)
            stream.synchronize()
            raise

    def _prepare_readers(self, readers):
        """Bind Forge kernels and Torch callbacks in declaration order."""
        prepared = []
        streams = set()
        for entry in readers:
            if callable(entry):
                if entry not in self._forge_readers:
                    self._forge_readers[entry] = _ForgeReader(entry, self._output, self._protected)
                prepared.append((self._owner, None, self._forge_readers[entry]))
                continue
            stream, callback = entry
            if (
                not callable(callback)
                or not isinstance(stream, self._cuda.Stream)
                or stream.device != self._device
                or stream.cuda_stream in streams
            ):
                raise ValueError("Expected one reader per CUDA stream on the exchange device")
            streams.add(stream.cuda_stream)
            prepared.append((stream, self._cuda.stream(stream), callback))
        return tuple(prepared)

    def _dispatch_readers(self, readers, slot, policy_stream):
        # The command has already been published. A throwing reader must not
        # leave its last read untracked or cause a second policy submission.
        error = None
        for stream, scope, callback in readers:
            external = stream != self._owner
            # A callback following the policy on its stream already inherits
            # the gather edge. Its own later read still needs a return fence.
            if external and stream != policy_stream:
                stream.wait_event(slot.ready)
            try:
                self._check_storage()
                if scope is None:
                    if any(not token.live for token in callback.lifetimes):
                        raise RuntimeError("Forge reader Field storage retired")
                    callback(slot)
                else:
                    with scope:
                        callback(slot.group, self.tick, self.generation)
            except Exception as exc:
                if error is None:
                    error = exc
            finally:
                if external:
                    self._retire(slot, stream)
        if error is not None:
            raise error

    def _join_readers(self, stream, ordered):
        # A previous controller can still be updating its own result or
        # reading feedback on a different stream. Reused slots have already
        # joined the owner before this gather. Leave manual frames alone.
        pending = []
        latest = {}
        for slot in self._output.slots:
            if slot.tails and slot.controlled:
                pending.append(slot)
                for handle, tail in slot.tails.items():
                    if handle not in ordered:
                        _keep_latest(latest, handle, tail)
        for _, event in latest.values():
            stream.wait_event(event)
        # Keep all slot fences intact if any of the waits failed.
        for slot in pending:
            _recycle(slot)

    def _prepare_summary(self, readers, policy_stream, after_readers, every):
        _index(every, "summary_every", 1)
        if after_readers is None:
            if every != 1:
                raise ValueError("summary_every requires after_readers")
            return None
        if not isinstance(after_readers, tuple) or len(after_readers) != 2:
            raise ValueError("Expected an after_readers (stream, callback) pair")
        stream, callback = after_readers
        if not callable(callback) or not isinstance(stream, self._cuda.Stream) or stream.device != self._device:
            raise ValueError("Expected a summary callback and a CUDA stream on the exchange device")
        scope = self._cuda.stream(stream)
        external = stream != self._owner
        # A policy can use the previous summary for feedback. Protect that
        # read before overwriting the result, even at a short command delay
        # where the policy has no explicit observation tail.
        producers = {reader.cuda_stream for reader, _, _ in readers}
        join_owner = external and (policy_stream == self._owner or self._owner.cuda_stream in producers)
        join_policy = (
            self._delay < self._period
            and policy_stream != self._owner
            and policy_stream != stream
            and policy_stream.cuda_stream not in producers
        )

        ordered = {stream.cuda_stream, self._owner.cuda_stream}
        if join_policy:
            ordered.add(policy_stream.cuda_stream)

        def summarize(slot, command):
            if (self.tick // self._period + 1) % every:
                return
            with scope:
                if self._cuda.is_current_stream_capturing():
                    raise RuntimeError("Expected a stream outside CUDA Graph capture")
                if join_owner:
                    _record(self._owner_done, self._owner)
                    stream.wait_event(self._owner_done)
                if join_policy:
                    stream.wait_event(command.ready)
                # All declared readers have returned. Their last uses now
                # precede one summary completion, including on callback error.
                self._join_readers(stream, ordered)
                try:
                    callback(slot.group, self.tick, self.generation)
                finally:
                    if external:
                        _record(self._summary_done, stream)
                        self._summary_tail = stream.cuda_stream, (next(self._event_order), self._summary_done)

        return summarize

    def controller(self, policy, stream, *, readers=(), after_readers=None, summary_every=1):
        """Prepare a policy and optional independent readers of its observation.

        Each (stream, callback) receives (observation, tick, generation) once
        per submitted command. A Forge kernel in the same list borrows 2D f32
        ndarrays by observation name on the default stream, writing only to
        separate output Fields. No view may escape. A policy failure allows
        resampling at the same tick. A reader failure leaves the submitted
        command intact. Resume with advance() or the prepared cycle.

        An optional after_readers=(stream, callback) runs after the policy
        and outstanding prepared readers across samples, before the next
        publication. It receives (observation, tick, generation) every
        summary_every samples counted from tick zero. Borrow only this
        observation and application-owned reader results. Physics can still
        be running when the callback's device work executes. The policy
        may read the previous summary before it is updated. The application
        handles missing and reset rows.
        """
        self._check()
        if not callable(policy) or not isinstance(stream, self._cuda.Stream) or stream.device != self._device:
            raise ValueError("Expected a policy and a CUDA stream on the exchange device")
        readers = self._prepare_readers(readers)
        summarize = self._prepare_summary(readers, stream, after_readers, summary_every)
        lifetimes = tuple(token for _, scope, reader in readers if scope is None for token in reader.lifetimes)
        scope = self._cuda.stream(stream)
        external = stream != self._owner
        signal = external or any(reader != self._owner for reader, _, _ in readers)

        def control():
            self._check()
            if lifetimes and any(not token.live for token in lifetimes):
                raise RuntimeError("Forge reader Field storage retired")
            if not self._free:
                raise BufferError("All command slots busy")
            command = self._free[0]
            obs = self._publish(record=signal, controlled=True)
            self._writing = True
            try:
                # This sample follows every previous scatter on the owner.
                # Its ready edge covers command reuse as well as the gather.
                _join(command, stream)
                if external:
                    stream.wait_event(obs.ready)
                command.scattered = False
                with scope:
                    policy(obs.group, command.group)
                self._command_ready(command, stream)
            except BaseException:
                self._sampled = False
                try:
                    self._retire(command, stream)
                finally:
                    self._retire(obs, stream)
                raise
            else:
                # When the delay is shorter than the period, consumption
                # already orders the next gather after the policy. This says
                # nothing about any reader launched after command.ready.
                self._commit(self.tick + self._delay, command, self.generation)
                if external and self._delay >= self._period:
                    self._retire(obs, stream)
                if readers:
                    self._dispatch_readers(readers, obs, stream)
                if summarize is not None:
                    self._check_storage()
                    summarize(obs, command)
            finally:
                obs.busy = self._writing = False

        return control

    def prepare_step(self, execution):
        """Bind and initialize a borrowed CUDA execution for advance or prepare_cycle.

        Use only when each admitted submission unconditionally accepts one
        physics step. A full domain returns False without accepting that step.
        The caller retains the execution and domain and serializes all use and
        teardown with this exchange. Close the exchange first.
        """
        self._check()
        if not hasattr(core, "_borrow_aot_runtime"):
            raise RuntimeError("Independent physics requires a split runtime built with the C API")
        if self._writing or self._cuda.current_stream() != self._owner:
            raise RuntimeError("Prepare independent physics on the Forge default stream outside a write")
        return _DomainStep(self, execution)

    def _check_step(self, step):
        if isinstance(step, _DomainStep):
            if step.exchange is not self:
                raise ValueError("Prepared physics belongs to another exchange")
            return
        # A raw submit returns None when busy, which would mean success for
        # an ordinary callback. A raw run omits both stream dependencies.
        target = step.func if isinstance(step, partial) else step
        target = getattr(target, "__self__", target)
        if hasattr(core, "_borrow_aot_runtime") and (
            hasattr(target, "_prepared") or hasattr(target, "_execution_domain")
        ):
            from taichi_forge.graph._execution_domain import GraphExecution
            from taichi_forge_runtime.aot import PreparedCall

            if isinstance(target, (GraphExecution, PreparedCall)):
                raise TypeError("Bind independent physics with prepare_step()")
        if not callable(step):
            raise TypeError("Expected a physics step")

    def prepare_cycle(self, policy, stream, step, *, readers=(), after_readers=None, summary_every=1):
        """Bind a policy, optional readers and step, returning one period per call.

        On rejection, return False immediately. The next call retries that step
        and finishes the remaining period without sampling or applying twice.
        As in controller(), after_readers summarizes the sample once, even on
        retry. Readers may still be executing after this call. Use drain() at the
        completion boundary to include them.
        """
        control = self.controller(
            policy, stream, readers=readers, after_readers=after_readers, summary_every=summary_every
        )
        self._check_step(step)

        def cycle():
            if isinstance(step, _DomainStep):
                self._check()
                step._live()
            if self.due:
                control()
            else:
                self._check()
            while True:
                if not self._advance(step):
                    return False
                if self.due:
                    return True

        return cycle

    def _target(self, frame, target):
        if not isinstance(frame, _Frame) or frame._link is not self or frame._slot is None:
            raise ValueError("Expected a live frame from this exchange")
        if self._writing:
            raise RuntimeError("Command writer active")
        expected = frame.tick + self._delay
        if target is not None and _index(target, "target") != expected:
            raise ValueError("Unexpected target tick")
        if expected < self.tick or (expected == self.tick and self._applied) or expected in self._pending:
            raise ValueError("Late or duplicate command")
        return expected

    @contextmanager
    def write(self, frame, *, target=None):
        """Write the entire command directly on the current stream, or raise to abort."""
        self._check()
        stream = self._cuda.current_stream()
        target = self._target(frame, target)
        if frame.generation != self.generation:
            raise ValueError("Stale generation")
        if not self._free:
            raise BufferError("All command slots busy")
        slot = self._free[0]
        _join(slot, stream)
        if slot.scattered:
            # An older frame can be written after a more recent scatter.
            if stream != self._owner:
                stream.wait_stream(self._owner)
            slot.scattered = False
        self._writing = True
        try:
            yield slot.group
            self._command_ready(slot, stream)
        except BaseException:
            self._retire(slot, stream)
            raise
        finally:
            self._writing = False
        self._commit(target, slot, frame.generation)

    def _commit(self, target, slot, generation):
        self._free.popleft()
        self._pending[target] = slot, generation
        self.submitted += 1

    def submit(self, frame, *, target=None, **values):
        """Stage a complete group of current-stream tensors with an explicit device copy."""
        import torch

        self._check()
        schema = self._input.slots[0].parts
        if values.keys() != schema.keys():
            raise ValueError("Expected every command member")
        for name, value in values.items():
            dst = schema[name]
            if (
                not isinstance(value, torch.Tensor)
                or value.layout != torch.strided
                or value.requires_grad
                or value.device != dst.device
                or value.dtype != dst.dtype
                or value.shape != dst.shape
            ):
                raise ValueError(f"Invalid command tensor {name}")
        with self.write(frame, target=target) as out:
            stream = torch.cuda.current_stream()
            for name, value in values.items():
                value.record_stream(stream)
                getattr(out, name).copy_(value)
                self.copy_bytes += value.numel() * value.element_size()

    def cancel(self, frame):
        """Explicitly hold the previous command at this target."""
        self._check()
        target = self._target(frame, None)
        self._pending[target] = None
        self.cancelled += 1

    def _check_reset(self):
        self._check()
        if self._writing or self._applied or self._retrying:
            raise RuntimeError("Finish the active command or retry first")

    def invalidate(self, worlds):
        """Drop old-generation rows only. The application owns physical reset."""
        self._check_reset()
        rows = set(_rows(worlds, max(self.worlds) + 1))
        if not rows.issubset(self.worlds):
            raise ValueError("Expected selected worlds")
        self._generation = self._next_generation(rows)

    def _next_generation(self, rows):
        return tuple(g + (w in rows) for g, w in zip(self.generation, self.worlds))

    def reset_worlds(self, worlds, reset):
        """Apply a host-reported reset at an accepted boundary, without polling.

        Pass unique world IDs or a NumPy boolean mask in physical world
        order. The application callback receives a tuple on the owner stream.
        Only a successful reset advances selected generations. Return the IDs
        passed to the callback, or () for an empty group. Deliver each event
        once, outside callbacks and retries. No command or tick is consumed.
        """
        self._check_reset()
        if not callable(reset):
            raise TypeError("Expected a reset callback")
        self._in_callback = True
        try:
            return self._apply_reset(worlds, reset)
        finally:
            self._in_callback = False

    def _apply_reset(self, worlds, reset):
        if isinstance(worlds, np.ndarray):
            if worlds.ndim != 1 or np.ma.isMaskedArray(worlds):
                raise ValueError("Expected one-dimensional world IDs or a full boolean mask")
            if worlds.dtype.kind == "b":
                if len(worlds) != self._world_count:
                    raise ValueError("Expected a boolean mask in physical world order")
                worlds = np.flatnonzero(worlds)
            elif worlds.dtype.kind not in "iu":
                raise ValueError("Expected integer world IDs or a boolean mask")
            ids = tuple(worlds.tolist())
        else:
            if hasattr(worlds, "device") or hasattr(worlds, "__cuda_array_interface__"):
                raise TypeError("Expected host world IDs or a NumPy mask")
            ids = tuple(worlds)
        if not ids:
            return ()
        _rows(ids, self._world_count)
        generation = self._next_generation(set(ids))
        self._check_storage()
        with self._cuda.stream(self._owner):
            result = reset(ids)
            if result is False or (isinstance(result, np.bool_) and not result):
                raise RuntimeError("Application reset rejected")
        self._generation = generation
        self._check_storage()
        return ids

    def _begin_tick(self):
        # The accepted boundary survives policy failures, exceptions in the
        # readers and rejected physics. A failed reset must be retried first.
        if self._reset_tick == self._tick:
            return
        self._in_callback = True
        try:
            worlds = self._reset_at(self._tick)
            self._check_storage()
            if worlds is not None:
                self._apply_reset(worlds, self._reset)
            self._reset_tick = self._tick
        finally:
            self._in_callback = False

    def _scatter_current_rows(self, slot, generation):
        # Only the owner uses either index array. Keep the original binding
        # and order mask, scatter and restore on that same stream. Recreating
        # the array with from_numpy() would synchronize the CUDA runtime.
        stale = [i for i, (old, new) in enumerate(zip(generation, self.generation)) if old != new]
        count = len(self.worlds) - len(stale)
        if not count:
            return 0
        with self._cuda.stream(self._owner):
            try:
                # One fill per run, including regularly interleaved resets.
                i = 0
                while i < len(stale):
                    start = stale[i]
                    i += 1
                    stride = stale[i] - start if i < len(stale) else 1
                    while i < len(stale) and stale[i] - stale[i - 1] == stride:
                        i += 1
                    self._scatter_ids[start : stale[i - 1] + 1 : stride].fill_(-1)
                self._input.run(slot)
            finally:
                self._scatter_ids.copy_(self._gather_ids)
        return count

    def _apply_command(self, slot, generation):
        ids, command = self.worlds, slot.group
        with self._cuda.stream(self._owner):
            if generation != self.generation:
                live = [i for i, (old, new) in enumerate(zip(generation, self.generation)) if old == new]
                if not live:
                    return 0
                ids = tuple(self.worlds[i] for i in live)
                command, copied = self._input.select(command, live)
                self.copy_bytes += copied

            # Leave the command queued if the application cannot commit it.
            # A later physics rejection, in contrast, retries only the step.
            self._retrying = self._in_callback = True
            try:
                result = self._apply(ids, command)
                if result is not None:
                    if not isinstance(result, (bool, np.bool_)):
                        raise TypeError("Command application must return None or a bool")
                    if not result:
                        raise RuntimeError("Application rejected command")
            finally:
                self._in_callback = False
        return len(ids)

    def _consume(self):
        command = self._pending[self.tick]
        if command is not None:
            slot, generation = command
            if not slot.on_owner:
                self._owner.wait_event(slot.ready)
            if self._apply is not None:
                count = self._apply_command(slot, generation)
            else:
                if generation == self.generation:
                    self._input.run(slot)
                    count = len(self.worlds)
                else:
                    count = self._scatter_current_rows(slot, generation)
                self.scatter_bytes += count * self._input.row_bytes
            slot.scattered = True
            self._free.append(slot)
            self.applied += int(count > 0)
        del self._pending[self.tick]
        self._applied = True

    def advance(self, step):
        """Apply once and call physics. Only acceptance advances the tick."""
        self._check()
        self._check_step(step)
        if isinstance(step, _DomainStep):
            step._live()
        return self._advance(step, single=True)

    def _advance(self, step, *, single=False):
        if self._writing or self.due:
            raise RuntimeError("Complete the sample or write first")
        consume = not self._applied and self.tick >= self._delay and (self.tick - self._delay) % self._period == 0
        if not single:
            if consume:
                self._check()
            else:
                self._check_storage()
        if consume and self.tick not in self._pending:
            raise BlockingIOError("Command not submitted")
        if self._reset_at is not None:
            self._begin_tick()
        if consume:
            self._consume()
            if self._apply is not None:
                # Preserve the receipt, but do not enter physics after retirement.
                self._check_storage()
        self._retrying = self._in_callback = True
        try:
            if isinstance(step, _DomainStep):
                count = 1
                if not single and self._reset_at is None:
                    # One pair of events covers consecutive submissions only
                    # until the next sample, due command or application hook.
                    count = self._period - self.tick % self._period
                    if self.tick < self._delay:
                        count = min(count, self._delay - self.tick)
                    else:
                        count = min(count, self._period - (self.tick - self._delay) % self._period)
                return step._submit_steps(count)
            result = step()
            if result is not None and type(result) is not bool:
                raise TypeError("Physics step must return None or a bool")
            if result is False:
                return False
        finally:
            self._in_callback = False
        self._accept()
        return True

    def _accept(self):
        self._tick += 1
        self._sampled = self._applied = self._retrying = False

    def _join_uses(self, stream):
        if self._writing or any(slot.busy for slot in self._output.slots):
            raise RuntimeError("Return all leases before draining")
        # Slot order is unrelated to last use. A reader can return an old
        # frame last, or write an earlier target after a more recent command.
        # Snapshot only events recorded by this exchange, never the current
        # end of a reader stream (which may include unrelated future work).
        latest = {}

        def include(handle, tail):
            if handle != stream.cuda_stream:
                _keep_latest(latest, handle, tail)

        for slot in (*self._output.slots, *self._input.slots):
            for handle, tail in slot.tails.items():
                if handle != self._owner.cuda_stream:
                    include(handle, tail)
        if self._summary_tail is not None:
            include(*self._summary_tail)
        for command in self._pending.values():
            if command is not None and not command[0].on_owner:
                include(*command[0].producer)
        if stream != self._owner:
            _record(self._owner_done, self._owner)
            stream.wait_event(self._owner_done)
        for _, event in latest.values():
            stream.wait_event(event)

    @contextmanager
    def _result_stream(self, stream):
        self._check()
        if not isinstance(stream, self._cuda.Stream) or stream.device != self._device:
            raise ValueError("Expected a CUDA stream on the exchange device")
        with self._cuda.stream(stream):
            if self._cuda.is_current_stream_capturing():
                raise RuntimeError("Expected a stream outside CUDA Graph capture")
            self._join_uses(stream)
            yield

    def wait_on(self, stream):
        """Order a CUDA stream after work submitted so far, without a host wait.

        Return all leases first. This orders access to application-owned
        results. It neither leases a frame nor protects results from future
        writes. Reuse on the owner still observes all original slot fences.
        """
        with self._result_stream(stream):
            pass

    @contextmanager
    def read_results(self, stream):
        """Read application-owned results before the next cycle overwrites them.

        Return all leases first. Enqueue reads only on the supplied stream,
        made current here. Even after an exception, the next gather on the
        owner and all its readers follow those reads. Independent writers
        outside the exchange still need application-provided ordering.
        """
        with self._result_stream(stream):
            self._in_callback = True
            try:
                yield
            finally:
                self._in_callback = False
                if stream != self._owner:
                    _record(self._results_done, stream)
                    try:
                        self._owner.wait_event(self._results_done)
                    except BaseException:
                        stream.synchronize()
                        raise

    def drain(self):
        """Finish all submitted device uses without consuming queued commands."""
        self._check(releasing=True)
        self._join_uses(self._owner)
        self._owner.synchronize()
        self._summary_tail = None
        for slot in (*self._output.slots, *self._input.slots):
            if slot.tails:
                _recycle(slot)

    def close(self):
        """Join outstanding device uses before releasing Graph bindings."""
        if self._closed:
            return
        self.drain()
        for reader in self._forge_readers.values():
            reader.close()
        self._forge_readers.clear()
        for transfer in (self._output, self._input):
            if transfer.graph is not None:
                transfer.graph.close()
        self._pending.clear()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
