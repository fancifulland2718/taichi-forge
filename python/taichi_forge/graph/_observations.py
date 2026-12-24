"""Observation publication, reader completion and reusable slot ownership."""

import os
import struct
import threading
import weakref
import numpy as np
from dataclasses import dataclass
from taichi_forge._lib import core as _ti_core
from taichi_forge.lang import impl
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang._storage_view import ndarray_view
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.lang.util import to_numpy_type
from ._storage import _graph_slot_capacity


def _copy_observation_result(result):
    return {batch: dict(values) for batch, values in result.items()}


def _observation_readback_mode():
    if os.environ.get("TI_GRAPH_COMPLETION_ATTACHED_OBSERVATION", "1") == "0":
        return "deferred_device_copy"
    arch = impl.current_cfg().arch
    if arch == _ti_core.Arch.cuda:
        return "completion_attached_pinned_copy"
    if arch in (_ti_core.Arch.x64, _ti_core.Arch.arm64, _ti_core.Arch.vulkan):
        return "completion_attached_host_visible"
    return "deferred_device_copy"

_SKIP_OBSERVATION = object()


@dataclass(frozen=True)
class GraphObservationSnapshot:
    """A complete, independently owned result from a latest-only submission."""

    index: int
    sequence: object
    workspace_lane: int
    values: dict


class _LatestObservations:
    """One Graph's bounded consumer. All access holds the Graph lifecycle lock."""

    def __init__(self):
        self.pending = []
        self.submitted = 0
        self.captured = 0
        self.delivered = 0
        self.idle = 0
        self.request_pending = False

    def _prune(self):
        # An exact writer can free the device slot without superseding
        # the last display. Only a successful newer capture replaces it.
        self.pending = [
            item for item in self.pending
            if not item[-1]._released or item[-1].retained_display
        ]

    @property
    def packet_bytes(self):
        return sum(len(state._result) for *_, state in self.pending if state._result is not None)

    def publish(self, state, completion, lane, *, idle, shared=False):
        self.submitted += 1
        if idle:
            self.idle += 1
            return
        if state is not None and self.pending:
            self.pending[-1][-1].newest = False
        self._prune()
        if state is not None:
            self.request_pending = False
            state.newest = True
            if shared:
                state.share_with_display()
            else:
                state.latest = True
            self.captured += 1
            self.pending.append((self.submitted, completion.sequence, lane, state))

    def poll(self):
        self._prune()
        for position in reversed(range(len(self.pending))):
            index, sequence, lane, state = self.pending[position]
            values = state.try_poll()
            if values is not None:
                for older in self.pending[:position]:
                    older[-1].drop_display()
                del self.pending[:position + 1]
                self.delivered += 1
                return GraphObservationSnapshot(index, sequence, lane, values)
        return None

    def statistics(self):
        self._prune()
        return {
            "submitted": self.submitted,
            "skipped": self.submitted - self.captured - self.idle,
            "idle": self.idle,
            "request_pending": self.request_pending,
            "superseded": self.captured - self.delivered - len(self.pending),
            "pending": len(self.pending),
            "delivered": self.delivered,
        }


class _GraphObservationState:
    def __init__(self, arena, slot, sequence):
        self._arena = arena
        self._slot = slot
        self._sequence = sequence
        self._completion = None
        self._attached = False
        self._tail_readback_attached = False
        self._result = None
        # latest means the display is the sole remaining owner. A shared
        # packet has the same protection from reclamation as an exact one.
        self.latest = self.newest = False
        self._consumer_lock = None
        self._reading = False
        self._discarded = False
        self._released = False
        self._lock = threading.Lock()

    @property
    def sequence(self):
        return self._sequence

    @property
    def bindings(self):
        return self._slot["bindings"]

    def attach(self, completion):
        with self._lock:
            if self._released:
                raise TaichiRuntimeError(
                    "Cannot attach a completion to a released observation slot"
                )
            self._attached = True
            self._completion = completion if completion.has_backend_work else None
        return self

    def enqueue_tail_readback(self):
        with self._lock:
            if self._released:
                raise TaichiRuntimeError(
                    "Cannot enqueue readback for a released observation slot"
                )
            if self._tail_readback_attached:
                raise TaichiRuntimeError(
                    "Graph observation readback was already enqueued"
                )
            if self._arena.readback_mode == "completion_attached_pinned_copy":
                self._arena._enqueue_slot(self._slot)
                self._tail_readback_attached = True

    def _wait_locked(self):
        if not self._attached:
            if impl.current_cfg().arch in (
                _ti_core.Arch.cuda,
                _ti_core.Arch.vulkan,
            ):
                self._arena._record_wait()
                impl.get_runtime().sync()
            return
        completion = self._completion
        if completion is None:
            return
        if not completion.done():
            self._arena._record_wait()
            completion.wait()

    def _read_locked(self):
        if self._result is None:
            if self._released:
                raise TaichiRuntimeError("Graph observation snapshot was discarded")
            self._wait_locked()
            self._result = self._arena._read_slot(
                self._slot,
                tail_readback_attached=self._tail_readback_attached,
            )
        return self._result

    def try_poll(self):
        # A concurrent ticket reader may be copying this slot. Never join
        # that copy or hold the packet lock while decoding a display.
        if not self._lock.acquire(blocking=False):
            return None
        try:
            if not self._ready_locked():
                return None
            packet = self._read_locked()
        finally:
            self._lock.release()

        # The lifecycle lock excludes another display or submission. Leave
        # the display eligible on decode failure. A ticket can independently
        # take the same immutable bytes and return the slot in the meantime.
        result = self._arena._decode(packet)
        with self._lock:
            if self._released:
                return result
            self._released = True
        self._arena._release(self._slot, self)
        return result

    def materialize(self):
        try:
            with self._lock:
                self._reading = True
                try:
                    packet = self._read_locked()
                finally:
                    self._reading = False
                release = not self._released
                self._released = True
        except BaseException:
            # No slot release follows a failed read. The submitter can
            # retry preserving this packet after we drop the reader lock.
            self._arena._read_failed()
            raise
        if release:
            self._arena._release(self._slot, self)
        return self._arena._decode(packet)

    def share_with_display(self):
        # Publish before the ticket escapes. Only the two owner drops
        # synchronize here, never a fence, host copy or decode.
        self._consumer_lock = threading.Lock()
        self._display_pending = True

    def drop_display(self, *, retiring=False):
        if self._consumer_lock is not None:
            with self._consumer_lock:
                self._display_pending = False
                if not self.latest:
                    return  # A ticket still needs the exact packet.
        # At close the arena drains display-only slots as a group,
        # checking for a fatal runtime fault before touching any fence.
        if not retiring:
            self._discard_unowned()

    def discard(self):
        if self._consumer_lock is not None:
            with self._consumer_lock:
                if self._display_pending:
                    self.latest = True  # Ticket dropped before the poll.
                    return
        self._discard_unowned()

    def _discard_unowned(self):
        release = False
        with self._lock:
            if self._released:
                return
            completion = self._completion
            if completion is None or completion.done():
                self._released = True
                release = True
            else:
                self._discarded = True
        if release:
            self._arena._release(self._slot, self)

    @property
    def retained_display(self):
        return self.newest and self._result is not None

    def _ready_locked(self):
        return self._attached and (
            self._result is not None or self._completion is None or self._completion.done()
        )

    def can_replace_display(self):
        # Only the display owns this packet. The Graph lifecycle lock keeps
        # it stable until launch, even if argument preparation releases the GIL.
        with self._lock:
            return self.latest and not self._released and self._ready_locked()

    def try_reclaim(self):
        # Only discarded packets may be reclaimed before launch.
        with self._lock:
            if self._released:
                return True
            if not self._attached or not self._discarded:
                return False
            if self._completion is not None and not self._completion.done():
                return False
            self._released = True
        self._arena._release(self._slot, self)
        return True

    def make_reusable(self, *, preserve_display=False, wait_for_reader=True):
        if not self._lock.acquire(blocking=wait_for_reader):
            return False
        try:
            if not self._released:
                # Keep at most one Graph-owned packet. Never copy an
                # obsolete or closing display.
                if self._discarded or (self.latest and not (preserve_display and self.newest)):
                    self._wait_locked()
                else:
                    self._read_locked()
                self._released = True
        finally:
            self._lock.release()
        # A reader can be between marking the packet released and
        # returning its slot. Release checks the current owner by identity.
        self._arena._release(self._slot, self)
        return True


def _probe_available(slot):
    # Submission holds the Graph lifecycle lock. Only an unsampled use
    # can outlive the slot's observation state.
    completion = slot.get("probe_use")
    if completion is None:
        return True
    if not completion.done():
        return False
    del slot["probe_use"]
    return True


class _GraphObservationArenaLease:
    def __init__(self, state, previous=None):
        self._state = state
        self._previous = previous
        self.bindings = state.bindings
        self._using_probe = False

    def before_launch(self):
        # Host-visible packs can overwrite the old display in the graph.
        # A completed CUDA tail copy has separate pinned bytes. Its device
        # sources can change without invalidating the last readable packet.
        if self._previous is not None and not self._previous._tail_readback_attached:
            self._commit_replacement()

    def _commit_replacement(self):
        # The lifecycle lock excludes another submit or poll. Until the
        # first possible write to the packet, cancellation can leave the
        # old owner installed. Never roll back a possibly partial write.
        previous = self._previous
        with previous._lock, previous._arena._lock:
            if previous._released or previous._slot["state"] is not previous:
                raise TaichiRuntimeError("Graph display slot changed before submission")
            previous._released = True
            previous._slot["state"] = self._state
            previous._arena._reuses += 1
        self._previous = None

    def attach(self, completion, *, capture_version=None):
        if self._state is None:
            return None
        state = self._state.attach(completion)
        # A failed preparation never changes placement. Do not keep a
        # retired binding or its device allocations alive for a cache hit.
        if capture_version is not None:
            state._slot["capture_version"] = weakref.ref(capture_version)
        else:
            state._slot.pop("capture_version", None)
        if self._using_probe:
            state._slot["probe_captures"] += 1
        self._state = None
        return state

    @property
    def probe_slot(self):
        return self._state._slot["index"]

    @property
    def has_probe(self):
        return "probe" in self._state._slot

    @property
    def probe_available(self):
        return _probe_available(self._state._slot)

    def claim_local_probe(self):
        # Reclamation of this slot already requires completion, including
        # discarded samples. Keep scratch out of the packed readback sources.
        slot = self._state._slot
        self._using_probe = True
        return slot

    def enqueue_tail_readback(self):
        if self._state is not None:
            if self._previous is not None:
                self._commit_replacement()
            self._state.enqueue_tail_readback()

    def materialize(self):
        if self._state is None:
            return {}
        state = self._state
        self._state = None
        return state.materialize()

    def cancel(self):
        if self._state is not None:
            self._state.discard()
            self._state = None


class _GroupedObservationLayout:
    """Disjoint pack destinations within one private array per scalar type."""

    @classmethod
    def create(cls, nodes, packet_bytes):
        sizes = {}
        ranges = {}
        for node in nodes:
            for key, dtype, names in node._groups:
                start = sizes.get(key, (dtype, 0))[1]
                stop = start + len(names)
                ranges[node.name, key] = slice(start, stop)
                sizes[key] = dtype, stop
        # Saving just one or two copies did not repay view preparation
        # and replay costs on small retry queues. Keep their usual buffers.
        if len(ranges) - len(sizes) < 3:
            return None
        return cls(sizes, ranges, packet_bytes)

    def __init__(self, sizes, ranges, packet_bytes):
        self.sizes = sizes
        self.ranges = ranges
        self.spans = []
        offsets = {}
        offset = 0
        for key, (dtype, count) in sizes.items():
            width = np.dtype(to_numpy_type(dtype)).itemsize
            offsets[key] = offset, width
            self.spans.append(slice(offset, offset + count * width))
            offset += count * width
        if offset != packet_bytes:
            raise TaichiRuntimeError("Inconsistent grouped Graph observation size")
        # The pinned copy follows allocation order. Freeze ticket bytes in
        # the original node/group order, coalescing adjacent ranges.
        order = []
        for (_, key), span in ranges.items():
            base, width = offsets[key]
            start, stop = base + span.start * width, base + span.stop * width
            if order and order[-1].stop == start:
                start = order.pop().start
            order.append(slice(start, stop))
        self.order = tuple(order) if len(order) > 1 else ()

    def allocate(self, nodes):
        arrays = {key: ScalarNdarray(dtype, (count,)) for key, (dtype, count) in self.sizes.items()}
        bindings = {}
        try:
            for node in nodes:
                buffers = {}
                for key, _, names in node._groups:
                    storage = arrays[key]
                    if len(names) != self.sizes[key][1]:
                        storage = ndarray_view(storage, slices=(self.ranges[node.name, key],))
                    buffers[key] = storage
                bindings[node.name] = node.snapshot_bindings(buffers)
        except ValueError:
            # A view can be declined by the storage or replay consumer.
            # No bindings have escaped and no work has been submitted.
            return None
        return bindings, tuple(storage.arr for storage in arrays.values())


class _GraphObservationArena:
    """Bounded device snapshot slots with deferred packed host readback."""

    def __init__(self, nodes, capacity=None):
        self.nodes = tuple(nodes)
        self.readback_mode = _observation_readback_mode()
        self._grouped = None
        self._reader_progress = None
        # Before the first display, the next slot may already own private
        # scratch. No packet, ticket or readback allocation is needed.
        self._next_probe = {}
        if not self.nodes:
            self.capacity = 0
            self._slots = []
            self._next_sequence = 1
            self._allocations = 0
            self._reuses = 0
            self._waits = 0
            self._materializations = 0
            self._host_readback_bytes = 0
            self._lock = threading.Lock()
            return
        configured = (
            capacity
            if capacity is not None
            else os.environ.get("TI_GRAPH_OBSERVATION_SLOTS", "4")
        )
        self.capacity = _graph_slot_capacity(configured, "TI_GRAPH_OBSERVATION_SLOTS")
        # The pinned CUDA tail is already one contiguous packet. Keep the
        # same byte order on host-visible and diagnostic copy paths. Native
        # endianness without alignment matches the concatenated device arrays.
        self._decoders = []
        self._spans = []
        offset = 0
        for node in self.nodes:
            start = offset
            fields = []
            names = []
            for _, dtype, group in node._groups:
                scalar = np.dtype(to_numpy_type(dtype))
                # NumPy may use native long for 64-bit integers on LP64.
                code = scalar.char
                if code in "lL" and scalar.itemsize == 8:
                    code = "q" if code == "l" else "Q"
                fields.append(f"{len(group)}{code}")
                names.extend(group)
                size = len(group) * scalar.itemsize
                self._spans.append(slice(offset, offset + size))
                offset += size
            decoder = struct.Struct("=" + "".join(fields))
            if decoder.size != offset - start:
                raise TaichiRuntimeError("Inconsistent Graph observation scalar layout")
            self._decoders.append((node.name, tuple(names), decoder, start))
        self._packet_bytes = offset
        self._slots = []
        self._next_sequence = 1
        self._allocations = 0
        self._reuses = 0
        self._waits = 0
        self._materializations = 0
        self._host_readback_bytes = 0
        self._lock = threading.Lock()

    def _new_slot(self):
        layout = self._grouped
        grouped = layout.allocate(self.nodes) if layout is not None else None
        if grouped is None:
            layout = None
            bindings = {}
            payload_bytes = 0
            for node in self.nodes:
                node_bindings, node_bytes = node.allocate_snapshot_buffers(
                    completion_attached=(
                        self.readback_mode == "completion_attached_host_visible"
                    )
                )
                bindings[node.name] = node_bindings
                payload_bytes += node_bytes
            if payload_bytes != self._packet_bytes:
                raise TaichiRuntimeError("Inconsistent Graph observation packet size")
            sources = tuple(storage.arr for buffers in bindings.values() for storage in buffers.values())
        else:
            bindings, sources = grouped
            payload_bytes = self._packet_bytes
        slot = {
            "index": len(self._slots),
            "bindings": bindings,
            "sources": sources,
            "layout": layout,
            "payload_bytes": payload_bytes,
            "state": None,
            "cuda_readback": (
                impl.get_runtime().prog._create_cuda_graph_observation_readback(
                    payload_bytes
                )
                if self.readback_mode == "completion_attached_pinned_copy"
                else None
            ),
        }
        if self._next_probe:
            # Transfer both the address and any outstanding idle use.
            # A capture may pack here immediately, but cannot write the
            # scratch until its own completion check succeeds.
            slot.update(self._next_probe)
            self._next_probe = {}
        self._slots.append(slot)
        self._allocations += 1
        return slot

    def require_attached_readback(self):
        if not self.readback_mode.startswith("completion_attached_"):
            raise TaichiRuntimeError(
                "Latest observations require completion-attached readback"
            )

    def _free_slot(self, capture_version):
        # Slots have independent recordings. Reordering a batch of
        # published bindings need not record every shape in every slot.
        # Never wait, reclaim, or allocate to honor a preference. A free
        # packet can still have outstanding scratch use on an idle replay.
        first = None
        for slot in self._slots:
            if slot["state"] is not None:
                continue
            if capture_version is None:
                return slot
            if first is None:
                first = slot
            previous = slot.get("capture_version")
            if previous is not None and previous() is capture_version and "probe_use" not in slot:
                return slot
        return first

    def acquire(self, *, latest=False, capture_version=None):
        if not self.nodes:
            return None
        if latest:
            self.require_attached_readback()
        while True:
            with self._lock:
                allocated = False
                slot = self._free_slot(capture_version)
                if slot is None and len(self._slots) < self.capacity:
                    slot = self._new_slot()
                    allocated = True
                if slot is not None:
                    if not allocated:
                        self._reuses += 1
                    state = _GraphObservationState(self, slot, self._next_sequence)
                    self._next_sequence += 1
                    slot["state"] = state
                    return _GraphObservationArenaLease(state)
                states = tuple(item["state"] for item in self._slots)
            # State methods may re-enter _release(). Never call them under
            # the arena lock, including when a ticket is read concurrently.
            # A dropped ticket can finish after discard(). Prefer its free
            # capacity to copying or losing a live result. The flag is only
            # a hint; try_reclaim rechecks ownership and the fence under lock.
            if any(state._discarded and state.try_reclaim() for state in states):
                continue
            if latest:
                # Exact tickets cannot be reclaimed for display. In
                # particular, never join an exact reader's host copy.
                displays = (state for state in states if state.latest)
                for previous in sorted(displays, key=lambda item: item.sequence):
                    if previous.can_replace_display():
                        with self._lock:
                            state = _GraphObservationState(self, previous._slot, self._next_sequence)
                            self._next_sequence += 1
                        return _GraphObservationArenaLease(state, previous)
                return None
            else:
                oldest = min(states, key=lambda item: item.sequence)
                if oldest.make_reusable(preserve_display=True, wait_for_reader=False):
                    continue
                # The oldest packet is being read. Only displace a peer
                # that is already complete, preserving its bytes as usual.
                # Saturation still requires backpressure if none is ready.
                for state in states:
                    if state is oldest or not state._attached:
                        continue
                    completion = state._completion
                    if completion is not None and not completion.done():
                        continue
                    if state.make_reusable(preserve_display=True, wait_for_reader=False):
                        break
                else:
                    if not self._wait_for_any_reader():
                        oldest.make_reusable(preserve_display=True)

    def _wait_for_any_reader(self):
        # Only host readers can release all these slots. Subscribe under
        # the same lock as release and failure notification. Never wait on
        # this condition for a device fence or an unread ticket.
        with self._lock:
            if any(slot["state"] is None or slot["state"]._released for slot in self._slots):
                return True
            if not all(slot["state"]._reading for slot in self._slots):
                return False
            if self._reader_progress is None:
                self._reader_progress = threading.Condition(self._lock)
            self._reader_progress.wait()
            return True

    def _read_failed(self):
        with self._lock:
            if self._reader_progress is not None:
                self._reader_progress.notify()

    def available_probe(self, *, allow_first_use=False, allow_unpacked=False):
        # A ticket owns the packed bytes, not the inputs to the pack.
        # Never consume display capacity or force readback just to reuse
        # an existing scalar. The Graph lifecycle lock excludes a new
        # submission. A concurrent ticket read may release the state but
        # cannot change its attached completion. Do not take its read lock.
        # Captures fill from the front, so prefer the last available frame.
        # A fixed sampling interval may always capture on the canonical
        # lane, so no slot has scratch yet. On first contention a slot
        # without a probe can supply a new, independent address even if
        # its packed result is still pending. Never grow the arena here.
        if allow_first_use and self._slots and not any("probe" in slot for slot in self._slots):
            return self._slots[-1]
        for slot in reversed(self._slots):
            if "probe" not in slot or not _probe_available(slot):
                continue
            state = slot["state"]
            if state is not None:
                if not state._attached:
                    continue
                completion = state._completion
                if completion is not None and not completion.done():
                    continue
            return slot
        # Before any capture, borrow just the first slot's scratch.
        # Once a packet exists only use materialized slots.
        if allow_unpacked and not self._slots and _probe_available(self._next_probe):
            return self._next_probe
        return None

    def retire_latest(self):
        # No future acquire or poll will break these slot/state cycles. Drain
        # only Graph-owned samples, leaving exact results for their tickets.
        with self._lock:
            states = tuple(
                slot["state"] for slot in self._slots
                if slot["state"] is not None and slot["state"].latest
            )
        # An unsampled use has no observation state for close to drain.
        borrowed = [slot["probe_use"] for slot in (*self._slots, self._next_probe) if "probe_use" in slot]
        if states or borrowed:
            program = impl.get_runtime().prog
            if program is not None and not program._runtime_has_fatal_fault():
                for completion in borrowed:
                    if not completion.done():
                        completion.wait()
                for state in states:
                    state.make_reusable()

    def _enqueue_slot(self, slot):
        impl.get_runtime().prog._enqueue_cuda_graph_observation_readback(
            slot["cuda_readback"], slot["sources"]
        )

    def _read_slot(self, slot, *, tail_readback_attached=False):
        # Spill only completed bytes on saturation. The ticket owns its
        # packet independently of the slot, even after Graph.close().
        packet = bytearray(self._packet_bytes)
        layout = slot["layout"]
        program = impl.get_runtime().prog
        if self.readback_mode == "completion_attached_pinned_copy" and tail_readback_attached:
            program._copy_cuda_graph_observation_readback_to_host(slot["cuda_readback"], (packet,))
        else:
            view = memoryview(packet)
            hosts = [view[span] for span in (layout.spans if layout is not None else self._spans)]
            if self.readback_mode == "completion_attached_host_visible":
                program._copy_host_readable_graph_observations_to_host(slot["sources"], hosts)
            else:
                program.copy_graph_observations_to_host(slot["sources"], hosts)
        if layout is not None and layout.order:
            view = memoryview(packet)
            result = b"".join(view[span] for span in layout.order)
        else:
            result = bytes(packet)
        with self._lock:
            self._materializations += 1
            self._host_readback_bytes += len(result)
        return result

    def _decode(self, packet):
        # Return independent mappings even for repeated reads of one ticket.
        return {
            batch: dict(zip(names, decoder.unpack_from(packet, offset)))
            for batch, names, decoder, offset in self._decoders
        }

    def _record_wait(self):
        with self._lock:
            self._waits += 1

    def _release(self, slot, state):
        with self._lock:
            if slot["state"] is state:
                slot["state"] = None
                if self._reader_progress is not None:
                    self._reader_progress.notify()

    @property
    def stats(self):
        with self._lock:
            return {
                "materialized": bool(self._slots),
                "capacity": self.capacity if self.nodes else 0,
                "slots": len(self._slots),
                "reserved_bytes": self._next_probe.get("probe_bytes", 0) + sum(
                    slot["payload_bytes"] + slot.get("probe_bytes", 0) for slot in self._slots
                ),
                "allocations": self._allocations,
                "reuses": self._reuses,
                "waits": self._waits,
                "materializations": self._materializations,
                "host_readback_bytes": self._host_readback_bytes,
                "readback_mode": self.readback_mode,
            }
