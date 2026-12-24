"""Complete prepared workspaces with separate completion and consumption."""

from collections import deque
from dataclasses import dataclass
import heapq
import operator
import threading
from types import MappingProxyType


class WorkspaceBusyError(RuntimeError):
    """No workspace is free; outstanding results still belong to their leases."""


@dataclass
class _Slot:
    call: object
    arrays: object
    generation: int = 0
    state: str = "free"
    ticket: object = None
    submission: int = 0
    exposed: bool = False
    alternate: object = None

    @property
    def calls(self):
        return (self.call,) if self.alternate is None else (self.call, self.alternate)


class WorkspacePool:
    """One module's code, independently prepared private resources per slot.

    Create through ``Module.prepare_workspace_pool``. Arrays are allocated once
    per slot. Shared arguments retain their identity. All submissions use
    one ordered queue, either the ordinary runtime queue or the supplied
    execution domain. A completed result remains leased until release/discard.
    """

    def __init__(
        self, module, plan, capacity, *, arguments=None, arrays=None, gradients=None,
        execution_domain=None,
    ):
        from ._plan import ExecutionPlan

        if isinstance(capacity, bool):
            raise TypeError("Workspace capacity must be a positive integer")
        capacity = operator.index(capacity)
        if capacity <= 0:
            raise ValueError("Workspace capacity must be positive")
        shared, descriptions = dict(arguments or {}), dict(arrays or {})
        if shared.keys() & descriptions.keys():
            raise ValueError(
                "Shared arguments and workspace arrays must have different names"
            )
        if isinstance(plan, str):
            plan = module.execution_plan(plan)
        if not isinstance(plan, ExecutionPlan):
            raise TypeError("Expected an ExecutionPlan or an exported plan name")
        # Freeze the caller's descriptions before allocating any slot.
        descriptions = {name: dict(spec) for name, spec in descriptions.items()}
        gradient_names = dict(gradients or {})
        self._module = module
        self._execution_domain = execution_domain
        self._lock = threading.RLock()
        self._reclaimed = threading.Condition(self._lock)
        self._reclaiming = 0
        self._submitted = 0
        self._retirement_lock = threading.RLock()
        self._slots = []
        self._free, self._discarded = deque(), []
        self._closed = self._retired = False
        self._failure = None
        try:
            for index in range(capacity):
                owned = {}
                call = None
                try:
                    for name, spec in descriptions.items():
                        owned[name] = self._allocate_array(module._runtime, spec)
                    bindings = dict(shared, **owned)
                    bound_gradients = {
                        name: bindings[value] for name, value in gradient_names.items()
                    }
                    # Each prepare rebuilds the full private resource DAG. A
                    # binding-family sibling would incorrectly share state.
                    call = module.prepare_execution(
                        plan, bindings, gradients=bound_gradients, execution_domain=execution_domain
                    )
                    self._slots.append(_Slot(call, MappingProxyType(owned)))
                    self._free.append(index)
                except BaseException:
                    if call is not None:
                        try:
                            call.close()
                        except Exception:
                            pass
                    for array in owned.values():
                        try:
                            array.close()
                        except Exception:
                            pass
                    raise
        except BaseException:
            try:
                self.close()
            except Exception:
                pass
            raise

    @staticmethod
    def _allocate_array(runtime, spec):
        return runtime.ndarray(**spec)

    def _admit(self):
        if self._closed:
            raise RuntimeError("Workspace pool is closed")
        if self._failure is not None:
            raise RuntimeError(
                "Workspace pool failed; close it before preparing a replacement"
            ) from self._failure

    def _record_failure(self, failure):
        with self._lock:
            if self._failure is None:
                self._failure = failure
                self._reclaimed.notify_all()

    def acquire(self, *, wait=False):
        """Lease a free slot, optionally waiting for an already discarded result.

        Waiting never takes a still-owned result away from its consumer. If all
        slots have live leases, both modes raise WorkspaceBusyError. When
        exhausted, poll at most one ticket, in submission order regardless
        of the order in which consumers discarded their results.
        """
        with self._lock:
            self._admit()
            if self._free:
                return self._lease_free()
            # The pool submits under this same lock to one ordered queue.
            # Its oldest unclaimed prefix is the only one we need to poll.
            # Reserve it while unlocked so another caller can reclaim a
            # different slot, even if this one is waiting on the device.
            while not self._discarded:
                if not self._reclaiming:
                    raise WorkspaceBusyError(
                        "All workspace results are leased; release or discard a lease"
                    )
                if not wait:
                    raise WorkspaceBusyError(
                        "Another caller is reclaiming a discarded workspace"
                    )
                self._reclaimed.wait()
                self._admit()
                if self._free:
                    return self._lease_free()
            candidate = heapq.heappop(self._discarded)
            self._reclaiming += 1
        return self._acquire_discarded(candidate, wait)

    def _lease_free(self):
        index = self._free.popleft()
        slot = self._slots[index]
        slot.generation += 1
        slot.state = "leased"
        return WorkspaceLease(self, index, slot.generation)

    def _acquire_discarded(self, candidate, wait):
        _, index = candidate
        slot = self._slots[index]
        ticket = slot.ticket
        try:
            try:
                if wait:
                    ticket.wait()
                    ready = True
                else:
                    ready = ticket.done()
                if ready:
                    ticket.close()
                    slot.ticket = None
            except BaseException as error:
                self._record_failure(error)
                raise
            with self._lock:
                self._admit()
                if ready:
                    slot.state = "free"
                    self._free.append(index)
                else:
                    heapq.heappush(self._discarded, candidate)
                if self._free:
                    return self._lease_free()
                raise WorkspaceBusyError(
                    "Discarded workspace is still in flight; acquire(wait=True) may wait"
                )
        finally:
            with self._lock:
                self._reclaiming -= 1
                self._reclaimed.notify_all()

    def initialize(self):
        """Initialize private resources at a cold boundary before leasing slots."""
        with self._lock:
            self._admit()
            if len(self._free) != len(self._slots):
                raise WorkspaceBusyError(
                    "Initialize workspaces before acquiring leases"
                )
            try:
                for slot in self._slots:
                    slot.call.initialize()
            except BaseException as error:
                self._record_failure(error)
                raise

    @property
    def info(self):
        """Cold diagnostics; no native counters are queried on warm acquisition."""
        with self._lock:
            self._admit()
            calls = tuple(call.info for slot in self._slots for call in slot.calls)
            return dict(
                capacity=len(self._slots),
                available=len(self._free),
                discarded=len(self._discarded) + self._reclaiming,
                array_bytes=sum(
                    array.nbytes
                    for slot in self._slots
                    for array in slot.arrays.values()
                ),
                argument_bytes=sum(call["argument_bytes"] for call in calls),
                workspace_bytes=sum(call["workspace_bytes"] for call in calls),
                resource_bytes=sum(call["resource_bytes"] for call in calls),
                native_resource_bytes=sum(
                    call["native_resource_bytes"] for call in calls
                ),
            )

    def close(self):
        with self._retirement_lock:
            self._close()

    def _close(self):
        with self._lock:
            if self._retired:
                return
            self._closed = True
            self._reclaimed.notify_all()
            self._reclaimed.wait_for(lambda: not self._reclaiming)
            slots = tuple(self._slots)
        failure = None
        for slot in slots:
            if slot.ticket is not None:
                try:
                    slot.ticket.wait()
                except BaseException as error:
                    if failure is None:
                        failure = error
                try:
                    slot.ticket.close()
                    slot.ticket = None
                except BaseException as error:
                    if failure is None:
                        failure = error
            for call in slot.calls:
                try:
                    call.close()
                except BaseException as error:
                    if failure is None:
                        failure = error
            # All calls on this slot have retired their last submissions.
            private = (failure is None and self._execution_domain is not None
                       and not slot.exposed and self._module._runtime.arch == "cuda"
                       and self._module._runtime._borrower is None)
            for array in slot.arrays.values():
                try:
                    if private:
                        with self._module._runtime._lock:
                            array._memory._retire_idle()
                    else:
                        array.close()
                except BaseException as error:
                    if failure is None:
                        failure = error
        with self._lock:
            self._retired = failure is None
        if failure is not None:
            self._record_failure(failure)
            raise failure

    def __enter__(self):
        self._admit()
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class WorkspaceLease:
    """One acquisition, one submission, and explicit ownership of its results.

    ``release()`` waits and returns the slot; ``discard()`` relinquishes results
    immediately but reuse still waits for completion. Array references are valid
    only while this lease is live. Keeping a raw reference after release does
    not reserve its storage. Leaving a context calls release().
    """

    def __init__(self, pool, index, generation):
        self._pool, self._index, self._generation = pool, index, generation
        self._released = False
        self._lock = threading.RLock()

    def _slot(self):
        # The caller holds pool._lock. Lease identity prevents stale reuse.
        if self._released or self._pool._closed:
            raise RuntimeError("Workspace lease is released or its pool is closed")
        slot = self._pool._slots[self._index]
        if slot.generation != self._generation:
            raise RuntimeError("Workspace lease generation is retired")
        return slot

    @property
    def arrays(self):
        with self._lock, self._pool._lock:
            slot = self._slot()
            # Raw arrays may acquire other writers. Never infer exclusivity
            # again for this storage, even on a later acquisition.
            slot.exposed = True
            return slot.arrays

    @property
    def index(self):
        """Stable slot ordinal, valid only during this acquisition."""
        with self._pool._lock:
            self._slot()
            return self._index

    def submit(self):
        """Submit once. A busy domain leaves this lease available for retry."""
        return self._submit(False)

    def _submit(self, alternate):
        with self._lock, self._pool._lock:
            self._pool._admit()
            slot = self._slot()
            if slot.state != "leased":
                raise RuntimeError("A workspace lease can submit only once")
            try:
                ticket = (slot.alternate if alternate else slot.call).submit()
            except BaseException as error:
                slot.state = "failed"
                self._pool._record_failure(error)
                raise
            if ticket is None:
                raise WorkspaceBusyError("Workspace submission was not accepted; retry this lease")
            slot.ticket = ticket
            self._pool._submitted += 1
            slot.submission = self._pool._submitted
            slot.state = "submitted"
        return self

    def _completion(self):
        with self._pool._lock:
            slot = self._slot()
            if slot.ticket is None:
                raise RuntimeError("Workspace lease has no submitted completion")
            return slot.ticket

    def done(self):
        with self._lock:
            ticket = self._completion()
            try:
                return ticket.done()
            except BaseException as error:
                self._pool._record_failure(error)
                raise

    def wait(self):
        with self._lock:
            ticket = self._completion()
            try:
                ticket.wait()
            except BaseException as error:
                self._pool._record_failure(error)
                raise

    def _return(self, discard):
        with self._lock:
            if self._released:
                return
            pool = self._pool
            with pool._lock:
                if pool._closed:
                    self._released = True
                    return
                slot = self._slot()
                if slot.state == "failed":
                    self._released = True
                    return
                ticket = slot.ticket
            if ticket is not None and not discard:
                try:
                    ticket.wait()
                except BaseException as error:
                    pool._record_failure(error)
                    raise
            with pool._lock:
                self._released = True
                if pool._closed:
                    return
                if ticket is not None and discard:
                    slot.state = "discarded"
                    heapq.heappush(pool._discarded, (slot.submission, self._index))
                else:
                    if ticket is not None:
                        try:
                            ticket.close()
                        except BaseException as error:
                            slot.state = "failed"
                            pool._record_failure(error)
                            raise
                    slot.ticket, slot.state = None, "free"
                    pool._free.append(self._index)
                if pool._reclaiming:
                    pool._reclaimed.notify()

    def release(self):
        self._return(False)

    def discard(self):
        self._return(True)

    close = release

    def __enter__(self):
        with self._pool._lock:
            self._slot()
        return self

    def __exit__(self, *_):
        self.release()

    def __del__(self):
        try:
            self.discard()
        except Exception:
            pass
