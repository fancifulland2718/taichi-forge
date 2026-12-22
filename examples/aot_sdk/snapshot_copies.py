"""Reuse ordinary AOT snapshot copies in a single host submission loop.

SnapshotCopies manages bindings. SnapshotFrames also reserves destinations
for readers. The application owns the instances and handles copy errors.
"""

import heapq
from collections import deque
from contextlib import AbstractContextManager
from weakref import WeakKeyDictionary, ref


class SnapshotCopies(AbstractContextManager):
    """One ordinary copy per current destination, with a fixed field selection."""

    def __init__(self, names):
        if isinstance(names, str):
            raise TypeError("Pass a sequence of field names")
        self._names = tuple(names)
        if not self._names:
            raise ValueError("Select at least one field")
        # Live calls already retain both owners. Avoid keeping retired
        # instances alive after either endpoint closes its calls.
        self._source = None
        self._calls = WeakKeyDictionary()
        self._retiring = []
        self._closed = False

    def _check(self):
        if self._closed or self._retiring:
            raise RuntimeError("Snapshot copies require a new scope or a close retry")

    def _drain(self):
        # Remove only after success. A failed close blocks further updates
        # and submissions until the owner retries close().
        while self._retiring:
            self._retiring[-1].close()
            self._retiring.pop()

    def bind(self, source, destinations):
        """Reconcile a complete set of destinations without copying any data."""
        self._check()
        targets = tuple(destinations)
        if len(set(targets)) != len(targets):
            raise ValueError("Duplicate snapshot destination")
        same = self._source is not None and self._source() is source
        if same and len(targets) == len(self._calls) and all(dst in self._calls for dst in targets):
            return

        # Stage all new recordings before changing any of the working set.
        staged = WeakKeyDictionary()
        created = []
        try:
            source_ref = ref(source)
            for dst in targets:
                if same and dst in self._calls:
                    staged[dst] = self._calls[dst]
                else:
                    call = dst.prepare_copy_from(source, self._names)
                    created.append(call)
                    call.initialize()
                    staged[dst] = call
            retiring = [call for dst, call in self._calls.items() if not same or dst not in staged]
        except BaseException:
            self._retiring = created
            self._drain()
            raise

        self._source, self._calls = source_ref, staged
        self._retiring = retiring
        self._drain()

    def submit(self, destination):
        """Return the ordinary completion ticket for one selected destination."""
        self._check()
        return self._calls[destination].submit()

    def close(self):
        if not self._closed:
            self._closed = True
            self._retiring.extend(self._calls.values())
            self._calls.clear()
            self._source = None
        self._drain()

    def __exit__(self, *_):
        self.close()


class SnapshotFrames(AbstractContextManager):
    """Keep selected fields in fixed, independent destinations on one queue.

    Each capture returns one reader. Share before handing a frame to another
    consumer. End every share explicitly after its last read has been submitted
    to this same ordinary queue. Do not write through aliases or retain them
    past that point. The application owns the instances throughout the scope.
    """

    def __init__(self, names, destinations):
        self._copies = SnapshotCopies(names)
        self._targets = tuple(destinations)
        if not self._targets or len(set(self._targets)) != len(self._targets):
            raise ValueError("Supply distinct snapshot destinations")
        self._free = deque(self._targets)
        self._pending = []
        self._sequence = 0
        self._closed = False
        self._failed = False

    def capture(self, source, *, wait=False):
        """Return None on exhaustion. Only released copies may be waited on."""
        if self._closed or self._failed:
            raise RuntimeError("Close this snapshot scope before replacing it")
        if not self._free:
            if not self._pending:
                return None
            # Released copies may arrive in any order. Only the oldest
            # submitted one needs a query on this ordered queue.
            _, slot = self._pending[0]
            if not slot.complete(wait):
                return None
            heapq.heappop(self._pending)
            self._free.append(slot.destination)

        self._copies.bind(source, self._targets)
        self._sequence += 1
        slot = _Frame(self, self._free[0], self._sequence)
        reader = _Reader(slot)
        try:
            slot.ticket = self._copies.submit(slot.destination)
        except BaseException:
            # A submission error need not imply an untouched destination.
            self._failed = True
            raise
        self._free.popleft()
        return reader

    def close(self):
        if len(self._free) + len(self._pending) != len(self._targets):
            raise RuntimeError("Release all snapshot readers before closing")
        self._closed = True
        while self._pending:
            _, slot = self._pending[0]
            slot.complete(True)
            heapq.heappop(self._pending)
            self._free.append(slot.destination)
        self._copies.close()
        self._free.clear()
        self._targets = ()

    def __exit__(self, *_):
        self.close()


class _Frame:
    def __init__(self, owner, destination, sequence):
        self.owner = owner
        self.destination = destination
        self.sequence = sequence
        self.ticket = None
        self.readers = 0

    def complete(self, wait):
        if self.ticket is not None:
            try:
                if wait:
                    self.ticket.wait()
                elif not self.ticket.done():
                    return False
                self.ticket.close()
                self.ticket = None
            except BaseException:
                self.owner._failed = True
                raise
        return True


class _Reader(AbstractContextManager):
    def __init__(self, frame):
        self._frame = frame
        frame.readers += 1

    def _live(self):
        if self._frame is None:
            raise RuntimeError("Snapshot reader has been released")
        return self._frame

    def share(self):
        return _Reader(self._live())

    @property
    def destination(self):
        return self._live().destination

    def wait(self):
        """Check the copy, leaving all readers and their storage live."""
        self._live().complete(True)

    def close(self):
        frame = self._frame
        if frame is None:
            return
        self._frame = None
        frame.readers -= 1
        if not frame.readers:
            if frame.ticket is None:
                frame.owner._free.append(frame.destination)
            else:
                heapq.heappush(frame.owner._pending, (frame.sequence, frame))

    def __exit__(self, *_):
        self.close()
