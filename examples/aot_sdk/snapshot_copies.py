"""Reuse ordinary AOT snapshot copies in a single host submission loop.

This example owns only prepared calls. The application owns the instances,
decides when a destination is safe to overwrite, and handles copy errors.
"""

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
